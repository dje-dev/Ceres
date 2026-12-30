#region License notice

/*
  This file is part of the Ceres project at https://github.com/dje-dev/ceres.
  Copyright (C) 2020- by David Elliott and the Ceres Authors.

  Ceres is free software under the terms of the GNU General Public License v3.0.
  You should have received a copy of the GNU General Public License
  along with Ceres. If not, see <http://www.gnu.org/licenses/>.
*/

#endregion

#region Using directives

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Numerics.Tensors;
using System.Threading;
using System.Threading.Tasks;

using Ceres.Base.DataTypes;
using Ceres.Base.Math;
using Ceres.Base.Threading;
using Ceres.Chess.EncodedPositions;
using Ceres.Chess.EncodedPositions.Basic;
using Ceres.Chess.LC0.Batches;
using Ceres.Chess.MoveGen;
using Ceres.Chess.MoveGen.Converters;
using Ceres.Chess.NetEvaluation.Batch;
using Ceres.Chess.NNBackends.ONNXRuntime;
using Ceres.Chess.NNEvaluators.Ceres;
using Ceres.Chess.NNEvaluators.Ceres.TPG;
using Ceres.Chess.NNEvaluators.Defs;
using Ceres.Chess.UserSettings;

#endregion

namespace Ceres.Chess.NNEvaluators.TensorRT;

/// <summary>
/// TensorRT-based neural network evaluator for Ceres.
///
/// Supports:
/// - TPG (Ceres) networks with Half (FP16) or Byte (INT8) inputs
/// - LC0 (Leela Chess Zero) networks with Half (FP16) plane inputs
/// - Multi-GPU with intelligent batch splitting
/// - Exact batch size engines for optimal performance
/// </summary>
public class NNEvaluatorTensorRT : NNEvaluator
{
  const bool USE_HISTORY = true;
  const bool SUBSTITUTE_VALUE3_INTO_VALUE2_IF_FOUND = false;

  // NaN-in-output handling: count every occurrence but only log to Console
  // at most once every NAN_LOG_MIN_INTERVAL_SECONDS (cumulative total included).
  const int NAN_LOG_MIN_INTERVAL_SECONDS = 5 * 60;
  static long nanOccurrenceCount;
  static long nanLastLoggedTicks;
  static readonly Lock nanLogLock = new();

  /// <summary>
  /// If true, loads TensorRT engines in parallel across GPUs (legacy path: each device independently
  /// reads the cached .plan and deserializes; see also SHARED_BLOB_PARALLEL_LOAD_ENABLED).
  /// </summary>
  public const bool PARALLEL_ENGINE_LOAD_ENABLED = true;

  /// <summary>
  /// If true, homogeneous multi-GPU loads (Exact mode, ONNX source) read each architecture group's
  /// serialized engine blob ONCE and deserialize the group's remaining devices in parallel from that
  /// in-memory blob. Each GPU still gets its own deserialized ICudaEngine (TensorRT weights are
  /// device-local and cannot be shared across physical GPUs); this only removes the redundant
  /// per-device disk read and the global-lock serialization of deserialization. The group leader is
  /// built first so a cold cache builds and saves the .plan exactly once before any follower reads it.
  /// Set false to revert to the per-device load path.
  /// </summary>
  public const bool SHARED_BLOB_PARALLEL_LOAD_ENABLED = true;

  /// <summary>
  /// If true, the per-GPU warmup / CUDA-graph-capture pass in MultiGPUEnginePool.Warmup runs
  /// concurrently across GPUs instead of one device at a time. Each GPU uses its own EnginePool
  /// (contexts/streams/buffers/device) — exactly as the production multi-GPU inference dispatch
  /// already does — so concurrent warmup is safe. Note: per-GPU execution timings are then measured
  /// under cross-GPU contention; for homogeneous GPUs the per-identical-GPU averaging keeps the
  /// speed-normalized batch fractions ~uniform.
  /// </summary>
  public const bool PARALLEL_WARMUP_ENABLED = false;

  /// <summary>
  /// If true, a second (overlap) evaluator built with a compatible reference evaluator shares the
  /// reference's already-deserialized ICudaEngine (weights) instead of deserializing/allocating
  /// them again — cutting the overlap evaluator's startup cost and halving network weight VRAM.
  /// Set false to revert to fully independent engines per evaluator.
  /// </summary>
  public const bool SHARE_REFERENCE_ENGINE_ENABLED = true;


  /// <summary>
  /// Path to the ONNX model file.
  /// </summary>
  public readonly string ONNXFileName;

  /// <summary>
  /// Type of neural network (LC0 or TPG).
  /// </summary>
  public readonly ONNXNetExecutor.NetTypeEnum NetType;

  public readonly EnginePoolMode PoolMode;
  public readonly int[] BatchSizes;

  /// <summary>
  /// GPU IDs used by this evaluator.
  /// </summary>
  public readonly int[] GpuIDs;

  private readonly TensorRT trt;
  private INNEnginePool pool;
  private OutputTensorInfo[] outputInfos;
  private int largestEngineBatchSize;

  // Network outputs layout - sizes are per-position
  private int valueSize;
  private int value2Size;
  private int value3Size;
  private int policySize;
  private int policy2Size;
  private int mlhSize;
  private int uncVSize;
  private int uncPSize;

  // Tensor indices in output (for computing per-engine offsets)
  private int valueTensorIndex;
  private int value2TensorIndex;
  private int value3TensorIndex;
  private int policyTensorIndex;
  private int policy2TensorIndex = -1;
  private int mlhTensorIndex;
  private int uncVTensorIndex;
  private int uncPTensorIndex;
  private int pieceMoveTensorIndex = -1;
  private int pieceCaptureTensorIndex = -1;
  private int punimSelfTensorIndex = -1;
  private int punimOpponentTensorIndex = -1;
  private int qDevLowerTensorIndex = -1;
  private int qDevUpperTensorIndex = -1;
  private int actionTensorIndex = -1;

  // Per-position sizes for ply-bin tensors
  private int pieceMoveSizePerPos;
  private int pieceCaptureSizePerPos;
  private bool hasPlyBinOutputs;

  // Per-position sizes for PUNIM tensors
  private int punimSelfSizePerPos;
  private int punimOpponentSizePerPos;
  private bool hasPunimOutputs;

  // Per-position sizes for Q deviation tensors
  private int qDevLowerSize;
  private int qDevUpperSize;
  private bool hasQDeviation;

  // Per-position size for action tensor (1858 possible moves * 3 elements per position)
  private int actionSizePerPos;
  private readonly bool hasAction;

  private readonly int inputElementsPerPosition;
  private readonly int outputElementsPerPosition;

  // Input mode: byte inputs or Half inputs with /100 normalization
  private readonly bool useByteInputs;

  // Shared call-level input staging buffers (allocated lazily / grown on demand by EnsureInputBuffers)
  private byte[] squareByteBuffer;
  private Half[] inputHalfBuffer;
  private int inputBuffersCapacity; // number of positions
  private int maxBatchSize;

  // Thread-static output buffer for parallel multi-GPU processing.
  // Each GPU thread gets its own buffer, eliminating lock contention.
  [ThreadStatic]
  private static float[] threadLocalOutputFloatBuffer;
  private int outputFloatBufferSize; // Required size, stored for thread-local allocation

  // Pre-allocated ply-bin result buffers
  private Half[] plyBinMoveBuffer;
  private Half[] plyBinCaptureBuffer;

  // Pre-allocated PUNIM result buffers
  private Half[] punimSelfBuffer;
  private Half[] punimOpponentBuffer;

  // Pre-allocated result buffers to reduce GC pressure
  private FP16[] wBuffer;
  private FP16[] lBuffer;
  private FP16[] w2Buffer;
  private FP16[] l2Buffer;
  private FP16[] blendedWBuffer;
  private FP16[] blendedLBuffer;
  private FP16[] mBuffer;
  private FP16[] uncVBuffer;
  private FP16[] uncPBuffer;
  private FP16[] extraStat0Buffer;
  private FP16[] extraStat1Buffer;
  private CompressedPolicyVector[] policiesBuffer;
  private CompressedPolicyVector[] policies2Buffer;
  private CompressedActionVector[] actionsBuffer;

  // Network capabilities (determined from output tensors)
  private readonly bool isWDL;
  private readonly bool hasM;
  private readonly bool hasUncertaintyV;
  private readonly bool hasUncertaintyP;
  private readonly bool hasValueSecondary;
  private readonly bool hasPolicySecondary;

  // Warmup tracking (static lock ensures only one Warmup runs at a time across all instances)
  private bool haveWarmedUp;

  /// <inheritdoc/>
  public override bool IsWDL => isWDL;

  /// <inheritdoc/>
  public override bool HasM => hasM;

  /// <inheritdoc/>
  public override bool HasUncertaintyV => hasUncertaintyV;

  /// <inheritdoc/>
  public override bool HasUncertaintyP => hasUncertaintyP;

  /// <inheritdoc/>
  public override bool HasAction => hasAction;

  /// <inheritdoc/>
  public override bool HasValueSecondary => hasValueSecondary;

  /// <inheritdoc/>
  public override bool HasPolicySecondary => hasPolicySecondary;

  /// <inheritdoc/>
  public override bool SupportsAdvancedPolicyFeatures => true;

  protected override bool AppliesActionTemperature => true;

  protected override string NetFileName => ONNXFileName;

  /// <inheritdoc/>
  public override int MaxBatchSize => maxBatchSize;

  /// <inheritdoc/>
  public override int NumDevices => GpuIDs.Length;

  /// <summary>
  /// Lazily computed backing value for Info, and the object guarding its initialization.
  /// </summary>
  EvaluatorInfo infoCached;
  readonly Lock infoCachedLockObj = new();

  /// <inheritdoc/>

  public override EvaluatorInfo Info
  {
    get
    {
      if (ONNXFileName == null)
      {
        return null;
      }

      lock (infoCachedLockObj)
      {
        return infoCached ??= new EvaluatorInfo(0, FileSizeBytesOrZero(ONNXFileName));
      }
    }
  }

  /// <inheritdoc/>
  public override int PaddedBatchCapacity(int numPositions)
  {
    if (pool == null || numPositions <= 0 || numPositions >= MaxBatchSize)
    {
      return numPositions;
    }

    return Math.Min(MaxBatchSize, pool.PaddedBatchCapacity(numPositions));
  }

  /// <summary>
  /// Types of input(s) required by the evaluator.
  /// TPG nets consume only the TPG converter output (built from CompactHistories) plus
  /// Positions/Moves/State; the LC0 board planes are never read (FillInputLC0 is the LC0-only
  /// branch), so Boards is not requested and producers skip plane encoding entirely.
  /// </summary>
  public override InputTypes InputsRequired => NetType == ONNXNetExecutor.NetTypeEnum.TPG
                                             ? InputTypes.Positions | InputTypes.Moves
                                               | (HasState ? InputTypes.State : 0) | InputTypes.CompactHistories
                                             : InputTypes.Positions | InputTypes.Boards | InputTypes.Moves
                                               | (HasState ? InputTypes.State : 0);




  /// <summary>
  /// Creates evaluator with pool of exact batch size engines for intelligent batch splitting.
  /// Uses MultiGPUEnginePool for multi-GPU support and optimized batch handling.
  /// </summary>
  /// <param name="onnxFileName">Path to ONNX model file</param>
  /// <param name="netType">Type of neural network (LC0 or TPG)</param>
  /// <param name="poolMode">Engine pool mode (Exact or Range)</param>
  /// <param name="batchSizes">Array of exact batch sizes for engines</param>
  /// <param name="buildOptions">Optional TensorRT build options (null uses default BF16)</param>
  /// <param name="gpuIDs">GPU IDs to use, defaults to [0]</param>
  /// <param name="useCudaGraphs">Enable CUDA graphs for faster inference</param>
  /// <param name="softMaxBatchSize">Soft max batch size (can exceed largest engine via splitting)</param>
  /// <param name="enginePool">Optional pool with another kind of engine. TensorRT is then not used at all, and the build options are ignored.</param>
  public NNEvaluatorTensorRT(string onnxFileName,
                             ONNXNetExecutor.NetTypeEnum netType,
                             EnginePoolMode poolMode,
                             int[] batchSizes,
                             TensorRTBuildOptions? buildOptions,
                             int[] gpuIDs = null,
                             bool useCudaGraphs = false,
                             int softMaxBatchSize = 0,
                             int optimizationLevel = 3,
                             bool forceBF16 = false,
                             bool refittable = false,
                             int fp32AllNormsOverride = -1,
                             NNEvaluatorTensorRT referenceEvaluator = null,
                             INNEnginePool enginePool = null)
  {
    if (!File.Exists(onnxFileName))
    {
      throw new FileNotFoundException($"ONNX model file not found: {onnxFileName}");
    }

    ONNXFileName = onnxFileName;
    NetType = netType;
    PoolMode = poolMode;
    BatchSizes = batchSizes;
    GpuIDs = gpuIDs ?? [0];
    EngineNetworkID = System.IO.Path.GetFileNameWithoutExtension(onnxFileName);

    if (enginePool != null)
    {
      pool = enginePool;
      maxBatchSize = softMaxBatchSize > 0 ? softMaxBatchSize : pool.MaxEngineBatchSize;
    }
    else
    {
      trt = TensorRT.Instance;
      pool = CreateTensorRTPool(onnxFileName, netType, poolMode, batchSizes, buildOptions, useCudaGraphs, softMaxBatchSize,
                                optimizationLevel, forceBF16, refittable, fp32AllNormsOverride, referenceEvaluator);
    }

    // Query actual max batch size from pool AFTER construction (may differ if optimization rebuilt engines)
    largestEngineBatchSize = pool.MaxEngineBatchSize;

    inputElementsPerPosition = pool.InputElementsPerPosition;
    outputElementsPerPosition = pool.OutputElementsPerPosition;
    outputInfos = pool.GetOutputTensorInfo();
    useByteInputs = pool.UseByteInputs;

    string inputTensorName = pool.GetInputName(0);

    int tensorIndex = 0;
    foreach (OutputTensorInfo info in outputInfos)
    {
      int sizePerPos = (int)(info.Size / largestEngineBatchSize);

      // Normalize output name: strip "/output/" prefix (LC0 format) and map "wdl" to "value"
      string name = info.Name.ToLower();
      if (name.StartsWith("/output/"))
      {
        name = name["/output/".Length..];
      }
      if (name == "wdl")
      {
        name = "value";
      }

      switch (name)
      {
        case "value":
          valueTensorIndex = tensorIndex;
          valueSize = sizePerPos;
          break;
        case "value2":
          value2TensorIndex = tensorIndex;
          value2Size = sizePerPos;
          break;
        case "value3":
          value3TensorIndex = tensorIndex;
          value3Size = sizePerPos;
          break;
        case "policy":
          policyTensorIndex = tensorIndex;
          policySize = sizePerPos;
          break;
        case "policy2":
          policy2TensorIndex = tensorIndex;
          policy2Size = sizePerPos;
          break;
        case "mlh":
          mlhTensorIndex = tensorIndex;
          mlhSize = sizePerPos;
          break;
        case "unc":
        case "uncertainty_v":
        case "unc_v":
          uncVTensorIndex = tensorIndex;
          uncVSize = sizePerPos;
          break;
        case "uncertainty_p":
        case "uncertainty_policy":
        case "unc_p":
          uncPTensorIndex = tensorIndex;
          uncPSize = sizePerPos;
          break;
        case "piece_move":
          pieceMoveTensorIndex = tensorIndex;
          pieceMoveSizePerPos = sizePerPos;
          break;
        case "piece_capture":
          pieceCaptureTensorIndex = tensorIndex;
          pieceCaptureSizePerPos = sizePerPos;
          break;
        case "punim_self":
          punimSelfTensorIndex = tensorIndex;
          punimSelfSizePerPos = sizePerPos;
          break;
        case "punim_opponent":
          punimOpponentTensorIndex = tensorIndex;
          punimOpponentSizePerPos = sizePerPos;
          break;
        case "q_deviation_lower":
        case "q_deviation_loser":
          qDevLowerTensorIndex = tensorIndex;
          qDevLowerSize = sizePerPos;
          break;
        case "q_deviation_upper":
          qDevUpperTensorIndex = tensorIndex;
          qDevUpperSize = sizePerPos;
          break;
        case "action":
          actionTensorIndex = tensorIndex;
          actionSizePerPos = sizePerPos;
          break;
      }
      tensorIndex++;
    }

    isWDL = valueSize == 3;
    hasM = mlhSize > 0;
    hasUncertaintyV = uncVSize > 0;
    hasUncertaintyP = uncPSize > 0;
    hasValueSecondary = value2Size > 0 || (SUBSTITUTE_VALUE3_INTO_VALUE2_IF_FOUND && value3Size > 0);
    hasPolicySecondary = policy2Size > 0;
    hasPlyBinOutputs = pieceMoveSizePerPos == 512 && pieceCaptureSizePerPos == 512;
    hasPunimOutputs = punimSelfSizePerPos == 8 && punimOpponentSizePerPos == 8;
    hasAction = actionSizePerPos == EncodedPolicyVector.POLICY_VECTOR_LENGTH * 3; // [B, 1858, 3] - WDL logits for all possible moves
    hasQDeviation = qDevLowerSize > 0 && qDevUpperSize > 0;

    // Call-level input staging buffers (squareByteBuffer / inputHalfBuffer) are allocated
    // lazily and grown on demand according to the actual per-call batch size via EnsureInputBuffers,
    // rather than pre-sized to the (soft) maxBatchSize. This way a large softMaxBatchSize
    // headroom costs no host memory unless/until a batch that large actually arrives — the
    // common case (search MaxBatchSize == 1024) never materializes the 4096-sized buffers.
    // (The internal engine sub-batch splitting does NOT shrink these: they must hold the
    //  whole call's input. The output/result buffers below are likewise sized to the whole
    //  call by contract, so they remain pre-allocated to maxBatchSize.)

    outputFloatBufferSize = (int)pool.MaxTotalOutputSize;

    // Pre-allocate result buffers
    wBuffer = new FP16[maxBatchSize];
    lBuffer = new FP16[maxBatchSize];
    w2Buffer = hasValueSecondary ? new FP16[maxBatchSize] : Array.Empty<FP16>();
    l2Buffer = hasValueSecondary ? new FP16[maxBatchSize] : Array.Empty<FP16>();
    blendedWBuffer = hasValueSecondary ? new FP16[maxBatchSize] : Array.Empty<FP16>();
    blendedLBuffer = hasValueSecondary ? new FP16[maxBatchSize] : Array.Empty<FP16>();
    mBuffer = hasM ? new FP16[maxBatchSize] : Array.Empty<FP16>();
    uncVBuffer = hasUncertaintyV ? new FP16[maxBatchSize] : Array.Empty<FP16>();
    uncPBuffer = hasUncertaintyP ? new FP16[maxBatchSize] : Array.Empty<FP16>();
    extraStat0Buffer = hasQDeviation ? new FP16[maxBatchSize] : Array.Empty<FP16>();
    extraStat1Buffer = hasQDeviation ? new FP16[maxBatchSize] : Array.Empty<FP16>();
    policiesBuffer = new CompressedPolicyVector[maxBatchSize];
    policies2Buffer = hasPolicySecondary ? new CompressedPolicyVector[maxBatchSize] : Array.Empty<CompressedPolicyVector>();
    actionsBuffer = hasAction ? new CompressedActionVector[maxBatchSize] : null;
    plyBinMoveBuffer = hasPlyBinOutputs ? new Half[maxBatchSize * 512] : Array.Empty<Half>();
    plyBinCaptureBuffer = hasPlyBinOutputs ? new Half[maxBatchSize * 512] : Array.Empty<Half>();
    punimSelfBuffer = hasPunimOutputs ? new Half[maxBatchSize * 8] : Array.Empty<Half>();
    punimOpponentBuffer = hasPunimOutputs ? new Half[maxBatchSize * 8] : Array.Empty<Half>();

    // Important to capture possible CUDA graphs and timing statistics up front
    Warmup();
  }


  /// <summary>
  /// Builds (or loads from the cache) the TensorRT engines. Also sets the maximum batch size.
  /// </summary>
  private MultiGPUEnginePool CreateTensorRTPool(string onnxFileName, ONNXNetExecutor.NetTypeEnum netType, EnginePoolMode poolMode,
                                                int[] batchSizes, TensorRTBuildOptions? buildOptions, bool useCudaGraphs, int softMaxBatchSize,
                                                int optimizationLevel, bool forceBF16, bool refittable, int fp32AllNormsOverride,
                                                NNEvaluatorTensorRT referenceEvaluator)
  {
    // Build per-GPU sizes: use provided sizesPerGPU or replicate batchSizes for all GPUs
    int[][] effectiveSizesPerGPU = new int[GpuIDs.Length][];
    for (int i = 0; i < GpuIDs.Length; i++)
    {
      effectiveSizesPerGPU[i] = AdjustToSM(GpuIDs[i], batchSizes);
    }

    string cacheDir = ONNXExecutor.GetTRTEngineCacheDir(onnxFileName);

    if (!string.IsNullOrEmpty(cacheDir))
    {
      System.IO.Directory.CreateDirectory(cacheDir);
    }

    // Compute max batch size for soft limit (pre-pool creation estimate)
    int maxEngineBatchSizeAll = poolMode == EnginePoolMode.Range
                                          ? effectiveSizesPerGPU.Max(s => s[^1])
                                          : effectiveSizesPerGPU.Max(s => s.Max());
    maxBatchSize = softMaxBatchSize > 0 ? softMaxBatchSize : maxEngineBatchSizeAll;

    string graphsLabel = useCudaGraphs ? " [CUDA Graphs]" : "";
    Console.WriteLine($"Creating NNEvaluatorTensorRT for {onnxFileName}{graphsLabel}");
    Console.WriteLine($"  GPUs: [{string.Join(", ", GpuIDs)}]  Batch sizes: [{string.Join(", ", batchSizes)}]");

    TensorRTBuildOptions options;
    if (buildOptions.HasValue)
    {
      options = buildOptions.Value;
      options.UseCudaGraphs = useCudaGraphs ? 1 : 0;
    }
    else
    {
      options = TensorRTBuildOptions.Default;
      options.BuilderOptimizationLevel = optimizationLevel;
      if (optimizationLevel == 5)
      {
        options.TilingOptimizationLevel = 3; // Also do tiling search, but this can be slow.
      }
      options.UseFP16 = 1;
      options.UseBF16 = 0;
      options.FP32PostAttentionNorm = 1;
      options.FP32Softmax = 1;
      options.FP32AllNorms = 3; // scope 3 = smolgen norms only (sufficient, zero perf cost)

      // NOTE: BF16 is best on datacenter cards (works for all nets, no upcasting required)
      //       Consumer cards can use FP32+post attention norm which is high accuraacy for most nets
      if (netType == ONNXNetExecutor.NetTypeEnum.TPG)
      {
        //options.FP32SmolgenNorm = 1;
      }
      options.UseCudaGraphs = useCudaGraphs ? 1 : 0;
    }

    if (forceBF16)
    {
      options.UseBF16 = 1;
      options.UseFP16 = 0;
      options.FP32PostAttentionNorm = 0;
      options.FP32PostAttentionNormStrict = 0;
      options.FP32SmolgenNorm = 0;
      options.FP32Softmax = 0;
      options.FP32AllNorms = 0;
    }

    if (refittable)
    {
      options.Refittable = 1;
    }

    if (fp32AllNormsOverride >= 0)
    {
      options.FP32AllNorms = fp32AllNormsOverride;
    }

    options.Validate();

    Console.WriteLine($"  Build options: FP16={options.UseFP16}, BF16={options.UseBF16}, FP32PostAttentionNorm={options.FP32PostAttentionNorm}, FP32Softmax={options.FP32Softmax}, FP32AllNorms={options.FP32AllNorms}, UseCUDAGraphs={options.UseCudaGraphs}");

    const int MIN_BATCH_SIZE_PER_GPU = 6;

    // If a compatible reference evaluator was supplied, share its already-deserialized engine(s)
    // rather than deserializing/allocating the network weights again. Requires identical engine
    // identity (same ONNX, GPUs, pool mode, batch sizes) and a non-refittable engine (refit would
    // mutate the shared weights). Falls back to an independent build otherwise.
    MultiGPUEnginePool referencePool = null;
    if (SHARE_REFERENCE_ENGINE_ENABLED && referenceEvaluator != null && !refittable)
    {
      if (CanShareEngineWith(referenceEvaluator, onnxFileName, poolMode, batchSizes, GpuIDs))
      {
        referencePool = (MultiGPUEnginePool)referenceEvaluator.pool;
        Console.WriteLine("  Sharing engine weights from reference evaluator (no re-deserialize).");
      }
      else
      {
        Console.WriteLine("  NOTE: reference evaluator engine identity differs; building independent engine (no sharing).");
      }
    }

    return new MultiGPUEnginePool(trt, onnxFileName, effectiveSizesPerGPU, poolMode, options, 0, 0, GpuIDs,
                                  MIN_BATCH_SIZE_PER_GPU, cacheDir, referencePool: referencePool);
  }

  private static readonly object warmupLock = new();

  /// <summary>
  /// Performs warmup by running dummy evaluations at each defined batch size.
  /// Only executes on first call; subsequent calls are no-ops.
  /// </summary>

  public override void Warmup()
  {
    if (haveWarmedUp)
    {
      return;
    }

    lock (warmupLock)
    {
      if (haveWarmedUp)
      {
        return;
      }

      // Determine batch sizes to warm up based on pool mode
      int[] warmupSizes;
      if (PoolMode == EnginePoolMode.Range)
      {
        // For Range mode, warm up at each range maximum
        warmupSizes = BatchSizes;
      }
      else
      {
        // For Exact mode, warm up at each exact batch size
        warmupSizes = BatchSizes;
      }

      // Allocate dummy input buffers for warmup
      int maxWarmupSize = warmupSizes.Max();
      Half[] dummyOutputBuffer = new Half[maxWarmupSize * outputElementsPerPosition];

      foreach (int batchSize in warmupSizes)
      {
        if (useByteInputs)
        {
          byte[] dummyInput = new byte[batchSize * inputElementsPerPosition];
          pool.ProcessBytes(dummyInput, dummyOutputBuffer, batchSize);
        }
        else
        {
          Half[] dummyInput = new Half[batchSize * inputElementsPerPosition];
          pool.Process(dummyInput, dummyOutputBuffer, batchSize);
        }
      }

      // Now that the engine is warmed up (CUDA graphs captured, device at full clocks), estimate
      // realistic throughput from timed runs so EstNPSBatch / EstNPSSingleton reflect this device +
      // engine rather than the conservative defaults. Best-effort: a measurement failure must never
      // abort warmup (the engine still works, just with default NPS estimates).
      try
      {
        const int NUM_TIMING_ITERATIONS = 10;
        int bigSize = maxWarmupSize;
        int singletonRunSize = warmupSizes.Min();

        double bestBigSecs = MeasureBestBatchSeconds(bigSize, NUM_TIMING_ITERATIONS);
        double bestSingletonSecs = MeasureBestBatchSeconds(singletonRunSize, NUM_TIMING_ITERATIONS);

        float bigBatchNPS = bestBigSecs > 0 && bestBigSecs < double.MaxValue ? (float)(bigSize / bestBigSecs) : 0;
        // A single position cannot be evaluated any faster than the smallest batch the engine runs,
        // so realistic singleton throughput is 1 / (time for the smallest warmed-up batch).
        float singletonNPS = bestSingletonSecs > 0 && bestSingletonSecs < double.MaxValue ? (float)(1.0 / bestSingletonSecs) : 0;

        SetEstimatedNPS(singletonNPS, bigBatchNPS);
      }
      catch (Exception exc)
      {
        Console.WriteLine($"Warning: NNEvaluatorTensorRT NPS estimation failed, using default estimates. {exc.Message}");
      }

      haveWarmedUp = true;
    }
  }


  /// <summary>
  /// Runs the given batch size through the execution pool <paramref name="numIterations"/> times with
  /// dummy (zero) inputs and returns the best (minimum) elapsed seconds observed. Used only for
  /// throughput estimation during warmup. The pool call is synchronous (it writes results into the
  /// host output buffer), so wall-clock timing around it measures device-busy time.
  /// </summary>
  double MeasureBestBatchSeconds(int batchSize, int numIterations)
  {
    Half[] outputBuffer = new Half[batchSize * outputElementsPerPosition];
    double bestSeconds = double.MaxValue;

    if (useByteInputs)
    {
      byte[] dummyInput = new byte[batchSize * inputElementsPerPosition];
      for (int i = 0; i < numIterations; i++)
      {
        Stopwatch sw = Stopwatch.StartNew();
        pool.ProcessBytes(dummyInput, outputBuffer, batchSize);
        sw.Stop();
        bestSeconds = Math.Min(bestSeconds, sw.Elapsed.TotalSeconds);
      }
    }
    else
    {
      Half[] dummyInput = new Half[batchSize * inputElementsPerPosition];
      for (int i = 0; i < numIterations; i++)
      {
        Stopwatch sw = Stopwatch.StartNew();
        pool.Process(dummyInput, outputBuffer, batchSize);
        sw.Stop();
        bestSeconds = Math.Min(bestSeconds, sw.Elapsed.TotalSeconds);
      }
    }

    return bestSeconds;
  }


  /// <summary>
  /// Converter function for converting positions to flat TPG format.
  /// Must be set before evaluation.
  /// </summary>
  public Action<NNEvaluatorOptions, IEncodedPositionBatchFlat, bool, Memory<byte>, Memory<Half>, short[]> ConverterToFlat { get; set; }
  public Func<NNEvaluatorOptions, object, Memory<byte>, int> ConverterToFlatFromTPG = null;

  // Thread-static buffers for native input conversion
  [ThreadStatic] static byte[] inputsPrimaryNative;


  /// <summary>
  /// Ensures the call-level input staging buffers are large enough to hold numPos positions,
  /// growing them on demand (grow-only; never shrinks). Sized according to the batches seen rather than
  /// the (soft) maxBatchSize so the softMaxBatchSize headroom costs no host memory until a batch
  /// that large actually arrives. Mirrors the constructor's by-net-type / by-input-type allocation.
  /// Must be called single-threaded at the top of an evaluation, before any input fill or the
  /// (parallel) sub-batch handler runs.
  ///
  /// The capacity is at least doubled, because batches become larger little by little during a search.
  /// Growing only to the size of the current batch would discard a buffer of up to several megabytes
  /// again and again (hundreds of megabytes in total, causing garbage collections of generation 2).
  /// </summary>
  private void EnsureInputBuffers(int numPos)
  {
    if (numPos <= inputBuffersCapacity)
    {
      return;
    }

    inputBuffersCapacity = Math.Max(numPos, Math.Min(maxBatchSize, 2 * inputBuffersCapacity));

    if (NetType == ONNXNetExecutor.NetTypeEnum.TPG)
    {
      // One page more than used, because the used parts of the arrays of several evaluators must not share a page (see CNETDriver.TryRegisterPinned).
      int numBytes = inputBuffersCapacity * 64 * TPGRecord.BYTES_PER_SQUARE_RECORD;
      squareByteBuffer = GC.AllocateArray<byte>(numBytes + Environment.SystemPageSize, pinned: true);
      if (useByteInputs)
      {
        pool.SetInputBuffer(squareByteBuffer, numBytes);
      }
    }

    if (!useByteInputs)
    {
      inputHalfBuffer = new Half[inputBuffersCapacity * inputElementsPerPosition];
    }
  }


  /// <summary>
  /// Optional worker method which evaluates batch of positions which are already converted into native format needed by evaluator.
  /// </summary>
  /// <param name="positionsNativeInput">The positions in native TPG format</param>
  /// <param name="usesSecondaryInputs">Whether secondary inputs are used (not supported)</param>
  /// <param name="numPositions">Number of positions in the batch</param>
  /// <param name="posMoveIsLegal">Function to check if a move is legal for a position</param>
  /// <param name="retrieveSupplementalResults">Whether to retrieve supplemental results</param>
  /// <returns>The position evaluation batch</returns>
  public override IPositionEvaluationBatch DoEvaluateNativeIntoBuffers(object positionsNativeInput, bool usesSecondaryInputs,
                                                                       int numPositions, Func<int, int, bool> posMoveIsLegal,
                                                                       bool retrieveSupplementalResults = false)
  {
    if (numPositions > MaxBatchSize)
    {
      throw new Exception($"Batch size {numPositions} too large, evaluator constructed for max {MaxBatchSize}.");
    }

    if (HasState)
    {
      throw new NotImplementedException("State not supported");
    }
    if (usesSecondaryInputs)
    {
      throw new NotImplementedException("Secondary inputs not supported");
    }
    System.Diagnostics.Debug.Assert(!retrieveSupplementalResults);

    if (NetType != ONNXNetExecutor.NetTypeEnum.TPG)
    {
      throw new Exception("DoEvaluateNativeIntoBuffers only supported for TPG net type.");
    }

    if (ConverterToFlatFromTPG == null)
    {
      throw new Exception("ConverterToFlatFromTPG must be provided");
    }

    EnsureInputBuffers(numPositions);

    // Allocate thread-static buffers if needed (sized to the actual batch, grown on demand)
    int requiredBufferSize = numPositions * 64 * TPGRecord.BYTES_PER_SQUARE_RECORD;

    if (inputsPrimaryNative == null || inputsPrimaryNative.Length < requiredBufferSize)
    {
      inputsPrimaryNative = new byte[requiredBufferSize];
    }

    // Convert native input to flat format
    int numConverted = ConverterToFlatFromTPG(Options, positionsNativeInput, inputsPrimaryNative);

    if (useByteInputs)
    {
      // Copy converted bytes directly to squareByteBuffer for ProcessBytesWithHandler
      Array.Copy(inputsPrimaryNative, squareByteBuffer, numConverted);
    }
    else
    {
      // Convert byte buffer to half buffer with /100 scaling
      int elemsToCopy = numPositions * inputElementsPerPosition;
      Memory<byte> sourceBytes = new Memory<byte>(inputsPrimaryNative, 0, elemsToCopy);
      Memory<Half> targetHalfs = new Memory<Half>(inputHalfBuffer, 0, elemsToCopy);
      TPGConvertersToFlat.CopyAndDivideSIMD(sourceBytes, targetHalfs, 100.0f);
    }

    return ProcessNativeBatchWithPool(numPositions, posMoveIsLegal);
  }


  /// <summary>
  /// Process native batch using MultiGPUEnginePool.
  /// Similar to ProcessBatchWithPool but uses pre-converted native inputs.
  /// </summary>
  private PositionEvaluationBatch ProcessNativeBatchWithPool(int numPos, Func<int, int, bool> posMoveIsLegal)
  {
    // Reuse pre-allocated buffers (sized to maxBatchSize)
    FP16[] w = wBuffer;
    FP16[] l = lBuffer;
    FP16[] w2 = w2Buffer;
    FP16[] l2 = l2Buffer;
    FP16[] m = mBuffer;
    FP16[] uncV = uncVBuffer;
    FP16[] uncP = uncPBuffer;
    FP16[] extraStat0 = extraStat0Buffer;
    FP16[] extraStat1 = extraStat1Buffer;
    CompressedPolicyVector[] policies = policiesBuffer;
    CompressedPolicyVector[] pol2 = policies2Buffer;
    CompressedActionVector[] actions = hasAction ? actionsBuffer : Array.Empty<CompressedActionVector>();
    Half[] plyBinMove = plyBinMoveBuffer;
    Half[] plyBinCapture = plyBinCaptureBuffer;
    Half[] punimSelf = punimSelfBuffer;
    Half[] punimOpponent = punimOpponentBuffer;

    // Get option values for value head temperature
    float valueHead1Temperature = Options?.ValueHead1Temperature ?? 1.0f;
    float valueHead2Temperature = Options?.ValueHead2Temperature ?? 1.0f;
    float valueHead1TemperatureScaling = Options?.Value1UncertaintyTemperatureScalingFactor ?? 0.0f;
    float valueHead2TemperatureScaling = Options?.Value2UncertaintyTemperatureScalingFactor ?? 0.0f;

    // Policy2 blend parameters
    float fractionPolicyHead2 = (hasPolicySecondary ? Options?.FractionPolicyHead2 : null) ?? 0.0f;
    bool policy2BlendLogits = Options?.Policy2BlendLogits ?? true;
    float policy1Temperature = Options?.Policy1Temperature ?? 1.0f;
    float policy2Temperature = Options?.Policy2Temperature ?? 1.0f;
    float actionTemperature = Options?.ActionTemperature > 0 ? Options.ActionTemperature : 1.0f; // no automatic choice here, only the search needs it

    // Capture buffer size for thread-local allocation in handler
    int requiredBufferSize = outputFloatBufferSize;

    SubBatchOutputHandler handler = (int globalStartPosition, int positionCount, int engineBatchSize, IntPtr rawOutputPtr, int outputElementCount) =>
    {
      // Ensure thread-local buffer is allocated
      if (threadLocalOutputFloatBuffer == null || threadLocalOutputFloatBuffer.Length < requiredBufferSize)
      {
        threadLocalOutputFloatBuffer = new float[requiredBufferSize];
      }

      // Vectorized conversion from Half to float (directly from pinned host memory)
      unsafe
      {
        ReadOnlySpan<Half> rawSpan = new ReadOnlySpan<Half>((void*)rawOutputPtr, outputElementCount);
        TensorPrimitives.ConvertToSingle(rawSpan, threadLocalOutputFloatBuffer.AsSpan(0, outputElementCount));
      }

      ExtractSubBatchResultsNative(globalStartPosition, positionCount, engineBatchSize,
                                   threadLocalOutputFloatBuffer, rawOutputPtr, w, l, w2, l2, m, uncV, uncP, policies,
                                   pol2, actions,
                                   plyBinMove, plyBinCapture, punimSelf, punimOpponent,
                                   extraStat0, extraStat1,
                                   valueHead1Temperature, valueHead2Temperature,
                                   valueHead1TemperatureScaling, valueHead2TemperatureScaling,
                                   fractionPolicyHead2, policy2BlendLogits,
                                   policy1Temperature, policy2Temperature,
                                   NetType == ONNXNetExecutor.NetTypeEnum.TPG,
                                   posMoveIsLegal, actionTemperature);
    };

    if (useByteInputs)
    {
      pool.ProcessBytesWithHandler(squareByteBuffer, numPos, handler);
    }
    else
    {
      pool.ProcessWithHandler(inputHalfBuffer, numPos, handler);
    }

    // Apply value head blending if FractionValueHead2 is specified
    float fractionValueHead2 = Options?.FractionValueHead2 ?? 0.0f;
    FP16[] finalW, finalL;

    if (fractionValueHead2 > 0.0f && hasValueSecondary)
    {
      float fractionValueHead1 = 1.0f - fractionValueHead2;
      FP16[] blendedW = blendedWBuffer;
      FP16[] blendedL = blendedLBuffer;

      for (int i = 0; i < numPos; i++)
      {
        blendedW[i] = (FP16)((float)w[i] * fractionValueHead1 + (float)w2[i] * fractionValueHead2);
        blendedL[i] = (FP16)((float)l[i] * fractionValueHead1 + (float)l2[i] * fractionValueHead2);
      }
      finalW = blendedW;
      finalL = blendedL;
    }
    else
    {
      finalW = w;
      finalL = l;
    }

    return new PositionEvaluationBatch(
      isWDL: IsWDL,
      hasM: HasM,
      hasUncertaintyV: HasUncertaintyV,
      hasUncertaintyP: hasUncertaintyP,
      hasAction: hasAction,
      hasValueSecondary: hasValueSecondary,
      hasState: false,
      numPos: numPos,
      policies: policies,
      actionProbabilties: actions,
      w: finalW,
      l: finalL,
      w2: w2,
      l2: l2,
      m: m,
      uncertaintyV: uncV,
      uncertaintyP: uncP,
      states: default,
      activations: default,
      stats: default,
      plyBinMoveProbs: hasPlyBinOutputs ? plyBinMove : default,
      plyBinCaptureProbs: hasPlyBinOutputs ? plyBinCapture : default,
      punimSelfProbs: hasPunimOutputs ? punimSelf : default,
      punimOpponentProbs: hasPunimOutputs ? punimOpponent : default,
      extraStat0: hasQDeviation ? extraStat0 : default,
      extraStat1: hasQDeviation ? extraStat1 : default,
      hasPolicySecondary: hasPolicySecondary,
      policies2: hasPolicySecondary ? pol2 : default);
  }


  /// <summary>
  /// Holds computed offsets into the output tensor buffer for each output type.
  /// </summary>
  private readonly struct TensorOffsets
  {
    public readonly int Value;
    public readonly int Value2;
    public readonly int Policy;
    public readonly int Policy2;
    public readonly int Mlh;
    public readonly int UncV;
    public readonly int UncP;
    public readonly int PieceMove;
    public readonly int PieceCapture;
    public readonly int PunimSelf;
    public readonly int PunimOpponent;
    public readonly int QDevLower;
    public readonly int QDevUpper;
    public readonly int Action;

    public TensorOffsets(int value, int value2, int policy, int policy2, int mlh, int uncV, int uncP,
                         int pieceMove, int pieceCapture, int punimSelf, int punimOpponent,
                         int qDevLower, int qDevUpper, int action)
    {
      Value = value;
      Value2 = value2;
      Policy = policy;
      Policy2 = policy2;
      Mlh = mlh;
      UncV = uncV;
      UncP = uncP;
      PieceMove = pieceMove;
      PieceCapture = pieceCapture;
      PunimSelf = punimSelf;
      PunimOpponent = punimOpponent;
      QDevLower = qDevLower;
      QDevUpper = qDevUpper;
      Action = action;
    }
  }


  /// <summary>
  /// Computes tensor offsets for a given engine batch size.
  /// </summary>
  private TensorOffsets ComputeTensorOffsets(int engineBatchSize)
  {
    int valueOffset = 0;
    int value2Offset = 0;
    int value3Offset = 0;
    int policyOffset = 0;
    int policy2Offset = 0;
    int mlhOffset = 0;
    int uncVOffset = 0;
    int uncPOffset = 0;
    int pieceMoveOffset = 0;
    int pieceCaptureOffset = 0;
    int punimSelfOffset = 0;
    int punimOpponentOffset = 0;
    int qDevLowerOffset = 0;
    int qDevUpperOffset = 0;
    int actionOffset = 0;

    int currentOffset = 0;
    for (int t = 0; t < outputInfos.Length; t++)
    {
      int sizePerPos = (int)(outputInfos[t].Size / largestEngineBatchSize);
      int tensorSize = engineBatchSize * sizePerPos;

      if (t == valueTensorIndex)
      {
        valueOffset = currentOffset;
      }
      else if (t == value2TensorIndex)
      {
        value2Offset = currentOffset;
      }
      else if (t == value3TensorIndex)
      {
        value3Offset = currentOffset;
      }
      else if (t == policyTensorIndex)
      {
        policyOffset = currentOffset;
      }
      else if (t == policy2TensorIndex)
      {
        policy2Offset = currentOffset;
      }
      else if (t == mlhTensorIndex)
      {
        mlhOffset = currentOffset;
      }
      else if (t == uncVTensorIndex)
      {
        uncVOffset = currentOffset;
      }
      else if (t == uncPTensorIndex)
      {
        uncPOffset = currentOffset;
      }
      else if (t == pieceMoveTensorIndex)
      {
        pieceMoveOffset = currentOffset;
      }
      else if (t == pieceCaptureTensorIndex)
      {
        pieceCaptureOffset = currentOffset;
      }
      else if (t == punimSelfTensorIndex)
      {
        punimSelfOffset = currentOffset;
      }
      else if (t == punimOpponentTensorIndex)
      {
        punimOpponentOffset = currentOffset;
      }
      else if (t == qDevLowerTensorIndex)
      {
        qDevLowerOffset = currentOffset;
      }
      else if (t == qDevUpperTensorIndex)
      {
        qDevUpperOffset = currentOffset;
      }
      else if (t == actionTensorIndex)
      {
        actionOffset = currentOffset;
      }

      // Align to 256-byte boundary (128 fp16 elements)
      const int ALIGN = 128;
      currentOffset += (tensorSize + ALIGN - 1) / ALIGN * ALIGN;
    }

    // Substitute value3 into value2 if enabled and value3 is present
    int effectiveValue2Offset = (SUBSTITUTE_VALUE3_INTO_VALUE2_IF_FOUND && value3Size > 0) ? value3Offset : value2Offset;

    return new TensorOffsets(valueOffset, effectiveValue2Offset, policyOffset, policy2Offset, mlhOffset, uncVOffset, uncPOffset,
                             pieceMoveOffset, pieceCaptureOffset, punimSelfOffset, punimOpponentOffset,
                             qDevLowerOffset, qDevUpperOffset, actionOffset);
  }


  /// <summary>
  /// Converts the output heads from FP16 to float, EXCEPT the large policy and action heads, and only
  /// for the used positions [0, count).
  /// </summary>
  /// <remarks>
  /// Also reports (and neutralizes) any NaN in the heads it converts. The test rides along with
  /// the conversion, while each head is still hot in cache.
  /// </remarks>
  /// <returns>True if any converted head contained a NaN (which has been replaced by 0).</returns>
  private bool PerfConvertNonPolicyHeads(ReadOnlySpan<Half> rawSpan, Span<float> floatBuf, int count, int engineBatchSize)
  {
    bool anyNaN = false;

    const int ALIGN = 128;
    int currentOffset = 0;
    for (int t = 0; t < outputInfos.Length; t++)
    {
      int sizePerPos = (int)(outputInfos[t].Size / largestEngineBatchSize);
      int tensorSize = engineBatchSize * sizePerPos;

      if (t != policyTensorIndex && !(hasAction && t == actionTensorIndex) && sizePerPos > 0)
      {
        int n = count * sizePerPos;
        ReadOnlySpan<Half> sourceSlice = rawSpan.Slice(currentOffset, n);
        Span<float> destSlice = floatBuf.Slice(currentOffset, n);
        TensorPrimitives.ConvertToSingle(sourceSlice, destSlice);

        // Tested on the FP16 source (half the bandwidth of the float result, and an early-exit
        // bitmask test rather than a full reduction).
        if (MathUtils.ContainsNaN(sourceSlice))
        {
          anyNaN = true;

          // Substitute 0 so downstream consumers of this head see a sane value.
          for (int i = 0; i < destSlice.Length; i++)
          {
            if (float.IsNaN(destSlice[i]))
            {
              destSlice[i] = 0;
            }
          }
        }
      }

      currentOffset += (tensorSize + ALIGN - 1) / ALIGN * ALIGN;
    }

    return anyNaN;
  }


  /// <summary>
  /// Applies softmax with bin reversal to 8-bin logits, writing to destination.
  /// Used for ply-bin and PUNIM outputs.
  /// </summary>
  private static void SoftmaxReversed8Bins(float[] source, int srcOffset, Half[] dest, int dstOffset)
  {
    float max = source[srcOffset];
    for (int b = 1; b < 8; b++)
    {
      float v = source[srcOffset + b];
      if (v > max) max = v;
    }

    float expSum = 0;
    Span<float> exps = stackalloc float[8];
    for (int b = 0; b < 8; b++)
    {
      float e = MathF.Exp(source[srcOffset + b] - max);
      exps[b] = e;
      expSum += e;
    }

    float invSum = 1.0f / expSum;
    for (int b = 0; b < 8; b++)
    {
      dest[dstOffset + b] = (Half)(exps[7 - b] * invSum);
    }
  }


  /// <summary>
  /// Extracts ply-bin outputs (piece_move and piece_capture) for a single position.
  /// </summary>
  private static void ExtractPlyBinOutputs(float[] subBatchOutput, int posPieceMoveOffset, int posPieceCaptureOffset,
                                           Half[] plyBinMove, Half[] plyBinCapture, int destOffset)
  {
    // piece_move: softmax per square (8 bins), reverse bin order
    for (int sq = 0; sq < 64; sq++)
    {
      SoftmaxReversed8Bins(subBatchOutput, posPieceMoveOffset + sq * 8, plyBinMove, destOffset + sq * 8);
    }

    // piece_capture: softmax per square (8 bins), reverse bin order
    for (int sq = 0; sq < 64; sq++)
    {
      SoftmaxReversed8Bins(subBatchOutput, posPieceCaptureOffset + sq * 8, plyBinCapture, destOffset + sq * 8);
    }
  }


  /// <summary>
  /// Extracts PUNIM outputs (punim_self and punim_opponent) for a single position.
  /// </summary>
  private static void ExtractPunimOutputs(float[] subBatchOutput, int posPunimSelfOffset, int posPunimOpponentOffset,
                                          Half[] punimSelf, Half[] punimOpponent, int punimDestOffset)
  {
    SoftmaxReversed8Bins(subBatchOutput, posPunimSelfOffset, punimSelf, punimDestOffset);
    SoftmaxReversed8Bins(subBatchOutput, posPunimOpponentOffset, punimOpponent, punimDestOffset);
  }


  /// <summary>
  /// Extract results from a sub-batch output buffer for native inputs.
  /// Uses posMoveIsLegal callback instead of batch.Moves for policy extraction.
  /// </summary>
  private unsafe void ExtractSubBatchResultsNative(int startPos, int count, int engineBatchSize,
                                            float[] subBatchOutput, IntPtr rawHalfPtr,
                                            FP16[] w, FP16[] l, FP16[] w2, FP16[] l2, FP16[] m, FP16[] uncV, FP16[] uncP,
                                            CompressedPolicyVector[] policies,
                                            CompressedPolicyVector[] policies2,
                                            CompressedActionVector[] actions,
                                            Half[] plyBinMove, Half[] plyBinCapture,
                                            Half[] punimSelf, Half[] punimOpponent,
                                            FP16[] extraStat0, FP16[] extraStat1,
                                            float valueHead1Temperature, float valueHead2Temperature,
                                            float valueHead1TemperatureScaling, float valueHead2TemperatureScaling,
                                            float fractionPolicyHead2, bool policy2BlendLogits,
                                            float policy1Temperature, float policy2Temperature,
                                            bool wdlIsLogistic,
                                            Func<int, int, bool> posMoveIsLegal,
                                            float actionTemperature = 1)
  {
    // Compute tensor offsets once outside the parallel loop
    TensorOffsets offsets = ComputeTensorOffsets(engineBatchSize);

    // Get policy temperature
    float policyTemperature = Options?.PolicyTemperature ?? 1.0f;

    const int POSITIONS_PER_THREAD = 32;
    ParallelUtils.For(0, count, POSITIONS_PER_THREAD, i =>
    {
      int resultIndex = startPos + i;

      // ===== Extract MLH =====
      if (hasM)
      {
        int posMlhOffset = offsets.Mlh + i * mlhSize;
        m[resultIndex] = (FP16)MathF.Max(subBatchOutput[posMlhOffset] * 100, 0);
      }

      // ===== Extract Uncertainty V =====
      float uncertaintyV = 0;
      if (hasUncertaintyV)
      {
        int posUncVOffset = offsets.UncV + i * uncVSize;
        uncertaintyV = subBatchOutput[posUncVOffset];
        uncV[resultIndex] = (FP16)uncertaintyV;
      }

      // ===== Extract Uncertainty P =====
      if (hasUncertaintyP)
      {
        int posUncPOffset = offsets.UncP + i * uncPSize;
        uncP[resultIndex] = (FP16)subBatchOutput[posUncPOffset];
      }

      // ===== Extract Value Head 1 =====
      int posValueOffset = offsets.Value + i * valueSize;
      (float value1W, float value1L) = ExtractValueHead(subBatchOutput, posValueOffset, isWDL, wdlIsLogistic,
                                                        valueHead1Temperature, valueHead1TemperatureScaling, uncertaintyV);
      w[resultIndex] = (FP16)value1W;
      l[resultIndex] = (FP16)value1L;

      // ===== Extract Value Head 2 (if present) =====
      if (hasValueSecondary)
      {
        int posValue2Offset = offsets.Value2 + i * value2Size;
        // N.B. head 2 is assumed always WDL when present.
        (float w2Val, float l2Val) = ExtractValueHead(subBatchOutput, posValue2Offset, isWDL: true, wdlIsLogistic,
                                                      valueHead2Temperature, valueHead2TemperatureScaling, uncertaintyV);
        w2[resultIndex] = (FP16)w2Val;
        l2[resultIndex] = (FP16)l2Val;
      }

      // ===== Extract Policy using posMoveIsLegal callback =====
      int batchIndex = startPos + i;
      int posPolicyOffset = offsets.Policy + i * policySize;
      ReadOnlySpan<float> policyLogits = subBatchOutput.AsSpan().Slice(posPolicyOffset, policySize);

      // Collect legal move indices and policy1 logits
      Span<int> indices = stackalloc int[128];
      Span<float> logits = stackalloc float[128];
      int numMoves = 0;
      float maxLogit = float.NegativeInfinity;

      for (int moveIndex = 0; moveIndex < policySize && numMoves < 128; moveIndex++)
      {
        if (posMoveIsLegal(batchIndex, moveIndex))
        {
          float logit = policyLogits[moveIndex];
          indices[numMoves] = moveIndex;
          logits[numMoves] = logit;
          if (logit > maxLogit)
          {
            maxLogit = logit;
          }
          numMoves++;
        }
      }

      if (numMoves == 0)
      {
        return;
      }

      indices = indices.Slice(0, numMoves);
      logits = logits.Slice(0, numMoves);

      // ===== Extract Action (if present) =====
      // IMPORTANT: Must extract actions BEFORE CompressedPolicyVector.Initialize,
      // because Initialize sorts the indices span in-place (when alreadySorted: false).
      if (hasAction)
      {
        ExtractActions((Half*)rawHalfPtr + offsets.Action + i * actionSizePerPos, indices, ref actions[resultIndex], actionTemperature);
      }

      bool policyInitialized = false;
      if (hasPolicySecondary)
      {
        // Read policy2 logits for the same legal moves
        int posPolicy2Offset = offsets.Policy2 + i * policy2Size;
        ReadOnlySpan<float> policy2Logits = subBatchOutput.AsSpan().Slice(posPolicy2Offset, policy2Size);

        Span<float> logits2 = stackalloc float[numMoves];
        float maxLogit2 = float.NegativeInfinity;
        for (int mv = 0; mv < numMoves; mv++)
        {
          float lg2 = policy2Logits[indices[mv]];
          logits2[mv] = lg2;
          if (lg2 > maxLogit2)
          {
            maxLogit2 = lg2;
          }
        }

        // Store unblended policy2 (always, when present)
        Span<float> p2Probs = stackalloc float[numMoves];
        TensorPrimitives.Subtract(logits2, maxLogit2, p2Probs);
        if (policyTemperature != 1.0f)
        {
          TensorPrimitives.Multiply(p2Probs, 1.0f / policyTemperature, p2Probs);
        }
        TensorPrimitives.Exp(p2Probs, p2Probs);
        float sum2 = TensorPrimitives.Sum(p2Probs);

        // Detect numeric underflow for unblended policy2
        Debug.Assert(sum2 > 0 && !float.IsNaN(sum2),
          $"Softmax underflow in unblended policy2 (Native): sum2={sum2}. " +
          $"numMoves={numMoves}, policyTemperature={policyTemperature}, maxLogit2={maxLogit2}");

        if (sum2 > 0)
        {
          TensorPrimitives.Multiply(p2Probs, 1.0f / sum2, p2Probs);
        }
        CompressedPolicyVector.Initialize(ref policies2[resultIndex], SideType.White, indices, p2Probs, alreadySorted: false);

        if (fractionPolicyHead2 > 0)
        {
          if (policy2BlendLogits)
          {
            // Apply per-head temperatures to logits before blending (in logit space).
            // Temperature is applied by dividing logits: logits_tempered = (logits - max) / temperature.
            // We subtract max BEFORE temperature scaling to prevent numeric overflow/underflow
            // when temperature < 1 (which amplifies the logits).
            Span<float> temperedLogits1 = stackalloc float[numMoves];
            Span<float> temperedLogits2 = stackalloc float[numMoves];

            if (policy1Temperature != 1.0f)
            {
              // Subtract max first, then apply temperature
              TensorPrimitives.Subtract(logits, maxLogit, temperedLogits1);
              TensorPrimitives.Multiply(temperedLogits1, 1.0f / policy1Temperature, temperedLogits1);
            }
            else
            {
              // Still subtract max for consistency
              TensorPrimitives.Subtract(logits, maxLogit, temperedLogits1);
            }

            if (policy2Temperature != 1.0f)
            {
              // Subtract max first, then apply temperature
              TensorPrimitives.Subtract(logits2, maxLogit2, temperedLogits2);
              TensorPrimitives.Multiply(temperedLogits2, 1.0f / policy2Temperature, temperedLogits2);
            }
            else
            {
              // Still subtract max for consistency
              TensorPrimitives.Subtract(logits2, maxLogit2, temperedLogits2);
            }

            // Blend in logit space: weighted average of tempered logits, then softmax
            float frac1 = 1.0f - fractionPolicyHead2;
            for (int mv = 0; mv < numMoves; mv++)
            {
              logits[mv] = frac1 * temperedLogits1[mv] + fractionPolicyHead2 * temperedLogits2[mv];
            }
            // Recompute maxLogit for the blended logits
            maxLogit = logits[0];
            for (int mv = 1; mv < numMoves; mv++)
            {
              if (logits[mv] > maxLogit)
              {
                maxLogit = logits[mv];
              }
            }
          }
          else
          {
            // Probability blending: softmax each head with per-head temperature, then blend
            float p1CombinedTemp = policyTemperature * policy1Temperature;
            TensorPrimitives.Subtract(logits, maxLogit, logits);
            if (p1CombinedTemp != 1.0f)
            {
              TensorPrimitives.Multiply(logits, 1.0f / p1CombinedTemp, logits);
            }
            TensorPrimitives.Exp(logits, logits);
            float sum1 = TensorPrimitives.Sum(logits);
            if (sum1 > 0)
            {
              TensorPrimitives.Multiply(logits, 1.0f / sum1, logits);
            }

            float frac1 = 1.0f - fractionPolicyHead2;
            if (policy2Temperature != 1.0f)
            {
              Span<float> temperedP2 = stackalloc float[numMoves];
              float p2CombinedTemp = policyTemperature * policy2Temperature;
              TensorPrimitives.Subtract(logits2, maxLogit2, temperedP2);
              if (p2CombinedTemp != 1.0f)
              {
                TensorPrimitives.Multiply(temperedP2, 1.0f / p2CombinedTemp, temperedP2);
              }
              TensorPrimitives.Exp(temperedP2, temperedP2);
              float sumT2 = TensorPrimitives.Sum(temperedP2);
              if (sumT2 > 0)
              {
                TensorPrimitives.Multiply(temperedP2, 1.0f / sumT2, temperedP2);
              }
              for (int mv = 0; mv < numMoves; mv++)
              {
                logits[mv] = frac1 * logits[mv] + fractionPolicyHead2 * temperedP2[mv];
              }
            }
            else
            {
              for (int mv = 0; mv < numMoves; mv++)
              {
                logits[mv] = frac1 * logits[mv] + fractionPolicyHead2 * p2Probs[mv];
              }
            }
            if (hasAction)
            {
              CompressedPolicyVector.Initialize(ref policies[resultIndex], SideType.White, indices, logits, alreadySorted: false,
                                                withActions: true, ref actions[resultIndex]);
            }
            else
            {
              CompressedPolicyVector.Initialize(ref policies[resultIndex], SideType.White, indices, logits, alreadySorted: false);
            }
            policyInitialized = true;
          }
        }
      }

      if (!policyInitialized)
      {
        // Apply softmax (for unblended policy1 or logit-blended result)
        TensorPrimitives.Subtract(logits, maxLogit, logits);

        if (policyTemperature != 1.0f)
        {
          float invPolicyTemp = 1.0f / policyTemperature;
          TensorPrimitives.Multiply(logits, invPolicyTemp, logits);
        }

        TensorPrimitives.Exp(logits, logits);

        float sum = TensorPrimitives.Sum(logits);

        // Detect numeric underflow: if sum is 0 or NaN, softmax failed (likely due to extreme temperature scaling)
        Debug.Assert(sum > 0 && !float.IsNaN(sum),
          $"Softmax underflow in ExtractSubBatchResultsNative: sum={sum}. " +
          $"numMoves={numMoves}, policyTemperature={policyTemperature}, maxLogit={maxLogit}");

        if (sum > 0)
        {
          float invSum = 1.0f / sum;
          TensorPrimitives.Multiply(logits, invSum, logits);
        }

        if (hasAction)
        {
          CompressedPolicyVector.Initialize(ref policies[resultIndex], SideType.White, indices, logits, alreadySorted: false,
                                            withActions: true, ref actions[resultIndex]);
        }
        else
        {
          CompressedPolicyVector.Initialize(ref policies[resultIndex], SideType.White, indices, logits, alreadySorted: false);
        }
      }

      // ===== Extract Ply-Bin Outputs (if present) =====
      if (hasPlyBinOutputs)
      {
        int destOffset = resultIndex * 512;
        int posPieceMoveOffset = offsets.PieceMove + i * pieceMoveSizePerPos;
        int posPieceCaptureOffset = offsets.PieceCapture + i * pieceCaptureSizePerPos;
        ExtractPlyBinOutputs(subBatchOutput, posPieceMoveOffset, posPieceCaptureOffset, plyBinMove, plyBinCapture, destOffset);
      }

      // ===== Extract PUNIM Outputs (if present) =====
      if (hasPunimOutputs)
      {
        int punimDestOffset = resultIndex * 8;
        int posPunimSelfOffset = offsets.PunimSelf + i * punimSelfSizePerPos;
        int posPunimOpponentOffset = offsets.PunimOpponent + i * punimOpponentSizePerPos;
        ExtractPunimOutputs(subBatchOutput, posPunimSelfOffset, posPunimOpponentOffset, punimSelf, punimOpponent, punimDestOffset);
      }

      // ===== Extract Q Deviation Outputs (if present) =====
      if (hasQDeviation)
      {
        extraStat0[resultIndex] = (FP16)subBatchOutput[offsets.QDevLower + i * qDevLowerSize];
        extraStat1[resultIndex] = (FP16)subBatchOutput[offsets.QDevUpper + i * qDevUpperSize];
      }
    });
  }


  /// <summary>
  /// Number of threads currently inside the evaluation path (expected to never exceed one).
  /// </summary>
  int numThreadsInEvaluate;


  /// <inheritdoc/>
  protected override IPositionEvaluationBatch DoEvaluateIntoBuffers(IEncodedPositionBatchFlat batch, bool retrieveSupplementalResults = false)
  {
    // This evaluation path is not reentrant: the batch being extracted (handlerBatch), the pinned
    // input buffer and every result buffer are instance fields reused across calls. Two threads
    // inside it at once therefore produce results silently attributed to the wrong positions, or
    // an IndexOutOfRange/NullReference deep inside ExtractSubBatchResults when the batches differ
    // in size. Fail loudly instead: a caller which shares one evaluator instance across threads
    // must serialize the calls itself (see NNEvaluator.BuffersLock).
    if (System.Threading.Interlocked.Increment(ref numThreadsInEvaluate) != 1)
    {
      System.Threading.Interlocked.Decrement(ref numThreadsInEvaluate);
      throw new InvalidOperationException($"NNEvaluatorTensorRT ({Description}) was entered concurrently by more than "
                                        + "one thread. This evaluator is not reentrant; serialize the callers, give each "
                                        + "concurrent user its own evaluator instance, or use a pooled evaluator.");
    }

    try
    {
      return DoEvaluateIntoBuffersNonReentrant(batch, retrieveSupplementalResults);
    }
    finally
    {
      System.Threading.Interlocked.Decrement(ref numThreadsInEvaluate);
    }
  }


  /// <summary>
  /// Performs the evaluation. Never call directly: DoEvaluateIntoBuffers enforces the
  /// single threaded access this method (and the instance buffers it uses) requires.
  /// </summary>
  private IPositionEvaluationBatch DoEvaluateIntoBuffersNonReentrant(IEncodedPositionBatchFlat batch, bool retrieveSupplementalResults)
  {
    int numPos = batch.NumPos;
    if (numPos > maxBatchSize)
    {
      throw new ArgumentException($"Batch size {numPos} exceeds maximum {maxBatchSize}");
    }

    EnsureInputBuffers(numPos);

    // LC0 path: the plane->Half conversion is deferred to FillInputLC0, invoked inside
    // ProcessWithHandlerDirect, which writes the result straight into the pinned input
    // buffer (no managed staging buffer / redundant copy). Only TPG pre-fills its buffer here.
    if (NetType != ONNXNetExecutor.NetTypeEnum.LC0)
    {
      // TPG path: convert positions to flat TPG byte format
      if (ConverterToFlat == null)
      {
        throw new InvalidOperationException("ConverterToFlat must be set before evaluation for TPG networks");
      }

      Memory<byte> byteBuffer = new Memory<byte>(squareByteBuffer, 0, numPos * 64 * TPGRecord.BYTES_PER_SQUARE_RECORD);
      Memory<Half> emptyHalf = Memory<Half>.Empty;
      ConverterToFlat(Options, batch, USE_HISTORY, byteBuffer, emptyHalf, null);

      // Apply PlySinceLastMove transformation for each position in the batch.
      // Pass pre-computed LastMovePlies if available; otherwise history-based estimation is used.
      // Only apply if Options is NNEvaluatorOptionsCeres; otherwise skip ply-since logic entirely.
      if (Options is NNEvaluatorOptionsCeres ceresOptions)
      {
        ReadOnlySpan<byte> lastMovePlies = batch.LastMovePlies.IsEmpty ? default : batch.LastMovePlies.Span.Slice(0, numPos * 64);
        ApplyPlySinceLastMoveTransformationToTPGBuffer(byteBuffer.Span, numPos, ceresOptions.PlySinceLastMoveMode, lastMovePlies);
      }
    }

    return ProcessBatchWithPool(batch, numPos);
  }


  /// <summary>
  /// Process batch using MultiGPUEnginePool with callback-based tensor-major extraction.
  /// </summary>
  private PositionEvaluationBatch ProcessBatchWithPool(IEncodedPositionBatchFlat batch, int numPos)
  {
    // Reuse pre-allocated buffers (sized to maxBatchSize)
    FP16[] w = wBuffer;
    FP16[] l = lBuffer;
    FP16[] w2 = w2Buffer;
    FP16[] l2 = l2Buffer;
    FP16[] m = mBuffer;
    FP16[] uncV = uncVBuffer;
    FP16[] uncP = uncPBuffer;
    FP16[] extraStat0 = extraStat0Buffer;
    FP16[] extraStat1 = extraStat1Buffer;
    CompressedPolicyVector[] policies = policiesBuffer;
    CompressedPolicyVector[] pol2 = policies2Buffer;
    CompressedActionVector[] actions = hasAction ? actionsBuffer : Array.Empty<CompressedActionVector>();
    Half[] plyBinMove = plyBinMoveBuffer;
    Half[] plyBinCapture = plyBinCaptureBuffer;
    Half[] punimSelf = punimSelfBuffer;
    Half[] punimOpponent = punimOpponentBuffer;

    // Set per-call state for the cached output handler. The handler is an instance
    // method whose delegate is allocated once (cachedHandler), avoiding a per-batch
    // closure + delegate allocation. All other state it needs (buffers, option-derived
    // parameters) is read from instance fields; only the batch varies per call.
    handlerBatch = batch;
    SubBatchOutputHandler handler = cachedHandler ??= OutputHandler;

    // For the TPG half path, perform the byte->Half conversion BEFORE the timed
    // backend region below so this managed (C#) work is not counted as backend time.
    bool isTPGHalfPath = NetType != ONNXNetExecutor.NetTypeEnum.LC0 && !useByteInputs;
    if (isTPGHalfPath)
    {
      // TPG half path: convert byte buffer to half buffer with /100 scaling
      int elemsToCopy = numPos * inputElementsPerPosition;
      Memory<byte> sourceBytes = new Memory<byte>(squareByteBuffer, 0, elemsToCopy);
      Memory<Half> targetHalfs = new Memory<Half>(inputHalfBuffer, 0, elemsToCopy);
      TPGConvertersToFlat.CopyAndDivideSIMD(sourceBytes, targetHalfs, 100.0f);
    }

    // Bracket the pool dispatch (the full GPU round-trip: H2D copy + inference +
    // D2H copy + stream sync) as "backend time" for utilization measurement.
    BackendTimeTracker tracker = this.BackendTimeTracker;

    // Exclusive device execution: when the NNEvaluatorSet installed a shared gate
    // (see NNEvaluator.DeviceExclusiveExecutionLock), the two evaluators' dispatches
    // execute on the shared device one at a time, back-to-back (work-conserving FIFO),
    // rather than concurrently on independent streams. Any wait here occurs while the
    // device is busy with the companion evaluator's batch. To keep CPU work out of the
    // exclusively-held region, the LC0 plane->Half conversion is performed BEFORE
    // acquiring the gate (into the managed scratch buffer, then dispatched via the
    // standard path — the same combination ProcessWithHandlerDirect's own multi-sub-batch
    // fallback uses); TPG/Ceres nets already convert above, outside this region.
    //
    // Small batches need not wait. Large ones would finish together if they ran concurrently, and the device would then be
    // idle while both iterators select. But small ones leave most of the device idle anyway, and in searches which find few
    // new positions (long endgames with a large reused graph) the iterators would mostly wait for each other.
    object deviceGate = numPos <= pool.MaxPositionsWithoutWaiting ? null : DeviceExclusiveExecutionLock;
    bool lc0PreconvertedForGate = NetType == ONNXNetExecutor.NetTypeEnum.LC0 && deviceGate != null;
    if (lc0PreconvertedForGate)
    {
      FillInputLC0(new Memory<Half>(inputHalfBuffer, 0, numPos * inputElementsPerPosition));
    }

    // If possible upload the batch before waiting for the device. Enter then returns as soon as the batch was
    // launched, possibly by the thread of the other evaluator at the moment its own batch was complete, and the
    // device is released before the last results are extracted. Neither leaves the device idle.
    DeviceExecutionGate gate = deviceGate as DeviceExecutionGate;
    bool sendBytes = useByteInputs && NetType != ONNXNetExecutor.NetTypeEnum.LC0;
    if (gate != null && (sendBytes ? pool.TryPrepare(squareByteBuffer, numPos) : pool.TryPrepare(inputHalfBuffer, numPos)))
    {
      gate.Enter(cachedLaunchPrepared ??= LaunchPrepared);
      holdsDevice = true;
      try
      {
        if (sendBytes)
        {
          pool.CompletePrepared(squareByteBuffer, handler, cachedReleaseDevice ??= ReleaseDevice);
        }
        else
        {
          pool.CompletePrepared(inputHalfBuffer, handler, cachedReleaseDevice ??= ReleaseDevice);
        }
      }
      finally
      {
        if (holdsDevice)
        {
          ReleaseDevice();
        }
      }
    }
    else
    {
      if (gate != null)
      {
        gate.Enter(null);
      }
      else if (deviceGate != null)
      {
        Monitor.Enter(deviceGate);
      }
      tracker?.EnterBackend();
      try
      {
        if (lc0PreconvertedForGate)
        {
          // LC0 with exclusive gate: input already converted above, outside the gate.
          pool.ProcessWithHandler(inputHalfBuffer, numPos, handler);
        }
        else if (NetType == ONNXNetExecutor.NetTypeEnum.LC0)
        {
          // LC0: convert the 112-plane input directly into the pinned input buffer via
          // FillInputLC0 (no managed staging buffer + redundant copy). handlerBatch was set above.
          // inputHalfBuffer is passed only as scratch for the rare multi-sub-batch fallback.
          pool.ProcessWithHandlerDirect(numPos, cachedFillInputLC0 ??= FillInputLC0, handler, inputHalfBuffer);
        }
        else if (useByteInputs)
        {
          // TPG byte path
          pool.ProcessBytesWithHandler(squareByteBuffer, numPos, handler);
        }
        else
        {
          // TPG half path (input already converted into inputHalfBuffer above)
          pool.ProcessWithHandler(inputHalfBuffer, numPos, handler);
        }
      }
      finally
      {
        tracker?.ExitBackend();
        if (gate != null)
        {
          gate.Exit();
        }
        else if (deviceGate != null)
        {
          Monitor.Exit(deviceGate);
        }
      }
    }

    // Apply value head blending into separate buffers if FractionValueHead2 is specified
    // This preserves original w/l (head 1) values, matching ONNX behavior where W1/L1 remain accessible
    float fractionValueHead2 = Options?.FractionValueHead2 ?? 0.0f;
    FP16[] finalW, finalL;

    if (fractionValueHead2 > 0.0f && hasValueSecondary)
    {
      // Blend into pre-allocated buffers, preserving original head 1 values
      float fractionValueHead1 = 1.0f - fractionValueHead2;
      FP16[] blendedW = blendedWBuffer;
      FP16[] blendedL = blendedLBuffer;

      for (int i = 0; i < numPos; i++)
      {
        blendedW[i] = (FP16)((float)w[i] * fractionValueHead1 + (float)w2[i] * fractionValueHead2);
        blendedL[i] = (FP16)((float)l[i] * fractionValueHead1 + (float)l2[i] * fractionValueHead2);
      }
      finalW = blendedW;
      finalL = blendedL;
    }
    else
    {
      // No blending - use head 1 values directly
      finalW = w;
      finalL = l;
    }

    return new PositionEvaluationBatch(
      isWDL: IsWDL,
      hasM: HasM,
      hasUncertaintyV: HasUncertaintyV,
      hasUncertaintyP: hasUncertaintyP,
      hasAction: hasAction,
      hasValueSecondary: hasValueSecondary,
      hasState: false,
      numPos: numPos,
      policies: policies,
      actionProbabilties: actions,
      w: finalW,
      l: finalL,
      w2: w2,
      l2: l2,
      m: m,
      uncertaintyV: uncV,
      uncertaintyP: uncP,
      states: default,
      activations: default,
      stats: default,
      plyBinMoveProbs: hasPlyBinOutputs ? plyBinMove : default,
      plyBinCaptureProbs: hasPlyBinOutputs ? plyBinCapture : default,
      punimSelfProbs: hasPunimOutputs ? punimSelf : default,
      punimOpponentProbs: hasPunimOutputs ? punimOpponent : default,
      extraStat0: hasQDeviation ? extraStat0 : default,
      extraStat1: hasQDeviation ? extraStat1 : default,
      hasPolicySecondary: hasPolicySecondary,
      policies2: hasPolicySecondary ? pol2 : default);
  }


  // Use of the device by a prepared batch (see ProcessBatchWithPool).
  private bool holdsDevice;
  private Action cachedLaunchPrepared;
  private Action cachedReleaseDevice;

  private void LaunchPrepared()
  {
    pool.LaunchPrepared();
    BackendTimeTracker?.EnterBackend();
  }

  private void ReleaseDevice()
  {
    holdsDevice = false;
    BackendTimeTracker?.ExitBackend();
    ((DeviceExecutionGate)DeviceExclusiveExecutionLock).Exit();
  }


  // Per-call state for the cached output handler (set before each pool call).
  private SubBatchOutputHandler cachedHandler;
  private IEncodedPositionBatchFlat handlerBatch;

  // Cached LC0 input-fill delegate (allocated once). Converts the current batch's 112-plane
  // representation directly into the destination Memory<Half> supplied by the engine pool
  // (the pinned input buffer for single-engine batches). Uses handlerBatch, set per call.
  private Action<Memory<Half>> cachedFillInputLC0;
  // N.B. scale50MoveCounter must be false: LC0-format nets expect the raw rule-50 ply count in plane 109
  //      (as LC0 itself and Ceres's ONNX Runtime LC0 path supply). Dividing by 99 here made the net
  //      effectively blind to the 50-move counter (e.g. ncz nets apply their own *0.01 internally).
  private void FillInputLC0(Memory<Half> dest) => handlerBatch.ConvertValuesToFlatFromPlanes(dest, false, false);

  /// <summary>
  /// Output handler invoked (possibly concurrently across GPU worker threads) for each
  /// sub-batch produced by the engine pool. Implemented as an instance method so its
  /// delegate can be cached once (see cachedHandler) rather than allocating a closure
  /// per batch. Reads buffers and option-derived parameters from instance state; the
  /// per-call batch is passed via the handlerBatch field. All worker threads for a single
  /// ProcessBatchWithPool call operate on the same batch (disjoint position sub-ranges),
  /// so a single shared field is correct.
  /// </summary>
  private void OutputHandler(int globalStartPosition, int positionCount, int engineBatchSize, IntPtr rawOutputPtr, int outputElementCount)
  {
    IEncodedPositionBatchFlat batch = handlerBatch;
    int requiredBufferSize = outputFloatBufferSize;

    // Option-derived parameters (constant for this evaluator; recomputed cheaply here
    // to keep the handler closure-free).
    float valueHead1Temperature = Options?.ValueHead1Temperature ?? 1.0f;
    float valueHead2Temperature = Options?.ValueHead2Temperature ?? 1.0f;
    float valueHead1TemperatureScaling = Options?.Value1UncertaintyTemperatureScalingFactor ?? 0.0f;
    float valueHead2TemperatureScaling = Options?.Value2UncertaintyTemperatureScalingFactor ?? 0.0f;
    float fractionPolicyHead2 = (hasPolicySecondary ? Options?.FractionPolicyHead2 : null) ?? 0.0f;
    bool policy2BlendLogits = Options?.Policy2BlendLogits ?? true;
    float policy1Temperature = Options?.Policy1Temperature ?? 1.0f;
    float policy2Temperature = Options?.Policy2Temperature ?? 1.0f;
    float actionTemperature = EffectiveActionTemperature;
    CompressedActionVector[] actions = hasAction ? actionsBuffer : Array.Empty<CompressedActionVector>();

    // Ensure thread-local buffer is allocated (each GPU thread gets its own buffer)
    if (threadLocalOutputFloatBuffer == null || threadLocalOutputFloatBuffer.Length < requiredBufferSize)
    {
      threadLocalOutputFloatBuffer = new float[requiredBufferSize];
    }

    // Vectorized conversion from Half to float directly from pinned host memory
    unsafe
    {
      ReadOnlySpan<Half> rawSpan = new ReadOnlySpan<Half>((void*)rawOutputPtr, outputElementCount);

      // Convert every head except policy and action to float, for the used positions only. These two are
      // not converted: extraction reads only the handful of legal-move values it needs directly
      // from this Half buffer ((float)Half is exact), so converting all ~1858 (policy) or ~5574 (action)
      // entries per position would be pure waste.
      //
      // The NaN check for those heads is performed inside the same walk (and substitutes 0), rather
      // than as a separate dense pass over the whole raw buffer — see the method's remarks. The
      // policy head is therefore no longer scanned; its own extraction NaN-guards each logit it
      // reads (see ExtractSubBatchResults), so values stay sane either way.
      bool hasNaN = PerfConvertNonPolicyHeads(rawSpan, threadLocalOutputFloatBuffer.AsSpan(), positionCount, engineBatchSize);

      if (hasNaN)
      {
        // Report which head(s) contain the NaN. Unlike the trigger above, this scan covers ALL
        // heads (policy included), so the message still names policy when it is also affected.
        string nanHeads = IdentifyNaNHeads(rawSpan, positionCount, engineBatchSize);

        ReportNaNOccurrence(positionCount, outputElementCount, nanHeads);
      }
    }

    ExtractSubBatchResults(batch, globalStartPosition, positionCount, engineBatchSize,
                           threadLocalOutputFloatBuffer, rawOutputPtr, wBuffer, lBuffer, w2Buffer, l2Buffer, mBuffer, uncVBuffer, uncPBuffer, policiesBuffer,
                           policies2Buffer, actions,
                           plyBinMoveBuffer, plyBinCaptureBuffer, punimSelfBuffer, punimOpponentBuffer,
                           extraStat0Buffer, extraStat1Buffer,
                           valueHead1Temperature, valueHead2Temperature,
                           valueHead1TemperatureScaling, valueHead2TemperatureScaling,
                           fractionPolicyHead2, policy2BlendLogits,
                           policy1Temperature, policy2Temperature,
                           NetType == ONNXNetExecutor.NetTypeEnum.TPG,
                           actionTemperature);
  }


  /// <summary>
  /// Records a NaN occurrence in TensorRT output and emits a red Console warning,
  /// rate-limited to once every NAN_LOG_MIN_INTERVAL_SECONDS. Cumulative count
  /// since process start is included in each emitted warning.
  /// </summary>
  private static void ReportNaNOccurrence(int positionCount, int elementCount, string headDescription)
  {
    long total = System.Threading.Interlocked.Increment(ref nanOccurrenceCount);

    long nowTicks = Environment.TickCount64;
    long lastTicks = System.Threading.Interlocked.Read(ref nanLastLoggedTicks);
    if (lastTicks != 0 && (nowTicks - lastTicks) < NAN_LOG_MIN_INTERVAL_SECONDS * 1000L)
    {
      return;
    }

    lock (nanLogLock)
    {
      long lastTicks2 = System.Threading.Interlocked.Read(ref nanLastLoggedTicks);
      if (lastTicks2 != 0 && (nowTicks - lastTicks2) < NAN_LOG_MIN_INTERVAL_SECONDS * 1000L)
      {
        return;
      }
      System.Threading.Interlocked.Exchange(ref nanLastLoggedTicks, nowTicks);

      ConsoleColor prev = Console.ForegroundColor;
      try
      {
        Console.ForegroundColor = ConsoleColor.Red;
        Console.WriteLine($"WARNING: NaN detected in TensorRT output (batch {positionCount} positions, "
                        + $"{elementCount} elements, {headDescription}); substituting 0. Cumulative occurrences: {total}.");
      }
      finally
      {
        Console.ForegroundColor = prev;
      }
    }
  }


  /// <summary>
  /// Scans the raw output buffer tensor-by-tensor to identify which head(s) contain NaN values.
  /// Returns a descriptor suitable for embedding in the NaN warning message,
  /// e.g. "MLH head", "value, policy heads", or "unknown head" if none matched.
  /// </summary>
  private string IdentifyNaNHeads(ReadOnlySpan<Half> rawSpan, int positionCount, int engineBatchSize)
  {
    List<string> heads = null;

    int currentOffset = 0;
    for (int t = 0; t < outputInfos.Length; t++)
    {
      int sizePerPos = (int)(outputInfos[t].Size / largestEngineBatchSize);
      int tensorSize = engineBatchSize * sizePerPos;
      int usedSize = positionCount * sizePerPos;

      if (usedSize > 0 && currentOffset + usedSize <= rawSpan.Length)
      {
        if (MathUtils.ContainsNaN(rawSpan.Slice(currentOffset, usedSize)))
        {
          string name = outputInfos[t].Name;
          if (name.StartsWith("/output/"))
          {
            name = name["/output/".Length..];
          }
          (heads ??= new List<string>()).Add(name);
        }
      }

      // Align to 128-element boundary (must match ComputeTensorOffsets).
      const int ALIGN = 128;
      currentOffset += (tensorSize + ALIGN - 1) / ALIGN * ALIGN;
    }

    if (heads == null)
    {
      return "unknown head";
    }
    return heads.Count == 1 ? heads[0] + " head" : string.Join(", ", heads) + " heads";
  }


  /// <summary>
  /// Computes inverse hyperbolic tangent (artanh).
  /// </summary>
  private static float Atanh(float x) => 0.5f * MathF.Log((1f + x) / (1f - x));


  /// <summary>
  /// Applies softmax-based temperature scaling to WDL logits.
  /// </summary>
  private static (float W, float L) ApplySoftmaxTemperature(float vW, float vD, float vL, float invTemp)
  {
    float maxV = MathF.Max(vW, MathF.Max(vD, vL));
    float expW = MathF.Exp((vW - maxV) * invTemp);
    float expD = MathF.Exp((vD - maxV) * invTemp);
    float expL = MathF.Exp((vL - maxV) * invTemp);
    float sumV = expW + expD + expL;
    return (expW / sumV, expL / sumV);
  }


  /// <summary>
  /// Applies temperature scaling to a WDL (win/draw/loss) distribution,
  /// compressing or sharpening the value (W-L) while preserving the draw probability.
  ///
  /// Temperature operates in arctanh (logit) space on V = W - L, then redistributes
  /// W and L symmetrically around the fixed draw mass.
  ///
  /// Parameters:
  ///   w, d, l      - Original win/draw/loss probabilities (should sum to 1).
  ///   temperature  - Temperature. t=1 returns original values unchanged.
  ///                  t>1 compresses V toward 0 (more uncertain).
  ///                  t&lt;1 pushes V toward ±1 (more decisive).
  ///   drawFactor   - Controls how much the draw probability resists temperature [0, 1].
  ///                  0: drawish positions are heavily resistant to temperature changes,
  ///                     preserving the natural buffering effect of high draw probability.
  ///                  1: temperature acts with full force regardless of draw probability,
  ///                     as if operating purely in value space.
  ///                  Values in between blend smoothly between these two extremes.
  /// </summary>
  private static (float W, float L) ApplyTanhTemperature(float w, float d, float l, float temperature, float drawFactor)
  {
    float v = Math.Clamp(w - l, -0.9999f, 0.9999f);

    // Draws resist temperature change, modulated by drawFactor
    // drawFactor=1: full bypass (temperature acts with full force)
    // drawFactor=0: draws fully dampen temperature effect
    float damping = MathF.Pow(1f - d, 1f - drawFactor);
    float tEff = 1f + (temperature - 1f) * damping;

    float vt = MathF.Tanh(Atanh(v) / tEff);

    // Preserve original draw, redistribute W/L to hit new V
    float delta = 1f - d;
    float newW = (delta + vt) / 2f;
    float newL = (delta - vt) / 2f;
    return (newW, newL);
  }


  /// <summary>
  /// Extracts WDL values from logits and applies appropriate temperature scaling.
  /// When temperatureScaling > 0: uses softmax with dynamic temperature based on uncertainty.
  /// When temperatureScaling < 0: uses tanh-based scaling with dynamic temperature based on uncertainty.
  /// When temperatureScaling == 0: uses softmax with fixed base temperature.
  /// </summary>
  private static (float W, float L) ExtractAndScaleWDL(float vW, float vD, float vL,
                                                        float baseTemperature, float temperatureScaling,
                                                        float uncertaintyV, bool wdlIsLogistic)
  {
    if (temperatureScaling < 0)
    {
      // Tanh-based scaling: first convert logits to probabilities, then apply tanh scaling
      float effectiveTemp = baseTemperature + uncertaintyV * (-temperatureScaling);

      // Convert logits to probabilities first (softmax with temp=1)
      float maxV = MathF.Max(vW, MathF.Max(vD, vL));
      float expW = MathF.Exp(vW - maxV);
      float expD = MathF.Exp(vD - maxV);
      float expL = MathF.Exp(vL - maxV);
      float sumV = expW + expD + expL;
      float probW = expW / sumV;
      float probD = expD / sumV;
      float probL = expL / sumV;

      const float DRAW_FACTOR = 0.3f;
      return ApplyTanhTemperature(probW, probD, probL, effectiveTemp, DRAW_FACTOR);
    }
    else
    {
      // Softmax-based scaling
      float effectiveTemp = temperatureScaling > 0
                          ? baseTemperature + uncertaintyV * temperatureScaling
                          : baseTemperature;
      float invTemp = 1.0f / effectiveTemp;
      return ApplySoftmaxTemperature(vW, vD, vL, invTemp);
    }
  }


  /// <summary>
  /// Extracts a value head (W, L) from the network output at the given offset, applying that head's
  /// temperature uniformly across all three cases: logistic WDL, non-logistic WDL.
  ///
  /// For non-logistic WDL the probabilities are converted to logits (log) before scaling, since
  /// softmax(log(p)/T) == p^(1/T) renormalized; this is exactly the identity when T==1 and there is
  /// no uncertainty scaling, so default-temperature behavior is byte-for-byte preserved.
  /// </summary>
  private static (float W, float L) ExtractValueHead(float[] subBatchOutput, int posValueOffset,
                                                     bool isWDL, bool wdlIsLogistic,
                                                     float temperature, float temperatureScaling, float uncertaintyV)
  {
    if (!isWDL)
    {
      float v = subBatchOutput[posValueOffset];
      return ((v + 1) * 0.5f, (1 - v) * 0.5f);
    }

    float vW = subBatchOutput[posValueOffset];
    float vD = subBatchOutput[posValueOffset + 1];
    float vL = subBatchOutput[posValueOffset + 2];

    if (wdlIsLogistic)
    {
      return ExtractAndScaleWDL(vW, vD, vL, temperature, temperatureScaling, uncertaintyV, wdlIsLogistic: true);
    }

    // Non-logistic (probabilities). Fast path preserves exact legacy output at the default temperature.
    if (temperature == 1.0f && temperatureScaling == 0.0f)
    {
      return (vW, vL);
    }

    const float EPS = 1e-9f;
    return ExtractAndScaleWDL(MathF.Log(MathF.Max(vW, EPS)), MathF.Log(MathF.Max(vD, EPS)), MathF.Log(MathF.Max(vL, EPS)),
                              temperature, temperatureScaling, uncertaintyV, wdlIsLogistic: true);
  }


  /// <summary>
  /// Extracts the action head for the legal moves of one position. Like the policy head, this head is not
  /// converted to float as a whole: only the values needed are read directly from the FP16 output buffer.
  /// The slots written are aligned with the moves in the indices span.
  /// </summary>
  /// <param name="actionHalf">first element of the action output of this position</param>
  /// <param name="indices">index in the policy output of each legal move, negative if not representable</param>
  /// <param name="actions">receives win and loss probability of each legal move</param>
  /// <param name="actionTemperature"></param>
  private unsafe void ExtractActions(Half* actionHalf, ReadOnlySpan<int> indices, ref CompressedActionVector actions, float actionTemperature)
  {
    // Cap at NUM_MOVE_SLOTS to match CompressedActionVector's inline-array capacity
    // (matches the truncation already performed by CompressedPolicyVector.Initialize).
    int numMoves = Math.Min(indices.Length, CompressedPolicyVector.NUM_MOVE_SLOTS);

    float inverseTemperature = 1.0f / actionTemperature;
    for (int mv = 0; mv < numMoves; mv++)
    {
      // IndexNeuralNet can return -1 for moves that are not representable in the NN format. The policy extraction
      // handles this with a NegativeInfinity logit. Write default here to keep the action slot index-aligned with
      // the policy slot prior to SortWithActions inside CompressedPolicyVector.Initialize.
      int nnIndex = indices[mv];
      if (nnIndex < 0 || 3 * nnIndex + 2 >= actionSizePerPos)
      {
        actions[mv] = default;
        continue;
      }

      float w = (float)actionHalf[3 * nnIndex];
      float d = (float)actionHalf[3 * nnIndex + 1];
      float l = (float)actionHalf[3 * nnIndex + 2];

      // Replace NaN by 0, as for the other heads.
      w = float.IsNaN(w) ? 0 : w;
      d = float.IsNaN(d) ? 0 : d;
      l = float.IsNaN(l) ? 0 : l;

      // Numerically stable softmax with optional temperature scaling
      float max = MathF.Max(MathF.Max(w, d), l);
      float expW = MathF.Exp((w - max) * inverseTemperature);
      float expD = MathF.Exp((d - max) * inverseTemperature);
      float expL = MathF.Exp((l - max) * inverseTemperature);
      float sum = expW + expD + expL;

      // Store (W_prob, L_prob) - D is derived as 1 - W - L
      actions[mv] = ((Half)(expW / sum), (Half)(expL / sum));
    }
  }


  /// <summary>
  /// Extract results from a sub-batch output buffer into the result arrays.
  /// Uses parallel processing for all per-position extractions (values, policies, etc.)
  /// for improved performance, matching the pattern used in the ONNX backend.
  /// </summary>
  private unsafe void ExtractSubBatchResults(IEncodedPositionBatchFlat batch, int startPos, int count, int engineBatchSize,
                                      float[] subBatchOutput, IntPtr rawHalfPtr,
                                      FP16[] w, FP16[] l, FP16[] w2, FP16[] l2, FP16[] m, FP16[] uncV, FP16[] uncP,
                                      CompressedPolicyVector[] policies,
                                      CompressedPolicyVector[] policies2,
                                      CompressedActionVector[] actions,
                                      Half[] plyBinMove, Half[] plyBinCapture,
                                      Half[] punimSelf, Half[] punimOpponent,
                                      FP16[] extraStat0, FP16[] extraStat1,
                                      float valueHead1Temperature, float valueHead2Temperature,
                                      float valueHead1TemperatureScaling, float valueHead2TemperatureScaling,
                                      float fractionPolicyHead2, bool policy2BlendLogits,
                                      float policy1Temperature, float policy2Temperature,
                                      bool wdlIsLogistic,
                                      float actionTemperature = 1f)
  {
    // Compute tensor offsets once outside the parallel loop
    TensorOffsets offsets = ComputeTensorOffsets(engineBatchSize);

    // Get policy temperature once
    float policyTemperature = Options?.PolicyTemperature ?? 1.0f;

    // Capture batch data for parallel access
    ReadOnlyMemory<MGMoveList> moves = batch.Moves;
    ReadOnlyMemory<MGPosition> positions = batch.Positions;

    // Single loop extracts all per-position results: values, M, uncertainties, and policies.
    // This improves cache locality and parallelism compared to separate sequential + parallel passes.
    // Parallel only once the sub-batch is large enough to pay for the threading, and without
    // allocating a ParallelOptions per sub-batch.
    const int POSITIONS_PER_THREAD = 32;
    ParallelUtils.For(0, count, POSITIONS_PER_THREAD, i =>
    {
      int resultIndex = startPos + i;

      // ===== Extract MLH =====
      if (hasM)
      {
        int posMlhOffset = offsets.Mlh + i * mlhSize;
        m[resultIndex] = (FP16)MathF.Max(subBatchOutput[posMlhOffset] * 100, 0); // NetTransformer.MLH_DIVISOR = 100
      }

      // ===== Extract Uncertainty V =====
      float uncertaintyV = 0;
      if (hasUncertaintyV)
      {
        int posUncVOffset = offsets.UncV + i * uncVSize;
        uncertaintyV = subBatchOutput[posUncVOffset];
        uncV[resultIndex] = (FP16)uncertaintyV;
      }

      // ===== Extract Uncertainty P =====
      if (hasUncertaintyP)
      {
        int posUncPOffset = offsets.UncP + i * uncPSize;
        uncP[resultIndex] = (FP16)subBatchOutput[posUncPOffset];
      }

      // ===== Extract Value Head 1 =====
      int posValueOffset = offsets.Value + i * valueSize;
      (float value1W, float value1L) = ExtractValueHead(subBatchOutput, posValueOffset, isWDL, wdlIsLogistic,
                                                        valueHead1Temperature, valueHead1TemperatureScaling, uncertaintyV);
      w[resultIndex] = (FP16)value1W;
      l[resultIndex] = (FP16)value1L;

      // ===== Extract Value Head 2 (if present) =====
      if (hasValueSecondary)
      {
        int posValue2Offset = offsets.Value2 + i * value2Size;
        // Head 2 is always WDL when present. Pass the real wdlIsLogistic (was hardcoded true): for
        // all current 2-head nets (Ceres/logistic) this is identical; it closes the non-logistic gap.
        (float w2Val, float l2Val) = ExtractValueHead(subBatchOutput, posValue2Offset, isWDL: true, wdlIsLogistic,
                                                      valueHead2Temperature, valueHead2TemperatureScaling, uncertaintyV);
        w2[resultIndex] = (FP16)w2Val;
        l2[resultIndex] = (FP16)l2Val;
      }

      // ===== Extract Policy =====
      int batchIndex = startPos + i;
      int posPolicyOffset = offsets.Policy + i * policySize;

      MGMoveList moveList = moves.Span[batchIndex];
      int numMoves = moveList.NumMovesUsed;
      if (numMoves == 0)
      {
        return;
      }

      // Policy logits are read directly from the FP16 output buffer (this head is NOT
      // bulk-converted to float, since only the legal-move entries are needed and
      // (float)Half is exact). NaN->0 reproduces the substitution applied to converted heads.
      Half* policyHalf = (Half*)rawHalfPtr + posPolicyOffset;

      // Collect move indices and find max logit in a single pass
      Span<int> indices = stackalloc int[numMoves];
      Span<float> logits = stackalloc float[numMoves];
      float maxLogit = float.NegativeInfinity;

      for (int mv = 0; mv < numMoves; mv++)
      {
        MGMove move = moveList.MovesArray[mv];
        EncodedMove encoded = ConverterMGMoveEncodedMove.MGChessMoveToEncodedMove(move);
        int nnIndex = encoded.IndexNeuralNet;
        indices[mv] = nnIndex;

        if (nnIndex >= 0 && nnIndex < policySize)
        {
          float logit = (float)policyHalf[nnIndex];
          if (float.IsNaN(logit))
          {
            logit = 0f;
          }
          logits[mv] = logit;
          if (logit > maxLogit)
          {
            maxLogit = logit;
          }
        }
        else
        {
          logits[mv] = float.NegativeInfinity;
        }
      }

      // ===== Extract Action (if present) =====
      // IMPORTANT: Must extract actions BEFORE CompressedPolicyVector.Initialize,
      // because Initialize sorts the indices span in-place (when alreadySorted: false).
      if (hasAction)
      {
        ExtractActions((Half*)rawHalfPtr + offsets.Action + i * actionSizePerPos, indices, ref actions[resultIndex], actionTemperature);
      }

      SideType side = positions.Span[batchIndex].SideToMove;

      bool policyInitialized = false;
      if (hasPolicySecondary)
      {
        // Read policy2 logits for the same moves
        int posPolicy2Offset = offsets.Policy2 + i * policy2Size;
        ReadOnlySpan<float> policy2Logits = subBatchOutput.AsSpan().Slice(posPolicy2Offset, policy2Size);

        Span<float> logits2 = stackalloc float[numMoves];
        float maxLogit2 = float.NegativeInfinity;
        for (int mv = 0; mv < numMoves; mv++)
        {
          int nnIndex = indices[mv];
          float lg2 = (nnIndex >= 0 && nnIndex < policy2Size) ? policy2Logits[nnIndex] : float.NegativeInfinity;
          logits2[mv] = lg2;
          if (lg2 > maxLogit2)
          {
            maxLogit2 = lg2;
          }
        }

        // Store unblended policy2
        Span<float> p2Probs = stackalloc float[numMoves];
        TensorPrimitives.Subtract(logits2, maxLogit2, p2Probs);
        if (policyTemperature != 1.0f)
        {
          TensorPrimitives.Multiply(p2Probs, 1.0f / policyTemperature, p2Probs);
        }
        TensorPrimitives.Exp(p2Probs, p2Probs);
        float sum2 = TensorPrimitives.Sum(p2Probs);

        // Detect numeric underflow for unblended policy2
        Debug.Assert(sum2 > 0 && !float.IsNaN(sum2),
          $"Softmax underflow in unblended policy2: sum2={sum2}. " +
          $"numMoves={numMoves}, policyTemperature={policyTemperature}, maxLogit2={maxLogit2}");

        if (sum2 > 0)
        {
          TensorPrimitives.Multiply(p2Probs, 1.0f / sum2, p2Probs);
        }
        CompressedPolicyVector.Initialize(ref policies2[resultIndex], side, indices, p2Probs, alreadySorted: false);

        if (fractionPolicyHead2 > 0)
        {
          if (policy2BlendLogits)
          {
            // Apply per-head temperatures to logits before blending (in logit space).
            // Temperature is applied by dividing logits: logits_tempered = (logits - max) / temperature.
            // We subtract max BEFORE temperature scaling to prevent numeric overflow/underflow
            // when temperature < 1 (which amplifies the logits).
            Span<float> temperedLogits1 = stackalloc float[numMoves];
            Span<float> temperedLogits2 = stackalloc float[numMoves];

            if (policy1Temperature != 1.0f)
            {
              // Subtract max first, then apply temperature
              TensorPrimitives.Subtract(logits, maxLogit, temperedLogits1);
              TensorPrimitives.Multiply(temperedLogits1, 1.0f / policy1Temperature, temperedLogits1);
            }
            else
            {
              // Still subtract max for consistency (will be added back by softmax logic)
              TensorPrimitives.Subtract(logits, maxLogit, temperedLogits1);
            }

            if (policy2Temperature != 1.0f)
            {
              // Subtract max first, then apply temperature
              TensorPrimitives.Subtract(logits2, maxLogit2, temperedLogits2);
              TensorPrimitives.Multiply(temperedLogits2, 1.0f / policy2Temperature, temperedLogits2);
            }
            else
            {
              // Still subtract max for consistency
              TensorPrimitives.Subtract(logits2, maxLogit2, temperedLogits2);
            }

            // Blend in logit space: weighted average of tempered logits, then softmax
            float frac1 = 1.0f - fractionPolicyHead2;
            for (int mv = 0; mv < numMoves; mv++)
            {
              logits[mv] = frac1 * temperedLogits1[mv] + fractionPolicyHead2 * temperedLogits2[mv];
            }
            maxLogit = logits[0];
            for (int mv = 1; mv < numMoves; mv++)
            {
              if (logits[mv] > maxLogit)
              {
                maxLogit = logits[mv];
              }
            }
          }
          else
          {
            // Probability blending: softmax each head with per-head temperature, then blend
            float p1CombinedTemp = policyTemperature * policy1Temperature;
            TensorPrimitives.Subtract(logits, maxLogit, logits);
            if (p1CombinedTemp != 1.0f)
            {
              TensorPrimitives.Multiply(logits, 1.0f / p1CombinedTemp, logits);
            }
            TensorPrimitives.Exp(logits, logits);
            float sum1 = TensorPrimitives.Sum(logits);
            if (sum1 > 0)
            {
              TensorPrimitives.Multiply(logits, 1.0f / sum1, logits);
            }

            float frac1 = 1.0f - fractionPolicyHead2;
            if (policy2Temperature != 1.0f)
            {
              Span<float> temperedP2 = stackalloc float[numMoves];
              float p2CombinedTemp = policyTemperature * policy2Temperature;
              TensorPrimitives.Subtract(logits2, maxLogit2, temperedP2);
              if (p2CombinedTemp != 1.0f)
              {
                TensorPrimitives.Multiply(temperedP2, 1.0f / p2CombinedTemp, temperedP2);
              }
              TensorPrimitives.Exp(temperedP2, temperedP2);
              float sumT2 = TensorPrimitives.Sum(temperedP2);
              if (sumT2 > 0)
              {
                TensorPrimitives.Multiply(temperedP2, 1.0f / sumT2, temperedP2);
              }
              for (int mv = 0; mv < numMoves; mv++)
              {
                logits[mv] = frac1 * logits[mv] + fractionPolicyHead2 * temperedP2[mv];
              }
            }
            else
            {
              for (int mv = 0; mv < numMoves; mv++)
              {
                logits[mv] = frac1 * logits[mv] + fractionPolicyHead2 * p2Probs[mv];
              }
            }
            if (hasAction)
            {
              CompressedPolicyVector.Initialize(ref policies[resultIndex], side, indices, logits, alreadySorted: false,
                                                withActions: true, ref actions[resultIndex]);
            }
            else
            {
              CompressedPolicyVector.Initialize(ref policies[resultIndex], side, indices, logits, alreadySorted: false);
            }
            policyInitialized = true;
          }
        }
      }

      if (!policyInitialized)
      {
        // Apply softmax (for unblended policy1 or logit-blended result)
        TensorPrimitives.Subtract(logits, maxLogit, logits);

        if (policyTemperature != 1.0f)
        {
          float invPolicyTemp = 1.0f / policyTemperature;
          TensorPrimitives.Multiply(logits, invPolicyTemp, logits);
        }

        TensorPrimitives.Exp(logits, logits);

        float sum = TensorPrimitives.Sum(logits);

        // Detect numeric underflow: if sum is 0 or NaN, softmax failed (likely due to extreme temperature scaling)
        Debug.Assert(sum > 0 && !float.IsNaN(sum),
          $"Softmax underflow in ExtractSubBatchResults: sum={sum}. " +
          $"numMoves={numMoves}, policyTemperature={policyTemperature}, maxLogit={maxLogit}");

        if (sum > 0)
        {
          float invSum = 1.0f / sum;
          TensorPrimitives.Multiply(logits, invSum, logits);
        }

        if (hasAction)
        {
          CompressedPolicyVector.Initialize(ref policies[resultIndex], side, indices, logits, alreadySorted: false,
                                            withActions: true, ref actions[resultIndex]);
        }
        else
        {
          CompressedPolicyVector.Initialize(ref policies[resultIndex], side, indices, logits, alreadySorted: false);
        }
        Debug.Assert(policies[resultIndex].SumProbabilities > 0.995);
      }

      // ===== Extract Ply-Bin Outputs (if present) =====
      if (hasPlyBinOutputs)
      {
        int destOffset = resultIndex * 512;
        int posPieceMoveOffset = offsets.PieceMove + i * pieceMoveSizePerPos;
        int posPieceCaptureOffset = offsets.PieceCapture + i * pieceCaptureSizePerPos;
        ExtractPlyBinOutputs(subBatchOutput, posPieceMoveOffset, posPieceCaptureOffset, plyBinMove, plyBinCapture, destOffset);
      }

      // ===== Extract PUNIM Outputs (if present) =====
      if (hasPunimOutputs)
      {
        int punimDestOffset = resultIndex * 8;
        int posPunimSelfOffset = offsets.PunimSelf + i * punimSelfSizePerPos;
        int posPunimOpponentOffset = offsets.PunimOpponent + i * punimOpponentSizePerPos;
        ExtractPunimOutputs(subBatchOutput, posPunimSelfOffset, posPunimOpponentOffset, punimSelf, punimOpponent, punimDestOffset);
      }

      // ===== Extract Q Deviation Outputs (if present) =====
      if (hasQDeviation)
      {
        extraStat0[resultIndex] = (FP16)subBatchOutput[offsets.QDevLower + i * qDevLowerSize];
        extraStat1[resultIndex] = (FP16)subBatchOutput[offsets.QDevUpper + i * qDevUpperSize];
      }
    });
  }



  /// <summary>
  /// Creates an NNEvaluatorTensorRT from an NNEvaluatorDef.
  /// Supports multi-GPU configurations when multiple devices are specified.
  /// </summary>
  /// <param name="def">The evaluator definition containing network and device specifications.</param>
  /// <param name="options">Optional evaluator options (if null, extracted from def.Options).</param>
  /// <param name="gpuIDs">Optional GPU IDs to use (if null, extracted from def.Devices).</param>
  /// <returns>A configured NNEvaluatorTensorRT instance.</returns>
  public static NNEvaluatorTensorRT FromDefinition(NNEvaluatorDef def, NNEvaluatorOptions options = null, int[] gpuIDs = null)
  {
    // Validate multi-device configuration
    if (def.Devices.Length > 1)
    {
      // Verify all devices have TensorRTNative as OverrideEngineType
      for (int i = 0; i < def.Devices.Length; i++)
      {
        string engineType = def.Devices[i].Device.OverrideEngineType;
        if (engineType == null || !engineType.Contains("TensorRTNative", StringComparison.OrdinalIgnoreCase))
        {
          throw new Exception($"All devices must have OverrideEngineType of 'TensorRTNative' for multi-GPU TensorRT. Device {i} has: {engineType ?? "null"}");
        }
      }

      // Verify all nets are the same
      var firstNet = def.Nets[0].Net;
      for (int i = 1; i < def.Nets.Length; i++)
      {
        if (!def.Nets[i].Net.Equals(firstNet))
        {
          throw new Exception($"All nets must be identical for multi-GPU TensorRT. Net {i} differs from Net 0.");
        }
      }
    }

    // Extract GPU IDs from devices if not provided
    if (gpuIDs == null)
    {
      gpuIDs = def.DeviceIndices;
    }

    // Get network definition (all should be the same, use first)
    NNEvaluatorNetDef netDef = def.Nets[0].Net;

    // Get options from def if not provided
    options = options ?? def.Options;

    string overrideFN = null;
    if (netDef.Type != NNEvaluatorType.Ceres)
    {
      string pathLc0Networks = CeresUserSettingsManager.Settings.DirLC0Networks;
      overrideFN = Path.Combine(CeresUserSettingsManager.Settings.DirLC0Networks, netDef.NetworkID);
      if (!overrideFN.ToUpper().Contains("ONNX"))
      {
        overrideFN += ".onnx";
      }
    }
    NNEvaluatorTensorRT trtNativeEngine = BuildEvaluator(netDef, gpuIDs, options,
                                                         netDef.Type == NNEvaluatorType.Ceres ? ONNXNetExecutor.NetTypeEnum.TPG
                                                                                              : ONNXNetExecutor.NetTypeEnum.LC0,
                                                         overrideFN);

    return trtNativeEngine;
  }


  /// <summary>
  /// Returns whether a reference evaluator's already-built engine(s) are identical to what this
  /// evaluator would build (same ONNX, GPUs, pool mode, and batch sizes) and can therefore be
  /// safely shared. Build options are a deterministic function of the same definition, so engine
  /// identity reduces to these cache-key inputs.
  /// </summary>
  static bool CanShareEngineWith(NNEvaluatorTensorRT reference, string onnxFileName,
                                 EnginePoolMode poolMode, int[] batchSizes, int[] gpuIDs)
  {
    return reference?.pool is MultiGPUEnginePool
        && string.Equals(reference.ONNXFileName, onnxFileName, StringComparison.Ordinal)
        && reference.PoolMode == poolMode
        && reference.GpuIDs.AsSpan().SequenceEqual(gpuIDs)
        && reference.BatchSizes.AsSpan().SequenceEqual(batchSizes);
  }


  public static NNEvaluatorTensorRT BuildEvaluator(NNEvaluatorNetDef netDef,
                                                     int[] gpuIDs,
                                                     NNEvaluatorOptions options,
                                                     ONNXNetExecutor.NetTypeEnum netType = ONNXNetExecutor.NetTypeEnum.TPG,
                                                     string overrideFileName = null,
                                                     NNEvaluator referenceEvaluator = null)
  {
    // Determine network file path
    string netFileName = overrideFileName ?? netDef.NetworkID;
    string extUpper = System.IO.Path.GetExtension(netFileName).ToUpper();
    if (extUpper != ".ONNX" && extUpper != ".ENGINE" && extUpper != ".PLAN")
    {
      netFileName += ".onnx";
    }

    if (!System.IO.File.Exists(netFileName))
    {
      netFileName = System.IO.Path.Combine(CeresUserSettingsManager.Settings.DirCeresNetworks, netFileName);
    }
    if (!System.IO.File.Exists(netFileName))
    {
      throw new Exception($"Ceres net {netFileName} not found. Use valid full path or set source directory using DirCeresNetworks in Ceres.json");
    }

    //    if (optionsCeres.HeadOverrides != null)
    //    { 
    //      throw new NotImplementedException("Ceres TensorRT Native evaluator does not yet support head overrides.");
    //    }
    bool EXACT_BATCHES = options.EnableCUDAGraphs;

    // Check if BF16 mode or refittable is requested via NNEvaluatorOptionsCeres
    TensorRTBuildOptions? buildOptions = null;

    // Determine set of batch sizes (for exact batch mode)
    // Smaller batch sizes are used with multiple GPUs because each GPU processes a smaller sub-batch
    int[] batchSizes = gpuIDs.Length switch
    {
      1 => [8, 32, 64, 96, 132, 168, 208, 224],
      2 => [8, 24, 40, 56, 72, 88, 104, 120],
      3 or 4 or 5 => [8, 20, 32, 48, 60, 72, 88, 104],
      _ => [8, 16, 24, 32, 40, 48, 56, 64],
    };

    bool forceBF16 = options is NNEvaluatorOptionsCeres optionsCeres && optionsCeres.UseBF16;
    bool refittable = options is NNEvaluatorOptionsCeres optionsCeresRefit && optionsCeresRefit.Refittable;
    int fp32AllNorms = options is NNEvaluatorOptionsCeres optionsCeresNorms ? optionsCeresNorms.Fp32AllNorms : -1;
    NNEvaluatorTensorRT trtNativeEngine = new(netFileName,
                                              netType,
                                              EXACT_BATCHES ? EnginePoolMode.Exact : EnginePoolMode.Range,
                                              EXACT_BATCHES ? batchSizes : [96, 1024],
                                              buildOptions,
                                              gpuIDs: gpuIDs,
                                              useCudaGraphs: EXACT_BATCHES,
                                              // Soft (logical) max batch size. Engines are NOT built at this size;
                                              // larger logical batches are split into engine-sized sub-batches
                                              // (engine ranges remain [96, 1024] above, exact sizes when CUDA graphs).
                                              // Drives only the host-side per-position buffers, not engine/pinned VRAM.
                                              softMaxBatchSize: 4096,
                                              optimizationLevel: options.OptimizationLevel,
                                              forceBF16: forceBF16,
                                              refittable: refittable,
                                              fp32AllNormsOverride: fp32AllNorms,
                                              referenceEvaluator: referenceEvaluator as NNEvaluatorTensorRT);
    trtNativeEngine.Options = options;

    if (netType == ONNXNetExecutor.NetTypeEnum.TPG)
    {
      trtNativeEngine.ConverterToFlatFromTPG = (opts, o, f1) => TPGConvertersToFlat.ConvertToFlatTPGFromTPG(opts, o, f1.Span);
      trtNativeEngine.ConverterToFlat = (opts, o, history, squaresBytes, squares, legalMoveIndices)
        => TPGConvertersToFlat.ConvertToFlatTPG(opts, o, history, squaresBytes, squares, legalMoveIndices);
    }

    trtNativeEngine.UpdateActionTemperature();

    return trtNativeEngine;
  }


  /// <summary>
  /// Returns a sequence of batch sizes aligned with the exact SM count of the specified device
  /// (if within a specified tolerance). The returned sizes are sorted ascending with duplicates
  /// removed, since snapping can map two nearby anchor sizes onto the same SM multiple and
  /// downstream code (engine construction, engine lookup by batch size, execution time lookup,
  /// batch size optimization) requires a strictly ascending set of distinct sizes.
  /// </summary>
  /// <param name="anchorBatchSizes"></param>
  /// <returns></returns>
  public static int[] AdjustToSM(int deviceID, int[] anchorBatchSizes)
  {
    int[] adjustedSizes = new int[anchorBatchSizes.Length];

    // Query actual SM count from GPU device
    int smCount = TensorRTNative.GetMultiProcessorCount(deviceID);
    if (smCount < 0)
    {
      throw new Exception($"Failed to query SM count for GPU {deviceID}");
    }
    const int THRESHOLD_ADJUST_TO_SM_DISTANCE = 6;

    int[] bases = { smCount };

    for (int i = 0; i < anchorBatchSizes.Length; i++)
    {
      int original = anchorBatchSizes[i];
      int bestAdjusted = original;
      int bestDistance = int.MaxValue;

      foreach (int baseVal in bases)
      {
        if (baseVal < 1) continue;

        int lower = (original / baseVal) * baseVal;
        int upper = lower + baseVal;

        if (lower > 0)
        {
          int dist = Math.Abs(original - lower);
          if (dist <= THRESHOLD_ADJUST_TO_SM_DISTANCE && dist < bestDistance)
          {
            bestDistance = dist;
            bestAdjusted = lower;
          }
        }

        int distUpper = Math.Abs(original - upper);
        if (distUpper <= THRESHOLD_ADJUST_TO_SM_DISTANCE && distUpper < bestDistance)
        {
          bestDistance = distUpper;
          bestAdjusted = upper;
        }
      }

      adjustedSizes[i] = bestAdjusted;
    }

    int[] normalizedSizes = EnginePool.SortedDistinctSizes(adjustedSizes, descending: false);
    if (normalizedSizes.Length != adjustedSizes.Length)
    {
      Console.WriteLine($"  NOTE: GPU {deviceID} SM alignment ({smCount} SMs) collapsed batch sizes "
                      + $"[{string.Join(", ", anchorBatchSizes)}] --> [{string.Join(", ", normalizedSizes)}]");
    }

    return normalizedSizes;
  }


  /// <inheritdoc/>
  public override bool IsEquivalentTo(NNEvaluator evaluator) => evaluator is NNEvaluatorTensorRT other
                                                             && other.ONNXFileName == ONNXFileName;



  /// <inheritdoc/>
  protected override void DoShutdown()
  {
    pool?.Dispose();
    pool = null;

    // Note: trt is a shared singleton, do not dispose it here
  }
}
