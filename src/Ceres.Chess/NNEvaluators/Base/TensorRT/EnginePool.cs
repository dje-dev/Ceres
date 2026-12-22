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
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;

using Ceres.Base.CUDA;

#endregion

namespace Ceres.Chess.NNEvaluators.TensorRT;

public sealed class EnginePool : IDisposable
{
  /// <summary>
  /// If true, outputs a line for each batch executed showing batch details.
  /// </summary>
  private const bool VERBOSE_DUMP_BATCHES = false;

  /// <summary>
  /// Number of concurrent compute streams for pipelined sub-batch processing.
  /// 1 = each sub-batch processed sequentially (H2D, compute, D2H, handler).
  /// 2 = sub-batches processed in pairs: each stream issues the full
  ///     H2D -> Compute -> D2H sequence asynchronously, enabling concurrent
  ///     compute on streams 0 and 2 (separate TRT execution contexts).
  /// </summary>
  private const int NUM_COMPUTE_STREAMS = 2;

  // Stream index constants (stream 1 reserved for future use)
  private const int STREAM_COMPUTE_A = 0;
  private const int STREAM_COMPUTE_B = 2;

  /// <summary>
  /// Maps buffer index [0..NUM_COMPUTE_STREAMS-1] to CUDA stream IDs.
  /// </summary>
  private static readonly int[] COMPUTE_STREAM_IDS = [STREAM_COMPUTE_A, STREAM_COMPUTE_B];

  /// <summary>
  /// If true, uses the optimized batch scheduling algorithm that considers
  /// actual execution times per batch size to minimize total inference time.
  /// When false, uses the legacy greedy algorithm with ExactModeBatchFractionAcceptablePadding.
  /// </summary>
  public static bool OPTIMIZED_SCHEDULING = true;

  /// <summary>
  /// If true, multi-sub-batch processing refills each compute stream as soon as its previous
  /// sub-batch has been handled, instead of processing sub-batches in lockstep groups of
  /// NUM_COMPUTE_STREAMS (which leaves the GPU idle while the group's handlers run on the
  /// dispatch thread). Applies only when no sub-batch uses dynamic inference.
  /// Set false to restore the lockstep schedule (see ProcessSubBatchesPipelined).
  /// </summary>
  public static bool ROLLING_SUBBATCH_PIPELINE = true;

  /// <summary>
  /// If true, each pool measures (once, after the engine timings) whether plans with several sub-batches
  /// run faster with one sub-batch computing at a time than with two, and uses the faster method.
  /// Set false to always compute sub-batches concurrently.
  /// </summary>
  public static bool ALLOW_SERIAL_SUBBATCH_COMPUTE = true;

  /// <summary>
  /// Waits expected to be at most this long (in milliseconds) spin instead of blocking. A blocking wait adds
  /// the wakeup latency of the operating system to every sub-batch (about 1 ms on an NVIDIA GB10), which is
  /// a large part of a short sub-batch but negligible for a long one.
  /// </summary>
  public static float MAX_SPIN_WAIT_MS = 30;

  /// <summary>
  /// If sub-batches of a plan compute one at a time (see SelectSubBatchCompute).
  /// </summary>
  public bool SerialSubBatchCompute { get; private set; } = false;


  private readonly TensorRT trt;
  private readonly bool ownsTrt;
  private readonly List<TensorRTEngine> engines = new();
  private readonly List<(int min, int max)> ranges = new();
  private readonly EnginePoolMode mode;
  private readonly string onnxPath;
  private readonly int deviceId;
  private readonly bool useByteInputs;
  private bool disposed;

  /// <summary>
  /// Flag indicating WarmupWithGraphCapture() has been called and completed.
  /// When true, all CUDA graphs are captured and pipelining can safely use direct replay calls.
  /// Marked volatile for thread-safe reads in the fast path.
  /// </summary>
  private volatile bool warmupCompleted;

  /// <summary>
  /// Groups pinned memory, GPU memory, and managed output buffers for one compute stream.
  /// Encapsulates the buffer lifecycle: allocate in constructor, free in Dispose.
  /// </summary>
  private readonly struct StreamBufferSet
  {
    public readonly IntPtr PinnedInput;
    public readonly IntPtr GpuInput;
    public readonly IntPtr PinnedOutput;
    public readonly IntPtr GpuOutput;

    public StreamBufferSet(long alignedInputBytes, long alignedOutputBytes)
    {
      PinnedInput = TensorRTNative.AllocPinned(alignedInputBytes);
      GpuInput = TensorRTNative.AllocGPU(alignedInputBytes);
      PinnedOutput = TensorRTNative.AllocPinned(alignedOutputBytes);
      GpuOutput = TensorRTNative.AllocGPU(alignedOutputBytes);
    }

    public void Free()
    {
      TensorRTNative.FreePinned(PinnedInput);
      TensorRTNative.FreeGPU(GpuInput);
      TensorRTNative.FreePinned(PinnedOutput);
      TensorRTNative.FreeGPU(GpuOutput);
    }
  }


  /// <summary>
  /// Exposes a fixed pinned (page-locked) host region as a <see cref="Memory{Half}"/> so
  /// callers can write into it via the normal Memory/Span APIs (e.g. plane conversion)
  /// without a managed staging array. The pointer is owned by a StreamBufferSet and stays
  /// valid for the pool's lifetime, so Pin/Unpin/Dispose are no-ops.
  /// </summary>
  private sealed unsafe class PinnedHalfMemoryManager : MemoryManager<Half>
  {
    private readonly Half* basePtr;
    private readonly int lengthElements;

    public PinnedHalfMemoryManager(IntPtr pinnedPtr, int lengthElements)
    {
      basePtr = (Half*)pinnedPtr;
      this.lengthElements = lengthElements;
    }

    public override Span<Half> GetSpan() => new Span<Half>(basePtr, lengthElements);
    public override MemoryHandle Pin(int elementIndex = 0) => new MemoryHandle(basePtr + elementIndex);
    public override void Unpin() { }
    protected override void Dispose(bool disposing) { }
  }

  // Per-stream buffer sets for pipelined sub-batch processing [0..NUM_COMPUTE_STREAMS-1].
  private StreamBufferSet[] streamBuffers;
  private long maxInputBytes;
  private long maxOutputBytes;

  // Per-position output element counts for each tensor (from largest engine).
  // Used to compute aligned total output size for any batch count.
  private int[] outputPerPosSizes;

  // Pre-allocated managed buffers to reduce GC pressure
  private byte[] cachedByteInputBuffer;
  private Half[] cachedHalfInputBuffer;
  private Half[] cachedOutputBuffer;

  // Support for ProcessWithHandlerDirect: wraps stream 0's pinned input as Memory<Half>
  // so plane conversion can write into it directly.
  private PinnedHalfMemoryManager pinnedInputMgr;

  /// <summary>
  /// CUDA graph capture requires 256-byte aligned memory addresses.
  /// This rounds up byte sizes to ensure proper alignment.
  /// </summary>
  private const int CUDA_GRAPH_ALIGNMENT = 256;

  /// <summary>
  /// Rounds up a byte size to the next 256-byte boundary for CUDA graph compatibility.
  /// </summary>
  private static long AlignForCudaGraph(long bytes) => (bytes + CUDA_GRAPH_ALIGNMENT - 1) & ~(CUDA_GRAPH_ALIGNMENT - 1);

  // (Per-stream buffers grouped in streamBuffers[])

  // Per-engine cached buffers for Exact mode (indexed by engine index)
  // Eliminates per-batch allocations when using multiple exact-size engines
  private byte[][] perEngineByteInputBuffers;
  private Half[][] perEngineHalfInputBuffers;
  private Half[][] perEngineOutputBuffers;

  // Cached batch plan to avoid allocations in pipelined processing
  // Each entry: (start position, actual positions, engine, engine batch size, use dynamic inference, engine index)
  private readonly List<(int start, int count, TensorRTEngine engine, int engineBatchSize, bool useDynamic, int engineIndex)> cachedBatchPlan = new();
  private int lastBatchPlanPositions = -1;
  private bool verboseDumpPending;

  /// <summary>
  /// Signals that a new multi-GPU batch is starting, so the next ComputeBatchPlan
  /// should produce verbose output even if the position count is unchanged.
  /// </summary>
  internal void MarkNewBatch() => verboseDumpPending = true;

  // Session cache: batch plan per totalPositions (engine sizes/timings are constant)
  private readonly Dictionary<int, (int start, int count, TensorRTEngine engine, int engineBatchSize, bool useDynamic, int engineIndex)[]> batchPlanCache = new();

  /// <summary>
  /// In Exact mode, the maximum fraction of an engine's batch size that can be padding
  /// while still preferring a single oversized engine over multiple smaller engine launches.
  /// For example, 0.25 means if we can satisfy a request with one engine where padding
  /// does not exceed 25% of the engine's batch size, we use that single engine.
  /// This avoids the latency cost of multiple kernel launches (which varies by platform).
  /// </summary>
  public float ExactModeBatchFractionAcceptablePadding { get; set; }

  /// <summary>
  /// In Exact mode, the maximum absolute number of padding positions that is acceptable
  /// when using an oversized engine. This provides a floor for small batch sizes where
  /// the fraction-based threshold would be too restrictive.
  /// For example, 8 means if padding is at most 8 positions, use the oversized engine.
  /// Either this OR ExactModeBatchFractionAcceptablePadding being satisfied allows oversized use.
  /// </summary>
  public int ExactModeBatchNumPositionsAcceptablePadding { get; set; }

  /// <summary>
  /// Execution times in milliseconds as measured during warmup, indexed in the order of the
  /// batch sizes that were passed to SetExecutionTimes (i.e. the caller's ascending order,
  /// which is NOT the engine order because engines are sorted descending in Exact mode).
  /// Null until SetExecutionTimes has been called (typically by MultiGPUEnginePool.Warmup).
  /// Internal lookups use executionTimesByEngineIndex instead.
  /// </summary>
  public float[] ExecutionTimes { get; private set; }

  /// <summary>
  /// Execution times in milliseconds indexed by engine index (same order as engines/ranges).
  /// Built by SetExecutionTimes by matching batch sizes, so correctness does not depend on
  /// any assumed relationship between the measurement order and the engine order.
  /// </summary>
  private float[] executionTimesByEngineIndex;

  /// <summary>
  /// Batch size associated with each engine (index matches engines/ranges).
  /// For Exact mode this is the engine's exact batch size, for Range mode the range maximum
  /// (the size at which that range's engine is benchmarked).
  /// Guaranteed distinct (see constructor), since batch size is used as a key to find engines.
  /// </summary>
  private int[] engineBatchSizes;

  /// <summary>
  /// Engine sizes array (batch sizes) for use by the optimized scheduler.
  /// In Exact mode, these are the exact batch sizes sorted descending.
  /// </summary>
  public int[] EngineSizes => ranges.Select(r => r.min).ToArray();


  /// <summary>
  /// Returns the specified batch sizes sorted (ascending or descending) with duplicates removed.
  /// Engine construction, batch size to engine index lookup, and execution time lookup all
  /// require a set of distinct sizes. Duplicates can arise from SM alignment snapping two
  /// nearby configured sizes onto the same multiple (see NNEvaluatorTensorRT.AdjustToSM).
  /// </summary>
  public static int[] SortedDistinctSizes(int[] sizes, bool descending)
  {
    if (sizes == null)
    {
      return null;
    }

    return descending ? sizes.Distinct().OrderByDescending(s => s).ToArray()
                      : sizes.Distinct().OrderBy(s => s).ToArray();
  }


  /// <summary>
  /// Sets the execution times measured during warmup, together with the batch sizes at which
  /// they were measured. The sizes are passed explicitly (rather than assumed to line up
  /// positionally with the engines) because the constructor reorders sizes into descending order
  /// whereas the benchmark loop runs in the caller's ascending order. Times are mapped to engine
  /// indices by matching batch sizes, and any mismatch throws instead of silently attributing
  /// timings to the wrong engines (which would yield wrong but plausible looking batch plans).
  /// </summary>
  /// <param name="measuredBatchSizes">Batch sizes at which the times were measured (distinct).</param>
  /// <param name="executionTimesMS">Execution time in milliseconds for each measured batch size.</param>
  public void SetExecutionTimes(int[] measuredBatchSizes, float[] executionTimesMS)
  {
    if (measuredBatchSizes == null || executionTimesMS == null)
    {
      ExecutionTimes = null;
      executionTimesByEngineIndex = null;
      return;
    }

    if (measuredBatchSizes.Length != executionTimesMS.Length)
    {
      throw new ArgumentException($"Device {deviceId}: {measuredBatchSizes.Length} measured batch sizes "
                                + $"but {executionTimesMS.Length} execution times.");
    }

    if (measuredBatchSizes.Length != engineBatchSizes.Length)
    {
      throw new ArgumentException($"Device {deviceId}: execution times measured at "
                                + $"[{string.Join(", ", measuredBatchSizes)}] but pool has engines "
                                + $"[{string.Join(", ", engineBatchSizes)}].");
    }

    float[] byEngineIndex = new float[engineBatchSizes.Length];
    for (int i = 0; i < engineBatchSizes.Length; i++)
    {
      int measuredIndex = Array.IndexOf(measuredBatchSizes, engineBatchSizes[i]);
      if (measuredIndex < 0)
      {
        throw new ArgumentException($"Device {deviceId}: no execution time measured for engine batch size "
                                  + $"{engineBatchSizes[i]} (measured [{string.Join(", ", measuredBatchSizes)}]).");
      }
      byEngineIndex[i] = executionTimesMS[measuredIndex];
    }

    ExecutionTimes = executionTimesMS;
    executionTimesByEngineIndex = byEngineIndex;
  }


  public int InputElementsPerPosition { get; private set; }
  public int OutputElementsPerPosition { get; private set; }
  public long MaxTotalOutputSize { get; private set; }
  public int DeviceId => deviceId;
  public bool UseByteInputs => useByteInputs;

  /// <summary>
  /// Returns true if WarmupWithGraphCapture() has been called.
  /// When true, all CUDA graphs are captured and direct replay calls can be used.
  /// </summary>
  public bool IsWarmedUp => warmupCompleted;

  /// <summary>
  /// Reader/writer lock for CUDA graph capture synchronization.
  /// Graph capture requires exclusive access - no other CUDA activity can happen concurrently.
  /// Uses the same lock as CUDADevice to synchronize across all CUDA backends.
  /// Only used during WarmupWithGraphCapture() - not needed after warmup.
  /// </summary>
  private static ReaderWriterLockSlim GraphCaptureRWLock => CUDADevice.GetContext(0).GraphCaptureRWLock;


  /// <summary>
  /// Gets output tensor info from the largest engine.
  /// For Exact mode, engines are sorted descending so [0] is largest.
  /// For Range mode, engines are sorted ascending so [^1] is largest.
  /// </summary>
  public OutputTensorInfo[] GetOutputTensorInfo() =>
      mode == EnginePoolMode.Range ? engines[^1].GetOutputTensorInfo() : engines[0].GetOutputTensorInfo();

  /// <summary>
  /// Gets input tensor name from the first engine.
  /// </summary>
  public string GetInputName(int index) => engines[0].GetInputName(index);

  /// <summary>
  /// Gets the largest engine batch size in the pool.
  /// For Exact mode, engines are sorted descending so _ranges[0].max is largest.
  /// For Range mode, engines are sorted ascending so _ranges[^1].max is largest.
  /// </summary>
  public int MaxEngineBatchSize => mode == EnginePoolMode.Range ? ranges[^1].max : ranges[0].max;

  /// <summary>
  /// Output tensor alignment (must match OUTPUT_TENSOR_ALIGN_ELEMS in TensorRTWrapper.cpp).
  /// </summary>
  private const int OUTPUT_TENSOR_ALIGN = 128;

  /// <summary>
  /// Computes the total aligned output element count for a given batch size.
  /// Each tensor's size is AlignUp(perPos * batchSize, 128) to match the C++ layout.
  /// </summary>
  public int ComputeAlignedOutputSize(int batchSize)
  {
    int total = 0;
    for (int i = 0; i < outputPerPosSizes.Length; i++)
    {
      int tensorSize = outputPerPosSizes[i] * batchSize;
      total += (tensorSize + OUTPUT_TENSOR_ALIGN - 1) / OUTPUT_TENSOR_ALIGN * OUTPUT_TENSOR_ALIGN;
    }
    return total;
  }


  public EnginePool(TensorRT trt, string onnxPath, int[] sizes, EnginePoolMode mode,
                    TensorRTBuildOptions options, int inputElementsPerPos, int outputElementsPerPos,
                    int deviceId = 0, string cacheDir = "/tmp/tensorrt_cache",
                    EnginePool referencePool = null,
                    IntPtr sharedBlob = default, long sharedBlobSize = 0)
  {
    this.onnxPath = onnxPath;
    this.mode = mode;
    this.deviceId = deviceId;
    // Store initial values - will be updated from first engine if provided values are estimates
    InputElementsPerPosition = inputElementsPerPos;
    OutputElementsPerPosition = outputElementsPerPos;

    this.trt = trt;
    ownsTrt = false;

    // Ensure cache directory exists
    if (!string.IsNullOrEmpty(cacheDir))
    {
      System.IO.Directory.CreateDirectory(cacheDir);
    }

    if (referencePool != null)
    {
      // Engine-sharing path: instead of deserializing/building engines again, clone each of the
      // reference pool's contexts. Each clone shares the reference's already-deserialized
      // ICudaEngine (weights, big VRAM) but gets its own execution context / streams / buffers,
      // so this pool can run concurrently with the reference. Works for both Exact (one engine,
      // N profiles) and Range (one engine per range) modes — we mirror the reference's engines
      // and ranges exactly. The shared engine is ref-counted natively (see CloneSharingEngine).
      for (int i = 0; i < referencePool.engines.Count; i++)
      {
        engines.Add(TensorRTEngine.CloneSharingEngine(referencePool.engines[i], deviceId));
        ranges.Add(referencePool.ranges[i]);
      }
    }
    else if (mode == EnginePoolMode.Range)
    {
      // sizes defines range boundaries: [1..sizes[0]], [sizes[0]+1..sizes[1]], etc.
      // e.g., sizes = {15, 127, 1024} means [1..15], [16..127], [128..1024]
      // Boundaries must be ascending and distinct (a duplicate would produce an empty range).
      sizes = SortedDistinctSizes(sizes, descending: false);

      int prevMax = 0;
      foreach (int maxSize in sizes)
      {
        int minSize = prevMax + 1;
        ranges.Add((minSize, maxSize));

        TensorRTBuildOptions opts = options;
        opts.MinBatchSize = minSize;
        opts.OptBatchSize = FindOptimalBatchSize(minSize, maxSize);
        opts.MaxBatchSize = maxSize;

        TensorRTEngine engine = this.trt.LoadEngineWithCache(onnxPath, maxSize, opts, cacheDir, deviceId);
        engines.Add(engine);
        prevMax = maxSize;
      }
    }
    else // Exact mode
    {
      // sizes defines exact batch sizes, sorted descending for processing.
      // Duplicates are removed (they can be created by SM alignment snapping two nearby
      // configured sizes onto the same multiple) so that engine index, engine batch size
      // and warmup execution time stay in one-to-one correspondence.
      sizes = SortedDistinctSizes(sizes, descending: true);

      // Build a single multi-profile engine with shared weights across all batch sizes.
      // This eliminates N-fold weight duplication in VRAM and requires only one cache file.
      string ext = System.IO.Path.GetExtension(onnxPath).ToLowerInvariant();
      TensorRTEngine[] multiEngines;
      if (ext == ".engine" || ext == ".plan")
      {
        // Load pre-built engine file directly (bypasses ONNX parsing and cache)
        multiEngines = this.trt.LoadMultiProfileEngineFile(onnxPath, sizes, options, deviceId);
      }
      else if (sharedBlob != IntPtr.Zero)
      {
        // Parallel homogeneous multi-GPU load: deserialize this device's engine from a serialized
        // blob already read once (by the group leader), instead of re-reading it from disk. Each
        // device still gets its own deserialized ICudaEngine (weights cannot be shared across
        // physical GPUs); this only avoids the duplicate disk read and the global-lock serialize.
        // sizes here match the leader's (homogeneous GPUs => identical AdjustToSM result), so the
        // profile order in the blob lines up with this device's profiles.
        multiEngines = this.trt.DeserializeMultiProfileFromBuffer(
          sharedBlob, sharedBlobSize, sizes, options, deviceId, onnxPath);
      }
      else
      {
        multiEngines = this.trt.LoadMultiProfileEngineWithCache(
          onnxPath, sizes, options, cacheDir, deviceId);
      }

      foreach (TensorRTEngine engine in multiEngines)
      {
        ranges.Add((engine.BatchSize, engine.BatchSize));
        engines.Add(engine);
      }
    }


    // Cache the batch size associated with each engine (Range mode engines are benchmarked and
    // selected at their range maximum). Verify distinctness: batch size is used as the key both
    // to map a scheduled batch size back to an engine and to attach warmup execution times to
    // engines, so a duplicate would silently misattribute work or timings.
    engineBatchSizes = new int[ranges.Count];
    for (int i = 0; i < ranges.Count; i++)
    {
      engineBatchSizes[i] = mode == EnginePoolMode.Range ? ranges[i].max : ranges[i].min;
    }
    if (engineBatchSizes.Distinct().Count() != engineBatchSizes.Length)
    {
      throw new Exception($"EnginePool device {deviceId}: engine batch sizes must be distinct, "
                        + $"saw [{string.Join(", ", engineBatchSizes)}].");
    }

    // Compute per-position sizes from largest engine
    // For Exact mode, engines are sorted descending so [0] is largest
    // For Range mode, engines are sorted ascending so [^1] is largest
    TensorRTEngine largestEngine = this.mode == EnginePoolMode.Range ? engines[^1] : engines[0];
    int largestBatchSize = this.mode == EnginePoolMode.Range ? ranges[^1].max : ranges[0].max;
    InputElementsPerPosition = (int)(largestEngine.TotalInputSize / largestBatchSize);
    OutputElementsPerPosition = (int)(largestEngine.TotalOutputSize / largestBatchSize);
    MaxTotalOutputSize = largestEngine.TotalOutputSize;

    // Compute per-position output sizes for aligned output calculations
    OutputTensorInfo[] tensorInfos = largestEngine.GetOutputTensorInfo();
    outputPerPosSizes = new int[tensorInfos.Length];
    for (int i = 0; i < tensorInfos.Length; i++)
    {
      outputPerPosSizes[i] = (int)(tensorInfos[i].Size / largestBatchSize);
    }

    // Detect input mode from largest engine's tensor data type (INT8 = byte inputs)
    useByteInputs = largestEngine.HasByteInput;


    // Allocate buffers sized for largest engine
    // Apply 256-byte alignment for CUDA graph capture compatibility
    maxInputBytes = 0;
    maxOutputBytes = 0;
    foreach (TensorRTEngine e in engines)
    {
      maxInputBytes = Math.Max(maxInputBytes, e.TotalInputSize * sizeof(float));
      maxOutputBytes = Math.Max(maxOutputBytes, e.TotalOutputSize * sizeof(float));
    }

    // Round up to 256-byte alignment for CUDA graph capture (required on some platforms)
    long alignedInputBytes = AlignForCudaGraph(maxInputBytes);
    long alignedOutputBytes = AlignForCudaGraph(maxOutputBytes);

    // Allocate NUM_COMPUTE_STREAMS sets of pinned/GPU buffers for pipelined processing
    long maxInputElements = largestEngine.TotalInputSize;
    long maxOutputElements = largestEngine.TotalOutputSize;

    streamBuffers = new StreamBufferSet[NUM_COMPUTE_STREAMS];
    for (int i = 0; i < NUM_COMPUTE_STREAMS; i++)
    {
      streamBuffers[i] = new StreamBufferSet(alignedInputBytes, alignedOutputBytes);
    }

    // Pre-allocate managed input buffers for non-pipelined paths (Process/ProcessBytes)
    if (useByteInputs)
    {
      cachedByteInputBuffer = new byte[maxInputElements];
    }
    else
    {
      cachedHalfInputBuffer = new Half[maxInputElements];
    }
    cachedOutputBuffer = new Half[maxOutputElements];

    // Pre-allocate per-engine buffers for Exact mode to eliminate GC pressure
    if (mode == EnginePoolMode.Exact)
    {
      perEngineByteInputBuffers = new byte[engines.Count][];
      perEngineHalfInputBuffers = new Half[engines.Count][];
      perEngineOutputBuffers = new Half[engines.Count][];

      for (int i = 0; i < engines.Count; i++)
      {
        if (useByteInputs)
        {
          perEngineByteInputBuffers[i] = new byte[engines[i].TotalInputSize];
        }
        else
        {
          perEngineHalfInputBuffers[i] = new Half[engines[i].TotalInputSize];
        }
        perEngineOutputBuffers[i] = new Half[engines[i].TotalOutputSize];
      }
    }

    // Synchronize device after loading all engines
    TensorRTNative.SynchronizeDevice(this.deviceId);

    // Detect if GPU has integrated memory (like GB10/Jetson) and adjust padding thresholds.
    // Integrated GPUs have unified memory with lower kernel launch overhead relative to compute,
    // so we should be more conservative about accepting padding (prefer exact-fit batches).
    bool isIntegrated = TensorRTNative.IsIntegratedGPU(this.deviceId) == 1;
    ExactModeBatchNumPositionsAcceptablePadding = isIntegrated ? 10 : 30; // was:10:20
    ExactModeBatchFractionAcceptablePadding = isIntegrated ? 0.10f : 0.25f; // was: 0.1:0.2

    if (options.UseCudaGraphs != 0)
    {
      WarmupWithGraphCapture();
    }
  }


  /// <summary>
  /// Warms up all engines by running inference and capturing CUDA graphs if enabled.
  /// This method uses only stream 0 (no pipelining) to safely capture graphs.
  /// Must be called before ProcessBytesWithHandler for optimal performance with CUDA graphs.
  /// Thread-safe: uses global graph capture lock to prevent concurrent capture across devices.
  /// After this method completes, IsWarmedUp returns true and pipelining uses direct graph replay.
  /// </summary>
  public unsafe void WarmupWithGraphCapture()
  {
    // Already warmed up - nothing to do
    if (warmupCompleted)
    {
      return;
    }

    // Warm up each engine to trigger CUDA graph capture on all compute streams.
    // Uses single-stream-at-a-time to avoid concurrent CUDA activity during capture.
    foreach (TensorRTEngine engine in engines)
    {
      if (!engine.UsesCudaGraphs || engine.IsStreamGraphCaptured(0))
      {
        continue;
      }

      int inputBytes = (int)engine.TotalInputSize * (useByteInputs ? 1 : 2);
      int outputBytes = (int)engine.TotalOutputSize * 2;

      // Capture CUDA graph on each compute stream.
      // If capture fails (e.g., resource exhaustion with many profiles),
      // disable CUDA graphs for this engine and continue — it will fall back
      // to direct enqueue at inference time.
      try
      {
        for (int s = 0; s < NUM_COMPUTE_STREAMS; s++)
        {
          int streamId = COMPUTE_STREAM_IDS[s];
          if (s > 0 && engine.IsStreamGraphCaptured(streamId))
          {
            continue;
          }

          // The transfers and the stream synchronization below are ordinary CUDA calls, and they
          // run concurrently with other devices' warmup (MultiGPUEnginePool warms up GPUs in
          // parallel) and potentially with graph capture by another component in this process.
          // They therefore take the graph capture READ lock, which excludes only an in-progress
          // capture (a capturer holds the write lock) and does not serialize the parallel warmup.
          // The lock is released before the inference call, which acquires the WRITE lock itself
          // if this stream still needs capture: ReaderWriterLockSlim (NoRecursion) does not permit
          // upgrading a read lock, so these sections must not enclose that call.
          GraphCaptureRWLock.EnterReadLock();
          try
          {
            engine.CopyToGPUOnStreamAsync(streamId, streamBuffers[s].GpuInput, streamBuffers[s].PinnedInput, inputBytes);
          }
          finally
          {
            GraphCaptureRWLock.ExitReadLock();
          }

          engine.InferOnStreamWithGraphAsync(streamId, streamBuffers[s].GpuInput, streamBuffers[s].GpuOutput, GraphCaptureRWLock);

          GraphCaptureRWLock.EnterReadLock();
          try
          {
            engine.CopyFromGPUOnStreamAsync(streamId, streamBuffers[s].PinnedOutput, streamBuffers[s].GpuOutput, outputBytes);
            engine.SyncStream(streamId, engine.BatchSize);
          }
          finally
          {
            GraphCaptureRWLock.ExitReadLock();
          }
        }
      }
      catch (Exception ex)
      {
        Console.Error.WriteLine($"[TensorRT] CUDA graph warmup failed for batch={engine.BatchSize}: {ex.Message}");
        Console.Error.WriteLine($"[TensorRT] Disabling CUDA graphs for this engine (will use direct enqueue).");
        engine.DisableCudaGraphs();
      }
    }

    warmupCompleted = true;
  }


  public void Process(Half[] input, Half[] output, int totalPositions,
                      int inputElementOffset = 0, int outputElementOffset = 0)
  {
    int processed = 0;
    int lastBatchSize = 0;

    while (processed < totalPositions)
    {
      int remaining = totalPositions - processed;
      (TensorRTEngine engine, int batchSize, bool useDynamic, int engineIndex) = SelectEngineWithMode(remaining, lastBatchSize);

      int actualPositions = Math.Min(batchSize, remaining);
      int inputOffset = inputElementOffset + processed * InputElementsPerPosition;
      int outputOffset = outputElementOffset + processed * OutputElementsPerPosition;
      int inputElements = actualPositions * InputElementsPerPosition;
      int outputElements = useDynamic ? ComputeAlignedOutputSize(actualPositions) : actualPositions * OutputElementsPerPosition;

      if (useDynamic)
      {
        // Dynamic inference: reuse pre-allocated max-size buffers
        // Copy input to cached buffer
        if (inputElements > 0)
        {
          Array.Copy(input, inputOffset, cachedHalfInputBuffer, 0, inputElements);
        }

        // Dynamic inference with actual batch size using oversized buffers
        engine.InferHostDynamic(cachedHalfInputBuffer, cachedOutputBuffer, actualPositions, inputElements, outputElements);

        // Copy output from cached buffer   copy only the unaligned per-position data.
        // Clamp to the destination bounds (see the byte-input path and the static path): warmup/benchmark
        // `output` is a dummy sized from the leader pool and never consumed; a non-leader GPU's span can
        // exceed it in a multi-GPU makespan split. Production inference uses the *WithHandler paths.
        int unalignedElements = actualPositions * OutputElementsPerPosition;
        int copyElements = Math.Min(unalignedElements, output.Length - outputOffset);
        if (copyElements > 0)
        {
          Array.Copy(cachedOutputBuffer, 0, output, outputOffset, copyElements);
        }
      }
      else
      {
        // Static inference: use pre-allocated per-engine buffers
        Half[] batchInput = perEngineHalfInputBuffers[engineIndex];
        Half[] batchOutput = perEngineOutputBuffers[engineIndex];

        // Copy input to buffer
        if (inputElements > 0)
        {
          Array.Copy(input, inputOffset, batchInput, 0, inputElements);
        }

        // Synchronous inference
        engine.InferHost(batchInput, batchOutput);

        // Copy output.
        // The engine writes exactly engine.TotalOutputSize elements into batchOutput, where
        // TotalOutputSize is the sum of each output tensor's size aligned up independently
        // (per-tensor 128-element alignment). The global OutputElementsPerPosition is derived
        // (truncated) from the LARGEST engine, so actualPositions * OutputElementsPerPosition can
        // slightly exceed an individual engine's TotalOutputSize for some bucket sets (the
        // alignment padding does not amortize identically across profiles). Clamp the copy to what
        // the engine actually produced to avoid over-reading batchOutput. This static path is used
        // only for warmup/benchmark timing (its output is never consumed — production inference
        // uses the *WithHandler paths, which size every copy with ComputeAlignedOutputSize and are
        // therefore exact); in all non-degenerate cases outputElements <= batchOutput.Length and
        // this clamp is a no-op.
        int copyElements = Math.Min(outputElements, batchOutput.Length);
        if (copyElements > 0)
        {
          Array.Copy(batchOutput, 0, output, outputOffset, copyElements);
        }
      }

      processed += actualPositions;
      lastBatchSize = batchSize;
    }
  }

  public void ProcessBytes(byte[] input, Half[] output, int totalPositions,
                           int inputByteOffset = 0, int outputElementOffset = 0)
  {
    int processed = 0;
    int lastBatchSize = 0;

    while (processed < totalPositions)
    {
      int remaining = totalPositions - processed;
      (TensorRTEngine engine, int batchSize, bool useDynamic, int engineIndex) = SelectEngineWithMode(remaining, lastBatchSize);

      int actualPositions = Math.Min(batchSize, remaining);
      int inputOffset = inputByteOffset + processed * InputElementsPerPosition;
      int outputOffset = outputElementOffset + processed * OutputElementsPerPosition;
      int inputElements = actualPositions * InputElementsPerPosition;
      int outputElements = useDynamic ? ComputeAlignedOutputSize(actualPositions) : actualPositions * OutputElementsPerPosition;

      if (useDynamic)
      {
        // Dynamic inference: reuse pre-allocated max-size buffers
        // Copy input to cached buffer
        if (inputElements > 0)
        {
          Array.Copy(input, inputOffset, cachedByteInputBuffer, 0, inputElements);
        }

        // Dynamic inference with actual batch size using oversized buffers
        engine.InferHostBytesDynamic(cachedByteInputBuffer, cachedOutputBuffer, actualPositions, inputElements, outputElements);

        // Copy output from cached buffer   copy only the unaligned per-position data.
        // Clamp to the destination bounds (mirrors the static path below): ProcessBytes is only used for
        // warmup/benchmark timing, where `output` is a dummy buffer sized from the leader pool
        // (pools[0]) and whose result is never consumed. In a multi-GPU makespan split a non-leader
        // GPU's aligned per-position span can exceed that dummy buffer; without this clamp the copy
        // overflows the destination. Production inference uses the *WithHandler paths (exact sizes).
        int unalignedElements = actualPositions * OutputElementsPerPosition;
        int copyElements = Math.Min(unalignedElements, output.Length - outputOffset);
        if (copyElements > 0)
        {
          Array.Copy(cachedOutputBuffer, 0, output, outputOffset, copyElements);
        }
      }
      else
      {
        // Static inference: use pre-allocated per-engine buffers
        byte[] batchInput = perEngineByteInputBuffers[engineIndex];
        Half[] batchOutput = perEngineOutputBuffers[engineIndex];

        // Copy input to buffer
        if (inputElements > 0)
        {
          Array.Copy(input, inputOffset, batchInput, 0, inputElements);
        }

        // Synchronous inference with byte inputs
        engine.InferHostBytes(batchInput, batchOutput);

        // Copy output. Clamp to engine.TotalOutputSize (= batchOutput.Length) to avoid over-reading:
        // the global OutputElementsPerPosition is truncated from the largest engine, so
        // actualPositions * OutputElementsPerPosition can exceed this engine's TotalOutputSize for
        // some bucket sets (per-tensor alignment padding amortizes differently across profiles).
        // Warmup/benchmark-only path (output never consumed); a no-op when outputElements fits.
        // See the matching comment in Process() for full detail. This was the INT8/TPG warmup crash.
        int copyElements = Math.Min(outputElements, batchOutput.Length);
        if (copyElements > 0)
        {
          Array.Copy(batchOutput, 0, output, outputOffset, copyElements);
        }
      }

      processed += actualPositions;
      lastBatchSize = batchSize;
    }
  }

  /// <summary>
  /// Process Half inputs with callback for tensor-major output extraction.
  /// Uses the unified pipelined path with async stream-based inference.
  /// </summary>
  public void ProcessWithHandler(Half[] input, int totalPositions, SubBatchOutputHandler handler,
                                 int globalPositionOffset = 0, int inputElementOffset = 0)
  {
    ComputeBatchPlan(totalPositions);
    if (cachedBatchPlan.Count == 0)
    {
      return;
    }
    ProcessSubBatchesPipelined(input, handler, globalPositionOffset, inputElementOffset);
  }


  /// <summary>
  /// Like <see cref="ProcessWithHandler"/>, but instead of receiving a pre-filled managed
  /// Half[] input buffer it invokes <paramref name="fillInput"/> to populate the input.
  /// When the batch maps to a single engine (the common case), the conversion writes
  /// directly into the pinned input buffer, eliminating the redundant managed->pinned
  /// Buffer.MemoryCopy. For multi-sub-batch plans it falls back to filling a reusable
  /// managed buffer and running the standard pipelined path (identical results).
  /// </summary>
  public unsafe void ProcessWithHandlerDirect(int totalPositions, Action<Memory<Half>> fillInput,
                                              SubBatchOutputHandler handler, Half[] fallbackBuffer,
                                              int globalPositionOffset = 0)
  {
    ComputeBatchPlan(totalPositions);
    if (cachedBatchPlan.Count == 0)
    {
      return;
    }

    if (cachedBatchPlan.Count == 1)
    {
      (int start, int count, TensorRTEngine engine, int engineBatchSize, bool useDynamic, int engineIndex) = cachedBatchPlan[0];
      int inputElements = count * InputElementsPerPosition;
      int inputBytes = inputElements * sizeof(Half);

      // Fill the conversion output straight into the pinned input buffer (no managed staging copy).
      pinnedInputMgr ??= new PinnedHalfMemoryManager(streamBuffers[0].PinnedInput, MaxEngineBatchSize * InputElementsPerPosition);
      fillInput(pinnedInputMgr.Memory.Slice(0, inputElements));

      engine.CopyToGPUOnStreamAsync(STREAM_COMPUTE_A, streamBuffers[0].GpuInput, streamBuffers[0].PinnedInput, inputBytes);

      if (useDynamic)
      {
        engine.InferOnStreamDynamicAsync(STREAM_COMPUTE_A, streamBuffers[0].GpuInput, streamBuffers[0].GpuOutput, count);
      }
      else
      {
        engine.InferOnStreamWithGraphAsync(STREAM_COMPUTE_A, streamBuffers[0].GpuInput, streamBuffers[0].GpuOutput);
      }

      int outputPositions = useDynamic ? count : engineBatchSize;
      int outputElements = ComputeAlignedOutputSize(outputPositions);
      long outputBytes = (long)outputElements * sizeof(ushort);
      engine.CopyFromGPUOnStreamAsync(STREAM_COMPUTE_A, streamBuffers[0].PinnedOutput, streamBuffers[0].GpuOutput, outputBytes);
      SyncSubBatch(engine, STREAM_COMPUTE_A, count, engineIndex);

      handler(globalPositionOffset + start, count, outputPositions, streamBuffers[0].PinnedOutput, outputElements);
      return;
    }

    // Multi-sub-batch fallback: fill the caller-provided scratch buffer, then use the standard path.
    int needed = totalPositions * InputElementsPerPosition;
    fillInput(new Memory<Half>(fallbackBuffer, 0, needed));
    ProcessSubBatchesPipelined(fallbackBuffer, handler, globalPositionOffset, 0);
  }






  /// <summary>
  /// Process byte inputs with callback for tensor-major output extraction.
  /// Uses the unified pipelined path with async stream-based inference.
  /// </summary>
  public void ProcessBytesWithHandler(byte[] input, int totalPositions, SubBatchOutputHandler handler,
                                      int globalPositionOffset = 0, int inputByteOffset = 0)
  {
    ComputeBatchPlan(totalPositions);
    if (cachedBatchPlan.Count == 0)
    {
      return;
    }
    ProcessSubBatchesPipelined(input, handler, globalPositionOffset, inputByteOffset);
  }


  /// <summary>
  /// Unified pipelined sub-batch processing for both byte and Half inputs.
  ///
  /// Each stream issues the complete H2D -> Compute -> D2H sequence asynchronously,
  /// enabling true concurrent compute across streams (separate TRT execution contexts)
  /// and overlapping D2H with compute:
  ///
  ///   Stream A: [H2D(0)] [Compute(0)] [D2H(0)]
  ///   Stream B: [H2D(1)] [Compute(1)] [D2H(1)]
  ///                       ^concurrent^  ^overlap^
  ///
  /// Sub-batches beyond the first NUM_COMPUTE_STREAMS are issued either as each stream frees up
  /// (rolling schedule, keeping the GPU busy across handler execution) or in lockstep groups,
  /// per ROLLING_SUBBATCH_PIPELINE; see the comments at the multi-batch loop below.
  ///
  /// For dynamic inference (no CUDA graphs), compute is serialized across streams
  /// since both streams share a single TRT execution context (lockstep schedule only).
  /// </summary>
  private unsafe void ProcessSubBatchesPipelined<TInput>(TInput[] input, SubBatchOutputHandler handler,
                                                          int globalPositionOffset, int inputElementOffset)
      where TInput : unmanaged
  {
    int batchCount = cachedBatchPlan.Count;

    // Single batch: direct H2D -> compute -> D2H -> handler (no pipelining overhead)
    if (batchCount == 1)
    {
      (int start, int count, TensorRTEngine engine, int engineBatchSize, bool useDynamic, int engineIndex) = cachedBatchPlan[0];
      int inputBytes = count * InputElementsPerPosition * sizeof(TInput);
      int elementOffset = inputElementOffset + start * InputElementsPerPosition;

      fixed (TInput* srcPtr = input)
      {
        Buffer.MemoryCopy(srcPtr + elementOffset, (void*)streamBuffers[0].PinnedInput, inputBytes, inputBytes);
      }

      engine.CopyToGPUOnStreamAsync(STREAM_COMPUTE_A, streamBuffers[0].GpuInput, streamBuffers[0].PinnedInput, inputBytes);

      if (useDynamic)
      {
        engine.InferOnStreamDynamicAsync(STREAM_COMPUTE_A, streamBuffers[0].GpuInput, streamBuffers[0].GpuOutput, count);
      }
      else
      {
        engine.InferOnStreamWithGraphAsync(STREAM_COMPUTE_A, streamBuffers[0].GpuInput, streamBuffers[0].GpuOutput);
      }

      int outputPositions = useDynamic ? count : engineBatchSize;
      int outputElements = ComputeAlignedOutputSize(outputPositions);
      long outputBytes = (long)outputElements * sizeof(ushort);
      engine.CopyFromGPUOnStreamAsync(STREAM_COMPUTE_A, streamBuffers[0].PinnedOutput, streamBuffers[0].GpuOutput, outputBytes);
      SyncSubBatch(engine, STREAM_COMPUTE_A, count, engineIndex);

      handler(globalPositionOffset + start, count, outputPositions, streamBuffers[0].PinnedOutput, outputElements);
      return;
    }

    // Multi-batch: two schedules are available.
    //
    //   Rolling (ROLLING_SUBBATCH_PIPELINE, static inference only): a sub-batch is issued as
    //   soon as the buffers it needs are free, which is immediately after the handler of the
    //   sub-batch two slots earlier (the previous user of that stream's buffers) has run:
    //
    //     stream A |b0........||b2........||b4...
    //     stream B      |b1........||b3........|
    //     this CPU       h(b0) issue(b2)  h(b1) issue(b3)  h(b2) ...
    //
    //   so the GPU always has the other stream's sub-batch in flight while a result is being
    //   post-processed here. Only the issue ORDER changes: each stream keeps its own buffers,
    //   so the captured CUDA graphs still see the tensor addresses they were captured with
    //   (the native layer silently falls back to plain enqueue when addresses differ, so
    //   rotating GPU buffers across sub-batches would quietly cost more than it gains).
    //
    //   Lockstep (below): sub-batches are issued in groups of NUM_COMPUTE_STREAMS, and the
    //   whole group is synced and handled before the next group is issued, leaving the GPU
    //   idle for the duration of the group's handlers. Required when any sub-batch uses
    //   dynamic inference, whose compute must be serialized across streams (they can share
    //   one TRT execution context) — a constraint the rolling schedule cannot express.
    bool anyDynamicInPlan = false;
    for (int i = 0; i < batchCount; i++)
    {
      if (cachedBatchPlan[i].useDynamic)
      {
        anyDynamicInPlan = true;
        break;
      }
    }

    Span<int> groupOutputPositions = stackalloc int[NUM_COMPUTE_STREAMS];
    Span<int> groupOutputElements = stackalloc int[NUM_COMPUTE_STREAMS];

    if (SerialSubBatchCompute && !anyDynamicInPlan)
    {
      ProcessSubBatchesSerialCompute(input, handler, globalPositionOffset, inputElementOffset);
      return;
    }

    if (ROLLING_SUBBATCH_PIPELINE && !anyDynamicInPlan && NUM_COMPUTE_STREAMS > 1)
    {
      // Prime the pipeline with one sub-batch per stream.
      int primeCount = Math.Min(NUM_COMPUTE_STREAMS, batchCount);
      for (int i = 0; i < primeCount; i++)
      {
        IssueStaticSubBatch(input, inputElementOffset, i, i, groupOutputPositions, groupOutputElements);
      }

      for (int i = 0; i < batchCount; i++)
      {
        int streamSlot = i % NUM_COMPUTE_STREAMS;
        int streamId = COMPUTE_STREAM_IDS[streamSlot];
        (int start, int count, TensorRTEngine engine, _, _, int engineIndex) = cachedBatchPlan[i];

        // Waits for this sub-batch only: the sub-batch that reuses this stream is not issued
        // until after the handler below has released these buffers.
        SyncSubBatch(engine, streamId, count, engineIndex);

        handler(globalPositionOffset + start, count, groupOutputPositions[streamSlot],
                streamBuffers[streamSlot].PinnedOutput, groupOutputElements[streamSlot]);

        // These buffers are free again, so refill this stream now rather than after the rest of
        // the group has been handled. The other stream's sub-batch keeps the GPU busy meanwhile.
        int next = i + NUM_COMPUTE_STREAMS;
        if (next < batchCount)
        {
          IssueStaticSubBatch(input, inputElementOffset, next, streamSlot, groupOutputPositions, groupOutputElements);
        }
      }

      return;
    }

    Span<long> groupOutputBytes = stackalloc long[NUM_COMPUTE_STREAMS];
    for (int groupStart = 0; groupStart < batchCount; groupStart += NUM_COMPUTE_STREAMS)
    {
      int groupEnd = Math.Min(groupStart + NUM_COMPUTE_STREAMS, batchCount);
      int groupSize = groupEnd - groupStart;

      // Check if any batch in this group uses dynamic inference.
      // Dynamic inference shares a single TRT execution context across streams,
      // so concurrent enqueueV3 is unsafe and compute must be serialized.
      bool anyDynamic = false;
      for (int s = 0; s < groupSize; s++)
      {
        if (cachedBatchPlan[groupStart + s].useDynamic)
        {
          anyDynamic = true;
          break;
        }
      }

      // Issue complete H2D -> Compute -> D2H per stream (all async on GPU)
      for (int s = 0; s < groupSize; s++)
      {
        int batchIdx = groupStart + s;
        int streamId = COMPUTE_STREAM_IDS[s];
        (int start, int count, TensorRTEngine engine, int engineBatchSize, bool useDynamic, int engineIndex) = cachedBatchPlan[batchIdx];

        int inputBytes = count * InputElementsPerPosition * sizeof(TInput);
        int elementOffset = inputElementOffset + start * InputElementsPerPosition;

        // Copy input to pinned memory (CPU-side, overlaps with previous stream's GPU work)
        fixed (TInput* srcPtr = input)
        {
          Buffer.MemoryCopy(srcPtr + elementOffset, (void*)streamBuffers[s].PinnedInput, inputBytes, inputBytes);
        }

        // H2D on this compute stream
        engine.CopyToGPUOnStreamAsync(streamId, streamBuffers[s].GpuInput, streamBuffers[s].PinnedInput, inputBytes);

        // Dynamic path safety: serialize compute when streams share execution context
        if (anyDynamic && s > 0)
        {
          cachedBatchPlan[groupStart + s - 1].engine.SyncStream(COMPUTE_STREAM_IDS[s - 1], cachedBatchPlan[groupStart + s - 1].count);
        }

        // Launch compute
        if (useDynamic)
        {
          engine.InferOnStreamDynamicAsync(streamId, streamBuffers[s].GpuInput, streamBuffers[s].GpuOutput, count);
        }
        else
        {
          engine.InferOnStreamWithGraphAsync(streamId, streamBuffers[s].GpuInput, streamBuffers[s].GpuOutput);
        }

        // D2H on same stream (queued after compute completes on this stream)
        int outputPositions = useDynamic ? count : engineBatchSize;
        int outputElements = ComputeAlignedOutputSize(outputPositions);
        long outputBytes = (long)outputElements * sizeof(ushort);
        groupOutputBytes[s] = outputBytes;
        groupOutputPositions[s] = outputPositions;
        groupOutputElements[s] = outputElements;
        engine.CopyFromGPUOnStreamAsync(streamId, streamBuffers[s].PinnedOutput, streamBuffers[s].GpuOutput, outputBytes);
      }

      // Sync each stream and process results in order
      for (int s = 0; s < groupSize; s++)
      {
        int batchIdx = groupStart + s;
        int streamId = COMPUTE_STREAM_IDS[s];
        (int start, int count, TensorRTEngine engine, _, _, int engineIndex) = cachedBatchPlan[batchIdx];

        SyncSubBatch(engine, streamId, count, engineIndex);

        handler(globalPositionOffset + start, count, groupOutputPositions[s],
                streamBuffers[s].PinnedOutput, groupOutputElements[s]);
      }
    }
  }


  /// <summary>
  /// Waits until the work queued for a sub-batch on the specified stream is complete.
  /// </summary>
  private void SyncSubBatch(TensorRTEngine engine, int streamId, int count, int engineIndex)
  {
    // The native layer decides between spinning and blocking by the number of positions (it spins up to 64).
    // What matters is the duration of the wait, so if that is known to be short pass a count which spins.
    bool shortWait = executionTimesByEngineIndex != null && executionTimesByEngineIndex[engineIndex] <= MAX_SPIN_WAIT_MS;
    engine.SyncStream(streamId, shortWait ? 1 : count);
  }


  /// <summary>
  /// Times a representative plan with concurrent and with serial compute and selects the faster method.
  /// Which one wins depends on the GPU (cache size, number of SMs) and on the size of the net.
  /// Must be called after SetExecutionTimes.
  /// </summary>
  public void SelectSubBatchCompute()
  {
    SerialSubBatchCompute = false;
    if (!ALLOW_SERIAL_SUBBATCH_COMPUTE || NUM_COMPUTE_STREAMS != 2
     || mode != EnginePoolMode.Exact || executionTimesByEngineIndex == null)
    {
      return;
    }

    // Large batches are mostly split into the engine size with the best throughput.
    int best = 0;
    for (int i = 1; i < engineBatchSizes.Length; i++)
    {
      if (executionTimesByEngineIndex[i] / engineBatchSizes[i] < executionTimesByEngineIndex[best] / engineBatchSizes[best])
      {
        best = i;
      }
    }

    const int NUM_SUBBATCHES = 4;
    const int ITERATIONS = 5;
    int numPositions = NUM_SUBBATCHES * engineBatchSizes[best];
    byte[] inputBytes = useByteInputs ? new byte[numPositions * InputElementsPerPosition] : null;
    Half[] inputHalfs = useByteInputs ? null : new Half[numPositions * InputElementsPerPosition];

    // Imitate the time needed to handle real results. Some drivers (WDDM on Windows) may not start launched
    // work before the next wait. Serial compute would then leave the GPU idle while results are handled,
    // and this comparison has to notice that.
    const double HANDLER_MICROSECONDS_PER_POSITION = 6;
    SubBatchOutputHandler imitatedHandler = static (_, positionCount, _, _, _) =>
    {
      long handlerStartTime = Stopwatch.GetTimestamp();
      while (Stopwatch.GetElapsedTime(handlerStartTime).TotalMicroseconds < positionCount * HANDLER_MICROSECONDS_PER_POSITION)
      {
      }
    };

    // Alternate between the methods so that any disturbance affects both, and compare the median times
    // (concurrent compute varies a lot, so its best time would flatter it).
    double[] concurrentTimes = new double[ITERATIONS];
    double[] serialTimes = new double[ITERATIONS];
    for (int i = 0; i < 2 * ITERATIONS; i++)
    {
      SerialSubBatchCompute = i % 2 == 1;
      long startTime = Stopwatch.GetTimestamp();
      if (useByteInputs)
      {
        ProcessBytesWithHandler(inputBytes, numPositions, imitatedHandler);
      }
      else
      {
        ProcessWithHandler(inputHalfs, numPositions, imitatedHandler);
      }
      (SerialSubBatchCompute ? serialTimes : concurrentTimes)[i / 2] = Stopwatch.GetElapsedTime(startTime).TotalMilliseconds;
    }

    Array.Sort(concurrentTimes);
    Array.Sort(serialTimes);
    double concurrentMs = concurrentTimes[ITERATIONS / 2];
    double serialMs = serialTimes[ITERATIONS / 2];
    SerialSubBatchCompute = serialMs < concurrentMs;
    Console.WriteLine($"DEVICE {deviceId} sub-batch compute: {(SerialSubBatchCompute ? "serial" : "concurrent")} "
                    + $"({numPositions} positions: concurrent {concurrentMs:F1} ms, serial {serialMs:F1} ms)");
  }


  /// <summary>
  /// Runs the sub-batches of a static plan so that only one of them is computing on the GPU at any time.
  ///
  /// Two sub-batches computing concurrently can take longer than one after the other (measured on an NVIDIA
  /// GB10), most likely because they evict each other's activations from the GPU's cache. Here the next
  /// sub-batch is uploaded early but launched only once the previous one is complete - and before the
  /// previous results are handled, so that the handler (CPU work) overlaps with compute and the GPU is
  /// idle only for the launch latency:
  ///
  ///   GPU       |compute b0      |compute b1      |compute b2 ...
  ///   this CPU   upload b1        handle b0, upload b2   handle b1, upload b3 ...
  /// </summary>
  private unsafe void ProcessSubBatchesSerialCompute<TInput>(TInput[] input, SubBatchOutputHandler handler,
                                                             int globalPositionOffset, int inputElementOffset)
      where TInput : unmanaged
  {
    UploadStaticSubBatch(input, inputElementOffset, 0, 0);
    LaunchStaticSubBatch(0, 0);
    if (cachedBatchPlan.Count > 1)
    {
      UploadStaticSubBatch(input, inputElementOffset, 1, 1);
    }
    CompleteSerialCompute(input, handler, globalPositionOffset, inputElementOffset, null);
  }


  /// <summary>
  /// Runs a batch whose first sub-batch was launched and whose second one (if any) was uploaded.
  /// The optional action is called when the work on the GPU is complete, before the last results are handled.
  /// </summary>
  private void CompleteSerialCompute<TInput>(TInput[] input, SubBatchOutputHandler handler,
                                             int globalPositionOffset, int inputElementOffset, Action deviceDone)
      where TInput : unmanaged
  {
    int batchCount = cachedBatchPlan.Count;
    for (int i = 0; i < batchCount; i++)
    {
      int slot = i % 2;
      (int start, int count, TensorRTEngine engine, int engineBatchSize, _, int engineIndex) = cachedBatchPlan[i];
      SyncSubBatch(engine, COMPUTE_STREAM_IDS[slot], count, engineIndex);

      if (i + 1 < batchCount)
      {
        LaunchStaticSubBatch(i + 1, 1 - slot);
      }
      else
      {
        deviceDone?.Invoke();
      }

      handler(globalPositionOffset + start, count, engineBatchSize,
              streamBuffers[slot].PinnedOutput, ComputeAlignedOutputSize(engineBatchSize));

      // The buffers of this slot are free again.
      if (i + 2 < batchCount)
      {
        UploadStaticSubBatch(input, inputElementOffset, i + 2, slot);
      }
    }
  }


  /// <summary>
  /// Plans a batch and uploads its first sub-batches without computing anything yet, so that
  /// LaunchPrepared can start it without delay and CompletePrepared can finish it.
  /// Returns false (having done nothing) if the plan does not support this.
  /// </summary>
  internal bool TryPrepare<TInput>(TInput[] input, int totalPositions) where TInput : unmanaged
  {
    ComputeBatchPlan(totalPositions);
    if (cachedBatchPlan.Count == 0 || (cachedBatchPlan.Count > 1 && !SerialSubBatchCompute))
    {
      return false;
    }
    foreach (var subBatch in cachedBatchPlan)
    {
      if (subBatch.useDynamic)
      {
        return false;
      }
    }

    UploadStaticSubBatch(input, 0, 0, 0);
    if (cachedBatchPlan.Count > 1)
    {
      UploadStaticSubBatch(input, 0, 1, 1);
    }
    return true;
  }


  /// <summary>
  /// Launches the first sub-batch of a prepared batch. May be called by any thread.
  /// </summary>
  internal void LaunchPrepared() => LaunchStaticSubBatch(0, 0);


  /// <summary>
  /// Runs the rest of a prepared and launched batch. The action is called when the work on the GPU is complete.
  /// </summary>
  internal void CompletePrepared<TInput>(TInput[] input, SubBatchOutputHandler handler, Action deviceDone) where TInput : unmanaged
    => CompleteSerialCompute(input, handler, 0, 0, deviceDone);


  /// <summary>
  /// Copies the input of one sub-batch into the pinned buffer of a slot and starts its transfer to the GPU.
  /// </summary>
  private unsafe void UploadStaticSubBatch<TInput>(TInput[] input, int inputElementOffset, int batchIdx, int streamSlot)
      where TInput : unmanaged
  {
    (int start, int count, TensorRTEngine engine, _, _, _) = cachedBatchPlan[batchIdx];
    int inputBytes = count * InputElementsPerPosition * sizeof(TInput);

    fixed (TInput* srcPtr = input)
    {
      Buffer.MemoryCopy(srcPtr + inputElementOffset + start * InputElementsPerPosition,
                        (void*)streamBuffers[streamSlot].PinnedInput, inputBytes, inputBytes);
    }
    engine.CopyToGPUOnStreamAsync(COMPUTE_STREAM_IDS[streamSlot], streamBuffers[streamSlot].GpuInput,
                                  streamBuffers[streamSlot].PinnedInput, inputBytes);
  }


  /// <summary>
  /// Starts compute and the transfer of results back to the host for a sub-batch which was already uploaded.
  /// </summary>
  private void LaunchStaticSubBatch(int batchIdx, int streamSlot)
  {
    (_, _, TensorRTEngine engine, int engineBatchSize, _, _) = cachedBatchPlan[batchIdx];
    int streamId = COMPUTE_STREAM_IDS[streamSlot];
    engine.InferOnStreamWithGraphAsync(streamId, streamBuffers[streamSlot].GpuInput, streamBuffers[streamSlot].GpuOutput);
    engine.CopyFromGPUOnStreamAsync(streamId, streamBuffers[streamSlot].PinnedOutput, streamBuffers[streamSlot].GpuOutput,
                                    (long)ComputeAlignedOutputSize(engineBatchSize) * sizeof(ushort));
  }


  /// <summary>
  /// Issues the complete H2D -> Compute -> D2H sequence for one statically sized sub-batch on the
  /// stream owned by the specified slot, and records the output geometry the handler will need.
  /// All three steps are asynchronous, so this returns as soon as the work is queued.
  /// Only valid for static (non-dynamic) inference; see ProcessSubBatchesPipelined.
  /// The caller must have synchronized (and handled) this slot's previous sub-batch, since the
  /// pinned input written here and the pinned output written by the D2H are reused per slot.
  /// </summary>
  private unsafe void IssueStaticSubBatch<TInput>(TInput[] input, int inputElementOffset,
                                                  int batchIdx, int streamSlot,
                                                  Span<int> outputPositionsPerSlot,
                                                  Span<int> outputElementsPerSlot)
      where TInput : unmanaged
  {
    int streamId = COMPUTE_STREAM_IDS[streamSlot];
    (int start, int count, TensorRTEngine engine, int engineBatchSize, _, _) = cachedBatchPlan[batchIdx];

    int inputBytes = count * InputElementsPerPosition * sizeof(TInput);
    int elementOffset = inputElementOffset + start * InputElementsPerPosition;

    fixed (TInput* srcPtr = input)
    {
      Buffer.MemoryCopy(srcPtr + elementOffset, (void*)streamBuffers[streamSlot].PinnedInput, inputBytes, inputBytes);
    }

    engine.CopyToGPUOnStreamAsync(streamId, streamBuffers[streamSlot].GpuInput,
                                  streamBuffers[streamSlot].PinnedInput, inputBytes);

    engine.InferOnStreamWithGraphAsync(streamId, streamBuffers[streamSlot].GpuInput,
                                       streamBuffers[streamSlot].GpuOutput);

    // Static inference always runs the engine's full batch, so the output covers engineBatchSize.
    int outputElements = ComputeAlignedOutputSize(engineBatchSize);
    outputPositionsPerSlot[streamSlot] = engineBatchSize;
    outputElementsPerSlot[streamSlot] = outputElements;

    engine.CopyFromGPUOnStreamAsync(streamId, streamBuffers[streamSlot].PinnedOutput,
                                    streamBuffers[streamSlot].GpuOutput, (long)outputElements * sizeof(ushort));
  }


  /// <summary>
  /// Cache for PaddedBatchCapacity results (thread-safe; plan is invariant per position count).
  /// </summary>
  private readonly ConcurrentDictionary<int, int> paddedCapacityCache = new();

  /// <summary>
  /// Returns the total number of position slots (including padding up to the fixed engine
  /// batch sizes) that would actually be executed to process the specified number of positions.
  /// Padding slots could instead be filled with additional real positions at no
  /// additional inference cost.
  /// Thread-safe (does not touch the mutable cachedBatchPlan state used by Process methods).
  /// </summary>
  public int PaddedBatchCapacity(int totalPositions)
  {
    // Only the optimized exact-batch path is supported; otherwise report no padding.
    // (Range mode runs dynamic batch sizes with no padding anyway.)
    if (totalPositions <= 0
     || mode != EnginePoolMode.Exact
     || !OPTIMIZED_SCHEDULING
     || executionTimesByEngineIndex == null)
    {
      return totalPositions;
    }

    return paddedCapacityCache.GetOrAdd(totalPositions, n =>
    {
      // Mirror ComputeBatchPlanOptimized: sizes and timings are both in engine index order.
      int[] batchSizes = BatchScheduler.ScheduleSingleGPU(engineBatchSizes, executionTimesByEngineIndex, n,
                                                          deviceId, concurrent: NUM_COMPUTE_STREAMS > 1);
      // Sum only the sub-batches that will actually be executed: ComputeBatchPlanOptimized stops
      // as soon as the positions are covered, which (now that the plan is emitted largest first)
      // can leave a trailing small sub-batch unused. Counting it here would overstate the
      // capacity that callers fill to.
      int capacity = 0;
      int covered = 0;
      foreach (int batchSize in batchSizes)
      {
        capacity += batchSize;
        covered += Math.Min(batchSize, n - covered);
        if (covered >= n)
        {
          break;
        }
      }
      return Math.Max(capacity, n);
    });
  }


  /// <summary>
  /// Computes the batch plan for processing totalPositions using the engine selection logic.
  /// Results are stored in cachedBatchPlan to avoid allocations.
  /// Each entry contains: (start position, actual positions, engine, engine batch size, use dynamic inference, engine index)
  /// </summary>
  private void ComputeBatchPlan(int totalPositions)
  {
    // Fast path: identical to last call, cachedBatchPlan already populated
    if (totalPositions == lastBatchPlanPositions)
    {
      if (verboseDumpPending)
      {
        verboseDumpPending = false;
        DumpBatchPlanVerbose(totalPositions);
      }
      return;
    }

    cachedBatchPlan.Clear();
    lastBatchPlanPositions = totalPositions;
    verboseDumpPending = false;

    // Session cache: engine sizes/timings are constant so the plan is invariant per totalPositions
    if (batchPlanCache.TryGetValue(totalPositions, out var cached))
    {
      foreach (var entry in cached)
      {
        cachedBatchPlan.Add(entry);
      }
      DumpBatchPlanVerbose(totalPositions);
      return;
    }

    // Use optimized scheduling if enabled and execution times are available (Exact mode only)
    if (OPTIMIZED_SCHEDULING && executionTimesByEngineIndex != null && mode == EnginePoolMode.Exact)
    {
      ComputeBatchPlanOptimized(totalPositions);
    }
    else
    {
      // Legacy greedy algorithm
      int processed = 0;
      int lastBatchSize = 0;

      while (processed < totalPositions)
      {
        int remaining = totalPositions - processed;
        (TensorRTEngine engine, int batchSize, bool useDynamic, int engineIndex) = SelectEngineWithMode(remaining, lastBatchSize);

        // For Exact mode, batchSize is the engine's configured size (may exceed remaining).
        // We process actualPositions but allocate/compute with engine's batchSize.
        int actualPositions = Math.Min(batchSize, remaining);
        cachedBatchPlan.Add((processed, actualPositions, engine, batchSize, useDynamic, engineIndex));

        processed += actualPositions;
        lastBatchSize = batchSize;
      }
    }

    batchPlanCache[totalPositions] = [.. cachedBatchPlan];
  }


  /// <summary>
  /// Computes batch plan using the optimized BatchScheduler algorithm.
  /// This considers actual execution times per batch size to minimize total inference time.
  /// </summary>
  private void ComputeBatchPlanOptimized(int totalPositions)
  {
    // Engine sizes and execution times are both indexed by engine index (engineBatchSizes and
    // executionTimesByEngineIndex are built together, matching timings to engines by batch size).
    int[] engineSizes = engineBatchSizes;
    float[] orderedExecutionTimes = executionTimesByEngineIndex;

    // Use the optimized single-GPU scheduler (accepts ReadOnlySpan, no allocation needed)
    // When concurrent compute is enabled, use the concurrent-aware scheduler
    int[] batchSizes = BatchScheduler.ScheduleSingleGPU(engineSizes, orderedExecutionTimes, totalPositions,
                                                         deviceId, concurrent: NUM_COMPUTE_STREAMS > 1);

    // Convert batch sizes to batch plan entries
    int processed = 0;
    foreach (int batchSize in batchSizes)
    {
      // Find engine index by linear scan (numEngines is small, typically < 8)
      int engineIndex = Array.IndexOf(engineSizes, batchSize);
      if (engineIndex < 0)
      {
        throw new Exception($"EnginePool device {deviceId}: scheduled batch size {batchSize} "
                          + $"does not correspond to any engine ([{string.Join(", ", engineSizes)}]).");
      }

      TensorRTEngine engine = engines[engineIndex];

      // In Exact mode, we process up to batchSize positions but use the full engine batch
      int actualPositions = Math.Min(batchSize, totalPositions - processed);

      // Exact mode always uses static inference (useDynamic = false)
      cachedBatchPlan.Add((processed, actualPositions, engine, batchSize, false, engineIndex));

      processed += actualPositions;
      if (processed >= totalPositions)
      {
        break;
      }
    }

    if (VERBOSE_DUMP_BATCHES)
    {
      int totalPos = batchSizes.Sum();
      float totalTime = 0;
      foreach (int b in batchSizes)
      {
        totalTime += orderedExecutionTimes[Array.IndexOf(engineSizes, b)];
      }
      Console.WriteLine($"OPTIMIZED_PLAN [device {deviceId}]: {totalPositions} -> [{string.Join(", ", batchSizes)}] " +
                        $"total={totalPos} padding={totalPos - totalPositions} time={totalTime:F1}ms");
    }
  }


  /// <summary>
  /// Dumps the current cached batch plan in OPTIMIZED_PLAN format.
  /// Called on cache hits so verbose output is always shown.
  /// </summary>
  private void DumpBatchPlanVerbose(int totalPositions)
  {
    if (!BatchScheduler.VERBOSE_DETAILS || cachedBatchPlan.Count == 0 || executionTimesByEngineIndex == null)
    {
      return;
    }

    int totalBatched = 0;
    float totalTime = 0;
    Span<int> planSizes = stackalloc int[cachedBatchPlan.Count];
    for (int i = 0; i < cachedBatchPlan.Count; i++)
    {
      int batchSize = cachedBatchPlan[i].engineBatchSize;
      planSizes[i] = batchSize;
      totalBatched += batchSize;

      // Timings are indexed by engine index, which the plan entry carries directly
      totalTime += executionTimesByEngineIndex[cachedBatchPlan[i].engineIndex];
    }

    // Add overhead (concurrent or sequential) matching the execution strategy
    if (cachedBatchPlan.Count > 1)
    {
      if (NUM_COMPUTE_STREAMS > 1)
      {
        int numGroups = (cachedBatchPlan.Count + NUM_COMPUTE_STREAMS - 1) / NUM_COMPUTE_STREAMS;
        totalTime += numGroups * BatchScheduler.PER_CONCURRENT_PAIR_OVERHEAD_MS;
      }
      else
      {
        totalTime += (cachedBatchPlan.Count - 1) * BatchScheduler.PER_BATCH_OVERHEAD_MS;
      }
    }

    int[] sizes = planSizes.ToArray();
    Console.WriteLine($"  OPTIMIZED_PLAN [device {deviceId}]: {totalPositions} -> [{string.Join(", ", sizes)}] " +
                      $"total={totalBatched} padding={totalBatched - totalPositions} time={totalTime:F1}ms");
  }


  /// <summary>
  /// Selects an engine for the given batch size and indicates whether to use dynamic inference.
  /// For Range mode, uses dynamic inference with actual batch size.
  /// For Exact mode, uses static inference with engine's configured batch size.
  /// </summary>
  private (TensorRTEngine engine, int batchSize, bool useDynamic, int engineIndex) SelectEngineWithMode(int remaining, int lastBatchSize)
  {
    (TensorRTEngine engine, int engineBatchSize, int engineIndex) = DoSelectEngineWithIndex(remaining, lastBatchSize);

    // For Range mode, use dynamic inference with actual batch size
    // For Exact mode, use static inference (engine expects its exact configured batch size)
    bool useDynamic = (mode == EnginePoolMode.Range);

    // For dynamic mode, the engineBatchSize returned is the engine's max, but we'll use 'remaining' 
    // as the actual batch size (up to the engine's max)
    int actualBatch = useDynamic ? Math.Min(remaining, engineBatchSize) : engineBatchSize;
    int padded = engineBatchSize - actualBatch;
    int remainingAfter = remaining - actualBatch;

    if (VERBOSE_DUMP_BATCHES)
    {
      DumpBatchInfo(actualBatch, engineBatchSize, engineIndex, padded, remainingAfter);
    }

    return (engine, actualBatch, useDynamic, engineIndex);
  }


  /// <summary>
  /// Dumps batch execution info to console with colored output.
  /// </summary>
  private void DumpBatchInfo(int actualBatch, int engineBatchSize, int engineIndex, int padded, int remaining)
  {
    string engineDesc;
    string paddedStr;

    if (mode == EnginePoolMode.Range)
    {
      (int min, int max) = ranges[engineIndex];
      engineDesc = $"Range({min}/{FindOptimalBatchSize(min, max)}/{max})";
      paddedStr = ""; // No padding in Range mode - we use dynamic batch size
    }
    else
    {
      engineDesc = $"Exact({engineBatchSize})";
      paddedStr = $" padded {padded}";
    }

    ConsoleColor color = padded > 0 ? ConsoleColor.Blue : ConsoleColor.Yellow;
    ConsoleColor prev = Console.ForegroundColor;
    Console.ForegroundColor = color;
    Console.WriteLine($"TRT_BATCH {actualBatch} allocated {engineBatchSize} from {engineDesc}{paddedStr} remaining {remaining}");
    Console.ForegroundColor = prev;
  }

  private (TensorRTEngine engine, int batchSize, int engineIndex) DoSelectEngineWithIndex(int remaining, int lastBatchSize)
  {
    if (mode == EnginePoolMode.Range)
    {
      // Find the range that contains 'remaining'
      for (int i = 0; i < ranges.Count; i++)
      {
        if (remaining >= ranges[i].min && remaining <= ranges[i].max)
        {
          return (engines[i], ranges[i].max, i);
        }
      }
      // If larger than all ranges, use largest engine
      int lastIndex = ranges.Count - 1;
      return (engines[^1], ranges[^1].max, lastIndex);
    }
    else // Exact mode
    {
      // Engines are sorted descending by size in Exact mode.
      // Acceptable padding is satisfied if EITHER:
      //   1. Fraction-based: (engineSize - remaining) <= engineSize * ExactModeBatchFractionAcceptablePadding
      //      Which simplifies to: remaining >= engineSize * (1 - ExactModeBatchFractionAcceptablePadding)
      //   2. Absolute: (engineSize - remaining) <= ExactModeBatchNumPositionsAcceptablePadding
      float minFillFraction = 1.0f - ExactModeBatchFractionAcceptablePadding;

      for (int i = 0; i < ranges.Count; i++)
      {
        // If the next smaller is already big enough then don't consider this one.
        if (i < ranges.Count - 1)
        {
          int nextSmallerEngineSize = ranges[i + 1].min;
          if (remaining <= nextSmallerEngineSize)
          {
            continue;
          }
        }

        int engineSize = ranges[i].min;

        // Check if padding is acceptable for this oversized engine
        int paddingPositions = engineSize - remaining;
        bool fractionAcceptable = remaining >= engineSize * minFillFraction;
        bool absoluteAcceptable = paddingPositions <= ExactModeBatchNumPositionsAcceptablePadding;

        if (fractionAcceptable || absoluteAcceptable)
        {
          // Padding is within acceptable limits, use this single engine
          return (engines[i], engineSize, i);
        }
      }

      // No engine with acceptable padding found; use smallest engine with padding
      int lastIndex = ranges.Count - 1;
      return (engines[^1], ranges[^1].min, lastIndex);
    }
  }



  /// <summary>
  /// Finds optimal batch size: prefer power of 2 closest to midpoint, else use midpoint.
  /// </summary>
  /// <param name="minSize"></param>
  /// <param name="maxSize"></param>
  /// <returns></returns>
  private static int FindOptimalBatchSize(int minSize, int maxSize)
  {
    int midpoint = (minSize + maxSize) / 2;

    // Find all powers of 2 within the range [minSize, maxSize]
    int bestPow2 = -1;
    int bestDistance = int.MaxValue;

    for (int pow2 = 1; pow2 <= maxSize; pow2 *= 2)
    {
      if (pow2 >= minSize && pow2 <= maxSize)
      {
        int distance = Math.Abs(pow2 - midpoint);
        if (distance < bestDistance)
        {
          bestDistance = distance;
          bestPow2 = pow2;
        }
      }
    }

    return bestPow2 > 0 ? bestPow2 : midpoint;
  }


  public string GetRangesDescription()
  {
    List<string> parts = new();
    foreach ((int min, int max) in ranges)
    {
      if (mode == EnginePoolMode.Range)
      {
        parts.Add($"[{min}..{max}]");
      }
      else
      {
        parts.Add($"{min}");
      }
    }
    return string.Join(", ", parts);
  }


  public void Dispose()
  {
    if (disposed) return;
    disposed = true;

    // Free stream buffers
    for (int i = 0; i < NUM_COMPUTE_STREAMS; i++)
    {
      streamBuffers[i].Free();
    }

    foreach (TensorRTEngine engine in engines)
    {
      engine.Dispose();
    }

    if (ownsTrt)
    {
      trt.Dispose();
    }
  }
}
