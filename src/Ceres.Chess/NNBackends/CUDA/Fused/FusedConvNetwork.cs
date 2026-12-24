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
using System.Runtime.InteropServices;

using ManagedCuda;
using ManagedCuda.BasicTypes;
using ManagedCuda.CudaBlas;

using Ceres.Base.CUDA;
using Ceres.Base.DataTypes;

using Math = System.Math;

#endregion

namespace Ceres.Chess.NNBackends.CUDA;

/// <summary>
/// Evaluates LC0 networks consisting of a residual tower (with convolutional, attention or classical policy head)
/// using the kernels in fused_conv_kernels.cu, which are considerably faster than the
/// kernels originating from LC0 (separate Winograd transforms and cuBLAS matrix multiplications).
///
/// A batch is processed as a sequence of chunks, sized such that all activations stay in the L2 cache.
/// Every chunk uses the same device memory (and the same captured graph, if of same size);
/// the position of the current chunk within the batch is kept in device memory (the "header").
///
/// Optionally the convolutions of the tower can also be evaluated by separate matrix multiplications (cuBLAS) and conversions ("split").
/// This is faster on devices with very high throughput of tensor cores and a large and fast L2 cache (such as GB300 or H100),
/// where the tensor core instructions usable by our own kernels reach only a small part of the performance.
/// </summary>
internal sealed class FusedConvNetwork : IDisposable
{
  /// <summary>
  /// The environment variable CERES_CUDA_FUSED can be set to 0 to never use these kernels,
  /// to 1 to always use the fused convolutions, or to 2 to always use separate multiplications and conversions.
  /// Otherwise the faster one of the two is determined by measurement.
  /// </summary>
  static readonly string option = Environment.GetEnvironmentVariable("CERES_CUDA_FUSED");

  static bool Enabled => option != "0";
  public static bool FusedForced => option == "1";
  public static bool SplitForced => option == "2";

  /// <summary>
  /// Positions are always processed in groups of this size.
  /// </summary>
  const int POSITIONS_PER_GROUP = 4;

  const int GROUP = FusedConvWeights.GROUP;

  /// <summary>
  /// Size (in 32 bit words) of the activations for 16 channels of a group of positions.
  /// </summary>
  const int WORDS_PER_ACTIVATIONS_GROUP = 2048;

  /// <summary>
  /// Limits of the kernels.
  /// </summary>
  const int MAX_FILTERS = 512;
  const int MAX_SE_HIDDEN = 128;

  /// <summary>
  /// The first layer of squeeze and excitation is calculated as partial sums over this number of channels.
  /// </summary>
  const int CHANNELS_PER_PARTIAL_SUM_SE = 32;

  const int NUM_SQUARES = 64;
  const int ATTENTION_LOGITS = 64 * 64 + 8 * 24;
  const int HEAD_POSITIONS_PER_BLOCK = 16;


  /// <summary>
  /// Numbers of positions for which graphs are created, in increasing order.
  /// </summary>
  public readonly int[] ChunkSizes;

  /// <summary>
  /// Same for the evaluation with separate multiplications and conversions (null if not available).
  /// </summary>
  public int[] SplitChunkSizes { get; private set; }

  /// <summary>
  /// If evaluation with separate multiplications and conversions is available.
  /// </summary>
  public bool HasSplit => SplitChunkSizes != null;


  readonly NNBackendExecContext execContext;
  readonly FusedConvKernels kernels;
  readonly FusedConvWeights weights;
  SplitConvWeights splitWeights;
  readonly int activation;
  readonly int numProcessors;
  readonly int numFilters;
  readonly bool hasMLH;
  readonly List<IDisposable> allocations = new();

  // Activations: skip connection (also network output), output of first convolution, output of second convolution.
  readonly CudaDeviceVariable<uint> activationsSkip;
  readonly CudaDeviceVariable<uint> activationsInner;
  readonly CudaDeviceVariable<uint> activationsOuter;
  readonly CudaDeviceVariable<float> hiddenSE;

  // Inputs and results of separate matrix multiplications (Winograd domain).
  CudaDeviceVariable<FP16> winogradInputs;
  CudaDeviceVariable<FP16> winogradOutputs;

  // Squeeze and excitation in case of separate multiplications: sums of the inputs of the second convolution, partial sums of the hidden layer.
  CudaDeviceVariable<uint> boardSums;
  CudaDeviceVariable<float> hiddenSqueeze;

  // Heads.
  readonly CudaDeviceVariable<float> hiddenHeads;
  readonly CudaDeviceVariable<uint> policyQueriesKeys;
  readonly CudaDeviceVariable<FP16> policyLogits;
  readonly CudaDeviceVariable<int> policyMap;
  readonly int numValueOutputs;

  // Policy heads for which there are no fused kernels use the layers of the original implementation.
  readonly BaseLayerCUDA[] policyLayers;
  readonly CudaDeviceVariable<FP16> policyLayersInput;
  readonly CudaDeviceVariable<FP16>[] policyLayersTemp;
  readonly long policyLayersTempBytes;

  // Progress within the batch, see fused_conv_kernels.cu.
  readonly CudaDeviceVariable<int> header;
  readonly CUDAPinnedMemory<int> headerHost;

  // Inputs and outputs (for the whole batch), owned by the backend.
  readonly NNBackendInputOutput inputOutput;
  readonly CudaDeviceVariable<short> moveIndices;
  readonly CudaDeviceVariable<float> outPolicies;
  readonly NNOutputCudaVariables outputs;


  /// <summary>
  /// If a network can be evaluated with this class on a given device.
  /// </summary>
  public static bool IsSupported(LC0LegacyWeights weights, NNBackendCUDALayers layers, int computeCapabilityMajor)
  {
    if (!Enabled
     || computeCapabilityMajor < FusedConvKernels.MIN_COMPUTE_CAPABILITY_MAJOR
     || layers.NumBlocks == 0
     || layers.attn_body_
     || layers.NumFilters % (2 * GROUP) != 0
     || layers.NumFilters > MAX_FILTERS
     || !FusedConvWeights.HeadsSupported(weights))
    {
      return false;
    }

    // All blocks must be alike with respect to squeeze and excitation.
    foreach (LC0LegacyWeights.Residual residual in weights.residual)
    {
      if (residual.has_se != layers.HasSE
       || (residual.has_se && (residual.se.b1.Length > MAX_SE_HIDDEN || residual.se.b1.Length != weights.residual[0].se.b1.Length)))
      {
        return false;
      }
    }

    return true;
  }


  /// <summary>
  /// Constructor.
  /// </summary>
  /// <param name="execContext"></param>
  /// <param name="legacyWeights"></param>
  /// <param name="layers">description of the network (no layers need to be loaded)</param>
  /// <param name="deviceProperties"></param>
  /// <param name="maxBatchSize"></param>
  /// <param name="inputOutput"></param>
  /// <param name="moveIndices"></param>
  /// <param name="outPolicies"></param>
  /// <param name="outputs"></param>
  /// <param name="prepareSplit">if evaluation with separate multiplications and conversions is wanted (in addition)</param>
  /// <param name="reference">optionally another instance for the same network and device, with which weights are shared</param>
  public FusedConvNetwork(NNBackendExecContext execContext, LC0LegacyWeights legacyWeights, NNBackendCUDALayers layers,
                          CudaDeviceProperties deviceProperties, int maxBatchSize,
                          NNBackendInputOutput inputOutput, CudaDeviceVariable<short> moveIndices,
                          CudaDeviceVariable<float> outPolicies, NNOutputCudaVariables outputs,
                          bool prepareSplit, FusedConvNetwork reference)
  {
    try
    {
      this.execContext = execContext;
      this.inputOutput = inputOutput;
      this.moveIndices = moveIndices;
      this.outPolicies = outPolicies;
      this.outputs = outputs;

      kernels = new FusedConvKernels(execContext.Device, execContext.PTXAssembly);
      numFilters = layers.NumFilters;
      hasMLH = layers.HasMLH;
      activation = (int)layers.DefaultActivation;
      numProcessors = deviceProperties.MultiProcessorCount;
      weights = reference != null ? reference.weights.AddReference()
                                  : new FusedConvWeights(legacyWeights, NNBackendInputOutput.NUM_INPUT_PLANES, layers.PolicyIsConvolutional);

      ChunkSizes = BuildChunkSizes(maxBatchSize);
      int maxChunkSize = ChunkSizes[^1];
      if (prepareSplit && numFilters % SPLIT_CHANNELS_PER_BLOCK == 0 && TryLoadSplit(legacyWeights, layers.PolicyIsConvolutional, maxBatchSize, reference))
      {
        maxChunkSize = Math.Max(maxChunkSize, SplitChunkSizes[^1]);
      }

      // Activations. The input planes and the embedding of the policy head (which could be wider than the tower) are also kept in one of these.
      int maxChannels = Math.Max(Math.Max(numFilters, NNBackendInputOutput.NUM_INPUT_PLANES), weights.PolicyEmbedding.NumOut);
      int positionGroups = CUDAUtils.DivUp(maxChunkSize, HEAD_POSITIONS_PER_BLOCK) * HEAD_POSITIONS_PER_BLOCK / POSITIONS_PER_GROUP;
      long activationWords = (long)positionGroups * (maxChannels / GROUP) * WORDS_PER_ACTIVATIONS_GROUP;
      activationsSkip = Allocate<uint>(activationWords);
      activationsInner = Allocate<uint>(activationWords);
      activationsOuter = Allocate<uint>(activationWords);
      if (weights.NumSEGroups > 0)
      {
        // Partial sums: 16 lanes with 4 values, for each group of hidden units.
        hiddenSE = Allocate<float>((long)positionGroups * (numFilters / CHANNELS_PER_PARTIAL_SUM_SE) * weights.NumSEGroups * 64);
      }

      // Header.
      header = Allocate<int>(4);
      headerHost = new CUDAPinnedMemory<int>(4);
      allocations.Add(headerHost);

      // Heads (which process up to 16 positions together).
      int maxPositions = CUDAUtils.DivUp(maxChunkSize, HEAD_POSITIONS_PER_BLOCK) * HEAD_POSITIONS_PER_BLOCK;
      numValueOutputs = legacyWeights.ip2_val_b.Length;
      hiddenHeads = Allocate<float>(maxPositions * 256);
      policyMap = Allocate<int>(NNBackendInputOutput.NUM_OUTPUT_POLICY);
      policyMap.CopyToDevice(BuildPolicyMap(layers));

      if (!layers.PolicyIsConvolutional)
      {
        if (weights.PolicyEmbedding.NumOut > 0)
        {
          policyLogits = Allocate<FP16>((long)maxPositions * ATTENTION_LOGITS);
          policyQueriesKeys = Allocate<uint>((long)positionGroups * (weights.PolicyQueriesKeys.NumOut / GROUP) * WORDS_PER_ACTIVATIONS_GROUP);
        }
        else
        {
          policyLayers = BuildPolicyLayers(legacyWeights, layers);
          long numElements = Math.Max((long)maxPositions * numFilters * NUM_SQUARES, 2L * NNBackendLC0_CUDA.MaxAttentionHeadSize(legacyWeights, maxPositions));
          policyLayersInput = Allocate<FP16>((long)maxPositions * numFilters * NUM_SQUARES);
          policyLayersTemp = [Allocate<FP16>(numElements), Allocate<FP16>(numElements), Allocate<FP16>(numElements)];
          policyLogits = Allocate<FP16>(numElements); // full size, because encoder layers also use this for temporary values
          policyLayersTempBytes = numElements * Marshal.SizeOf<FP16>();
        }
      }
    }
    catch
    {
      // Release everything already allocated (and the shared weights), because the caller will continue without this object.
      Dispose();
      throw;
    }
  }


  /// <summary>
  /// Loads what is needed for the evaluation with separate multiplications and conversions,
  /// returning if this was successful (typically it fails if there is not enough device memory).
  /// </summary>
  bool TryLoadSplit(LC0LegacyWeights legacyWeights, bool policyIsConvolutional, int maxBatchSize, FusedConvNetwork reference)
  {
    try
    {
      SplitChunkSizes = BuildSplitChunkSizes(maxBatchSize);
      kernels.LoadSplit(execContext.Device, execContext.PTXAssembly);
      splitWeights = reference?.splitWeights != null ? reference.splitWeights.AddReference()
                                                     : new SplitConvWeights(legacyWeights, NNBackendInputOutput.NUM_INPUT_PLANES, policyIsConvolutional);
      long maxPositions = SplitChunkSizes[^1];
      winogradInputs = new CudaDeviceVariable<FP16>(maxPositions * TILES_PER_POSITION * FusedConvKernels.SPLIT_TILE_STRIDE);
      winogradOutputs = new CudaDeviceVariable<FP16>(maxPositions * TILES_PER_POSITION * FusedConvKernels.SPLIT_TILE_STRIDE);
      if (weights.NumSEGroups > 0)
      {
        boardSums = new CudaDeviceVariable<uint>(maxPositions * SplitConvWeights.NUM_BOARD_SUMS * (numFilters / 2));
        hiddenSqueeze = new CudaDeviceVariable<float>(maxPositions * (numFilters / SPLIT_CHANNELS_PER_BLOCK) * weights.NumSEGroups * GROUP);
      }
      return true;
    }
    catch (Exception exc)
    {
      Console.WriteLine($"Note: separate matrix multiplications not available on GPU {execContext.Device.GPUID}, using fused convolution kernels. {exc.Message}");
      ReleaseSplit();
      return false;
    }
  }


  /// <summary>
  /// Releases everything needed only for the evaluation with separate multiplications and conversions.
  /// </summary>
  public void ReleaseSplit()
  {
    SplitChunkSizes = null;
    winogradInputs?.Dispose();
    winogradInputs = null;
    winogradOutputs?.Dispose();
    winogradOutputs = null;
    boardSums?.Dispose();
    boardSums = null;
    hiddenSqueeze?.Dispose();
    hiddenSqueeze = null;
    splitWeights?.Release();
    splitWeights = null;
  }


  CudaDeviceVariable<T> Allocate<T>(long numElements) where T : unmanaged
  {
    CudaDeviceVariable<T> variable = new(numElements);
    allocations.Add(variable);
    return variable;
  }


  static int NumPositionGroups(int numPositions) => CUDAUtils.DivUp(numPositions, POSITIONS_PER_GROUP);


  #region Chunks

  /// <summary>
  /// Determines the chunk sizes to be used.
  /// </summary>
  int[] BuildChunkSizes(int maxBatchSize)
  {
    // The three activation tensors should fill only part of the L2 cache (through which the weights pass too).
    // The cost of exceeding this is less for wide networks, because calculations increase with
    // the square of the number of filters but the size of the activations only linearly.
    double maxCacheFraction = 0.027 * Math.Sqrt(numFilters);
    int cacheBytes = CacheBytes();
    long bytesPerGroup = 3L * numFilters * NUM_SQUARES * POSITIONS_PER_GROUP * Marshal.SizeOf<FP16>();
    int groupsInCache = (int)(maxCacheFraction * cacheBytes / bytesPerGroup);

    // Prefer the size (not much smaller than possible) with the lowest estimated cost per position, which mostly depends on
    // how well the thread blocks occupy all processors. In any case all processors should be used at least once.
    int groupsOccupyingProcessors = numProcessors * ConvShapes[0].PositionGroups / CUDAUtils.DivUp(numFilters, ConvShapes[0].ChannelGroups * GROUP);
    int limitGroups = Math.Max(1, Math.Max(groupsInCache, groupsOccupyingProcessors));
    int maxGroups = limitGroups;
    double bestCost = double.MaxValue;
    for (int groups = limitGroups; groups >= Math.Max(1, limitGroups / 2); groups--)
    {
      double cost = BestShape(numFilters / GROUP, groups).cost / groups;
      if (cost < bestCost * 0.999)
      {
        bestCost = cost;
        maxGroups = groups;
      }
    }
    return AllSizesUpTo(Math.Min(maxGroups, NumPositionGroups(maxBatchSize)));
  }


  static int[] AllSizesUpTo(int maxGroups)
  {
    int[] sizes = new int[maxGroups];
    for (int i = 0; i < maxGroups; i++)
    {
      sizes[i] = (i + 1) * POSITIONS_PER_GROUP;
    }
    return sizes;
  }


  /// <summary>
  /// Determines the chunk sizes to be used with separate multiplications and conversions.
  /// </summary>
  int[] BuildSplitChunkSizes(int maxBatchSize)
  {
    // Inputs and results of the multiplications (2.25 times the size of activations) and the skip connection should fit into the L2 cache.
    const double MAX_CACHE_FRACTION = 0.77;
    long bytesPerPosition = (2 * SplitConvWeights.NUM_FREQUENCIES * TILES_PER_POSITION + NUM_SQUARES) * numFilters * Marshal.SizeOf<FP16>();
    int limit = (int)(MAX_CACHE_FRACTION * CacheBytes() / bytesPerPosition);
    if (limit > POSITIONS_PER_MULTIPLICATION_TILE)
    {
      limit = limit / POSITIONS_PER_MULTIPLICATION_TILE * POSITIONS_PER_MULTIPLICATION_TILE;
    }
    return AllSizesUpTo(Math.Min(Math.Max(1, limit / POSITIONS_PER_GROUP), NumPositionGroups(maxBatchSize)));
  }

  /// <summary>
  /// The matrix multiplications of cuBLAS are most efficient for multiples of this number of positions (256 rows).
  /// </summary>
  const int POSITIONS_PER_MULTIPLICATION_TILE = 64;

  /// <summary>
  /// The conversions between separate multiplications process this number of channels per thread block.
  /// The number of filters has to be a multiple.
  /// </summary>
  const int SPLIT_CHANNELS_PER_BLOCK = 64;

  const int TILES_PER_POSITION = 4;


  /// <summary>
  /// Returns size of the L2 cache.
  /// </summary>
  int CacheBytes()
  {
    const int TYPICAL_CACHE_BYTES_PER_PROCESSOR = 512 * 1024;
    int cacheBytes = DeviceAttribute(DEVICE_ATTRIBUTE_L2_CACHE_SIZE);
    return cacheBytes > 0 ? cacheBytes : numProcessors * TYPICAL_CACHE_BYTES_PER_PROCESSOR;
  }

  /// <summary>
  /// Returns an attribute of the device (or 0 if not available).
  /// </summary>
  int DeviceAttribute(CUDeviceAttribute attribute)
  {
    int value = 0;
    CUResult result = DriverAPINativeMethods.DeviceManagement.cuDeviceGetAttribute(ref value, attribute, execContext.Device.Context.Device);
    return result == CUResult.Success ? value : 0;
  }

  /// <summary>
  /// CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE (not defined by ManagedCuda).
  /// </summary>
  const CUDeviceAttribute DEVICE_ATTRIBUTE_L2_CACHE_SIZE = (CUDeviceAttribute)38;


  /// <summary>
  /// Returns size of the next chunk if a given number of positions remain to be evaluated.
  /// </summary>
  public int NextChunkSize(int numRemaining, bool split)
  {
    int maxChunkSize = split ? SplitChunkSizes[^1] : ChunkSizes[^1];
    if (split && numRemaining > maxChunkSize)
    {
      // Small chunks are inefficient, therefore use chunks of about equal size (but if these are large prefer complete tiles).
      numRemaining = CUDAUtils.DivUp(numRemaining, CUDAUtils.DivUp(numRemaining, maxChunkSize));
      if (numRemaining > 2 * POSITIONS_PER_MULTIPLICATION_TILE)
      {
        numRemaining = CUDAUtils.DivUp(numRemaining, POSITIONS_PER_MULTIPLICATION_TILE) * POSITIONS_PER_MULTIPLICATION_TILE;
      }
    }
    return Math.Min(maxChunkSize, NumPositionGroups(numRemaining) * POSITIONS_PER_GROUP);
  }


  /// <summary>
  /// Enqueues initialization of the header, to be done once per batch before the first chunk.
  /// </summary>
  public void StartBatch(CudaStream stream, int batchSize)
  {
    Span<int> span = headerHost.AsSpan();
    span[0] = 0;
    span[1] = 0;
    span[2] = batchSize;
    headerHost.CopyToDeviceAsync(header, 4, stream);
  }

  #endregion


  #region Timing

#if FUSED_TIMING
  readonly List<(string name, CudaEvent when)> marks = new();
#endif

  /// <summary>
  /// Records the time at which all operations launched so far have finished.
  /// Only for diagnostics, in builds with FUSED_TIMING defined (and with graphs disabled).
  /// </summary>
  [System.Diagnostics.Conditional("FUSED_TIMING")]
  void Mark(CudaStream stream, string name)
  {
#if FUSED_TIMING
    CudaEvent when = new();
    when.Record(stream.Stream);
    marks.Add((name, when));
#endif
  }

  /// <summary>
  /// Outputs elapsed time between marks, combined by name.
  /// </summary>
  [System.Diagnostics.Conditional("FUSED_TIMING")]
  public void DumpMarks(CudaStream stream)
  {
#if FUSED_TIMING
    stream.Synchronize();
    Dictionary<string, float> sums = new();
    for (int i = 1; i < marks.Count; i++)
    {
      sums[marks[i].name] = sums.GetValueOrDefault(marks[i].name) + CudaEvent.ElapsedTime(marks[i - 1].when, marks[i].when) * 1000;
    }
    foreach ((string name, float microseconds) in sums)
    {
      Console.Write($"  {name} {microseconds:F0}");
    }
    Console.WriteLine();
    marks.Clear();
#endif
  }

  #endregion


  #region Evaluation

  static ulong Ptr<T>(CudaDeviceVariable<T> variable) where T : unmanaged => FusedConvKernels.Ptr(variable.DevicePointer);


  /// <summary>
  /// Launches (or records) all operations to evaluate the next chunk of the batch.
  /// </summary>
  public void RunChunk(CudaStream stream, int numPositions) => RunChunk(stream, numPositions, false);

  /// <summary>
  /// Same, but using separate multiplications and conversions for the convolutions.
  /// </summary>
  public void RunChunkSplit(CudaStream stream, int numPositions) => RunChunk(stream, numPositions, true);


  void RunChunk(CudaStream stream, int numPositions, bool split)
  {
    int positionGroups = NumPositionGroups(numPositions);
    Mark(stream, "start");

    // Input.
    kernels.Launch(stream, kernels.ExpandPlanes, positionGroups, 1, 7 * 32,
                   Ptr(inputOutput.input_masks_gpu_), Ptr(inputOutput.input_val_gpu_), Ptr(activationsInner), Ptr(header));
    if (split)
    {
      int numPositionsPadded = positionGroups * POSITIONS_PER_GROUP;
      LaunchConversion(stream, kernels.SplitInput, NNBackendInputOutput.NUM_INPUT_PLANES, numPositionsPadded, Ptr(activationsInner), Ptr(winogradInputs));
      Multiply(numPositionsPadded, splitWeights.InputConv, NNBackendInputOutput.NUM_INPUT_PLANES, numFilters);
      LaunchConversion(stream, kernels.SplitOutput, numFilters, numPositionsPadded, Ptr(winogradOutputs), weights.InputConv.Bias, Ptr(activationsSkip), (ulong)activation);
    }
    else
    {
      LaunchConv(stream, positionGroups, weights.InputConv, activationsInner, activationsSkip, activation);
    }
    Mark(stream, "input");

    // Tower.
    if (split)
    {
      RunTowerSplit(stream, positionGroups * POSITIONS_PER_GROUP);
    }
    else
    {
      RunTower(stream, positionGroups);
    }
    Mark(stream, "tower");

    // Policy head.
    (ulong logits, int groupStride, int positionStride) = RunPolicyHead(stream, numPositions, split);
    Mark(stream, "policy");

    // Value and moves left heads.
    LaunchPointConv(stream, positionGroups, weights.HeadConv, activationsSkip, activationsInner, activation, split);
    kernels.Launch(stream, kernels.HeadDense, 8, CUDAUtils.DivUp(numPositions, HEAD_POSITIONS_PER_BLOCK), 256,
                   Ptr(activationsInner), weights.HeadDense, weights.HeadDenseBias, Ptr(hiddenHeads), (ulong)activation);
    Mark(stream, "value and mlh");

    // Output.
    kernels.Launch(stream, kernels.GatherOutputs, numPositions, 1, 128, logits, (ulong)groupStride, (ulong)positionStride,
                   Ptr(policyMap), Ptr(moveIndices), Ptr(hiddenHeads), weights.HeadFinal, (ulong)numValueOutputs, (ulong)activation,
                   Ptr(header), Ptr(outPolicies), Ptr(outputs.ValueOut), hasMLH ? Ptr(outputs.MLHOut) : 0);
    Mark(stream, "gather");
  }


  /// <summary>
  /// Launches the residual blocks, using fused convolutions.
  /// </summary>
  void RunTower(CudaStream stream, int positionGroups)
  {
    int channelGroups = numFilters / GROUP;
    bool hasSE = weights.NumSEGroups > 0;
    foreach (FusedConvWeights.Block block in weights.Blocks)
    {
      LaunchConv(stream, positionGroups, block.Conv1, activationsSkip, activationsInner, activation);
      LaunchConv(stream, positionGroups, block.Conv2, activationsInner, activationsOuter, (int)BaseLayerCUDA.ActivationFunction.NONE, block.SE.W1);
      kernels.Launch(stream, kernels.SqueezeExcite, CUDAUtils.DivUp(channelGroups, 4), positionGroups, 512,
                     (ulong)numFilters, (ulong)weights.NumSEGroups, (ulong)(numFilters / CHANNELS_PER_PARTIAL_SUM_SE),
                     Ptr(activationsOuter), Ptr(activationsSkip), hasSE ? Ptr(hiddenSE) : 0,
                     block.SE.B1, block.SE.W2, block.SE.B2, Ptr(activationsSkip), (ulong)activation);
    }
  }


  /// <summary>
  /// Launches the residual blocks, using separate multiplications and conversions.
  /// The kernels in between two multiplications convert the results of one to the inputs of the next.
  /// </summary>
  void RunTowerSplit(CudaStream stream, int numPositions)
  {
    bool inputsNeededByPolicy = splitWeights.PolicyConvs != null;
    LaunchConversion(stream, kernels.SplitInput, numFilters, numPositions, Ptr(activationsSkip), Ptr(winogradInputs));
    for (int i = 0; i < weights.Blocks.Length; i++)
    {
      FusedConvWeights.Block block = weights.Blocks[i];
      SplitConvWeights.Block splitBlock = splitWeights.Blocks[i];
      bool hasSE = weights.NumSEGroups > 0;
      bool needOutput = i < weights.Blocks.Length - 1 || inputsNeededByPolicy;

      Multiply(numPositions, splitBlock.Conv1, numFilters, numFilters);
      LaunchConversion(stream, kernels.SplitInner, numFilters, numPositions, Ptr(winogradOutputs), block.Conv1.Bias, Ptr(winogradInputs), (ulong)activation,
                       hasSE ? Ptr(boardSums) : 0);
      if (hasSE)
      {
        const int POSITIONS_PER_BLOCK = 16;
        kernels.Launch(stream, kernels.SplitSqueeze, numFilters / SPLIT_CHANNELS_PER_BLOCK, CUDAUtils.DivUp(numPositions, POSITIONS_PER_BLOCK), 256,
                       (ulong)numPositions, (ulong)numFilters, Ptr(boardSums), splitBlock.SqueezeWeights, Ptr(hiddenSqueeze), (ulong)weights.NumSEGroups);
      }
      Multiply(numPositions, splitBlock.Conv2, numFilters, numFilters);
      LaunchConversion(stream, kernels.SplitOuter, numFilters, numPositions, Ptr(winogradOutputs), block.Conv2.Bias,
                       Ptr(activationsSkip), needOutput ? Ptr(winogradInputs) : 0, (ulong)activation,
                       hasSE ? Ptr(hiddenSqueeze) : 0, splitBlock.SqueezeBias, block.SE.W2, block.SE.B2, (ulong)weights.NumSEGroups);
    }
  }


  /// <summary>
  /// Launches one of the conversions which process 64 channels of a position per thread block.
  /// The number of channels is always the first argument of these kernels.
  /// </summary>
  void LaunchConversion(CudaStream stream, CudaKernel kernel, int numChannels, int numPositions, params ReadOnlySpan<ulong> args)
  {
    const int THREADS = 128;
    Span<ulong> allArgs = stackalloc ulong[args.Length + 1];
    allArgs[0] = (ulong)numChannels;
    args.CopyTo(allArgs[1..]);
    kernels.Launch(stream, kernel, CUDAUtils.DivUp(numChannels, SPLIT_CHANNELS_PER_BLOCK), numPositions, THREADS, allArgs);
  }


  /// <summary>
  /// Launches the matrix multiplications of a convolution in the Winograd domain, from winogradInputs to winogradOutputs.
  /// Accumulation in FP32 is not only more accurate than cublasHgemmStridedBatched but also faster (up to 40% on a GB300).
  /// </summary>
  unsafe void Multiply(int numPositions, ulong weights, int numIn, int numOut)
  {
    // The declaration of this overload has an outdated type for the parameter (since version 11 cuBLAS expects values of ComputeType).
    const cudaDataType COMPUTE_TYPE = (cudaDataType)ComputeType.Compute32F;

    float one = 1;
    float zero = 0;
    CublasStatus status = CudaBlasNativeMethods.cublasGemmStridedBatchedEx(execContext.CuBlas.CublasHandle, Operation.NonTranspose, Operation.NonTranspose,
                                                                           numOut, TILES_PER_POSITION * numPositions, numIn,
                                                                           (IntPtr)(&one), new CUdeviceptr((SizeT)weights), cudaDataType.CUDA_R_16F, numOut, numOut * numIn,
                                                                           winogradInputs.DevicePointer, cudaDataType.CUDA_R_16F,
                                                                           FusedConvKernels.SPLIT_TILE_STRIDE, FusedConvKernels.SPLIT_FREQUENCY_STRIDE,
                                                                           (IntPtr)(&zero), winogradOutputs.DevicePointer, cudaDataType.CUDA_R_16F,
                                                                           FusedConvKernels.SPLIT_TILE_STRIDE, FusedConvKernels.SPLIT_FREQUENCY_STRIDE,
                                                                           SplitConvWeights.NUM_FREQUENCIES, COMPUTE_TYPE, GemmAlgo.DefaultTensorOp);
    if (status != CublasStatus.Success)
    {
      throw new Exception($"CUDA cublasGemmStridedBatchedEx error: {status}");
    }
  }


  /// <summary>
  /// Launches the policy head, returning address and layout of the logits (see kernel GatherOutputs).
  /// The output of the tower remains intact, other activations are overwritten.
  /// </summary>
  (ulong logits, int groupStride, int positionStride) RunPolicyHead(CudaStream stream, int numPositions, bool split)
  {
    int positionGroups = NumPositionGroups(numPositions);
    if (weights.PolicyConvs != null)
    {
      if (split)
      {
        int numPositionsPadded = positionGroups * POSITIONS_PER_GROUP;
        int numOut = weights.PolicyConvs[1].NumOut;
        Multiply(numPositionsPadded, splitWeights.PolicyConvs[0], numFilters, numFilters);
        LaunchConversion(stream, kernels.SplitInner, numFilters, numPositionsPadded, Ptr(winogradOutputs), weights.PolicyConvs[0].Bias, Ptr(winogradInputs), (ulong)activation, 0);
        Multiply(numPositionsPadded, splitWeights.PolicyConvs[1], numFilters, numOut);
        LaunchConversion(stream, kernels.SplitOutput, numOut, numPositionsPadded, Ptr(winogradOutputs), weights.PolicyConvs[1].Bias, Ptr(activationsOuter),
                         (ulong)(int)BaseLayerCUDA.ActivationFunction.NONE);
      }
      else
      {
        LaunchConv(stream, positionGroups, weights.PolicyConvs[0], activationsSkip, activationsInner, activation);
        LaunchConv(stream, positionGroups, weights.PolicyConvs[1], activationsInner, activationsOuter, (int)BaseLayerCUDA.ActivationFunction.NONE);
      }

      const int POSITION_STRIDE = 8 * 2 * 2; // 8 pairs, 2 squares, 2 channels
      return (Ptr(activationsOuter), weights.PolicyConvs[1].NumOut / GROUP * WORDS_PER_ACTIVATIONS_GROUP * 2, POSITION_STRIDE);
    }
    else if (weights.PolicyEmbedding.NumOut > 0)
    {
      // Networks with attention policy but without attention body always use SELU for the embedding.
      int dim = weights.PolicyQueriesKeys.NumOut / 2;
      LaunchPointConv(stream, positionGroups, weights.PolicyEmbedding, activationsSkip, activationsInner, (int)BaseLayerCUDA.ActivationFunction.SELU, split);
      LaunchPointConv(stream, positionGroups, weights.PolicyQueriesKeys, activationsInner, policyQueriesKeys, (int)BaseLayerCUDA.ActivationFunction.NONE, split);
      kernels.Launch(stream, kernels.AttentionLogits, numPositions, 1, 128, (ulong)dim, Ptr(policyQueriesKeys), weights.PolicyPromotion,
                     BitConverter.SingleToUInt32Bits(1.0f / MathF.Sqrt(dim)), Ptr(policyLogits));
      return (Ptr(policyLogits), POSITIONS_PER_GROUP * ATTENTION_LOGITS, ATTENTION_LOGITS);
    }
    else
    {
      kernels.Launch(stream, kernels.ToNCHW, numFilters / GROUP, positionGroups, 32, (ulong)numFilters, Ptr(activationsSkip), Ptr(policyLayersInput));
      CudaDeviceVariable<FP16> flow = policyLayersInput;
      for (int i = 0; i < policyLayers.Length; i++)
      {
        CudaDeviceVariable<FP16> dest = i == policyLayers.Length - 1 ? policyLogits : policyLayersTemp[0];
        policyLayers[i].Eval(stream, numPositions, dest, flow, policyLayersTemp[1], policyLayersTemp[2], policyLayersTempBytes, null);
        flow = dest;
      }
      int stride = policyLayers[^1].GetOutputSize(1);
      return (Ptr(policyLogits), POSITIONS_PER_GROUP * stride, stride);
    }
  }


  /// <summary>
  /// The available sizes of thread blocks for convolutions.
  /// </summary>
  /// <param name="ChannelGroups">number of groups of output channels per block</param>
  /// <param name="PositionGroups">number of groups of positions per block</param>
  /// <param name="Threads">number of threads per block</param>
  /// <param name="BlocksPerProcessor">number of blocks which a processor executes at the same time</param>
  /// <param name="Cost">duration, relative to the fastest (approximately the same on Hopper and Blackwell)</param>
  readonly record struct ConvShape(int ChannelGroups, int PositionGroups, int Threads, int BlocksPerProcessor, float Cost);

  /// <summary>
  /// Sizes of the kernels Conv8, Conv4, Conv2 and ConvSmall.
  /// </summary>
  static readonly ConvShape[] ConvShapes = [new(4, 2, 256, 1, 1.9f), new(4, 1, 256, 1, 1.25f), new(2, 1, 128, 2, 1.3f), new(2, 1, 256, 1, 1.0f)];


  /// <summary>
  /// Returns index of the fastest shape for a convolution, and an estimate of the relative duration.
  /// Large blocks need the least time per output, but only if there are enough of them for all processors.
  /// </summary>
  (int index, float cost) BestShape(int outGroups, int positionGroups)
  {
    (int index, float cost) best = (-1, float.MaxValue);
    for (int i = 0; i < ConvShapes.Length; i++)
    {
      ConvShape shape = ConvShapes[i];
      if (outGroups % shape.ChannelGroups == 0)
      {
        int numBlocks = outGroups / shape.ChannelGroups * CUDAUtils.DivUp(positionGroups, shape.PositionGroups);
        float cost = CUDAUtils.DivUp(numBlocks, numProcessors * shape.BlocksPerProcessor) * shape.Cost;
        if (cost < best.cost)
        {
          best = (i, cost);
        }
      }
    }
    return best;
  }


  /// <summary>
  /// Launches a convolution. The choice between the kernels does not affect the results.
  /// </summary>
  void LaunchConv(CudaStream stream, int positionGroups, FusedConvWeights.Conv conv, CudaDeviceVariable<uint> input, CudaDeviceVariable<uint> output,
                 int activation, ulong weightsSE = 0)
  {
    int outGroups = conv.NumOut / GROUP;
    int shapeIndex = BestShape(outGroups, positionGroups).index;
    ConvShape shape = ConvShapes[shapeIndex];
    (CudaKernel kernel, int sharedBytes) = shapeIndex switch
    {
      0 => (kernels.Conv8, FusedConvKernels.CONV8_SHARED_BYTES),
      1 => (kernels.Conv4, 0),
      2 => (kernels.Conv2, 0),
      _ => (kernels.ConvSmall, 0)
    };

    // With an odd number of position groups Conv8 processes one more than needed, for which there always is room in the buffers.
    kernels.LaunchWithSharedMemory(stream, kernel, outGroups / shape.ChannelGroups, CUDAUtils.DivUp(positionGroups, shape.PositionGroups), shape.Threads, sharedBytes,
                                   (ulong)conv.NumIn, (ulong)conv.NumOut, Ptr(input), conv.Weights, conv.Bias, Ptr(output), (ulong)activation,
                                   weightsSE, weightsSE != 0 ? Ptr(hiddenSE) : 0, (ulong)weights.NumSEGroups);
  }


  /// <summary>
  /// Launches a 1x1 convolution. The choice between the kernels does not affect the results.
  /// </summary>
  void LaunchPointConv(CudaStream stream, int positionGroups, FusedConvWeights.PointConv conv, CudaDeviceVariable<uint> input, CudaDeviceVariable<uint> output, int activation, bool split)
    => kernels.LaunchWithSharedMemory(stream, split ? kernels.SplitConv1x1 : kernels.Conv1x1, CUDAUtils.DivUp(conv.NumOut, 8 * GROUP), positionGroups, 256,
                                      split ? FusedConvKernels.SPLIT_CONV1X1_SHARED_BYTES : 0,
                                      (ulong)conv.NumIn, (ulong)conv.NumOut, Ptr(input), conv.Weights, conv.Bias, Ptr(output), (ulong)activation);

  #endregion


  #region Policy head

  /// <summary>
  /// Returns layers of a policy head not supported by the fused kernels (attention with encoder layers, or fully connected).
  /// </summary>
  BaseLayerCUDA[] BuildPolicyLayers(LC0LegacyWeights legacyWeights, NNBackendCUDALayers layers)
  {
    LayerShapeCUDA input = new(execContext, "tower", numFilters, 8, 8);
    BaseLayerCUDA.ActivationFunction activation = layers.DefaultActivation;
    if (layers.PolicyIsAttention)
    {
      return [new AttentionPolicyHead(execContext, "policy_attn", 0, legacyWeights, ATTENTION_LOGITS, 1, 1, input, false, activation)];
    }
    else
    {
      LayerConv1CUDA conv = new(execContext, "policy_conv", 0, input, legacyWeights.policy.biases.Length, 8, 8, numFilters, true, activation);
      conv.LoadWeights(legacyWeights.policy.weights, legacyWeights.policy.biases);
      LayerFCCUDA fc = new(execContext, "policy_fc", 0, conv, legacyWeights.ip_pol_b.Length, 1, 1, true, BaseLayerCUDA.ActivationFunction.NONE);
      fc.LoadWeights(legacyWeights.ip_pol_w, legacyWeights.ip_pol_b);
      return [conv, fc];
    }
  }


  /// <summary>
  /// Returns for each move index the offset of its logit within the output of the policy head for a position.
  /// </summary>
  static int[] BuildPolicyMap(NNBackendCUDALayers layers)
  {
    int[] map = new int[NNBackendInputOutput.NUM_OUTPUT_POLICY];
    if (!layers.PolicyIsConvolutional && !layers.PolicyIsAttention)
    {
      for (int i = 0; i < map.Length; i++)
      {
        map[i] = i;
      }
      return map;
    }

    short[] moveOfLogit = layers.PolicyIsConvolutional ? PolicyMap.ConvolutionPolicyMap : PolicyMap.AttentionPolicyMap;
    int numLogits = layers.PolicyIsConvolutional ? 73 * NUM_SQUARES : ATTENTION_LOGITS;
    for (int i = 0; i < numLogits; i++)
    {
      if (moveOfLogit[i] >= 0)
      {
        map[moveOfLogit[i]] = layers.PolicyIsConvolutional ? ActivationOffset(i / NUM_SQUARES, i % NUM_SQUARES) : i;
      }
    }
    return map;
  }


  /// <summary>
  /// Offset (in FP16 values) of a channel and square in the grouped activations layout, for first position of a group.
  /// </summary>
  static int ActivationOffset(int channel, int square)
  {
    int channelInGroup = channel % GROUP;
    int word = ((channel / GROUP * 32 + square / 2) * 32 + channelInGroup % 8) * 2 + square % 2;
    return word * 2 + channelInGroup / 8;
  }

  #endregion


  public void Dispose()
  {
    foreach (BaseLayerCUDA layer in policyLayers ?? [])
    {
      layer.Dispose();
    }

    foreach (IDisposable allocation in allocations)
    {
      allocation.Dispose();
    }
    allocations.Clear();

    ReleaseSplit();
    weights?.Release();
  }


  /// <summary>
  /// Represents only the dimensions of the tower output (as input of the heads).
  /// </summary>
  sealed class LayerShapeCUDA(NNBackendExecContext parent, string name, int c, int h, int w)
    : BaseLayerCUDA(parent, name, 0, c, h, w, null, ActivationFunction.NONE)
  {
    public override void LoadKernels() { }

    protected override void DoEval(CudaStream stream, int N, CudaDeviceVariable<FP16> output, CudaDeviceVariable<FP16> input, CudaDeviceVariable<FP16> input2,
                                   CudaDeviceVariable<FP16> scratch, long scratchSizeBytes, CudaDeviceVariable<FP16> scratchSecondHalf = null)
      => throw new NotSupportedException();

    public override void Dispose() { }
  }
}
