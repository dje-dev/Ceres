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
using System.Linq;
using System.Threading;
using System.Threading.Tasks;

#endregion

namespace Ceres.Chess.NNEvaluators.TensorRT;

/// <summary>
/// Multi-GPU engine pool that distributes work across multiple GPUs.
/// </summary>
public sealed class MultiGPUEnginePool : INNEnginePool
{
  /// <summary>
  /// Maximum number of GPUs supported for stackalloc optimization.
  /// </summary>
  private const int MAX_GPUS_STACKALLOC = 16;

  /// <summary>
  /// When true, runs batch size optimization during warmup and actually rebuilds
  /// engines with the optimized sizes for improved throughput.
  /// N.B. This significantly slows down initialization and has unclear benefit.
  ///      Therefore disabled by default (but can be run manually for experimentation).
  /// </summary>
  public static bool APPLY_BATCH_SIZE_OPTIMIZATION = false;


  private readonly TensorRT trt;
  private List<EnginePool> pools = new();
  private readonly int[] deviceIDs;
  private readonly int minBatchSizePerGPU;
  private readonly EnginePoolMode mode;
  private int[][] sizesPerGPU;
  private readonly bool useByteInputs;
  private bool disposed;

  // True when this pool's engines are cloned from (and share the ICudaEngine of) a reference
  // pool. In that case batch-size optimization is skipped (sizes are fixed by the shared engine).
  private readonly bool isSharedPool;

  // Fields needed for rebuilding pools with optimized sizes
  private readonly string onnxPath;
  private readonly TensorRTBuildOptions buildOptions;
  private readonly string cacheDir;

  // Pinned memory buffers for async transfers
  private long pinnedInputBytes;
  private long pinnedOutputBytes;
  // Cached arrays per GPU to avoid per-batch allocations
  private readonly Half[][] cachedHalfInputs;
  private readonly Half[][] cachedHalfOutputs;
  private readonly byte[][] cachedByteInputs;
  private readonly int[] cachedInputCapacities;
  private readonly int[] cachedOutputCapacities;

  // Cached unique device set (cleared and reused)
  private readonly HashSet<int> cachedUniqueDevices = new();

  // Pre-allocated arrays for parallel dispatch (avoids per-batch heap allocations)
  private readonly int[] cachedStarts;
  private readonly int[] cachedCounts;

  // Dedicated worker threads for zero-allocation multi-GPU dispatch.
  // Each non-primary GPU gets a persistent background thread that waits for work signals.
  private readonly Thread[] workerThreads;
  private readonly ManualResetEventSlim[] workerStartSignals;
  private readonly ManualResetEventSlim[] workerDoneSignals;
  private volatile bool workerShutdown;

  // Shared work parameters (set by main thread before signaling workers).
  // Memory ordering guaranteed by ManualResetEventSlim Set/Wait memory barriers.
  private const int WORK_PROCESS = 0;
  private const int WORK_PROCESS_BYTES = 1;
  private const int WORK_WITH_HANDLER = 2;
  private const int WORK_BYTES_WITH_HANDLER = 3;
  private int workerWorkType;
  private byte[] workerByteInput;
  private Half[] workerHalfInput;
  private Half[] workerHalfOutput;
  private SubBatchOutputHandler workerHandler;

  // Execution times (average) by GPU (outer index) and batch size index (inner index)
  // Initialized during Warmup()
  private float[][] executionTimesPerGPU;

  // Device names for each GPU (e.g., "NVIDIA RTX PRO 6000 Blackwell")
  // Used for grouping identical GPUs when computing speed fractions
  private readonly string[] deviceNames;

  // Cached speed-normalized fractions for each GPU count (computed once after warmup)
  // Index is numGPUs, value is the fractions array for that GPU count
  private float[][] cachedSpeedFractions;

  // Precomputed per-GPU cost tables: gpuCostTable[g][n] = min execution time (ms)
  // for GPU g to process n positions using optimal engine combination.
  // Computed during Warmup() via DP over engine sizes.
  private float[][] gpuCostTable;
  private int maxCostTableSize;

  // Preallocated DP buffers for TryComputeOptimalDistribution (avoids per-call allocation)
  private float[] dpBufA, dpBufB;
  private int[] dpChoices;

  // Per-session distribution cache: since engine sizes, GPU timings, and penalty constants
  // are fixed for the session, the optimal distribution for a given totalPositions is invariant.
  // distCache[totalPositions * pools.Count + g] = positions assigned to GPU g.
  private int[] distCache;
  private bool[] distCacheValid;

  /// <summary>
  /// Input elements per position.
  /// </summary>
  public int InputElementsPerPosition { get; private set; }

  /// <summary>
  /// Output elements per position.
  /// </summary>
  public int OutputElementsPerPosition { get; private set; }

  public long MaxTotalOutputSize { get; private set; }

  /// <summary>
  /// Number of GPU devices in the pool.
  /// </summary>
  public int NumDevices => deviceIDs.Length;

  /// <summary>
  /// Whether inputs are byte (INT8) format.
  /// </summary>
  public bool UseByteInputs => useByteInputs;

  /// <summary>
  /// Gets output tensor info from the first pool (same layout for all).
  /// </summary>
  public OutputTensorInfo[] GetOutputTensorInfo() => pools[0].GetOutputTensorInfo();

  /// <summary>
  /// Gets input tensor name from the first pool.
  /// </summary>
  public string GetInputName(int index) => pools[0].GetInputName(index);

  /// <summary>
  /// Gets the largest engine batch size across all pools.
  /// </summary>
  public int MaxEngineBatchSize => pools[0].MaxEngineBatchSize;

  /// <summary>
  /// Execution times (in milliseconds) by GPU (outer index) and batch size index (inner index).
  /// Populated by Warmup() method. Returns null if Warmup() has not been called.
  /// </summary>
  public float[][] ExecutionTimesPerGPU => executionTimesPerGPU;

  /// <summary>
  /// Constructor.
  /// </summary>
  /// <summary>
  /// Serializes pool construction process wide (see ConstructionScope).
  /// </summary>
  static readonly object constructionLock = new();


  /// <summary>
  /// Scope holding the construction lock for the lifetime of a pool constructor.
  ///
  /// Building a pool deserializes engines, creates contexts and streams, and (in Warmup)
  /// captures CUDA graphs. CUDA invalidates a capture in progress if another thread touches the
  /// device meanwhile (error 901, stream capture isolation), which surfaces as "Failed to capture
  /// CUDA graph" and can take the process down. Construction happens once per evaluator, so
  /// serializing it costs nothing at steady state.
  /// </summary>
  private readonly struct ConstructionScope : IDisposable
  {
    public ConstructionScope(object lockObject)
    {
      LockObject = lockObject;
      Monitor.Enter(LockObject);
    }

    readonly object LockObject;

    public void Dispose() => Monitor.Exit(LockObject);
  }


  public MultiGPUEnginePool(TensorRT trt, string onnxPath, int[][] sizesPerGPU, EnginePoolMode mode,
                             TensorRTBuildOptions options, int inputElementsPerPos, int outputElementsPerPos,
                             int[] deviceIds, int minBatchSizePerGPU, string cacheDir,
                             MultiGPUEnginePool referencePool = null)
  {
    using ConstructionScope constructionScope = new(constructionLock);

    this.trt = trt;
    this.onnxPath = onnxPath;
    this.buildOptions = options;
    this.cacheDir = cacheDir;
    deviceIDs = deviceIds;
    this.minBatchSizePerGPU = minBatchSizePerGPU;
    this.mode = mode;
    this.sizesPerGPU = sizesPerGPU;
    isSharedPool = referencePool != null;

    if (isSharedPool)
    {
      // Mirror the reference pool's FINAL per-GPU sizes (which reflect any batch-size optimization
      // it performed) so this pool's scheduler/cost tables line up with the cloned engines.
      this.sizesPerGPU = new int[referencePool.sizesPerGPU.Length][];
      for (int i = 0; i < referencePool.sizesPerGPU.Length; i++)
      {
        this.sizesPerGPU[i] = (int[])referencePool.sizesPerGPU[i].Clone();
      }
    }

    // Normalize each GPU's batch sizes exactly once, here at the boundary: sorted ascending with
    // duplicates removed (SM alignment can snap two configured sizes onto the same multiple, see
    // NNEvaluatorTensorRT.AdjustToSM). EnginePool builds one engine per distinct size, and Warmup
    // below measures execution times walking these arrays in this order, so this normalization is
    // what keeps engines, batch sizes and timings in agreement (EnginePool.SetExecutionTimes
    // verifies the correspondence). Copies are made, so caller arrays are never mutated.
    int[][] normalizedSizesPerGPU = new int[this.sizesPerGPU.Length][];
    for (int i = 0; i < this.sizesPerGPU.Length; i++)
    {
      normalizedSizesPerGPU[i] = EnginePool.SortedDistinctSizes(this.sizesPerGPU[i], descending: false);
    }
    this.sizesPerGPU = normalizedSizesPerGPU;
    sizesPerGPU = normalizedSizesPerGPU;  // parameter is also referenced directly by the load paths below

    // Load engines in parallel across GPUs when enabled, multi-GPU, and all device IDs are unique
    // (duplicate device IDs can occur for testing purposes and require sequential loading)
    bool hasDuplicateDevices = deviceIds.Length != deviceIds.Distinct().Count();
    bool useParallel = NNEvaluatorTensorRT.PARALLEL_ENGINE_LOAD_ENABLED
                       && deviceIds.Length > 1
                       && !hasDuplicateDevices;

    // Shared-blob parallel load: for homogeneous multi-GPU (Exact mode, ONNX source) read each
    // architecture group's serialized engine once and deserialize the rest of the group's devices
    // in parallel from that in-memory blob (see LoadHomogeneousGroupsSharingBlob).
    string srcExt = System.IO.Path.GetExtension(onnxPath).ToLowerInvariant();
    bool isOnnxSource = srcExt != ".engine" && srcExt != ".plan";
    bool useSharedBlobParallel = NNEvaluatorTensorRT.SHARED_BLOB_PARALLEL_LOAD_ENABLED
                                 && !isSharedPool
                                 && mode == EnginePoolMode.Exact
                                 && isOnnxSource
                                 && deviceIds.Length > 1
                                 && !hasDuplicateDevices;

    if (isSharedPool)
    {
      // Engine-sharing path: clone each GPU's pool from the corresponding reference pool. No
      // deserialization or weight allocation — only new contexts/streams/buffers are created.
      for (int i = 0; i < deviceIds.Length; i++)
      {
        EnginePool pool = new EnginePool(trt, onnxPath, (int[])this.sizesPerGPU[i].Clone(), mode, options,
                                          inputElementsPerPos, outputElementsPerPos, deviceIds[i], cacheDir,
                                          referencePool: referencePool.pools[i]);
        pools.Add(pool);
      }
    }
    else if (useSharedBlobParallel)
    {
      LoadHomogeneousGroupsSharingBlob(trt, onnxPath, options, inputElementsPerPos, outputElementsPerPos,
                                       deviceIds, cacheDir);
    }
    else if (useParallel)
    {
      // Pre-allocate array for thread-safe parallel assignment
      EnginePool[] poolsArray = new EnginePool[deviceIds.Length];

      Parallel.For(0, deviceIds.Length, i =>
      {
        poolsArray[i] = new EnginePool(trt, onnxPath, (int[])sizesPerGPU[i].Clone(), mode, options,
                                        inputElementsPerPos, outputElementsPerPos, deviceIds[i], cacheDir);
      });

      // Add to list in order
      for (int i = 0; i < deviceIds.Length; i++)
      {
        pools.Add(poolsArray[i]);
      }
    }
    else
    {
      // Sequential loading for single GPU or when parallel loading is disabled
      for (int i = 0; i < deviceIds.Length; i++)
      {
        EnginePool pool = new EnginePool(trt, onnxPath, (int[])sizesPerGPU[i].Clone(), mode, options,
                                          inputElementsPerPos, outputElementsPerPos, deviceIds[i], cacheDir);
        pools.Add(pool);
      }
    }

    InputElementsPerPosition = pools[0].InputElementsPerPosition;
    OutputElementsPerPosition = pools[0].OutputElementsPerPosition;
    MaxTotalOutputSize = pools[0].MaxTotalOutputSize;

    useByteInputs = pools[0].UseByteInputs;

    int maxBatch = GetMaxBatchSize();
    pinnedInputBytes = maxBatch * InputElementsPerPosition * sizeof(ushort);
    pinnedOutputBytes = maxBatch * OutputElementsPerPosition * sizeof(ushort);

    // Initialize cached arrays for each GPU
    int numPools = pools.Count;
    cachedHalfInputs = new Half[numPools][];
    cachedHalfOutputs = new Half[numPools][];
    cachedByteInputs = new byte[numPools][];
    cachedInputCapacities = new int[numPools];
    cachedOutputCapacities = new int[numPools];

    // Pre-allocate arrays for parallel dispatch (avoids per-batch heap allocations)
    cachedStarts = new int[numPools];
    cachedCounts = new int[numPools];

    // Create dedicated worker threads for non-primary GPUs
    int numWorkers = Math.Max(0, numPools - 1);
    workerThreads = new Thread[numWorkers];
    workerStartSignals = new ManualResetEventSlim[numWorkers];
    workerDoneSignals = new ManualResetEventSlim[numWorkers];
    for (int w = 0; w < numWorkers; w++)
    {
      workerStartSignals[w] = new ManualResetEventSlim(false);
      workerDoneSignals[w] = new ManualResetEventSlim(false);
      int workerIndex = w;
      workerThreads[w] = new Thread(() => WorkerLoop(workerIndex))
      {
        IsBackground = true,
        Name = $"GPU-{w + 1}-Worker"
      };
      workerThreads[w].Start();
    }

    // Get device names for each GPU (used for grouping identical GPUs)
    deviceNames = new string[numPools];
    for (int i = 0; i < numPools; i++)
    {
      deviceNames[i] = TensorRTNative.GetDeviceName(deviceIds[i]);
    }

    // Sync policy (spin vs block) is chosen per-sync from the per-GPU batch size in the
    // native layer's "auto" mode (default), so no pool-level promotion is needed here.
    Warmup();
  }


  /// <summary>
  /// Loads engines for homogeneous-GPU groups by reading each group's serialized engine blob once
  /// and deserializing the group's remaining devices in parallel from that in-memory blob. Each
  /// device still receives its own deserialized ICudaEngine (TensorRT weights are device-local and
  /// cannot be shared across physical GPUs); this only removes the redundant per-device disk read
  /// and the global-lock serialization of deserialization. Group leaders are built first
  /// (sequentially) so a cold cache builds and saves the .plan exactly once before any follower
  /// reads it. A device whose blob could not be read falls back to the normal per-device load.
  /// </summary>
  private void LoadHomogeneousGroupsSharingBlob(TensorRT trt, string onnxPath, TensorRTBuildOptions options,
                                                int inputElementsPerPos, int outputElementsPerPos,
                                                int[] deviceIds, string cacheDir)
  {
    EnginePool[] poolsArray = new EnginePool[deviceIds.Length];

    // Group device indices by architecture AND batch-size profile. The on-disk cache file is keyed
    // by (architecture, batch sizes, build options); devices sharing a key share the same .plan, so
    // the leader's blob is valid for its followers and the profile order lines up exactly.
    Dictionary<string, List<int>> groups = new Dictionary<string, List<int>>();
    for (int i = 0; i < deviceIds.Length; i++)
    {
      string archName = TensorRTNative.GetDeviceName(deviceIds[i]) ?? ("dev" + deviceIds[i]);
      string key = archName + "|" + string.Join(",", sizesPerGPU[i]);
      if (!groups.TryGetValue(key, out List<int> members))
      {
        members = new List<int>();
        groups[key] = members;
      }
      members.Add(i);
    }

    // Build each group's leader first (sequentially) — reading or building+saving its .plan exactly
    // once — then capture the leader's serialized blob for sharing with the group's followers.
    List<(int index, IntPtr blob, long size)> followers = new List<(int index, IntPtr blob, long size)>();
    List<IntPtr> blobsToFree = new List<IntPtr>();
    foreach (List<int> members in groups.Values)
    {
      int leaderIdx = members[0];
      poolsArray[leaderIdx] = new EnginePool(trt, onnxPath, (int[])sizesPerGPU[leaderIdx].Clone(), mode, options,
                                             inputElementsPerPos, outputElementsPerPos, deviceIds[leaderIdx], cacheDir);
      if (members.Count == 1)
      {
        continue;  // Singleton (heterogeneous) group — nothing to share.
      }

      // The cache filename's batch order matches EnginePool's internal descending ordering, so
      // apply the same normalization to a copy before resolving the blob's cache filename.
      int[] leaderSizes = EnginePool.SortedDistinctSizes(sizesPerGPU[leaderIdx], descending: true);

      bool haveBlob = trt.TryReadMultiProfileBlobFromCache(onnxPath, leaderSizes, options, cacheDir,
                                                           deviceIds[leaderIdx], out IntPtr blob, out long size);
      if (haveBlob)
      {
        blobsToFree.Add(blob);
      }
      else
      {
        // Blob unexpectedly unavailable (e.g. no cache dir); followers load independently (blob == 0).
        Console.WriteLine("  NOTE: shared-blob multi-GPU load could not read leader engine blob; "
                          + "followers will load independently.");
      }

      for (int m = 1; m < members.Count; m++)
      {
        followers.Add((members[m], blob, size));
      }
    }

    // Deserialize all followers (across all groups) in parallel from their group's shared blob.
    // A zero blob makes the EnginePool fall back to the normal cached path for that device.
    Parallel.ForEach(followers, f =>
    {
      poolsArray[f.index] = new EnginePool(trt, onnxPath, (int[])sizesPerGPU[f.index].Clone(), mode, options,
                                           inputElementsPerPos, outputElementsPerPos, deviceIds[f.index], cacheDir,
                                           referencePool: null, sharedBlob: f.blob, sharedBlobSize: f.size);
    });

    foreach (IntPtr blob in blobsToFree)
    {
      trt.FreeMultiProfileBlob(blob);
    }

    for (int i = 0; i < deviceIds.Length; i++)
    {
      pools.Add(poolsArray[i]);
    }
  }


  /// <summary>
  /// Persistent worker loop for non-primary GPU threads.
  /// Waits for work signal, processes based on workerWorkType, then signals completion.
  /// </summary>
  private void WorkerLoop(int workerIndex)
  {
    int poolIndex = workerIndex + 1;
    while (true)
    {
      workerStartSignals[workerIndex].Wait();
      workerStartSignals[workerIndex].Reset();
      if (workerShutdown)
      {
        return;
      }

      int start = cachedStarts[poolIndex];
      int count = cachedCounts[poolIndex];
      int inputByteOff = start * InputElementsPerPosition;
      int outputElemOff = start * OutputElementsPerPosition;

      switch (workerWorkType)
      {
        case WORK_PROCESS:
          pools[poolIndex].Process(workerHalfInput, workerHalfOutput, count,
            inputElementOffset: inputByteOff, outputElementOffset: outputElemOff);
          break;
        case WORK_PROCESS_BYTES:
          pools[poolIndex].ProcessBytes(workerByteInput, workerHalfOutput, count,
            inputByteOffset: inputByteOff, outputElementOffset: outputElemOff);
          break;
        case WORK_WITH_HANDLER:
          pools[poolIndex].ProcessWithHandler(workerHalfInput, count, workerHandler,
            globalPositionOffset: start, inputElementOffset: inputByteOff);
          break;
        case WORK_BYTES_WITH_HANDLER:
          pools[poolIndex].ProcessBytesWithHandler(workerByteInput, count, workerHandler,
            globalPositionOffset: start, inputByteOffset: inputByteOff);
          break;
      }

      workerDoneSignals[workerIndex].Set();
    }
  }


  /// <summary>
  /// Dispatches work to worker threads and runs GPU 0 on the current thread.
  /// Zero-allocation: uses pre-set shared state and ManualResetEventSlim signals.
  /// </summary>
  private void DispatchAndWait(int numGPUs, int workType)
  {
    int numWorkers = numGPUs - 1;

    // Signal workers (they read shared state after ManualResetEventSlim memory barrier)
    for (int i = 0; i < numWorkers; i++)
    {
      workerDoneSignals[i].Reset();
      workerStartSignals[i].Set();
    }

    int start0 = cachedStarts[0];
    int count0 = cachedCounts[0];
    int inputByteOff0 = start0 * InputElementsPerPosition;
    int outputElemOff0 = start0 * OutputElementsPerPosition;

    // GPU 0 on current thread
    switch (workType)
    {
      case WORK_PROCESS:
        pools[0].Process(workerHalfInput, workerHalfOutput, count0,
          inputElementOffset: inputByteOff0, outputElementOffset: outputElemOff0);
        break;
      case WORK_PROCESS_BYTES:
        pools[0].ProcessBytes(workerByteInput, workerHalfOutput, count0,
          inputByteOffset: inputByteOff0, outputElementOffset: outputElemOff0);
        break;
      case WORK_WITH_HANDLER:
        pools[0].ProcessWithHandler(workerHalfInput, count0, workerHandler,
          globalPositionOffset: start0, inputElementOffset: inputByteOff0);
        break;
      case WORK_BYTES_WITH_HANDLER:
        pools[0].ProcessBytesWithHandler(workerByteInput, count0, workerHandler,
          globalPositionOffset: start0, inputByteOffset: inputByteOff0);
        break;
    }

    // Wait for all workers to complete
    for (int i = 0; i < numWorkers; i++)
    {
      workerDoneSignals[i].Wait();
    }
  }


  private int GetMaxBatchSize()
  {
    int max = 0;
    foreach (int[] gpuSizes in sizesPerGPU)
    {
      int gpuMax = mode == EnginePoolMode.Range ? gpuSizes[^1] : gpuSizes.Max();
      max = Math.Max(max, gpuMax);
    }
    return max;
  }


  /// <summary>
  /// Ensures cached Half input/output arrays for the given GPU index have sufficient capacity.
  /// </summary>
  private void EnsureHalfArrayCapacity(int gpuIndex, int requiredInputElements, int requiredOutputElements)
  {
    if (cachedInputCapacities[gpuIndex] < requiredInputElements)
    {
      cachedHalfInputs[gpuIndex] = new Half[requiredInputElements];
      cachedInputCapacities[gpuIndex] = requiredInputElements;
    }

    if (cachedOutputCapacities[gpuIndex] < requiredOutputElements)
    {
      cachedHalfOutputs[gpuIndex] = new Half[requiredOutputElements];
      cachedOutputCapacities[gpuIndex] = requiredOutputElements;
    }
  }


  /// <summary>
  /// Ensures cached byte input array for the given GPU index has sufficient capacity.
  /// </summary>
  private void EnsureByteInputCapacity(int gpuIndex, int requiredInputElements)
  {
    if (cachedInputCapacities[gpuIndex] < requiredInputElements)
    {
      cachedByteInputs[gpuIndex] = new byte[requiredInputElements];
      cachedInputCapacities[gpuIndex] = requiredInputElements;
    }
  }


  /// <summary>
  /// Synchronizes all unique devices in the pool.
  /// </summary>
  private void SynchronizeUniqueDevices()
  {
    cachedUniqueDevices.Clear();
    foreach (int deviceId in deviceIDs)
    {
      if (cachedUniqueDevices.Add(deviceId))
      {
        TensorRTNative.SynchronizeDevice(deviceId);
      }
    }
  }


  /// <summary>
  /// Synchronizes only the devices that were marked as unique.
  /// </summary>
  private void SynchronizeTrackedDevices()
  {
    foreach (int deviceId in cachedUniqueDevices)
    {
      TensorRTNative.SynchronizeDevice(deviceId);
    }
  }


  /// <summary>
  /// Warms up all GPUs and benchmarks execution times for each batch size.
  /// Runs each batch size 3 times and takes the minimum (best) time as the estimate.
  /// Must be called before using ExecutionTimesPerGPU property.
  /// </summary>
  public void Warmup()
  {
    const int WARMUP_ITERATIONS = 5;

    int numGPUs = pools.Count;

    executionTimesPerGPU = new float[numGPUs][];

    void WarmupGPU(int gpuIndex)
    {
      int[] gpuSizes = sizesPerGPU[gpuIndex];
      int numBatchSizes = gpuSizes.Length;
      executionTimesPerGPU[gpuIndex] = new float[numBatchSizes];
      EnginePool pool = pools[gpuIndex];

      for (int sizeIndex = 0; sizeIndex < numBatchSizes; sizeIndex++)
      {
        int batchSize = gpuSizes[sizeIndex];

        // Allocate dummy input/output arrays for this batch size
        int inputElements = batchSize * InputElementsPerPosition;
        int outputElements = batchSize * OutputElementsPerPosition;

        float bestTimeMs = float.MaxValue;

        if (useByteInputs)
        {
          byte[] dummyInput = new byte[inputElements];
          Half[] dummyOutput = new Half[outputElements];

          for (int iter = 0; iter < WARMUP_ITERATIONS; iter++)
          {
            // Synchronize before timing
            TensorRTNative.SynchronizeDevice(deviceIDs[gpuIndex]);

            Stopwatch sw = Stopwatch.StartNew();
            pool.ProcessBytes(dummyInput, dummyOutput, batchSize);
            TensorRTNative.SynchronizeDevice(deviceIDs[gpuIndex]);
            sw.Stop();

            float elapsedMs = (float)sw.Elapsed.TotalMilliseconds;
            bestTimeMs = Math.Min(bestTimeMs, elapsedMs);
          }
        }
        else
        {
          Half[] dummyInput = new Half[inputElements];
          Half[] dummyOutput = new Half[outputElements];

          for (int iter = 0; iter < WARMUP_ITERATIONS; iter++)
          {
            // Synchronize before timing
            TensorRTNative.SynchronizeDevice(deviceIDs[gpuIndex]);

            Stopwatch sw = Stopwatch.StartNew();
            pool.Process(dummyInput, dummyOutput, batchSize);
            TensorRTNative.SynchronizeDevice(deviceIDs[gpuIndex]);
            sw.Stop();

            float elapsedMs = (float)sw.Elapsed.TotalMilliseconds;
            bestTimeMs = Math.Min(bestTimeMs, elapsedMs);
          }
        }

        executionTimesPerGPU[gpuIndex][sizeIndex] = bestTimeMs;
      }

      // Output raw timing estimates for this GPU
      string sizesStr = string.Join(", ", sizesPerGPU[gpuIndex]);
      string timingsStr = string.Join(", ", executionTimesPerGPU[gpuIndex].Select(t => t.ToString("F1")));
      Console.WriteLine($"DEVICE {deviceIDs[gpuIndex]} sizes: [{sizesStr}] timings: [{timingsStr}] ms ({deviceNames[gpuIndex]})");
    }

    // Warm up (and trigger CUDA-graph capture for) the GPUs. When enabled, do this concurrently
    // across GPUs instead of one device at a time — each GPU uses its own EnginePool
    // (contexts/streams/buffers/device), so this is the same concurrency the production multi-GPU
    // dispatch already relies on. Parallel.For has an implicit barrier, so all per-GPU timings are
    // populated before the averaging/speed-fraction computation below runs.
    if (NNEvaluatorTensorRT.PARALLEL_WARMUP_ENABLED && numGPUs > 1)
    {
      Parallel.For(0, numGPUs, WarmupGPU);
    }
    else
    {
      for (int gpuIndex = 0; gpuIndex < numGPUs; gpuIndex++)
      {
        WarmupGPU(gpuIndex);
      }
    }

    // Average execution timings for identical GPU types to reduce measurement noise.
    // GPUs with the same device name have the same SM count and engine sizes.
    float[][] rawTimings = new float[numGPUs][];
    for (int g = 0; g < numGPUs; g++)
    {
      rawTimings[g] = (float[])executionTimesPerGPU[g].Clone();
    }
    for (int g = 0; g < numGPUs; g++)
    {
      string name = deviceNames[g];
      if (name == null)
      {
        continue;
      }
      int numSizes = rawTimings[g].Length;
      int count = 0;
      for (int other = 0; other < numGPUs; other++)
      {
        if (string.Equals(name, deviceNames[other], StringComparison.Ordinal)
            && rawTimings[other].Length == numSizes)
        {
          count++;
        }
      }
      if (count <= 1)
      {
        continue;
      }
      for (int s = 0; s < numSizes; s++)
      {
        float sum = 0;
        for (int other = 0; other < numGPUs; other++)
        {
          if (string.Equals(name, deviceNames[other], StringComparison.Ordinal))
          {
            sum += rawTimings[other][s];
          }
        }
        executionTimesPerGPU[g][s] = sum / count;
      }
    }

    // Log averaged timings and pass to each EnginePool
    for (int g = 0; g < numGPUs; g++)
    {
      if (executionTimesPerGPU[g][0] != rawTimings[g][0] || executionTimesPerGPU[g][^1] != rawTimings[g][^1])
      {
        string avgStr = string.Join(", ", executionTimesPerGPU[g].Select(t => t.ToString("F1")));
        Console.WriteLine($"DEVICE {deviceIDs[g]} averaged timings: [{avgStr}] ms");
      }
      // Pass the sizes the timings were measured at along with the timings; the pool maps them
      // onto its engines by batch size (it holds them in descending order) and throws on mismatch.
      pools[g].SetExecutionTimes(sizesPerGPU[g], executionTimesPerGPU[g]);
      pools[g].SelectSubBatchCompute();
    }

    // Run batch size optimization if enabled. Skipped for shared pools: their engine sizes are
    // fixed by the reference's already-built engines, and rebuilding would deserialize fresh
    // engines and defeat the sharing.
    // The optimizer interpolates GPU 0's sizes against every GPU's timings, so it requires all
    // GPUs to have the same number of batch sizes (which can differ across heterogeneous devices
    // if SM alignment collapsed a different number of duplicates on each).
    bool uniformSizeCounts = true;
    for (int g = 1; g < numGPUs; g++)
    {
      if (sizesPerGPU[g].Length != sizesPerGPU[0].Length)
      {
        uniformSizeCounts = false;
        break;
      }
    }

    if (APPLY_BATCH_SIZE_OPTIMIZATION && mode == EnginePoolMode.Exact && !isSharedPool && !uniformSizeCounts)
    {
      Console.WriteLine("Batch size optimization skipped: GPUs have differing numbers of engine batch sizes.");
    }
    else if (APPLY_BATCH_SIZE_OPTIMIZATION && mode == EnginePoolMode.Exact && !isSharedPool)
    {
      int maxBatchSize = sizesPerGPU[0][^1] * numGPUs;
      BatchSizeOptimizer.OptimizationResult result = BatchSizeOptimizer.Optimize(sizesPerGPU[0], executionTimesPerGPU, numGPUs, 1024);

      // Check if sizes actually changed
      bool changed = false;
      for (int i = 0; i < sizesPerGPU[0].Length; i++)
      {
        if (sizesPerGPU[0][i] != result.OptimizedSizes[i])
        {
          changed = true;
          break;
        }
      }

      if (changed)
      {
        Console.WriteLine($"Batch size optimization: [{string.Join(", ", result.OriginalSizes)}] -> [{string.Join(", ", result.OptimizedSizes)}]");
        float origThroughput = -result.OriginalScore / 1000f;
        float optThroughput = -result.OptimizedScore / 1000f;
        float pctImprove = origThroughput > 0 ? (optThroughput - origThroughput) / origThroughput * 100f : 0f;
        Console.WriteLine($"  Estimated throughput: {origThroughput:F0}k -> {optThroughput:F0}k nps ({pctImprove:+0.0;-0.0}%)");

        // Rebuild pools with optimized sizes
        RebuildPoolsWithSizes(result.OptimizedSizes);
        return; // Warmup will be called again by RebuildPoolsWithSizes
      }
      else
      {
        Console.WriteLine("Batch size optimization: sizes are near-optimal.");
      }
    }

    // Pre-compute speed fractions for all possible GPU counts (1 to numGPUs)
    // This avoids recomputation on every ComputeOptimalDistribution call
    cachedSpeedFractions = new float[numGPUs + 1][];
    for (int n = 1; n <= numGPUs; n++)
    {
      cachedSpeedFractions[n] = BatchScheduler.ComputeSpeedNormalizedFractions(executionTimesPerGPU, deviceNames, n);
    }

    // Precompute cost-per-position tables for engine-aware multi-GPU distribution.
    // gpuCostTable[g][n] = min execution time for GPU g to process n positions,
    // using DP: cost[n] = min over engines e of (cost[max(0,n-sizes[e])] + times[e] + overhead).
    if (mode == EnginePoolMode.Exact)
    {
      int maxSize = 0;
      foreach (int[] gpuSizes in sizesPerGPU)
      {
        maxSize = Math.Max(maxSize, gpuSizes[^1]);
      }
      int maxN = maxSize * numGPUs;
      maxCostTableSize = maxN;
      gpuCostTable = new float[numGPUs][];
      for (int g = 0; g < numGPUs; g++)
      {
        int[] gSizes = sizesPerGPU[g];
        int numGpuBatchSizes = gSizes.Length;
        gpuCostTable[g] = new float[maxN + 1];
        gpuCostTable[g][0] = 0;
        for (int n = 1; n <= maxN; n++)
        {
          float best = float.MaxValue;
          for (int e = 0; e < numGpuBatchSizes; e++)
          {
            int remainder = Math.Max(0, n - gSizes[e]);
            float credit = remainder > 0 ? BatchScheduler.PER_BATCH_OVERHEAD_MS : 0;
            float cost = gpuCostTable[g][remainder]
                       + executionTimesPerGPU[g][e]
                       + credit;
            if (cost < best)
            {
              best = cost;
            }
          }
          gpuCostTable[g][n] = best;
        }
      }

      dpBufA = new float[maxN + 1];
      dpBufB = new float[maxN + 1];
      dpChoices = new int[numGPUs * (maxN + 1)];
      distCache = new int[(maxN + 1) * numGPUs];
      distCacheValid = new bool[maxN + 1];
    }
  }


  /// <summary>
  /// Rebuilds all engine pools with new batch sizes.
  /// Disposes existing pools and creates new ones with optimized sizes.
  /// </summary>
  private void RebuildPoolsWithSizes(int[] newSizes)
  {
    // Dispose existing pools
    foreach (EnginePool pool in pools)
    {
      pool.Dispose();
    }
    pools.Clear();

    // Update sizesPerGPU with new sizes for all GPUs
    for (int i = 0; i < deviceIDs.Length; i++)
    {
      sizesPerGPU[i] = NNEvaluatorTensorRT.AdjustToSM(deviceIDs[i], newSizes);
    }

    Console.WriteLine($"Rebuilding engines with optimized sizes...");

    // Rebuild pools with new sizes (same logic as constructor)
    bool hasDuplicateDevices = deviceIDs.Length != deviceIDs.Distinct().Count();
    bool useParallel = NNEvaluatorTensorRT.PARALLEL_ENGINE_LOAD_ENABLED
                       && deviceIDs.Length > 1
                       && !hasDuplicateDevices;

    if (useParallel)
    {
      EnginePool[] poolsArray = new EnginePool[deviceIDs.Length];
      Parallel.For(0, deviceIDs.Length, i =>
      {
        poolsArray[i] = new EnginePool(trt, onnxPath, (int[])sizesPerGPU[i].Clone(), mode, buildOptions,
                                        InputElementsPerPosition, OutputElementsPerPosition, deviceIDs[i], cacheDir);
      });
      for (int i = 0; i < deviceIDs.Length; i++)
      {
        pools.Add(poolsArray[i]);
      }
    }
    else
    {
      for (int i = 0; i < deviceIDs.Length; i++)
      {
        EnginePool pool = new EnginePool(trt, onnxPath, (int[])sizesPerGPU[i].Clone(), mode, buildOptions,
                                          InputElementsPerPosition, OutputElementsPerPosition, deviceIDs[i], cacheDir);
        pools.Add(pool);
      }
    }

    // Clear caches that depend on old sizes
    cachedSpeedFractions = null;
    gpuCostTable = null;
    distCache = null;
    distCacheValid = null;

    // Re-run warmup with new engines (this will measure timings and rebuild cost tables)
    // Temporarily disable optimization to prevent infinite recursion
    bool savedFlag = APPLY_BATCH_SIZE_OPTIMIZATION;
    APPLY_BATCH_SIZE_OPTIMIZATION = false;
    Warmup();
    APPLY_BATCH_SIZE_OPTIMIZATION = savedFlag;
  }


  /// <summary>
  /// Rotating counter used to spread single-GPU batches across equally fast GPUs.
  /// </summary>
  private int singleGPURotation;

  /// <summary>
  /// Chooses which pool executes a batch that ShouldUseSingleGPU has routed to one GPU.
  ///
  /// Prefers the GPU with the lowest estimated execution time for this batch size, which on a
  /// heterogeneous system is not necessarily pool 0 (the previous unconditional choice), and
  /// rotates among GPUs that are equally fast so consecutive small batches do not all land on
  /// the same device.
  ///
  /// N.B. Rotation only raises utilization when batches can actually overlap, i.e. when several
  ///      evaluators drive these engines concurrently (see the engine sharing path,
  ///      CloneSharingEngine). One caller submitting batches through this API synchronously
  ///      still keeps just one GPU busy at a time whichever GPU is picked; making sub-threshold
  ///      batches genuinely parallel requires accepting concurrent requests (per-GPU queue plus
  ///      per-GPU dispatch state), which this class is not structured for today: the multi-GPU
  ///      path uses shared worker fields (workerByteInput/cachedStarts/...) that assume exactly
  ///      one batch in flight.
  /// </summary>
  /// <param name="totalPositions">Positions in the batch to be executed.</param>
  /// <param name="rotate">If true, advances the rotation (pass false for pure queries).</param>
  private int SelectSingleGPUIndex(int totalPositions, bool rotate)
  {
    int numPools = pools.Count;

    // Without cost tables (Range mode, or before warmup) there is no basis for choosing; the
    // cost table is also the only thing that makes the choice sane on heterogeneous GPUs.
    if (numPools == 1
     || gpuCostTable == null
     || totalPositions <= 0
     || totalPositions > maxCostTableSize)
    {
      return 0;
    }

    float bestCost = float.MaxValue;
    for (int g = 0; g < numPools; g++)
    {
      float cost = gpuCostTable[g][totalPositions];
      if (cost < bestCost)
      {
        bestCost = cost;
      }
    }

    // GPUs within a small tolerance of the best are treated as interchangeable.
    const float EQUIVALENT_COST_TOLERANCE = 1.10f;
    float threshold = bestCost * EQUIVALENT_COST_TOLERANCE;

    int numCandidates = 0;
    for (int g = 0; g < numPools; g++)
    {
      if (gpuCostTable[g][totalPositions] <= threshold)
      {
        numCandidates++;
      }
    }

    if (numCandidates <= 1)
    {
      // A single fastest GPU: always use it (rotating onto a slower one would cost latency).
      for (int g = 0; g < numPools; g++)
      {
        if (gpuCostTable[g][totalPositions] <= threshold)
        {
          return g;
        }
      }
      return 0;
    }

    int rotation = rotate ? Interlocked.Increment(ref singleGPURotation) - 1
                          : Volatile.Read(ref singleGPURotation);
    int pick = (int)((uint)rotation % (uint)numCandidates);  // unsigned so counter wraparound stays in range

    for (int g = 0; g < numPools; g++)
    {
      if (gpuCostTable[g][totalPositions] <= threshold && pick-- == 0)
      {
        return g;
      }
    }

    return 0;
  }


  private bool ShouldUseSingleGPU(int totalPositions)
  {
    if (pools.Count == 1)
    {
      return true;
    }

    if (totalPositions < minBatchSizePerGPU * 2)
    {
      return true;
    }

    // When cost tables are available, compare single-GPU cost against
    // the best multi-GPU estimate (with per-GPU coordination overhead).
    if (gpuCostTable != null && EnginePool.OPTIMIZED_SCHEDULING && totalPositions <= maxCostTableSize)
    {
      float singleGPUCost = gpuCostTable[0][totalPositions];
      int maxGPUs = Math.Min(pools.Count, totalPositions / Math.Max(1, minBatchSizePerGPU));
      for (int k = 2; k <= maxGPUs; k++)
      {
        int perGPU = (totalPositions + k - 1) / k;
        float worstGPUCost = 0;
        for (int g = 0; g < k; g++)
        {
          float cost = gpuCostTable[g][perGPU];
          if (cost > worstGPUCost)
          {
            worstGPUCost = cost;
          }
        }
        if (worstGPUCost + k * BatchScheduler.PER_GPU_FIXED_COST_MS < singleGPUCost)
        {
          return false; // Multi-GPU with k GPUs beats single GPU
        }
      }
      return true; // No multi-GPU config beats single GPU with overhead
    }

    if (mode == EnginePoolMode.Exact)
    {
      foreach (int size in sizesPerGPU[0])
      {
        if (totalPositions <= size && (size - totalPositions) < minBatchSizePerGPU)
        {
          return true;
        }
      }
    }

    if (mode == EnginePoolMode.Range)
    {
      int prevMax = 0;
      foreach (int maxSize in sizesPerGPU[0])
      {
        int minSize = prevMax + 1;
        if (totalPositions >= minSize && totalPositions <= maxSize)
        {
          return true;
        }
        prevMax = maxSize;
      }
    }

    return false;
  }


  /// <summary>
  /// Returns the total number of position slots (including padding up to fixed engine
  /// batch sizes) that would actually be executed to process the specified number of positions.
  /// Padding slots could instead be filled with additional real positions at no
  /// additional inference cost.
  /// For multi-GPU execution this is the sum of the padded capacities of each GPU's
  /// share under the same distribution the Process methods would use (for example a
  /// request of 100 positions split 50/50 across two GPUs each padding to 60 yields 120).
  /// Thread-safe.
  /// </summary>
  public int PaddedBatchCapacity(int totalPositions)
  {
    if (totalPositions <= 0)
    {
      return totalPositions;
    }

    if (ShouldUseSingleGPU(totalPositions))
    {
      // Query only: do not advance the rotation (this is called to size batches, not to run them).
      return pools[SelectSingleGPUIndex(totalPositions, rotate: false)].PaddedBatchCapacity(totalPositions);
    }

    // Mirror the distribution logic of the Process methods.
    int numGPUs = Math.Max(1, Math.Min(pools.Count, totalPositions / minBatchSizePerGPU));
    Span<int> distribution = stackalloc int[pools.Count];
    if (!TryComputeOptimalDistribution(totalPositions, numGPUs, distribution))
    {
      // Mirror the even-split fallback used by the Process methods.
      int baseSize = totalPositions / numGPUs;
      int remainder = totalPositions % numGPUs;
      for (int g = 0; g < numGPUs; g++)
      {
        distribution[g] = baseSize + (g < remainder ? 1 : 0);
      }
    }

    int capacity = 0;
    for (int g = 0; g < numGPUs; g++)
    {
      if (distribution[g] > 0)
      {
        capacity += pools[g].PaddedBatchCapacity(distribution[g]);
      }
    }

    return Math.Max(capacity, totalPositions);
  }


  /// <summary>
  /// Process batch with Half inputs.
  /// </summary>
  public void Process(Half[] input, Half[] output, int totalPositions)
  {
    for (int i = 0; i < pools.Count; i++) pools[i].MarkNewBatch();

    if (ShouldUseSingleGPU(totalPositions))
    {
      pools[SelectSingleGPUIndex(totalPositions, rotate: true)].Process(input, output, totalPositions);
      return;
    }

    int numGPUs = Math.Min(pools.Count, totalPositions / minBatchSizePerGPU);
    numGPUs = Math.Max(1, numGPUs);

    if (numGPUs > MAX_GPUS_STACKALLOC)
    {
      throw new InvalidOperationException($"Number of GPUs ({numGPUs}) exceeds maximum supported ({MAX_GPUS_STACKALLOC}).");
    }

    Span<int> counts = stackalloc int[numGPUs];
    int offset = 0;

    // Try to get optimal distribution, fall back to equal split
    if (TryComputeOptimalDistribution(totalPositions, numGPUs, counts))
    {
      for (int i = 0; i < numGPUs; i++)
      {
        cachedStarts[i] = offset;
        cachedCounts[i] = counts[i];
        offset += counts[i];
      }
    }
    else
    {
      int baseSize = totalPositions / numGPUs;
      int remainder = totalPositions % numGPUs;
      for (int i = 0; i < numGPUs; i++)
      {
        cachedStarts[i] = offset;
        int c = baseSize + (i < remainder ? 1 : 0);
        cachedCounts[i] = c;
        counts[i] = c;
        offset += c;
      }
    }

    // Trim unused trailing GPUs (distribution may use fewer than numGPUs)
    while (numGPUs > 1 && counts[numGPUs - 1] == 0)
    {
      numGPUs--;
    }

    workerHalfInput = input;
    workerHalfOutput = output;
    workerWorkType = WORK_PROCESS;
    DispatchAndWait(numGPUs, WORK_PROCESS);
  }


  /// <summary>
  /// Process batch with byte inputs.
  /// </summary>
  public void ProcessBytes(byte[] input, Half[] output, int totalPositions)
  {
    for (int i = 0; i < pools.Count; i++) pools[i].MarkNewBatch();

    if (ShouldUseSingleGPU(totalPositions))
    {
      pools[SelectSingleGPUIndex(totalPositions, rotate: true)].ProcessBytes(input, output, totalPositions);
      return;
    }

    int numGPUs = Math.Min(pools.Count, totalPositions / minBatchSizePerGPU);
    numGPUs = Math.Max(1, numGPUs);

    if (numGPUs > MAX_GPUS_STACKALLOC)
    {
      throw new InvalidOperationException($"Number of GPUs ({numGPUs}) exceeds maximum supported ({MAX_GPUS_STACKALLOC}).");
    }

    Span<int> counts = stackalloc int[numGPUs];
    int offset = 0;

    // Try to get optimal distribution, fall back to equal split
    if (TryComputeOptimalDistribution(totalPositions, numGPUs, counts))
    {
      for (int i = 0; i < numGPUs; i++)
      {
        cachedStarts[i] = offset;
        cachedCounts[i] = counts[i];
        offset += counts[i];
      }
    }
    else
    {
      int baseSize = totalPositions / numGPUs;
      int remainder = totalPositions % numGPUs;
      for (int i = 0; i < numGPUs; i++)
      {
        cachedStarts[i] = offset;
        int c = baseSize + (i < remainder ? 1 : 0);
        cachedCounts[i] = c;
        counts[i] = c;
        offset += c;
      }
    }

    // Trim unused trailing GPUs (distribution may use fewer than numGPUs)
    while (numGPUs > 1 && counts[numGPUs - 1] == 0)
    {
      numGPUs--;
    }

    workerByteInput = input;
    workerHalfOutput = output;
    workerWorkType = WORK_PROCESS_BYTES;
    DispatchAndWait(numGPUs, WORK_PROCESS_BYTES);
  }


  /// <summary>
  /// Process with callback for tensor-major output extraction.
  /// Thread-safe: handler is called concurrently from multiple GPU threads.
  /// Handlers must use thread-local buffers and write to non-overlapping position ranges.
  /// </summary>
  public void ProcessWithHandler(Half[] input, int totalPositions, SubBatchOutputHandler handler)
  {
    for (int i = 0; i < pools.Count; i++) pools[i].MarkNewBatch();

    if (ShouldUseSingleGPU(totalPositions))
    {
      pools[SelectSingleGPUIndex(totalPositions, rotate: true)].ProcessWithHandler(input, totalPositions, handler, globalPositionOffset: 0);
      return;
    }

    int numGPUs = Math.Min(pools.Count, totalPositions / minBatchSizePerGPU);
    numGPUs = Math.Max(1, numGPUs);

    if (numGPUs > MAX_GPUS_STACKALLOC)
    {
      throw new InvalidOperationException($"Number of GPUs ({numGPUs}) exceeds maximum supported ({MAX_GPUS_STACKALLOC}).");
    }

    Span<int> counts = stackalloc int[numGPUs];
    int offset = 0;

    // Try to get optimal distribution, fall back to equal split
    if (TryComputeOptimalDistribution(totalPositions, numGPUs, counts))
    {
      for (int i = 0; i < numGPUs; i++)
      {
        cachedStarts[i] = offset;
        cachedCounts[i] = counts[i];
        offset += counts[i];
      }
    }
    else
    {
      int baseSize = totalPositions / numGPUs;
      int remainder = totalPositions % numGPUs;
      for (int i = 0; i < numGPUs; i++)
      {
        cachedStarts[i] = offset;
        int c = baseSize + (i < remainder ? 1 : 0);
        cachedCounts[i] = c;
        counts[i] = c;
        offset += c;
      }
    }

    // Trim unused trailing GPUs (distribution may use fewer than numGPUs)
    while (numGPUs > 1 && counts[numGPUs - 1] == 0)
    {
      numGPUs--;
    }

    workerHalfInput = input;
    workerHandler = handler;
    workerWorkType = WORK_WITH_HANDLER;
    DispatchAndWait(numGPUs, WORK_WITH_HANDLER);
  }


  /// <summary>
  /// Like <see cref="ProcessWithHandler"/>, but receives a fill delegate instead of a
  /// pre-filled managed input buffer. When the batch is routed to a single GPU, the
  /// conversion writes directly into that GPU's pinned input buffer (no managed staging
  /// copy). For the multi-GPU split path it fills a reusable managed buffer and uses the
  /// standard split path (identical results).
  /// </summary>
  public void ProcessWithHandlerDirect(int totalPositions, Action<Memory<Half>> fillInput,
                                       SubBatchOutputHandler handler, Half[] fallbackBuffer)
  {
    for (int i = 0; i < pools.Count; i++) pools[i].MarkNewBatch();

    if (ShouldUseSingleGPU(totalPositions))
    {
      pools[SelectSingleGPUIndex(totalPositions, rotate: true)].ProcessWithHandlerDirect(totalPositions, fillInput, handler, fallbackBuffer, globalPositionOffset: 0);
      return;
    }

    // Multi-GPU split: fill the caller-provided scratch buffer, then run the standard split path.
    int needed = totalPositions * InputElementsPerPosition;
    fillInput(new Memory<Half>(fallbackBuffer, 0, needed));
    ProcessWithHandler(fallbackBuffer, totalPositions, handler);
  }


  // Pool which holds the batch prepared by TryPrepare.
  private EnginePool preparedPool;

  /// <summary>
  /// Prepares a batch which will run on a single GPU (see EnginePool.TryPrepare).
  /// Returns false if the batch has to be processed in the ordinary way.
  /// </summary>
  public bool TryPrepare<TInput>(TInput[] input, int totalPositions) where TInput : unmanaged
  {
    if (!ShouldUseSingleGPU(totalPositions))
    {
      return false;
    }

    preparedPool = pools[SelectSingleGPUIndex(totalPositions, rotate: true)];
    preparedPool.MarkNewBatch();
    return preparedPool.TryPrepare(input, totalPositions);
  }

  /// <summary>
  /// Launches the prepared batch. May be called by any thread.
  /// </summary>
  public void LaunchPrepared() => preparedPool.LaunchPrepared();

  /// <summary>
  /// Completes the prepared batch. The action is called when the work on the GPU is complete.
  /// </summary>
  public void CompletePrepared<TInput>(TInput[] input, SubBatchOutputHandler handler, Action deviceDone) where TInput : unmanaged
    => preparedPool.CompletePrepared(input, handler, deviceDone);


  /// <summary>
  /// Process byte inputs with callback for tensor-major output extraction.
  /// Thread-safe: handler uses thread-local buffers and writes to non-overlapping position ranges.
  /// </summary>
  public void ProcessBytesWithHandler(byte[] input, int totalPositions, SubBatchOutputHandler handler)
  {
    for (int i = 0; i < pools.Count; i++) pools[i].MarkNewBatch();

    if (ShouldUseSingleGPU(totalPositions))
    {
      pools[SelectSingleGPUIndex(totalPositions, rotate: true)].ProcessBytesWithHandler(input, totalPositions, handler, globalPositionOffset: 0);
      return;
    }

    int numGPUs = Math.Min(pools.Count, totalPositions / minBatchSizePerGPU);
    numGPUs = Math.Max(1, numGPUs);

    if (numGPUs > MAX_GPUS_STACKALLOC)
    {
      throw new InvalidOperationException($"Number of GPUs ({numGPUs}) exceeds maximum supported ({MAX_GPUS_STACKALLOC}).");
    }

    Span<int> counts = stackalloc int[numGPUs];
    int offset = 0;

    // Try to get optimal distribution, fall back to equal split
    if (TryComputeOptimalDistribution(totalPositions, numGPUs, counts))
    {
      for (int i = 0; i < numGPUs; i++)
      {
        cachedStarts[i] = offset;
        cachedCounts[i] = counts[i];
        offset += counts[i];
      }
    }
    else
    {
      int baseSize = totalPositions / numGPUs;
      int remainder = totalPositions % numGPUs;
      for (int i = 0; i < numGPUs; i++)
      {
        cachedStarts[i] = offset;
        int c = baseSize + (i < remainder ? 1 : 0);
        cachedCounts[i] = c;
        counts[i] = c;
        offset += c;
      }
    }

    // Trim unused trailing GPUs (distribution may use fewer than numGPUs)
    while (numGPUs > 1 && counts[numGPUs - 1] == 0)
    {
      numGPUs--;
    }

    workerByteInput = input;
    workerHandler = handler;
    workerWorkType = WORK_BYTES_WITH_HANDLER;
    DispatchAndWait(numGPUs, WORK_BYTES_WITH_HANDLER);
  }


  /// <summary>
  /// Computes optimal position distribution across GPUs using DP over position counts.
  /// Uses precomputed gpuCostTable[g][n] (min time for GPU g to process n positions
  /// with optimal engine combination) to find the distribution minimizing makespan.
  /// The per-GPU EnginePool then independently schedules sub-batches for its allocation.
  /// Falls back to fraction-based distribution when cost tables are unavailable.
  /// </summary>
  private bool TryComputeOptimalDistribution(int totalPositions, int numGPUs, Span<int> distribution)
  {
    if (gpuCostTable == null || !EnginePool.OPTIMIZED_SCHEDULING ||
        numGPUs <= 0 || mode != EnginePoolMode.Exact || totalPositions > maxCostTableSize)
    {
      return TryFractionBasedDistribution(totalPositions, numGPUs, distribution);
    }

    if (TryReadDistCache(totalPositions, numGPUs, distribution))
    {
      return true;
    }

    // Serialize the DP computation: it mutates shared scratch buffers (dpBufA/dpBufB/dpChoices)
    // and may be invoked concurrently with Process (e.g. PaddedBatchCapacity queried from
    // search threads while another thread is evaluating).
    lock (distComputeLock)
    {
      if (TryReadDistCache(totalPositions, numGPUs, distribution))
      {
        return true;
      }

      return ComputeOptimalDistributionUnderLock(totalPositions, numGPUs, distribution);
    }
  }


  private readonly object distComputeLock = new();

  /// <summary>
  /// Attempts to read a previously computed distribution from the session cache
  /// (engine sizes, timings, and penalties are constant). Thread-safe.
  /// </summary>
  private bool TryReadDistCache(int totalPositions, int numGPUs, Span<int> distribution)
  {
    if (!Volatile.Read(ref distCacheValid[totalPositions]))
    {
      return false;
    }

    int cBase = totalPositions * pools.Count;
    for (int g = 0; g < numGPUs; g++)
    {
      distribution[g] = distCache[cBase + g];
    }

    if (BatchScheduler.VERBOSE_DETAILS)
    {
      int usedGPUs = 0;
      for (int g = 0; g < numGPUs; g++)
      {
        if (distribution[g] > 0) usedGPUs++;
      }
      Console.WriteLine($"  MULTI_GPU_DIST (cached): {totalPositions} positions -> GPUs used={usedGPUs} " +
                        $"distribution=[{string.Join(", ", distribution.Slice(0, numGPUs).ToArray())}]");
    }

    return true;
  }


  private bool ComputeOptimalDistributionUnderLock(int totalPositions, int numGPUs, Span<int> distribution)
  {
    // Select optimal GPU count by running lightweight DP for each k.
    // Unlike an even-split heuristic, this accounts for uneven distributions
    // across heterogeneous GPUs (e.g., NVL vs PCIe).
    int stride = maxCostTableSize + 1;
    int minPerGPU = minBatchSizePerGPU;
    int bestK = 2;
    float bestTotalCost = float.MaxValue;

    for (int k = 2; k <= numGPUs; k++)
    {
      if ((totalPositions + k - 1) / k < minPerGPU)
      {
        break;
      }

      // Lightweight DP (no choice tracking) to compute true makespan for k GPUs
      float[] dpA = dpBufA;
      float[] dpB = dpBufB;
      float[] lastCost = gpuCostTable[k - 1];
      for (int r = 0; r <= totalPositions; r++)
      {
        dpA[r] = r >= minPerGPU ? lastCost[r] : float.MaxValue;
      }

      for (int g = k - 2; g >= 0; g--)
      {
        float[] gCost = gpuCostTable[g];
        int trailing = k - 1 - g;
        for (int r = 0; r <= totalPositions; r++)
        {
          int maxN = r - trailing * minPerGPU;
          if (maxN < minPerGPU)
          {
            dpB[r] = float.MaxValue;
            continue;
          }
          maxN = Math.Min(maxN, maxCostTableSize);

          // Binary search for crossing: smallest ng where gCost[ng] >= dpA[r - ng]
          int lo = minPerGPU, hi = maxN;
          while (lo < hi)
          {
            int mid = lo + (hi - lo) / 2;
            if (gCost[mid] < dpA[r - mid])
            {
              lo = mid + 1;
            }
            else
            {
              hi = mid;
            }
          }
          float best = float.MaxValue;
          int cLo = Math.Max(minPerGPU, lo - 1);
          int cHi = Math.Min(maxN, lo + 1);
          for (int ng = cLo; ng <= cHi; ng++)
          {
            float hv = dpA[r - ng];
            if (hv >= float.MaxValue)
            {
              continue;
            }
            float m = Math.Max(gCost[ng], hv);
            if (m < best)
            {
              best = m;
            }
          }
          dpB[r] = best;
        }
        (dpA, dpB) = (dpB, dpA);
      }

      float makespan = dpA[totalPositions];
      if (makespan < float.MaxValue * 0.5f)
      {
        float total = makespan + k * BatchScheduler.PER_GPU_FIXED_COST_MS;
        if (total < bestTotalCost)
        {
          bestTotalCost = total;
          bestK = k;
        }
      }
    }

    // Base case: last GPU (index bestK-1) handles all remaining positions
    float[] dpNext = dpBufA;
    float[] dpThis = dpBufB;
    float[] lastGpuCost = gpuCostTable[bestK - 1];
    for (int r = 0; r <= totalPositions; r++)
    {
      dpNext[r] = r >= minPerGPU ? lastGpuCost[r] : float.MaxValue;
    }

    // DP from second-to-last GPU down to first.
    // dpNext[r] = min makespan distributing r positions across GPUs [g+1..bestK-1].
    // dpThis[r] = min makespan distributing r positions across GPUs [g..bestK-1].
    for (int g = bestK - 2; g >= 0; g--)
    {
      float[] gpuCost = gpuCostTable[g];
      int choiceBase = g * stride;
      int trailingGPUs = bestK - 1 - g;

      for (int r = 0; r <= totalPositions; r++)
      {
        // Ensure trailing GPUs can each get minPerGPU
        int maxN = r - trailingGPUs * minPerGPU;
        if (maxN < minPerGPU)
        {
          dpThis[r] = float.MaxValue;
          dpChoices[choiceBase + r] = 0;
          continue;
        }
        maxN = Math.Min(maxN, maxCostTableSize);

        // Binary search for crossing: smallest ng where gpuCost[ng] >= dpNext[r - ng]
        int lo = minPerGPU, hi = maxN;
        while (lo < hi)
        {
          int mid = lo + (hi - lo) / 2;
          if (gpuCost[mid] < dpNext[r - mid])
          {
            lo = mid + 1;
          }
          else
          {
            hi = mid;
          }
        }
        float bestMakespan = float.MaxValue;
        int bestN = minPerGPU;
        int checkLo = Math.Max(minPerGPU, lo - 1);
        int checkHi = Math.Min(maxN, lo + 1);
        for (int ng = checkLo; ng <= checkHi; ng++)
        {
          float rest = dpNext[r - ng];
          if (rest >= float.MaxValue)
          {
            continue;
          }
          float makespan = Math.Max(gpuCost[ng], rest);
          if (makespan <= bestMakespan)
          {
            bestMakespan = makespan;
            bestN = ng;
          }
        }

        dpThis[r] = bestMakespan;
        dpChoices[choiceBase + r] = bestN;
      }

      (dpNext, dpThis) = (dpThis, dpNext);
    }

    // Check feasibility
    if (dpNext[totalPositions] >= float.MaxValue * 0.5f)
    {
      if (!TryFractionBasedDistribution(totalPositions, numGPUs, distribution))
      {
        return false;
      }
      StoreDistCache(totalPositions, numGPUs, distribution);
      return true;
    }

    // Backtrack to recover distribution for bestK GPUs
    int rem = totalPositions;
    for (int g = 0; g < bestK - 1; g++)
    {
      int ng = dpChoices[g * stride + rem];
      distribution[g] = ng;
      rem -= ng;
    }
    distribution[bestK - 1] = rem;

    // Zero out unused GPU slots
    for (int g = bestK; g < numGPUs; g++)
    {
      distribution[g] = 0;
    }

    if (BatchScheduler.VERBOSE_DETAILS)
    {
      float makespan = dpNext[totalPositions];
      float penalty = BatchScheduler.PER_GPU_FIXED_COST_MS * Math.Max(0, bestK - 1);
      Console.WriteLine($"  MULTI_GPU_DIST: {totalPositions} positions -> GPUs used={bestK} " +
                        $"distribution=[{string.Join(", ", distribution.Slice(0, numGPUs).ToArray())}] " +
                        $"makespan={makespan:F1}ms penalty={penalty:F1}ms total={makespan + penalty:F1}ms");
    }

    StoreDistCache(totalPositions, numGPUs, distribution);
    return true;
  }


  /// <summary>
  /// Within each group of identical GPUs (same device name), redistributes that group's total
  /// assigned positions as evenly as possible. For symmetric GPUs this produces the expected
  /// balanced split (e.g. 50/50) instead of the makespan DP's lower-plateau-edge result
  /// (e.g. 160 positions -> [72, 88] rather than [80, 80]).
  ///
  /// Makespan-safe: because each GPU's cost(n) is non-decreasing, the evened group maximum
  /// (cost of ceil(total/k)) is &lt;= the original group maximum (cost of the largest member),
  /// so this can only keep or reduce the makespan, never increase it. Any remainder goes to the
  /// earliest GPU indices, so GPU 0 (which runs inline on the caller thread, with no dispatch/join
  /// handoff latency) carries the larger share. Only GPUs the optimizer actually used (count &gt; 0)
  /// participate, which preserves any fewer-GPU decision.
  /// </summary>
  private void RebalanceWithinDeviceGroups(Span<int> distribution, int numGPUs)
  {
    for (int g = 0; g < numGPUs; g++)
    {
      string name = deviceNames[g];
      if (name == null || distribution[g] <= 0)
      {
        continue;
      }

      // Only process each group once, at its first used member.
      bool isFirstOfGroup = true;
      for (int p = 0; p < g; p++)
      {
        if (distribution[p] > 0 && string.Equals(deviceNames[p], name, StringComparison.Ordinal))
        {
          isFirstOfGroup = false;
          break;
        }
      }
      if (!isFirstOfGroup)
      {
        continue;
      }

      int groupCount = 0;
      int groupTotal = 0;
      for (int m = g; m < numGPUs; m++)
      {
        if (distribution[m] > 0 && string.Equals(deviceNames[m], name, StringComparison.Ordinal))
        {
          groupCount++;
          groupTotal += distribution[m];
        }
      }
      if (groupCount <= 1)
      {
        continue;
      }

      // Even split; first (groupTotal % groupCount) members get one extra position.
      int baseShare = groupTotal / groupCount;
      int remainder = groupTotal % groupCount;
      int assigned = 0;
      for (int m = g; m < numGPUs; m++)
      {
        if (distribution[m] > 0 && string.Equals(deviceNames[m], name, StringComparison.Ordinal))
        {
          distribution[m] = baseShare + (assigned < remainder ? 1 : 0);
          assigned++;
        }
      }
    }
  }


  private void StoreDistCache(int totalPositions, int numGPUs, Span<int> distribution)
  {
    // Even out the load within each group of identical GPUs before caching, so symmetric
    // GPUs get equal (e.g. 50/50) splits. Makespan-safe (see RebalanceWithinDeviceGroups).
    RebalanceWithinDeviceGroups(distribution, numGPUs);

    int cBase = totalPositions * pools.Count;
    for (int g = 0; g < numGPUs; g++)
    {
      distCache[cBase + g] = distribution[g];
    }
    // Release write: readers (TryReadDistCache, possibly on other threads)
    // must observe the distCache values above before the valid flag.
    Volatile.Write(ref distCacheValid[totalPositions], true);
  }


  /// <summary>
  /// Fraction-based distribution fallback using cached speed-normalized fractions.
  /// </summary>
  private bool TryFractionBasedDistribution(int totalPositions, int numGPUs, Span<int> distribution)
  {
    if (cachedSpeedFractions == null || numGPUs <= 0 || numGPUs >= cachedSpeedFractions.Length)
    {
      return false;
    }

    float[] fractions = cachedSpeedFractions[numGPUs];
    if (fractions == null)
    {
      return false;
    }

    int remaining = totalPositions;
    for (int gpu = 0; gpu < numGPUs && remaining > 0; gpu++)
    {
      int positionsForGpu;
      if (gpu == numGPUs - 1)
      {
        positionsForGpu = remaining;
      }
      else
      {
        positionsForGpu = (int)Math.Round(fractions[gpu] * totalPositions);
        positionsForGpu = Math.Min(positionsForGpu, remaining);
        if (positionsForGpu < minBatchSizePerGPU && remaining > minBatchSizePerGPU)
        {
          positionsForGpu = minBatchSizePerGPU;
        }
      }
      distribution[gpu] = positionsForGpu;
      remaining -= positionsForGpu;
    }

    return true;
  }


  /// <summary>
  /// Get description of the pool configuration.
  /// </summary>
  public string GetDescription()
  {
    return $"MultiGPU[{string.Join(",", deviceIDs)}] mode={mode} minPerGPU={minBatchSizePerGPU}";
  }


  /// <summary>
  /// Dispose the pool and all engine pools.
  /// </summary>
  public void Dispose()
  {
    if (disposed)
    {
      return;
    }
    disposed = true;

    // Shutdown worker threads
    workerShutdown = true;
    for (int i = 0; i < workerThreads.Length; i++)
    {
      workerStartSignals[i].Set();
      workerThreads[i].Join(1000);
      workerStartSignals[i].Dispose();
      workerDoneSignals[i].Dispose();
    }

    foreach (EnginePool pool in pools)
    {
      pool.Dispose();
    }
  }
}
