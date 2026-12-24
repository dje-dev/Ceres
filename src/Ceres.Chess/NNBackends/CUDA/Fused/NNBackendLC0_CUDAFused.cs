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
using System.Collections.Concurrent;
using System.Diagnostics;

using ManagedCuda;
using Pblczero;

#endregion

namespace Ceres.Chess.NNBackends.CUDA;

/// <summary>
/// Part of the backend related to the alternate implementation using fused kernels (see FusedConvNetwork).
///
/// The fused kernels are usually much faster. However on devices with very high throughput of
/// both tensor cores and memory (for example H100) the original implementation is
/// faster for some networks and batch sizes. Therefore both are timed when the first backend for a
/// network and device is created, and the faster one is used for each batch size.
/// </summary>
public partial class NNBackendLC0_CUDA
{
  /// <summary>
  /// Implementation using fused kernels (or null if not supported for this network or device).
  /// </summary>
  FusedConvNetwork fusedNetwork;

  /// <summary>
  /// Graphs for the chunks of fusedNetwork.
  /// </summary>
  NNBackendCUDAGraphSet fusedGraphSet;

  /// <summary>
  /// If the original implementation (Layers) has been loaded.
  /// </summary>
  bool originalLoaded;

  /// <summary>
  /// If the fused implementation is to be used, for each of comparisonBatchSizes (null if always to be used when available).
  /// </summary>
  bool[] useFusedForSize;

  /// <summary>
  /// Batch sizes at which implementations are compared. The decision also applies
  /// to batches between the prior size and this size, and the last one to all larger batches.
  /// </summary>
  static readonly int[] comparisonBatchSizes = [4, 8, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256, 384, 512, 768, 1024];

  /// <summary>
  /// Results of comparisons already made in this process.
  /// </summary>
  static readonly ConcurrentDictionary<(int gpuID, string netFileName, int maxBatchSize), bool[]> priorComparisons = new();


  /// <summary>
  /// If a batch of specified size is to be evaluated by the fused implementation.
  /// </summary>
  bool UseFused(int batchSize)
  {
    if (fusedNetwork == null || !originalLoaded || useFusedForSize == null)
    {
      return fusedNetwork != null;
    }

    int index = 0;
    while (index < comparisonBatchSizes.Length - 1 && comparisonBatchSizes[index] < batchSize)
    {
      index++;
    }
    return useFusedForSize[index];
  }


  /// <summary>
  /// Creates the fused implementation. In case of any failure (such as a driver not able to
  /// compile the kernels) a message is output and the original implementation will be used.
  /// </summary>
  void TryCreateFusedNetwork(LC0LegacyWeights weights)
  {
    try
    {
      // Weights can be shared only if for same network on same device.
      bool canShare = ReferenceBackend != null && ReferenceBackend.GPUID == GPUID && ReferenceBackend.Net.FileName == Net.FileName;
      ExecContext.ReferenceLayers = null;
      fusedNetwork = new FusedConvNetwork(ExecContext, weights, Layers, deviceProperties, MaxBatchSize,
                                          inputOutput, moveMasksGPU, outputMaskedPoliciesGPU, networkOutputs,
                                          canShare ? ReferenceBackend.fusedNetwork : null);
    }
    catch (Exception exc)
    {
      Console.WriteLine($"Warning: fused convolution kernels not available on GPU {GPUID}, using original implementation. {exc.Message}");
      fusedNetwork = null;
    }
  }


  /// <summary>
  /// Loads the original implementation. If this fails (typically because of insufficient memory)
  /// although the fused implementation is available, then only the latter will be used.
  /// </summary>
  void LoadOriginal(Net net, LC0LegacyWeights weights)
  {
    try
    {
      // Layers of the reference can be used only if these are (still) loaded.
      ExecContext.ReferenceLayers = ReferenceBackend is { originalLoaded: true } ? ReferenceBackend.Layers : null;
      AllocateGPUMemory(net, weights);
      Layers.BuildNetworkAndLoadWeights(ExecContext, weights, NNBackendInputOutput.NUM_INPUT_PLANES);
      originalLoaded = true;
    }
    catch (Exception exc) when (fusedNetwork != null)
    {
      Console.WriteLine($"Note: original implementation not available for comparison on GPU {GPUID}, using fused convolution kernels. {exc.Message}");
      Layers.Dispose();
      networkInputs?.Dispose();
      networkInputs = null;
      useFusedForSize = null;
    }
  }


  /// <summary>
  /// If a comparison is necessary (and thus the original implementation has to be loaded in addition).
  /// </summary>
  bool ComparisonNeeded()
  {
    if (FusedConvNetwork.Forced)
    {
      return false;
    }

    // Results are the same for the same network on the same device (null if the fused implementation is always better).
    return !priorComparisons.TryGetValue((GPUID, Net.FileName, MaxBatchSize), out useFusedForSize) || useFusedForSize != null;
  }


  /// <summary>
  /// Compares speed of the implementations (unless already known) and
  /// releases the original one if it is not needed.
  /// </summary>
  void CompareImplementations()
  {
    if (fusedNetwork == null || !originalLoaded)
    {
      return;
    }

    if (useFusedForSize == null)
    {
      useFusedForSize = priorComparisons.GetOrAdd((GPUID, Net.FileName, MaxBatchSize), _ => MeasureImplementations());
    }

    if (useFusedForSize == null)
    {
      ReleaseOriginal();
    }
  }


  /// <summary>
  /// Returns for each of comparisonBatchSizes if the fused implementation is to be used, or null if this is true for all.
  /// </summary>
  bool[] MeasureImplementations()
  {
    bool[] useFused = new bool[comparisonBatchSizes.Length];

    double Time(int batchSize, bool fused)
    {
      const int NUM_RUNS = 3;
      Array.Fill(useFused, fused);
      useFusedForSize = useFused;

      double best = double.MaxValue;
      for (int i = 0; i <= NUM_RUNS; i++)
      {
        long start = Stopwatch.GetTimestamp();
        EvaluateNN(batchSize);
        if (i > 0) // First run includes creation of graphs.
        {
          best = Math.Min(best, Stopwatch.GetElapsedTime(start).TotalMilliseconds);
        }
      }
      return best;
    }

    try
    {
      // Usually the advantage is large, then avoid a full comparison.
      const double CLEAR_ADVANTAGE = 0.80;
      int sizeLarge = Math.Min(256, MaxBatchSize);
      int sizeMedium = Math.Min(64, MaxBatchSize);
      if (Time(sizeLarge, true) < CLEAR_ADVANTAGE * Time(sizeLarge, false)
       && Time(sizeMedium, true) < CLEAR_ADVANTAGE * Time(sizeMedium, false))
      {
        return null;
      }

      // If about equal prefer the fused implementation, because it is more accurate and its results do not depend on
      // the batch size. This also makes the outcome more consistent between runs.
      const double MAX_DISADVANTAGE = 1.05;
      bool[] result = new bool[comparisonBatchSizes.Length];
      for (int i = 0; i < result.Length; i++)
      {
        int batchSize = Math.Min(comparisonBatchSizes[i], MaxBatchSize);
        result[i] = Time(batchSize, true) <= MAX_DISADVANTAGE * Time(batchSize, false);
      }
      return Array.TrueForAll(result, r => r) ? null : result;
    }
    finally
    {
      useFusedForSize = null;
    }
  }


  /// <summary>
  /// Releases all resources used only by the original implementation.
  /// </summary>
  void ReleaseOriginal()
  {
    // Must not coincide with evaluations on this device, or with the capture of a graph on any device.
    lock (ExecContext.Device.ExecLockObj)
    {
      ExecContext.Device.GraphCaptureRWLock.EnterReadLock();
      try
      {
        graphSet?.Dispose();
        graphSet = null;
        Layers.Dispose();
        networkInputs?.Dispose();
        networkInputs = null;
        originalLoaded = false;
      }
      finally
      {
        ExecContext.Device.GraphCaptureRWLock.ExitReadLock();
      }
    }
  }


  /// <summary>
  /// Runs all chunks of a batch.
  /// </summary>
  void RunFusedNetwork(int batchSize)
  {
    for (int numDone = 0; numDone < batchSize;)
    {
      int chunkSize = fusedNetwork.NextChunkSize(batchSize - numDone);
      NNBackendCUDAGraph graph = UseGraphs ? fusedGraphSet.GetGraphForBatchSize(ExecContext, chunkSize) : null;
      if (graph != null)
      {
        graph.RunGraph(ExecContext.Stream, chunkSize);
      }
      else
      {
        fusedNetwork.RunChunk(ExecContext.Stream, chunkSize);
      }
      numDone += chunkSize;
    }
  }


  /// <summary>
  /// If any graph needed to evaluate a batch of specified size does not yet exist.
  /// </summary>
  bool GraphsNeedConstruction(int batchSize)
  {
    if (!UseFused(batchSize))
    {
      return graphSet.GraphForBatchSizeNeedsConstruction(batchSize);
    }

    for (int numDone = 0; numDone < batchSize;)
    {
      int chunkSize = fusedNetwork.NextChunkSize(batchSize - numDone);
      if (fusedGraphSet.GraphForBatchSizeNeedsConstruction(chunkSize))
      {
        return true;
      }
      numDone += chunkSize;
    }
    return false;
  }
}
