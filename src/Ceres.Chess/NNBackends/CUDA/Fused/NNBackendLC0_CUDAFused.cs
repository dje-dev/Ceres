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
/// Part of the backend related to the alternate implementation of networks with
/// residual towers (see FusedConvNetwork), which replaces the original one (Layers) if supported.
///
/// This offers two ways to evaluate the convolutions, fused kernels or separate matrix multiplications by cuBLAS ("split").
/// The latter are usually slower, except on devices with very high throughput of both tensor cores and memory (for example GB300 or H100),
/// depending on the network and the batch size. Therefore both are timed when the first backend for a
/// network and device is created, and the faster one is used for each batch size.
/// </summary>
public partial class NNBackendLC0_CUDA
{
  /// <summary>
  /// Alternate implementation (or null if not supported for this network or device).
  /// </summary>
  FusedConvNetwork fusedNetwork;

  /// <summary>
  /// Graphs for the chunks of fusedNetwork, with fused convolutions or with separate multiplications.
  /// </summary>
  NNBackendCUDAGraphSet fusedGraphSet;
  NNBackendCUDAGraphSet splitGraphSet;

  /// <summary>
  /// If the original implementation (Layers) has been loaded.
  /// </summary>
  bool originalLoaded;

  /// <summary>
  /// If separate multiplications are to be used, for each of comparisonBatchSizes (null if never).
  /// </summary>
  bool[] useSplitForSize;

  /// <summary>
  /// Batch sizes at which the alternatives are compared. The decision also applies
  /// to batches between the prior size and this size, and the last one to all larger batches.
  /// </summary>
  static readonly int[] comparisonBatchSizes = [4, 8, 16, 24, 32, 48, 64, 80, 96, 128, 160, 192, 256, 384, 512, 768, 1024];

  /// <summary>
  /// Results of comparisons already made in this process.
  /// </summary>
  static readonly ConcurrentDictionary<(int gpuID, string netFileName, int maxBatchSize), bool[]> priorComparisons = new();


  /// <summary>
  /// If a batch of specified size is to be evaluated with separate multiplications.
  /// </summary>
  bool UseSplit(int batchSize)
  {
    if (useSplitForSize == null)
    {
      return false;
    }

    int index = 0;
    while (index < comparisonBatchSizes.Length - 1 && comparisonBatchSizes[index] < batchSize)
    {
      index++;
    }
    return useSplitForSize[index];
  }


  /// <summary>
  /// Creates the alternate implementation. In case of any failure (such as a driver not able to
  /// compile the kernels) a message is output and the original implementation will be used.
  /// </summary>
  void TryCreateFusedNetwork(LC0LegacyWeights weights)
  {
    try
    {
      // Weights can be shared only if for same network on same device.
      bool canShare = ReferenceBackend != null && ReferenceBackend.GPUID == GPUID && ReferenceBackend.Net.FileName == Net.FileName;
      ExecContext.ReferenceLayers = null;

      FusedConvNetwork Create(bool prepareSplit)
        => new(ExecContext, weights, Layers, deviceProperties, MaxBatchSize,
               inputOutput, moveMasksGPU, outputMaskedPoliciesGPU, networkOutputs,
               prepareSplit, canShare ? ReferenceBackend.fusedNetwork : null);

      bool splitNeeded = SplitNeeded();
      try
      {
        fusedNetwork = Create(splitNeeded);
      }
      catch (Exception exc) when (splitNeeded)
      {
        // Possibly there is enough memory without the resources for separate multiplications.
        Console.WriteLine($"Note: separate matrix multiplications not available on GPU {GPUID}, using fused convolution kernels. {exc.Message}");
        fusedNetwork = Create(false);
      }
    }
    catch (Exception exc)
    {
      Console.WriteLine($"Warning: fused convolution kernels not available on GPU {GPUID}, using original implementation. {exc.Message}");
      fusedNetwork = null;
    }
  }


  /// <summary>
  /// Loads the original implementation.
  /// </summary>
  void LoadOriginal(Net net, LC0LegacyWeights weights)
  {
    // Layers of the reference can be used only if these are loaded.
    ExecContext.ReferenceLayers = ReferenceBackend is { originalLoaded: true } ? ReferenceBackend.Layers : null;
    AllocateGPUMemory(net, weights);
    Layers.BuildNetworkAndLoadWeights(ExecContext, weights, NNBackendInputOutput.NUM_INPUT_PLANES);
    originalLoaded = true;
  }


  /// <summary>
  /// If the evaluation with separate multiplications is needed, either because it
  /// will be used or because it is not yet known if it is faster.
  /// </summary>
  bool SplitNeeded()
  {
    if (FusedConvNetwork.FusedForced || FusedConvNetwork.SplitForced)
    {
      return FusedConvNetwork.SplitForced;
    }

    // Results are the same for the same network on the same device (null if fused convolutions are always better).
    return !priorComparisons.TryGetValue((GPUID, Net.FileName, MaxBatchSize), out bool[] priorResult) || priorResult != null;
  }


  /// <summary>
  /// Determines for which batch sizes separate multiplications are faster (unless already known),
  /// and releases everything related to these if never used.
  /// </summary>
  void CompareImplementations()
  {
    if (fusedNetwork == null || !fusedNetwork.HasSplit)
    {
      return;
    }

    if (FusedConvNetwork.SplitForced)
    {
      useSplitForSize = new bool[comparisonBatchSizes.Length];
      Array.Fill(useSplitForSize, true);
      return;
    }

    useSplitForSize = priorComparisons.GetOrAdd((GPUID, Net.FileName, MaxBatchSize), _ => MeasureImplementations());
    if (useSplitForSize == null)
    {
      ReleaseSplit();
    }
  }


  /// <summary>
  /// Returns for each of comparisonBatchSizes if separate multiplications are to be used, or null if this is false for all.
  /// </summary>
  bool[] MeasureImplementations()
  {
    bool[] useSplit = new bool[comparisonBatchSizes.Length];

    double Time(int batchSize, bool split)
    {
      const int NUM_RUNS = 3;
      Array.Fill(useSplit, split);
      useSplitForSize = useSplit;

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
      // On most devices the fused convolutions have a clear advantage, then avoid a full comparison.
      const double CLEAR_ADVANTAGE = 0.90;
      int sizeLarge = Math.Min(256, MaxBatchSize);
      int sizeMedium = Math.Min(64, MaxBatchSize);
      if (Time(sizeLarge, false) < CLEAR_ADVANTAGE * Time(sizeLarge, true)
       && Time(sizeMedium, false) < CLEAR_ADVANTAGE * Time(sizeMedium, true))
      {
        return null;
      }

      // If about equal prefer the fused convolutions, because their results do not depend on
      // the batch size. This also makes the outcome more consistent between runs.
      const double MAX_DISADVANTAGE = 1.05;
      bool[] result = new bool[comparisonBatchSizes.Length];
      for (int i = 0; i < result.Length; i++)
      {
        int batchSize = Math.Min(comparisonBatchSizes[i], MaxBatchSize);
        result[i] = Time(batchSize, false) > MAX_DISADVANTAGE * Time(batchSize, true);
      }
      return Array.TrueForAll(result, r => !r) ? null : result;
    }
    catch (Exception exc) when (useSplit[0])
    {
      // Failure of the evaluation with separate multiplications (such as insufficient memory for graphs), the other one still can be used.
      Console.WriteLine($"Note: evaluation with separate matrix multiplications failed on GPU {GPUID}, using fused convolution kernels. {exc.Message}");
      return null;
    }
    finally
    {
      useSplitForSize = null;
    }
  }


  /// <summary>
  /// Releases all resources used only for separate multiplications.
  /// </summary>
  void ReleaseSplit()
  {
    // Must not coincide with evaluations on this device, or with the capture of a graph on any device.
    lock (ExecContext.Device.ExecLockObj)
    {
      ExecContext.Device.GraphCaptureRWLock.EnterReadLock();
      try
      {
        splitGraphSet?.Dispose();
        splitGraphSet = null;
        fusedNetwork.ReleaseSplit();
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
    bool split = UseSplit(batchSize);
    for (int numDone = 0; numDone < batchSize;)
    {
      int chunkSize = fusedNetwork.NextChunkSize(batchSize - numDone, split);
      NNBackendCUDAGraph graph = UseGraphs ? (split ? splitGraphSet : fusedGraphSet).GetGraphForBatchSize(ExecContext, chunkSize) : null;
      if (graph != null)
      {
        graph.RunGraph(ExecContext.Stream, chunkSize);
      }
      else if (split)
      {
        fusedNetwork.RunChunkSplit(ExecContext.Stream, chunkSize);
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
    if (fusedNetwork == null)
    {
      return graphSet.GraphForBatchSizeNeedsConstruction(batchSize);
    }

    bool split = UseSplit(batchSize);
    for (int numDone = 0; numDone < batchSize;)
    {
      int chunkSize = fusedNetwork.NextChunkSize(batchSize - numDone, split);
      if ((split ? splitGraphSet : fusedGraphSet).GraphForBatchSizeNeedsConstruction(chunkSize))
      {
        return true;
      }
      numDone += chunkSize;
    }
    return false;
  }
}
