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
using ManagedCuda;

#endregion

namespace Ceres.Chess.NNBackends.CUDA
{
  /// <summary>
  /// Manages a pool of NNBackendCUDAGraph objects
  /// each of which is created for a specified batch size.
  /// </summary>
  internal class NNBackendCUDAGraphSet : IDisposable
  {
    /// <summary>
    /// Delegate called during graph capture
    /// which performs the CUDA operations. 
    /// </summary>
    /// <param name="batchSize"></param>
    public delegate void GraphBuilder(CudaStream stream, int batchSize);

    /// <summary>
    /// Set of batch size breaks at which new graphs are created.
    /// </summary>
    public readonly int[] BatchSizes;

    /// <summary>
    /// Method that can be called in streaming mode to capture 
    /// CUDA operations to be present in the graph.
    /// </summary>
    public GraphBuilder Builder;

    /// <summary>
    /// Cache of graphs already created (indexed by maximum batch size).
    /// </summary>
    Dictionary<int, NNBackendCUDAGraph> graphs = new ();


    /// <summary>
    /// Constructor
    /// </summary>
    /// <param name="builder"></param>
    /// <param name="batchSizes"></param>
    public NNBackendCUDAGraphSet(GraphBuilder builder, int[] batchSizes)
    {
      Builder = builder;
      BatchSizes = batchSizes;
    }

    /// <summary>
    /// Returns the smallest batch size in the set of valid sizes
    /// which is large enough to contain the batch of specified size.
    /// </summary>
    /// <param name="batchSize"></param>
    /// <returns></returns>
    int SizeToUse(int batchSize)
    {
      for (int i = 0; i < BatchSizes.Length; i++)
      {
        if (BatchSizes[i] >= batchSize)
        {
          return BatchSizes[i];
        }
      }
      return -1;
    }


    /// <summary>
    /// Returns if it will be necessary to construct a 
    /// new graph if a batch size of a specified size is requested.
    /// </summary>
    /// <param name="batchSize"></param>
    /// <returns></returns>
    public bool GraphForBatchSizeNeedsConstruction(int batchSize)
    {
      int sizeToUse = SizeToUse(batchSize);

      if (sizeToUse == -1) return false;

      return !graphs.ContainsKey(sizeToUse);
    }


    /// <summary>
    /// Returns a graph able to evaluate a batch of specified size,
    /// or null if no such graph is available.
    /// </summary>
    /// <param name="batchSize"></param>
    /// <param name="stream"></param>
    /// <returns></returns>
    public NNBackendCUDAGraph GetGraphForBatchSize(NNBackendExecContext execContext, int batchSize)
    {
      int sizeToUse = SizeToUse(batchSize);

      if (sizeToUse == -1)
      {
        return null;
      }

      if (!graphs.ContainsKey(sizeToUse))
      {
        AddGraphOfSize(execContext, sizeToUse);
      }

      return graphs[sizeToUse];
    }


    /// <summary>
    /// Makes sure graph of specified size is created (creates if not already extant).
    /// </summary>
    /// <param name="execContext"></param>
    /// <param name="graphSize"></param>
    public void EnsureGraphOfSizeCreated(NNBackendExecContext execContext, int graphSize)
    {
      // Only graphs with one of the sizes in BatchSizes are ever used.
      int sizeToUse = SizeToUse(graphSize);
      if (sizeToUse != -1 && !graphs.ContainsKey(sizeToUse))
      {
        AddGraphOfSize(execContext, sizeToUse);
      }
    }


    private void AddGraphOfSize(NNBackendExecContext execContext, int sizeToUse)
    {
      // Create a graph for this batch size.
      NNBackendCUDAGraph graph = new NNBackendCUDAGraph(execContext.Device, sizeToUse);

      // Record CUDA operations to evaluate batch of this size.
      graph.BeginCaptureGraph(execContext.Stream);
      try
      {
        Builder(execContext.Stream, sizeToUse);
      }
      catch
      {
        graph.AbortCaptureGraph(execContext.Stream);
        throw;
      }
      graph.EndCaptureGraph(execContext.Stream);

      // Save graph for future use.
      graphs[sizeToUse] = graph;
    }


    #region Disposal

    private bool disposedValue;

    protected virtual void Dispose(bool disposing)
    {
      if (!disposedValue)
      {
        if (disposing)
        {
          foreach (NNBackendCUDAGraph graph in graphs.Values)
          {
            graph.Dispose();
          }
        }

        disposedValue = true;
      }
    }

    public void Dispose()
    {
      Dispose(disposing: true);
    }

    #endregion
  }

}
