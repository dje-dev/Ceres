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
using System.Linq;
using System.Runtime.ExceptionServices;
using System.Threading;

using Ceres.Chess.NNEvaluators.TensorRT;

#endregion

namespace Ceres.Chess.NNEvaluators.CNET
{
  /// <summary>
  /// Several GPUs which evaluate one batch together. Each has a CNETEnginePool and a thread of its own, and gets a share of
  /// the batch according to its speed. A small batch goes to fewer GPUs, in turns.
  /// </summary>
  public sealed class CNETMultiEnginePool : INNEnginePool
  {
    /// <summary>
    /// What a GPU has to do in the batch in progress.
    /// </summary>
    sealed class Worker
    {
      internal CNETEnginePool Pool;
      internal double Weight;
      internal Thread Thread;
      internal readonly SemaphoreSlim Start = new(0);
      internal readonly SemaphoreSlim Done = new(0);
      internal byte[] Input;
      internal int First, Count;
      internal SubBatchOutputHandler Handler;
      internal ExceptionDispatchInfo Failure;
    }

    static int numInstances;

    readonly Worker[] workers;
    readonly int[] shares;
    int next; // GPU which comes first in the next batch
    volatile bool isDisposing;


    /// <summary>
    /// Constructor.
    /// </summary>
    /// <param name="pools">one for each GPU; will be disposed together with this object</param>
    /// <param name="weights">relative speeds of the GPUs</param>
    public CNETMultiEnginePool(CNETEnginePool[] pools, double[] weights)
    {
      workers = pools.Select((pool, i) => new Worker() { Pool = pool, Weight = weights[i] }).ToArray();
      shares = new int[pools.Length];

      // Evaluators which work at the same time (such as the two of a search) should not begin with the same GPU.
      next = (Interlocked.Increment(ref numInstances) - 1) % pools.Length;

      for (int i = 0; i < workers.Length; i++)
      {
        Worker worker = workers[i];
        worker.Thread = new Thread(() => Work(worker)) { IsBackground = true, Name = $"CNET GPU worker {i}" };
        worker.Thread.Start();
      }
    }


    #region Properties

    CNETEnginePool LargestPool => workers.MaxBy(w => w.Pool.MaxEngineBatchSize).Pool;

    public int InputElementsPerPosition => workers[0].Pool.InputElementsPerPosition;
    public int OutputElementsPerPosition => workers[0].Pool.OutputElementsPerPosition;
    public long MaxTotalOutputSize => LargestPool.MaxTotalOutputSize;
    public int MaxEngineBatchSize => LargestPool.MaxEngineBatchSize;
    public int MaxPositionsWithoutWaiting => workers.Min(w => w.Pool.MaxPositionsWithoutWaiting); // (so few positions go to a single GPU)
    public bool UseByteInputs => true;
    public string GetInputName(int index) => workers[0].Pool.GetInputName(index);
    public OutputTensorInfo[] GetOutputTensorInfo() => LargestPool.GetOutputTensorInfo();

    #endregion


    #region Shares

    /// <summary>
    /// Divides a batch among the GPUs, beginning with GPU `first`. Returns the number of GPUs which get something.
    /// </summary>
    int Divide(int totalPositions, int first, Span<int> shares)
    {
      // A run takes nearly as long with a quarter of its largest size as with one position.
      int minShare = Math.Max(1, MaxEngineBatchSize / 4);
      int numUsed = Math.Clamp(totalPositions / minShare, 1, workers.Length);

      shares.Clear();
      double weightLeft = 0;
      for (int i = 0; i < numUsed; i++)
      {
        weightLeft += workers[(first + i) % workers.Length].Weight;
      }

      int left = totalPositions;
      for (int i = 0; i < numUsed; i++)
      {
        int index = (first + i) % workers.Length;
        double weight = workers[index].Weight;
        int share = i == numUsed - 1 ? left : Math.Min(left, workers[index].Pool.PaddedBatchCapacity((int)Math.Round(left * weight / weightLeft)));
        shares[index] = share;
        left -= share;
        weightLeft -= weight;
      }
      return numUsed;
    }


    /// <inheritdoc/>
    public int PaddedBatchCapacity(int totalPositions)
    {
      if (totalPositions <= 0)
      {
        return totalPositions;
      }

      // (May be called by another thread while a batch is in progress.)
      Span<int> itsShares = stackalloc int[workers.Length];
      Divide(totalPositions, 0, itsShares);
      int capacity = 0;
      for (int i = 0; i < workers.Length; i++)
      {
        capacity += workers[i].Pool.PaddedBatchCapacity(itsShares[i]);
      }
      return capacity;
    }

    #endregion


    #region Evaluation

    void Work(Worker worker)
    {
      while (true)
      {
        worker.Start.Wait();
        if (isDisposing && worker.Handler == null) // (a batch which has begun is completed first, because somebody waits for it)
        {
          return;
        }

        try
        {
          worker.Pool.ProcessPart(worker.Input, worker.First, worker.Count, worker.Handler);
        }
        catch (Exception exception)
        {
          worker.Failure = ExceptionDispatchInfo.Capture(exception);
        }
        finally
        {
          worker.Input = null;
          worker.Handler = null;
          worker.Done.Release();
        }
      }
    }


    /// <inheritdoc/>
    public void SetInputBuffer(byte[] buffer, int numBytes)
    {
      bool isRegistered = false;
      foreach (Worker worker in workers)
      {
        isRegistered = worker.Pool.SetInputBuffer(buffer, numBytes, isRegistered);
      }
    }


    /// <summary>
    /// Evaluates a batch. The handler is called by several threads at the same time, for different positions.
    /// </summary>
    public void ProcessBytesWithHandler(byte[] input, int totalPositions, SubBatchOutputHandler handler)
    {
      Divide(totalPositions, next, shares);
      next = (next + 1) % workers.Length;

      int first = 0;
      for (int i = 0; i < workers.Length; i++)
      {
        if (shares[i] > 0)
        {
          (workers[i].Input, workers[i].First, workers[i].Count, workers[i].Handler, workers[i].Failure) = (input, first, shares[i], handler, null);
          first += shares[i];
          workers[i].Start.Release();
        }
      }

      // Always wait for all of them, because they use the buffers of this batch.
      ExceptionDispatchInfo failure = null;
      for (int i = 0; i < workers.Length; i++)
      {
        if (shares[i] > 0)
        {
          workers[i].Done.Wait();
          failure ??= workers[i].Failure;
        }
      }
      failure?.Throw();
    }


    /// <summary>
    /// Evaluates a batch. The output has the layout of a single run: one tensor after the other, for totalPositions each.
    /// </summary>
    public void ProcessBytes(byte[] input, Half[] output, int totalPositions)
      => ProcessBytesWithHandler(input, totalPositions, workers[0].Pool.CopyingHandler(output, totalPositions));


    /// <summary>
    /// Sharing GPUs with other evaluators in three steps is only possible for one GPU at a time (see DeviceExecutionGate),
    /// therefore a batch is processed in the ordinary way here.
    /// </summary>
    public bool TryPrepare<TInput>(TInput[] input, int totalPositions) where TInput : unmanaged => false;
    public void LaunchPrepared() => throw new InvalidOperationException();
    public void CompletePrepared<TInput>(TInput[] input, SubBatchOutputHandler handler, Action deviceDone) where TInput : unmanaged => throw new InvalidOperationException();

    public void Process(Half[] input, Half[] output, int totalPositions) => workers[0].Pool.Process(input, output, totalPositions);
    public void ProcessWithHandler(Half[] input, int totalPositions, SubBatchOutputHandler handler) => workers[0].Pool.ProcessWithHandler(input, totalPositions, handler);
    public void ProcessWithHandlerDirect(int totalPositions, Action<Memory<Half>> fillInput, SubBatchOutputHandler handler, Half[] fallbackBuffer)
      => workers[0].Pool.ProcessWithHandlerDirect(totalPositions, fillInput, handler, fallbackBuffer);

    #endregion


    public void Dispose()
    {
      isDisposing = true;
      foreach (Worker worker in workers)
      {
        worker.Start.Release();
      }
      foreach (Worker worker in workers)
      {
        worker.Thread.Join();
        worker.Pool.Dispose();
      }
    }

    public override string ToString() => string.Join(", ", workers.Select(w => w.Pool.ToString()));
  }
}
