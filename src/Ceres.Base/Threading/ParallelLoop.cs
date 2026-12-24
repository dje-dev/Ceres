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
using System.Diagnostics;
using System.Threading;

#endregion

namespace Ceres.Base.Threading
{
  /// <summary>
  /// A loop over a range of indices shared by the calling thread and some helpers from the thread pool,
  /// used internally by ParallelUtils.For and ParallelUtils.ForRange.
  ///
  /// This does the same as Parallel.For but without allocating any memory. Parallel.For creates
  /// several objects per participating thread every time, which adds up because the search
  /// executes multiple (very short) loops for every batch.
  ///
  /// Each participant repeatedly claims the next chunk of indices until none are left.
  /// The caller returns as soon as all iterations are complete. In particular it does not wait for helpers
  /// not yet started by the thread pool, hence a loop always completes even if no pool thread is available
  /// (such as with nested loops). A helper which starts too late finds nothing left to do.
  ///
  /// The objects are recycled, but only after every participant (including late helpers) is finished with them.
  /// </summary>
  internal sealed class ParallelLoop : IThreadPoolWorkItem
  {
    // Description of the loop. Exactly one of the two types of body is not null.
    private int fromInclusive;
    private int numItems;
    private int chunkSize;
    private Action<int> itemBody;
    private Action<int, int> rangeBody;

    /// <summary>
    /// First exception thrown by the body (if any).
    /// </summary>
    private Exception exception;

    /// <summary>
    /// Offset of the next item to be claimed (beyond numItems if there are none left).
    /// </summary>
    private PaddedInt32 nextItem;

    /// <summary>
    /// Number of items which were completed (updated by each participant only once, when it runs out of work).
    /// </summary>
    private PaddedInt32 numItemsCompleted;

    /// <summary>
    /// Number of participants (the caller and all helpers) which might still access this object.
    /// </summary>
    private PaddedInt32 numParticipants;

    private readonly ManualResetEventSlim allItemsCompleted = new();


    /// <summary>
    /// Executes a loop, returning when all iterations are complete.
    /// Any exception thrown by the body is rethrown within an AggregateException (as does Parallel.For).
    /// </summary>
    /// <param name="fromInclusive"></param>
    /// <param name="toExclusive"></param>
    /// <param name="chunkSize">number of consecutive items claimed at a time by a thread</param>
    /// <param name="maxThreads">maximum number of threads used (including the calling thread)</param>
    /// <param name="itemBody">body to be called with each index (null if rangeBody is specified)</param>
    /// <param name="rangeBody">body to be called with inclusive start and exclusive end of each chunk (null if itemBody is specified)</param>
    public static void Run(int fromInclusive, int toExclusive, int chunkSize, int maxThreads,
                           Action<int> itemBody, Action<int, int> rangeBody)
    {
      Debug.Assert((itemBody == null) != (rangeBody == null));
      Debug.Assert(chunkSize > 0 && (long)toExclusive - fromInclusive + (long)chunkSize * maxThreads <= int.MaxValue);

      ParallelLoop loop = TakeIdleLoop() ?? new ParallelLoop();
      loop.fromInclusive = fromInclusive;
      loop.numItems = toExclusive - fromInclusive;
      loop.chunkSize = chunkSize;
      loop.itemBody = itemBody;
      loop.rangeBody = rangeBody;
      loop.exception = null;
      loop.nextItem.Value = 0;
      loop.numItemsCompleted.Value = 0;
      loop.numParticipants.Value = maxThreads;
      loop.allItemsCompleted.Reset();

      for (int i = 1; i < maxThreads; i++)
      {
        ThreadPool.UnsafeQueueUserWorkItem(loop, preferLocal: false);
      }

      loop.ExecuteChunks();
      loop.allItemsCompleted.Wait();

      // The bodies are no longer needed (late helpers do not get to use them), so do not keep alive what they refer to.
      Exception thrownException = loop.exception;
      loop.itemBody = null;
      loop.rangeBody = null;
      loop.exception = null;
      loop.EndParticipation();

      if (thrownException != null)
      {
        throw new AggregateException(thrownException);
      }
    }


    /// <summary>
    /// Entry point for the helpers.
    /// </summary>
    void IThreadPoolWorkItem.Execute()
    {
      ExecuteChunks();
      EndParticipation();
    }


    /// <summary>
    /// Claims and executes chunks until there are none left.
    /// </summary>
    private void ExecuteChunks()
    {
      int numCompletedHere = 0;
      while (true)
      {
        int start = Interlocked.Add(ref nextItem.Value, chunkSize) - chunkSize;
        if (start >= numItems)
        {
          break;
        }

        int end = System.Math.Min(start + chunkSize, numItems);
        if (Volatile.Read(ref exception) == null) // otherwise just skip whatever remains
        {
          try
          {
            ExecuteBody(fromInclusive + start, fromInclusive + end);
          }
          catch (Exception e)
          {
            Interlocked.CompareExchange(ref exception, e, null);
          }
        }
        numCompletedHere += end - start;
      }

      // Every item is claimed (and thus counted) by exactly one participant, so exactly one of them reaches the total.
      if (numCompletedHere > 0 && Interlocked.Add(ref numItemsCompleted.Value, numCompletedHere) == numItems)
      {
        allItemsCompleted.Set();
      }
    }


    private void ExecuteBody(int start, int end)
    {
      if (rangeBody != null)
      {
        rangeBody(start, end);
      }
      else
      {
        Action<int> body = itemBody;
        for (int i = start; i < end; i++)
        {
          body(i);
        }
      }
    }


    #region Recycling

    /// <summary>
    /// Loop objects available for reuse. Normally only a few exist, one for each loop executing at the same time.
    /// </summary>
    private static readonly ParallelLoop[] idleLoops = new ParallelLoop[64];


    private static ParallelLoop TakeIdleLoop()
    {
      for (int i = 0; i < idleLoops.Length; i++)
      {
        if (Volatile.Read(ref idleLoops[i]) != null)
        {
          ParallelLoop loop = Interlocked.Exchange(ref idleLoops[i], null);
          if (loop != null)
          {
            return loop;
          }
        }
      }
      return null;
    }


    /// <summary>
    /// Called by each participant when it no longer needs this object, the last of them makes it available for reuse.
    /// </summary>
    private void EndParticipation()
    {
      if (Interlocked.Decrement(ref numParticipants.Value) == 0)
      {
        for (int i = 0; i < idleLoops.Length; i++)
        {
          if (Volatile.Read(ref idleLoops[i]) == null && Interlocked.CompareExchange(ref idleLoops[i], this, null) == null)
          {
            return;
          }
        }
      }
    }

    #endregion
  }
}
