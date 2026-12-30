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
  /// A loop over a range of indices shared by the calling thread and some helpers from the WorkerTeam,
  /// used internally by ParallelUtils.For and ParallelUtils.ForRange.
  ///
  /// This does the same as Parallel.For but without allocating any memory, and it is much faster if the loop is
  /// very short, because the helpers begin almost immediately. (The search executes several such loops for every batch.)
  ///
  /// Each participant repeatedly claims the next chunk of indices until none are left.
  /// Helpers are not needed for the loop to complete. If no (or not enough) workers are available at the beginning,
  /// the participants try again to get some after every chunk.
  ///
  /// The objects are recycled, but only after every participant (including late helpers) is finished with them.
  /// </summary>
  internal sealed class ParallelLoop : ITeamWork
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

    /// <summary>
    /// How many helpers would still be welcome.
    /// </summary>
    private PaddedInt32 numHelpersWanted;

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
      loop.numParticipants.Value = 1;
      loop.numHelpersWanted.Value = maxThreads - 1;
      loop.allItemsCompleted.Reset();

      loop.GetHelpers();
      loop.ExecuteChunks();
      loop.WaitUntilCompleted();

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
    void ITeamWork.Execute(object argument, int number)
    {
      GetHelpers();
      ExecuteChunks();
      EndParticipation();
    }


    /// <summary>
    /// Asks workers of the team to participate, as many as are wanted and available.
    /// At most one sleeping worker is woken up, because this takes time. (It will then wake up the next one.)
    /// </summary>
    private void GetHelpers()
    {
      bool mayWakeUp = true;
      while (Volatile.Read(ref numHelpersWanted.Value) > 0 && Volatile.Read(ref nextItem.Value) < numItems)
      {
        if (Interlocked.Decrement(ref numHelpersWanted.Value) < 0)
        {
          Interlocked.Increment(ref numHelpersWanted.Value);
          return;
        }

        bool wakesUp = !WorkerTeam.AnyAwake;
        Interlocked.Increment(ref numParticipants.Value);
        if (!WorkerTeam.TryGive(this, mayWakeUp: mayWakeUp))
        {
          EndParticipation(); // (never the last one, because the caller of this method participates)
          Interlocked.Increment(ref numHelpersWanted.Value);
          return;
        }
        mayWakeUp &= !wakesUp;
      }
    }


    /// <summary>
    /// Waits until the other participants have finished their last chunks. This is normally a matter of microseconds.
    /// </summary>
    private void WaitUntilCompleted()
    {
      const int MAX_POLLS = 1000;
      for (int i = 0; Volatile.Read(ref numItemsCompleted.Value) != numItems; i++)
      {
        if (i == MAX_POLLS)
        {
          allItemsCompleted.Wait();
          return;
        }
        Thread.SpinWait(1);
      }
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

        if (Volatile.Read(ref numHelpersWanted.Value) > 0 && WorkerTeam.AnyAwake)
        {
          GetHelpers();
        }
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
