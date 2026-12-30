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
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;

using Ceres.Base.OperatingSystem;

#endregion

namespace Ceres.Base.Threading
{
  /// <summary>
  /// A piece of work for WorkerTeam.
  /// </summary>
  public interface ITeamWork
  {
    /// <summary>
    /// Does the work (on a thread of the team). An exception would end the process.
    /// </summary>
    /// <param name="argument">as passed to WorkerTeam.TryGive</param>
    /// <param name="number">as passed to WorkerTeam.TryGive</param>
    void Execute(object argument, int number);
  }


  /// <summary>
  /// A small number of threads which begin with a piece of work almost immediately (well below a microsecond), shared by
  /// everything in the process which has to be done quickly in parallel.
  ///
  /// The phases of a search last only a fraction of a millisecond with a fast network. To wake up a sleeping thread takes 30 to 90
  /// microseconds, and costs the thread which does it some microseconds as well. Therefore workers without
  /// work do not sleep during such a search (see StayAwake). Each of them polls a memory location of its own. To give it work
  /// takes a single write to this location, and the workers do not get in each other's way as they would at a common queue.
  ///
  /// There is no queue at all: if no worker is available, the work is not accepted, and the caller does it itself. This way
  /// there are never more threads than processors, no matter how much work there is or how many searches are running.
  /// </summary>
  public static class WorkerTeam
  {
    /// <summary>
    /// More workers do not make a search faster (the loops of a phase have too few items).
    /// </summary>
    const int MAX_WORKERS = 16;

    /// <summary>
    /// Number of threads in the team. Because they poll while waiting, other processors should remain for other threads.
    /// </summary>
    public static readonly int NumWorkers = System.Math.Clamp(HardwareManager.MaxAvailableProcessors / 2, 1, MAX_WORKERS);

    static readonly Worker[] workers = new Worker[NumWorkers];

    // One bit for each worker. Whoever clears the bit of a worker (and only he) may give it work.
    static PaddedUInt64 awake;    // without work, polling
    static PaddedUInt64 sleeping; // without work, has to be woken up

    /// <summary>
    /// An UInt64 on a cache line of its own (compare PaddedInt32).
    /// </summary>
    [StructLayout(LayoutKind.Explicit, Size = 128)]
    struct PaddedUInt64
    {
      [FieldOffset(64)] internal ulong Value;
    }


    static WorkerTeam()
    {
      for (int i = 0; i < NumWorkers; i++)
      {
        workers[i] = new Worker(1UL << i);
        new Thread(workers[i].Run) { IsBackground = true, Name = $"WorkerTeam-{i}" }.Start();
      }
    }


    /// <summary>
    /// Gives a piece of work to a worker if one is available.
    /// </summary>
    /// <param name="work"></param>
    /// <param name="argument">passed to work.Execute</param>
    /// <param name="number">passed to work.Execute</param>
    /// <param name="mayWakeUp">if a sleeping worker may be woken up (which takes this thread some microseconds)</param>
    /// <returns>if the work was accepted (otherwise the caller has to do it)</returns>
    public static bool TryGive(ITeamWork work, object argument = null, int number = 0, bool mayWakeUp = true)
    {
      if (TryTake(ref awake.Value, out Worker worker))
      {
        worker.Give(work, argument, number);
        return true;
      }
      else if (mayWakeUp && TryTake(ref sleeping.Value, out worker))
      {
        worker.Give(work, argument, number);
        worker.WakeUp();
        return true;
      }
      return false;
    }


    /// <summary>
    /// Until the returned object is disposed, workers without work stay awake for longer than the
    /// pauses between the phases of a search with a fast network (otherwise only very briefly).
    /// </summary>
    /// <param name="condition">if false, this has no effect</param>
    public static StayAwakeScope StayAwake(bool condition = true) => new(condition);

    static int numStayAwake;

    public readonly struct StayAwakeScope : IDisposable
    {
      readonly int count;

      internal StayAwakeScope(bool condition)
      {
        count = condition ? 1 : 0;
        Interlocked.Add(ref numStayAwake, count);
      }

      public void Dispose() => Interlocked.Add(ref numStayAwake, -count);
    }


    /// <summary>
    /// If any worker is without work and awake.
    /// </summary>
    public static bool AnyAwake => Volatile.Read(ref awake.Value) != 0;


    static bool TryTake(ref ulong set, out Worker worker)
    {
      for (ulong mask = Volatile.Read(ref set); mask != 0; mask = Volatile.Read(ref set))
      {
        int index = BitOperations.TrailingZeroCount(mask);
        ulong bit = 1UL << index;
        if ((Interlocked.And(ref set, ~bit) & bit) != 0)
        {
          worker = workers[index];
          return true;
        }
      }
      worker = null;
      return false;
    }


    sealed class Worker
    {
      // The work given to this worker (written last), and its arguments
      ITeamWork work;
      object argument;
      int number;

      /// <summary>
      /// Makes the objects so large that what one worker polls is never on the same cache line as the fields of another one.
      /// </summary>
      [StructLayout(LayoutKind.Sequential, Size = 256)]
      struct Padding { }
      readonly Padding padding;

      // How long a worker without work polls before it falls asleep
      static readonly long POLLING_TICKS = Stopwatch.Frequency / 10_000;
      static readonly long POLLING_TICKS_STAY_AWAKE = Stopwatch.Frequency / 500;

      readonly ulong bit;
      readonly SemaphoreSlim wakeUp = new(0);


      internal Worker(ulong bit) => this.bit = bit;


      internal void Give(ITeamWork work, object argument, int number)
      {
        this.argument = argument;
        this.number = number;
        Volatile.Write(ref this.work, work);
      }

      internal void WakeUp() => wakeUp.Release();


      internal void Run()
      {
        while (true)
        {
          Interlocked.Or(ref awake.Value, bit);
          ITeamWork given = WaitForWork();
          object givenArgument = argument;
          argument = null;
          work = null;
          given.Execute(givenArgument, number);
        }
      }


      ITeamWork WaitForWork()
      {
        const int POLLS_PER_CHECK = 128;

        long start = Stopwatch.GetTimestamp();
        for (int i = 1; ; i++)
        {
          ITeamWork given = Volatile.Read(ref work);
          if (given != null)
          {
            return given;
          }
          Thread.SpinWait(1);

          if (i % POLLS_PER_CHECK == 0)
          {
            // (Lets others run if there are more threads than processors.)
            Thread.Yield();
            long maxTicks = Volatile.Read(ref numStayAwake) > 0 ? POLLING_TICKS_STAY_AWAKE : POLLING_TICKS;
            if (Stopwatch.GetTimestamp() - start > maxTicks
             && (Interlocked.And(ref awake.Value, ~bit) & bit) != 0) // otherwise work is just being given
            {
              Interlocked.Or(ref sleeping.Value, bit);
              wakeUp.Wait();
              return Volatile.Read(ref work);
            }
          }
        }
      }
    }
  }


  /// <summary>
  /// Pieces of work of the same kind which are given to the WorkerTeam one by one (possibly from within
  /// others of the same group), and whose completion can be awaited together.
  ///
  /// What the team does not accept because no worker is available is done as soon as a
  /// piece of the same group is finished, at the latest by the thread which waits for completion.
  ///
  /// An exception in a piece done by the team ends the process. It is not passed on to the waiting thread, because
  /// this might wait forever: other pieces could depend on something the failed one did not release.
  /// </summary>
  public sealed class WorkerTeamGroup : ITeamWork
  {
    readonly Action<object, int> action;
    readonly ConcurrentQueue<(object argument, int number)> notAccepted = new();
    PaddedInt32 numPending;


    /// <param name="action">does a piece of work, given its argument and number</param>
    public WorkerTeamGroup(Action<object, int> action) => this.action = action;


    /// <summary>
    /// Has a piece of work done by some other thread.
    /// </summary>
    public void Give(object argument, int number)
    {
      Interlocked.Increment(ref numPending.Value);
      if (!WorkerTeam.TryGive(this, argument, number))
      {
        notAccepted.Enqueue((argument, number));
      }
    }


    /// <summary>
    /// Waits until everything is done which was given to the group (and participates if possible).
    /// </summary>
    public void WaitAll()
    {
      SpinWait spinner = new();
      while (Volatile.Read(ref numPending.Value) != 0)
      {
        if (notAccepted.TryDequeue(out (object argument, int number) piece))
        {
          Do(piece.argument, piece.number);
        }
        else
        {
          spinner.SpinOnce(sleep1Threshold: -1);
        }
      }
    }


    void ITeamWork.Execute(object argument, int number)
    {
      Do(argument, number);
      while (notAccepted.TryDequeue(out (object argument, int number) piece))
      {
        Do(piece.argument, piece.number);
      }
    }


    void Do(object argument, int number)
    {
      action(argument, number);
      Interlocked.Decrement(ref numPending.Value);
    }
  }
}
