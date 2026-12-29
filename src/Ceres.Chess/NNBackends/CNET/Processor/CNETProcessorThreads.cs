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
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Threading;

#endregion

namespace Ceres.Chess.NNBackends.CNET.Processor
{
  /// <summary>
  /// The threads with which nets are calculated on the processor. All evaluators of the process share them
  /// and use them one after the other. The thread which asks for a calculation takes part in it as number 0.
  /// A small batch needs only some of them; the others stay asleep, so that they do not take cores away from
  /// those which have work.
  ///
  /// After a calculation the threads look out for the next one for a moment, because a search usually has it
  /// soon, and then sleep. They are started like a tree: number i starts 2 i + 1 and 2 i + 2. (One thread
  /// would need milliseconds to wake 64.)
  /// </summary>
  internal sealed class CNETProcessorThreads
  {
    /// <summary>
    /// How long a thread waits actively before it sleeps.
    /// </summary>
    const double SECONDS_ACTIVE = 200E-6;

    internal readonly int NumThreads;

    // For each thread: how often it was started, whether it sleeps, and what wakes it. The numbers of
    // different threads are in different cache lines, because each thread looks at its own ones all the time
    // while it waits.
    const int STRIDE = 256 / sizeof(int), IS_SLEEPING = STRIDE / 2;
    readonly int[] states;
    readonly SemaphoreSlim[] wake;

    readonly Lock runLock = new();
    readonly ManualResetEventSlim allDone = new(false);

    Action<int> action;
    int numTakingPart;
    int numBusy;
    Exception failure;

    static readonly Dictionary<int, CNETProcessorThreads> instances = new();


    CNETProcessorThreads(int numThreads)
    {
      NumThreads = numThreads;
      states = new int[(numThreads + 1) * STRIDE];
      wake = Enumerable.Range(0, numThreads).Select(_ => new SemaphoreSlim(0)).ToArray();
      for (int i = 1; i < numThreads; i++)
      {
        int id = i;
        new Thread(() => Work(id)) { IsBackground = true, Name = $"CNET processor {id}" }.Start();
      }
    }


    /// <summary>
    /// The threads for evaluators which want this number of them.
    /// </summary>
    internal static CNETProcessorThreads Get(int numThreads)
    {
      lock (instances)
      {
        return instances.TryGetValue(numThreads, out CNETProcessorThreads threads) ? threads : instances[numThreads] = new CNETProcessorThreads(numThreads);
      }
    }


    /// <summary>
    /// Number of threads which a core can run at the same time (hyperthreading).
    /// </summary>
    internal static int ThreadsPerCore
    {
      get
      {
        const int TOPOLOGY_LEAF = 0xB, FEATURES_LEAF = 7, HYBRID_BIT = 15;
        const int FIRST_LEAF_AMD = unchecked((int)0x80000000), CORE_LEAF_AMD = unchecked((int)0x8000001E);

        if (!X86Base.IsSupported)
        {
          return 1;
        }

        int threads = 1;
        if ((uint)X86Base.CpuId(FIRST_LEAF_AMD, 0).Eax >= unchecked((uint)CORE_LEAF_AMD))
        {
          threads = (X86Base.CpuId(CORE_LEAF_AMD, 0).Ebx >> 8 & 0xFF) + 1;
        }
        else if (X86Base.CpuId(0, 0).Eax >= TOPOLOGY_LEAF)
        {
          // Of Intel's processors with two kinds of cores only the fast half counts, because the threads of a
          // team wait for the slowest.
          bool twoKindsOfCores = (X86Base.CpuId(FEATURES_LEAF, 0).Edx >> HYBRID_BIT & 1) == 1;
          threads = twoKindsOfCores ? 2 : X86Base.CpuId(TOPOLOGY_LEAF, 0).Ebx & 0xFFFF;
        }
        return Math.Clamp(threads, 1, 2);
      }
    }


    /// <summary>
    /// Lets the first threads (as many as wanted) execute an action with their numbers, and returns when all
    /// have finished.
    /// </summary>
    internal void Run(Action<int> work, int numThreads)
    {
      lock (runLock)
      {
        failure = null;
        action = work;
        numTakingPart = numThreads;
        Volatile.Write(ref numBusy, numThreads);
        StartNext(0);

        Execute(0);
        if (!WaitActively(() => Volatile.Read(ref numBusy) == 0))
        {
          // (In a loop, because the signal can still come from the run before, whose last thread was
          // interrupted before it gave it.)
          allDone.Reset();
          while (Volatile.Read(ref numBusy) != 0)
          {
            allDone.Wait();
            allDone.Reset();
          }
        }
        if (failure != null)
        {
          throw new Exception("Calculation of a net on the processor failed: " + failure.Message, failure);
        }
      }
    }


    void Execute(int id)
    {
      try
      {
        action(id);
      }
      catch (Exception e)
      {
        failure = e;
      }

      if (Interlocked.Decrement(ref numBusy) == 0)
      {
        allDone.Set();
      }
    }


    #region Places on Windows

    /// <summary>
    /// Environment variable which switches the hints off if it is 0.
    /// </summary>
    const string PLACES_VARIABLE = "CERES_PROCESSOR_PLACES";

    static readonly bool suggestCores = CanSuggestCores();


    /// <summary>
    /// If the number of a processor means the same for Windows and for this process.
    /// </summary>
    static bool CanSuggestCores()
    {
      int numProcessors = Environment.ProcessorCount;
      if (!OperatingSystem.IsWindows() || numProcessors > 64 || Environment.GetEnvironmentVariable(PLACES_VARIABLE) == "0")
      {
        return false;
      }

      try
      {
        // Not if somebody has limited this process to some of the processors.
        using Process process = Process.GetCurrentProcess();
        return (ulong)process.ProcessorAffinity == ulong.MaxValue >> (64 - numProcessors);
      }
      catch (Exception)
      {
        return false;
      }
    }


    /// <summary>
    /// Suggests a core to Windows for the calling thread: first a core of its own for each thread, then the
    /// second place of each core. Otherwise Windows moves the threads around and sometimes puts two on one
    /// core while others are idle. It is only a hint: if another program uses this core, Windows takes
    /// another one.
    /// </summary>
    static void SuggestCore(int id)
    {
      if (!suggestCores)
      {
        return;
      }

      // The places of a core have numbers one after the other.
      int threadsPerCore = ThreadsPerCore;
      int numCores = Environment.ProcessorCount / threadsPerCore;
      int place = id < numCores ? id * threadsPerCore : (id - numCores) * threadsPerCore + 1;
      if (place < Environment.ProcessorCount)
      {
        SetThreadIdealProcessor(GetCurrentThread(), (uint)place);
      }
    }

    [DllImport("kernel32")] static extern IntPtr GetCurrentThread();
    [DllImport("kernel32")] static extern uint SetThreadIdealProcessor(IntPtr thread, uint processor);

    #endregion


    void Work(int id)
    {
      SuggestCore(id);

      int numStartsSeen = 0;
      bool IsStarted() => Volatile.Read(ref states[id * STRIDE]) != numStartsSeen;

      while (true)
      {
        // (In a loop, because a thread can be woken late, when it has already noticed the start by itself and
        // finished its part.)
        while (!WaitActively(IsStarted))
        {
          // Either this thread sees the start after it has said that it sleeps, or the one which starts it
          // sees that it sleeps.
          Interlocked.Exchange(ref states[id * STRIDE + IS_SLEEPING], 1);
          if (!IsStarted() || Interlocked.Exchange(ref states[id * STRIDE + IS_SLEEPING], 0) == 0)
          {
            wake[id].Wait();
          }
        }

        numStartsSeen++; // (all which take part have to finish before the next calculation begins)
        StartNext(id);
        Execute(id);
      }
    }


    void StartNext(int id)
    {
      for (int i = 2 * id + 1; i <= 2 * id + 2 && i < numTakingPart; i++)
      {
        Interlocked.Increment(ref states[i * STRIDE]);
        if (Interlocked.Exchange(ref states[i * STRIDE + IS_SLEEPING], 0) == 1)
        {
          wake[i].Release();
        }
      }
    }


    /// <summary>
    /// Waits until a condition is true, but not for long. Returns whether it is true.
    /// </summary>
    static bool WaitActively(Func<bool> condition)
    {
      const int CHECKS_PER_LOOK_AT_THE_CLOCK = 32, PAUSE = 8;

      long start = Stopwatch.GetTimestamp();
      do
      {
        for (int i = 0; i < CHECKS_PER_LOOK_AT_THE_CLOCK; i++)
        {
          if (condition())
          {
            return true;
          }
          Thread.SpinWait(PAUSE);
        }
      }
      while (Stopwatch.GetElapsedTime(start).TotalSeconds < SECONDS_ACTIVE);
      return condition();
    }
  }
}
