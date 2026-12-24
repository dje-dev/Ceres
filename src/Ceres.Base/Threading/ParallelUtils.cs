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
using System.Threading.Tasks;
using Ceres.Base.OperatingSystem;

#endregion

namespace Ceres.Base.Threading
{
  /// <summary>
  /// Various static helper methods for functions such as 
  /// calculating optimal number of threads for work.
  /// </summary>
  public static class ParallelUtils
  {
  
    // Reuse ParallelOptions objects if possible to reduce GC pressure
    const int MAX_CACHED_OPTIONS = 256;
    static ParallelOptions[] cachedOptions = new ParallelOptions[MAX_CACHED_OPTIONS];


    /// <summary>
    /// Returns a ParallelOptions object customized for necessary number of threads
    /// to process a set of items, assuming a specified optimal number of items per thread.
    /// </summary>
    /// <param name="numItems"></param>
    /// <param name="optimalItemsPerThread"></param>
    /// <returns></returns>
    public static ParallelOptions ParallelOptions(int numItems, int optimalItemsPerThread)
      => ParallelOptionsForMaxThreads(CalcMaxParallelism(numItems, optimalItemsPerThread));


    /// <summary>
    /// Returns a ParallelOptions object with the specified maximum degree of parallelism,
    /// reusing a cached instance if one is available for that thread count.
    /// </summary>
    /// <param name="maxThreads"></param>
    /// <returns></returns>
    public static ParallelOptions ParallelOptionsForMaxThreads(int maxThreads)
    {
      if (maxThreads >= MAX_CACHED_OPTIONS)
      {
        return new ParallelOptions() { MaxDegreeOfParallelism = maxThreads };
      }
      else if (cachedOptions[maxThreads] != null)
      {
        return cachedOptions[maxThreads];
      }
      else
      {
        return cachedOptions[maxThreads] = new ParallelOptions() { MaxDegreeOfParallelism = maxThreads };
      }
    }


    /// <summary>
    /// Executes a loop body over the half-open range [fromInclusive, toExclusive),
    /// in parallel only if the item count justifies more than one thread
    /// (see CalcMaxParallelism), otherwise serially on the calling thread.
    ///
    /// Has the same semantics as Parallel.For, but does not allocate any memory (see ParallelLoop)
    /// and has no setup cost if executed serially (which would be substantial relative to the work
    /// when batches are small).
    /// </summary>
    /// <param name="fromInclusive"></param>
    /// <param name="toExclusive"></param>
    /// <param name="optimalItemsPerThread"></param>
    /// <param name="body"></param>
    /// <param name="maxParallelism">optionally an upper bound on the number of threads used</param>
    public static void For(int fromInclusive, int toExclusive, int optimalItemsPerThread, Action<int> body,
                           int maxParallelism = int.MaxValue)
    {
      int numItems = toExclusive - fromInclusive;
      int maxThreads = System.Math.Min(CalcMaxParallelism(numItems, optimalItemsPerThread), maxParallelism);
      if (maxThreads <= 1)
      {
        for (int i = fromInclusive; i < toExclusive; i++)
        {
          body(i);
        }
      }
      else
      {
        ParallelLoop.Run(fromInclusive, toExclusive, DefaultChunkSize(numItems, maxThreads), maxThreads, body, null);
      }
    }


    /// <summary>
    /// Executes a body over contiguous subranges partitioning [fromInclusive, toExclusive),
    /// in parallel only if the item count justifies more than one thread
    /// (see CalcMaxParallelism), otherwise as a single serial call on the calling thread.
    ///
    /// As with For, no memory is allocated.
    /// </summary>
    /// <param name="fromInclusive"></param>
    /// <param name="toExclusive"></param>
    /// <param name="optimalItemsPerThread"></param>
    /// <param name="rangeBody">action accepting the inclusive start and exclusive end of a subrange</param>
    /// <param name="maxParallelism">optionally an upper bound on the number of threads used</param>
    /// <param name="rangeSize">optionally the size of the subranges (if executed in parallel)</param>
    public static void ForRange(int fromInclusive, int toExclusive, int optimalItemsPerThread, Action<int, int> rangeBody,
                                int maxParallelism = int.MaxValue, int? rangeSize = null)
    {
      int numItems = toExclusive - fromInclusive;
      int maxThreads = System.Math.Min(CalcMaxParallelism(numItems, optimalItemsPerThread), maxParallelism);
      if (maxThreads <= 1)
      {
        if (numItems > 0)
        {
          rangeBody(fromInclusive, toExclusive);
        }
      }
      else
      {
        ParallelLoop.Run(fromInclusive, toExclusive, rangeSize ?? DefaultChunkSize(numItems, maxThreads), maxThreads, null, rangeBody);
      }
    }


    /// <summary>
    /// Number of consecutive items assigned to a thread at a time. The several chunks per thread
    /// balance the load if some threads start late or some items take longer.
    /// </summary>
    static int DefaultChunkSize(int numItems, int numThreads)
    {
      const int CHUNKS_PER_THREAD = 4;
      return System.Math.Max(1, numItems / (numThreads * CHUNKS_PER_THREAD));
    }


    public static int CalcMaxParallelism(int numItems, int optimalItemsPerThread)
    {
      if (numItems < optimalItemsPerThread + optimalItemsPerThread / 2)
      {
        return 1;
      }

      return System.Math.Min(HardwareManager.MaxAvailableProcessors, numItems / optimalItemsPerThread);
    }


    /// <summary>
    /// 
    /// TODO: Tune this further.
    /// </summary>
    /// <param name="numBatchItems"></param>
    /// <param name="targetNumItemsPerThread"></param>
    /// <returns></returns>
    static int CalcNumThreadsForBatch(int numBatchItems, int targetNumItemsPerThread)
    {
      int numProcessors = HardwareManager.MaxAvailableProcessors;

      int idealNumThreads = 1 + (numBatchItems / targetNumItemsPerThread);

      // Try to leave a small number of processors not involved in this task
      if (numProcessors <= 6)
      {
        idealNumThreads = System.Math.Min(idealNumThreads, numProcessors - 1); // If <=6 processors, leave 1 unused
      }
      else
      {
        idealNumThreads = System.Math.Min(idealNumThreads, numProcessors - 2); // if >6 processors, leave 2 unused
      }

      // Final check:  can't have less than one processor!
      if (idealNumThreads <= 1)
      {
        idealNumThreads = 1;
      }

      return idealNumThreads;
    }

  }
}
