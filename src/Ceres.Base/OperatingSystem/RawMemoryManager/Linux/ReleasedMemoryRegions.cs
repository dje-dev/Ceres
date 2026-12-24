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
using System.Threading;

#endregion

namespace Ceres.Base.OperatingSystem
{
  /// <summary>
  /// A region of virtual address space, of which the first part is already accessible.
  /// </summary>
  internal readonly record struct MemoryRegion(IntPtr Address, long NumBytesReserved, long NumBytesAllocated);


  /// <summary>
  /// Keeps small regions of address space which are no longer used, to be handed out again when
  /// another region of the same size is reserved. All content reads as zeros (exactly as if newly reserved)
  /// and no physical memory is occupied in the meantime.
  ///
  /// The purpose is to avoid mapping and unmapping memory whenever a graph is created for a very short search.
  /// Besides being slow relative to the search of a single node, the kernel executes these operations
  /// only one at a time per process, which almost entirely prevented games played in parallel from
  /// making progress concurrently.
  /// </summary>
  internal static class ReleasedMemoryRegions
  {
    /// <summary>
    /// Larger regions belong to graphs of longer searches, for which the cost does not matter.
    /// </summary>
    const long MAX_BYTES_PER_REGION = 32L * 1024 * 1024;

    /// <summary>
    /// Maximum number of regions kept (each search graph uses about six).
    /// </summary>
    const int MAX_REGIONS = 1024;

    /// <summary>
    /// The regions available, by size. Usually a thread takes back what it released itself, which a ConcurrentBag does without contention.
    /// </summary>
    static readonly ConcurrentDictionary<long, ConcurrentBag<MemoryRegion>> regionsBySize = new();

    static int numRegions;


    /// <summary>
    /// Offers a region to be kept for later use. The caller must already have discarded its content.
    /// </summary>
    /// <param name="region"></param>
    /// <returns>if accepted (otherwise the caller remains responsible for unmapping the region)</returns>
    internal static bool TryAdd(MemoryRegion region)
    {
      if (region.NumBytesReserved > MAX_BYTES_PER_REGION)
      {
        return false;
      }

      if (Interlocked.Increment(ref numRegions) > MAX_REGIONS)
      {
        Interlocked.Decrement(ref numRegions);
        return false;
      }

      regionsBySize.GetOrAdd(region.NumBytesReserved, static _ => []).Add(region);
      return true;
    }


    /// <summary>
    /// Returns a region of exactly the specified size, if one is available.
    /// </summary>
    /// <param name="numBytesReserved"></param>
    /// <param name="region"></param>
    /// <returns></returns>
    internal static bool TryTake(long numBytesReserved, out MemoryRegion region)
    {
      if (regionsBySize.TryGetValue(numBytesReserved, out ConcurrentBag<MemoryRegion> regions) && regions.TryTake(out region))
      {
        Interlocked.Decrement(ref numRegions);
        Debug.Assert(ContentIsZero(region), "Memory was modified after having been released.");
        return true;
      }

      region = default;
      return false;
    }


    static unsafe bool ContentIsZero(MemoryRegion region)
      => !new ReadOnlySpan<byte>((void*)region.Address, (int)region.NumBytesAllocated).ContainsAnyExcept((byte)0);
  }
}
