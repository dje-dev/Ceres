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
using System.Collections;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

using Ceres.Base.OperatingSystem;

using Line = Ceres.Base.DataTypes.ConcurrentDictionaryFlatLine;

#endregion

namespace Ceres.Base.DataTypes;

/// <summary>
/// One cache line of a ConcurrentDictionaryFlat: up to 5 entries and the lock protecting them.
///
/// This must not be nested within the dictionary, because a type nested in a generic class is itself generic
/// and Marshal.SizeOf (used by the Windows memory manager) throws an exception for generic types.
/// </summary>
[StructLayout(LayoutKind.Sequential, Size = 64)]
internal unsafe struct ConcurrentDictionaryFlatLine
{
  public const int SlotsPerLine = 5;

  public fixed ulong Keys[SlotsPerLine];
  public fixed int Values[SlotsPerLine]; // zero if slot empty; slots are filled in order
  public int LockState;                  // nonzero if locked
}


/// <summary>
/// A concurrent hash map from 8 byte keys to nonzero 4 byte values designed for tables so large that
/// lookup cost is dominated by memory latency (such as the transposition table of a large search graph).
///
/// Entries live in unmanaged memory in lines of 64 bytes, each holding up to 5 entries (complete key and
/// value) and the lock protecting it. A lookup therefore normally touches a single cache line whose
/// address follows directly from the key, so that:
///   - there is one cache miss per lookup rather than a chain of dependent ones, and
///   - the caller can prefetch the line (see HomeAddress) as soon as the key is known.
///
/// Growth is by extendible hashing: the table consists of segments (256 KB) located via a small directory,
/// and a segment which becomes full is split without disturbing the others. There are no stop-the-world
/// resize pauses; only operations on the segment being split have to wait (some tens of microseconds).
///
/// Within a segment an entry is stored in its home line or, if that is full, in the first line after it
/// having room. Since entries are never removed (other than all at once by Clear) a search can stop at the
/// first line which is not full.
/// </summary>
public sealed unsafe class ConcurrentDictionaryFlat<TKey, TValue> : IConcurrentDictionary<TKey, TValue>, IDisposable
  where TKey : unmanaged, IEquatable<TKey>
  where TValue : unmanaged
{
  const int SlotsPerLine = Line.SlotsPerLine;
  const int LinesPerSegment = 4096;

  /// <summary>
  /// The last lines of a segment are nobody's home line, being reserved for overflow from those before them.
  /// Lines are always locked in ascending order, which (there being no wraparound) excludes deadlock.
  /// </summary>
  const int OverflowLinesPerSegment = 64;
  const int HomeLinesPerSegment = LinesPerSegment - OverflowLinesPerSegment;

  /// <summary>
  /// Number of entries at which a segment is split (75% of its slots).
  /// </summary>
  const int MaxEntriesPerSegment = LinesPerSegment * SlotsPerLine * 3 / 4;

  /// <summary>
  /// Typical number of entries per segment assumed when converting an expected number of entries
  /// into an initial number of segments.
  /// </summary>
  const int TypicalEntriesPerSegment = LinesPerSegment * SlotsPerLine * 55 / 100;

  /// <summary>
  /// The number of entries in each segment is maintained by sampling (one in this many insertions,
  /// chosen by hash) because the counters are shared between processors and expensive to update.
  /// </summary>
  const int CountSamplingInterval = 8;


  struct SegmentInfo
  {
    public int LocalDepth;
    public int SampledCount;
  }


  readonly MemoryBufferOS<Line> memory;
  readonly Line* lines;
  readonly int maxSegments;
  readonly Lock allocationLock = new();
  readonly Lock directoryLock = new();

  /// <summary>
  /// Segment index for each value of the low order hash bits (length always a power of 2).
  /// </summary>
  int[] directory;
  int globalDepth;

  /// <summary>
  /// Information about the segments, allocated in blocks as segments are created. The blocks are small because
  /// most dictionaries only ever have a few segments (and one is created for every new search graph).
  /// </summary>
  readonly SegmentInfo[][] segmentInfoBlocks;
  const int SegmentInfosPerBlock = 256;

  int numSegments;
  bool disposed;


  /// <summary>
  /// Constructor.
  /// </summary>
  /// <param name="capacity">expected number of entries (determines initial size only)</param>
  /// <param name="maxEntries">upper limit on number of entries (determines only the address space reserved)</param>
  public ConcurrentDictionaryFlat(long capacity, long maxEntries)
  {
    if (sizeof(TKey) != sizeof(ulong) || sizeof(TValue) != sizeof(int) || sizeof(Line) != 64)
    {
      throw new NotSupportedException("ConcurrentDictionaryFlat requires 8 byte keys and 4 byte values.");
    }

    // Just after being split segments may be little more than a third full.
    // The few extra segments are sufficient for small dictionaries, since segments less than half full are never split.
    maxEntries = System.Math.Max(maxEntries, capacity);
    maxSegments = (int)(maxEntries / (MaxEntriesPerSegment / 4)) + 8;
    memory = new MemoryBufferOS<Line>((long)maxSegments * LinesPerSegment, false, null, false, true);
    lines = (Line*)memory.RawMemory;
    segmentInfoBlocks = new SegmentInfo[maxSegments / SegmentInfosPerBlock + 1][];

    globalDepth = 0;
    while (((long)TypicalEntriesPerSegment << globalDepth) < capacity && (1L << (globalDepth + 1)) < maxSegments)
    {
      globalDepth++;
    }

    int[] initialDirectory = new int[1 << globalDepth];
    for (int i = 0; i < initialDirectory.Length; i++)
    {
      initialDirectory[i] = AllocateSegment(globalDepth);
    }
    directory = initialDirectory;
  }


  #region Addressing

  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  static ulong Hash(ulong key)
  {
    ulong hash = key * 0x9E3779B97F4A7C15UL;
    return hash ^ (hash >> 32);
  }


  /// <summary>
  /// Index within a segment of the home line (from the high order hash bits,
  /// which are independent of the low order bits used to select the segment).
  /// </summary>
  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  static int HomeLine(ulong hash) => (int)(((hash >> 32) * HomeLinesPerSegment) >> 32);


  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  int SegmentFor(ulong hash)
  {
    int[] currentDirectory = Volatile.Read(ref directory);
    return Volatile.Read(ref currentDirectory[(int)hash & (currentDirectory.Length - 1)]);
  }


  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  Line* SegmentLines(int segment) => lines + (long)segment * LinesPerSegment;


  ref SegmentInfo InfoFor(int segment) => ref segmentInfoBlocks[segment / SegmentInfosPerBlock][segment % SegmentInfosPerBlock];


  /// <summary>
  /// Returns the address of the cache line which will be examined first by operations on the specified key,
  /// intended for use in a prefetch instruction.
  /// </summary>
  /// <param name="key"></param>
  /// <returns></returns>
  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  public void* HomeAddress(TKey key)
  {
    ulong hash = Hash(Unsafe.BitCast<TKey, ulong>(key));
    return SegmentLines(SegmentFor(hash)) + HomeLine(hash);
  }


  int AllocateSegment(int localDepth)
  {
    lock (allocationLock)
    {
      int segment = numSegments;
      if (segment >= maxSegments)
      {
        throw new InvalidOperationException($"ConcurrentDictionaryFlat overflow, limit of {maxSegments} segments reached.");
      }

      memory.InsureAllocated((long)(segment + 1) * LinesPerSegment);
      segmentInfoBlocks[segment / SegmentInfosPerBlock] ??= new SegmentInfo[SegmentInfosPerBlock];
      InfoFor(segment).LocalDepth = localDepth;
      Volatile.Write(ref numSegments, segment + 1);
      return segment;
    }
  }

  #endregion

  #region Locking

  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  static void LockLine(Line* line)
  {
    if (Interlocked.CompareExchange(ref line->LockState, 1, 0) != 0)
    {
      LockLineContended(line);
    }
  }


  [MethodImpl(MethodImplOptions.NoInlining)]
  static void LockLineContended(Line* line)
  {
    SpinWait spinner = default;
    do
    {
      spinner.SpinOnce(sleep1Threshold: -1);
    }
    while (Volatile.Read(ref line->LockState) != 0 || Interlocked.CompareExchange(ref line->LockState, 1, 0) != 0);
  }


  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  static void UnlockLine(Line* line) => Volatile.Write(ref line->LockState, 0);


  /// <summary>
  /// Locks and returns the home line for the specified hash. The segment is verified
  /// after the lock was obtained since it might have been split in the interim.
  /// </summary>
  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  Line* LockedHomeLine(ulong hash, out int segment)
  {
    int homeLine = HomeLine(hash);
    while (true)
    {
      segment = SegmentFor(hash);
      Line* line = SegmentLines(segment) + homeLine;
      LockLine(line);
      if (SegmentFor(hash) == segment)
      {
        return line;
      }
      UnlockLine(line);
    }
  }

  #endregion

  #region Operations

  /// <summary>
  /// Searches one line for the key, returning its slot or else
  /// -1 with firstFree set to the first empty slot (SlotsPerLine if none).
  /// </summary>
  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  static int FindInLine(Line* line, ulong key, out int firstFree)
  {
    for (int i = 0; i < SlotsPerLine; i++)
    {
      if (line->Values[i] == 0)
      {
        firstFree = i;
        return -1;
      }
      else if (line->Keys[i] == key)
      {
        firstFree = SlotsPerLine;
        return i;
      }
    }
    firstFree = SlotsPerLine;
    return -1;
  }


  /// <summary>
  /// Attempts to get the value associated with the specified key.
  /// </summary>
  /// <param name="key"></param>
  /// <param name="value"></param>
  /// <returns></returns>
  public bool TryGetValue(TKey key, out TValue value)
  {
    ulong rawKey = Unsafe.BitCast<TKey, ulong>(key);
    Line* line = LockedHomeLine(Hash(rawKey), out int segment);
    Line* lineEnd = SegmentLines(segment) + LinesPerSegment;

    while (true)
    {
      int slot = FindInLine(line, rawKey, out int firstFree);
      if (slot >= 0)
      {
        value = Unsafe.BitCast<int, TValue>(line->Values[slot]);
        UnlockLine(line);
        return true;
      }

      Line* nextLine = line + 1;
      if (firstFree < SlotsPerLine || nextLine == lineEnd)
      {
        UnlockLine(line);
        value = default;
        return false;
      }

      LockLine(nextLine);
      UnlockLine(line);
      line = nextLine;
    }
  }


  /// <summary>
  /// Attempts to add a key and value. Returns true if added, false if the key was already present.
  /// </summary>
  /// <param name="key"></param>
  /// <param name="value"></param>
  /// <returns></returns>
  public bool TryAdd(TKey key, TValue value) => Insert(key, value, false);


  /// <summary>
  /// Sets the value for the specified key (adding it if not already present).
  /// </summary>
  /// <param name="key"></param>
  public TValue this[TKey key]
  {
    set => Insert(key, value, true);
  }


  bool Insert(TKey key, TValue value, bool replaceExisting)
  {
    ulong rawKey = Unsafe.BitCast<TKey, ulong>(key);
    int rawValue = Unsafe.BitCast<TValue, int>(value);
    if (rawValue == 0)
    {
      throw new ArgumentException("ConcurrentDictionaryFlat cannot store a value having all bits zero.");
    }

    ulong hash = Hash(rawKey);
    while (true)
    {
      // The home line remains locked throughout, which serializes all insertions of this key.
      Line* homeLine = LockedHomeLine(hash, out int segment);
      Line* lineEnd = SegmentLines(segment) + LinesPerSegment;
      Line* line = homeLine;
      bool inserted = false;
      bool found = false;
      while (true)
      {
        int slot = FindInLine(line, rawKey, out int firstFree);
        if (slot >= 0)
        {
          found = true;
          if (replaceExisting)
          {
            line->Values[slot] = rawValue;
          }
          break;
        }

        if (firstFree < SlotsPerLine)
        {
          line->Keys[firstFree] = rawKey;
          line->Values[firstFree] = rawValue;
          inserted = true;
          break;
        }

        if (line + 1 == lineEnd)
        {
          break; // overflow area exhausted, segment must be split
        }

        line++;
        LockLine(line);
      }

      for (Line* locked = line; locked >= homeLine; locked--)
      {
        UnlockLine(locked);
      }

      if (found)
      {
        return false;
      }

      if (inserted)
      {
        if (((hash >> 24) & (CountSamplingInterval - 1)) == 0
         && Interlocked.Add(ref InfoFor(segment).SampledCount, CountSamplingInterval) > MaxEntriesPerSegment)
        {
          SplitSegment(segment, hash);
        }
        return true;
      }

      SplitSegment(segment, hash);
    }
  }


  /// <summary>
  /// Splits a segment, moving about half of its entries to a new one.
  /// Does nothing if the hash no longer maps to the segment (because already split by another thread).
  /// </summary>
  void SplitSegment(int segment, ulong hash)
  {
    Line* oldLines = SegmentLines(segment);

    // Obtain exclusive use of the segment.
    LockLine(oldLines);
    ref SegmentInfo info = ref InfoFor(segment);
    if (SegmentFor(hash) != segment || info.SampledCount <= MaxEntriesPerSegment / 2)
    {
      UnlockLine(oldLines);
      return;
    }
    for (int i = 1; i < LinesPerSegment; i++)
    {
      LockLine(oldLines + i);
    }

    int oldLocalDepth = info.LocalDepth;
    ulong splitBit = 1UL << oldLocalDepth;
    int sibling = AllocateSegment(oldLocalDepth + 1);
    Line* siblingLines = SegmentLines(sibling);

    // Redistribute, working from a copy.
    Line* copy = (Line*)NativeMemory.AlignedAlloc((nuint)LinesPerSegment * 64, 64);
    Unsafe.CopyBlock(copy, oldLines, LinesPerSegment * 64);
    for (int i = 0; i < LinesPerSegment; i++)
    {
      for (int slot = 0; slot < SlotsPerLine; slot++)
      {
        oldLines[i].Values[slot] = 0;
      }
    }

    int numKept = 0;
    int numMoved = 0;
    for (int i = 0; i < LinesPerSegment; i++)
    {
      for (int slot = 0; slot < SlotsPerLine && copy[i].Values[slot] != 0; slot++)
      {
        ulong key = copy[i].Keys[slot];
        ulong entryHash = Hash(key);
        bool moves = (entryHash & splitBit) != 0;
        AppendExclusive(moves ? siblingLines : oldLines, HomeLine(entryHash), key, copy[i].Values[slot]);
        numMoved += moves ? 1 : 0;
        numKept += moves ? 0 : 1;
      }
    }
    NativeMemory.AlignedFree(copy);

    info.SampledCount = numKept;
    info.LocalDepth = oldLocalDepth + 1;
    InfoFor(sibling).SampledCount = numMoved;

    // Publish. The lock also excludes concurrent doubling, which might otherwise
    // copy the directory entries before they are updated here.
    lock (directoryLock)
    {
      if (oldLocalDepth == globalDepth)
      {
        int[] doubled = new int[directory.Length * 2];
        Array.Copy(directory, 0, doubled, 0, directory.Length);
        Array.Copy(directory, 0, doubled, directory.Length, directory.Length);
        globalDepth++;
        Volatile.Write(ref directory, doubled);
      }

      int[] currentDirectory = directory;
      int step = 1 << (oldLocalDepth + 1);
      for (int i = (int)(hash & (splitBit - 1)) | (int)splitBit; i < currentDirectory.Length; i += step)
      {
        Volatile.Write(ref currentDirectory[i], sibling);
      }
    }

    for (int i = 0; i < LinesPerSegment; i++)
    {
      UnlockLine(oldLines + i);
    }
  }


  /// <summary>
  /// Adds an entry known not to be present to a segment to which the caller has exclusive access.
  /// </summary>
  static void AppendExclusive(Line* segmentLines, int homeLine, ulong key, int value)
  {
    for (int i = homeLine; i < LinesPerSegment; i++)
    {
      Line* line = segmentLines + i;
      for (int slot = 0; slot < SlotsPerLine; slot++)
      {
        if (line->Values[slot] == 0)
        {
          line->Keys[slot] = key;
          line->Values[slot] = value;
          return;
        }
      }
    }
    throw new InvalidOperationException("ConcurrentDictionaryFlat segment overflow (unsuitable hash function).");
  }

  #endregion

  #region Other methods

  /// <summary>
  /// Returns the number of entries. Slow (examines the entire table), intended for diagnostics.
  /// </summary>
  public int Count
  {
    get
    {
      long count = 0;
      Parallel.For(0, Volatile.Read(ref numSegments), segment =>
      {
        Line* segmentLines = SegmentLines(segment);
        int countThisSegment = 0;
        for (int i = 0; i < LinesPerSegment; i++)
        {
          for (int slot = 0; slot < SlotsPerLine && segmentLines[i].Values[slot] != 0; slot++)
          {
            countThisSegment++;
          }
        }
        Interlocked.Add(ref count, countThisSegment);
      });
      return (int)count;
    }
  }


  /// <summary>
  /// Removes all entries but retains the segments, so that refilling requires few if any splits.
  /// The caller must have exclusive access.
  /// </summary>
  public void Clear()
  {
    Parallel.For(0, numSegments, segment =>
    {
      Unsafe.InitBlock(SegmentLines(segment), 0, LinesPerSegment * 64);
      InfoFor(segment).SampledCount = 0;
    });
  }


  /// <summary>
  /// Enumerates all entries (intended for diagnostics). Entries may be
  /// skipped or repeated if there are concurrent modifications.
  /// </summary>
  /// <returns></returns>
  public IEnumerator<KeyValuePair<TKey, TValue>> GetEnumerator()
  {
    for (int segment = 0; segment < numSegments; segment++)
    {
      foreach (KeyValuePair<TKey, TValue> entry in EntriesInSegment(segment))
      {
        yield return entry;
      }
    }
  }


  List<KeyValuePair<TKey, TValue>> EntriesInSegment(int segment)
  {
    List<KeyValuePair<TKey, TValue>> entries = new();
    Line* segmentLines = SegmentLines(segment);
    for (int i = 0; i < LinesPerSegment; i++)
    {
      for (int slot = 0; slot < SlotsPerLine && segmentLines[i].Values[slot] != 0; slot++)
      {
        entries.Add(new KeyValuePair<TKey, TValue>(Unsafe.BitCast<ulong, TKey>(segmentLines[i].Keys[slot]),
                                                   Unsafe.BitCast<int, TValue>(segmentLines[i].Values[slot])));
      }
    }
    return entries;
  }


  IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();


  /// <summary>
  /// Releases the underlying memory. No other operation may be in progress or subsequently attempted.
  /// </summary>
  public void Dispose()
  {
    if (!disposed)
    {
      disposed = true;
      memory?.Dispose(); // null if the constructor did not complete
      GC.SuppressFinalize(this);
    }
  }


  ~ConcurrentDictionaryFlat() => Dispose();


  /// <summary>
  /// Returns string representation.
  /// </summary>
  /// <returns></returns>
  public override string ToString() => $"<ConcurrentDictionaryFlat {numSegments} segments, {(long)numSegments * LinesPerSegment * 64 / (1024 * 1024):N0} MB>";

  #endregion
}
