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
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Win32.SafeHandles;

using Ceres.Chess.NNEvaluators.Remote;
using Ceres.Chess.Positions;
using Ceres.MCGS.Graphs.GEdgeHeaders;
using Ceres.MCGS.Graphs.GEdges;
using Ceres.MCGS.Graphs.GNodes;
using Ceres.MCGS.Graphs.GParents;
using Ceres.MCGS.Search.Params;

#endregion

namespace Ceres.MCGS.Graphs.GraphStores;

/// <summary>
/// Saves a search graph to (and restores it from) a file, quickly enough to be practical for graphs of
/// tens of millions of nodes.
///
/// The graph stores refer to each other only by index, so their raw memory can be written as it is.
/// It is divided into slices which are compressed (and later decompressed) independently and in parallel.
/// The transposition dictionaries (and sibling sets) are derived entirely from the nodes and are
/// rebuilt upon load rather than stored.
///
/// The format is a cache/exchange format for use by the same build of the engine, not an archival one:
/// a signature of the layout of every stored struct is recorded, and a file written by a build having a
/// different layout is rejected.
///
/// The graph must be quiescent (no search running) when saved.
/// </summary>
public static unsafe class GraphSnapshot
{
  const ulong FileMagic = 0x50414E5347434D43UL; // "CMCGSNAP"
  const int FormatVersion = 2;

  /// <summary>
  /// The file begins with this many bytes (magic, version, location of the description), followed by the slices
  /// (in any order) and finally the description of the graph, which includes the locations of the slices.
  /// </summary>
  const int PreambleBytes = 32;

  /// <summary>
  /// Size of a slice (a multiple of the size of every struct stored). Sizes from 128KB to 16MB were tested,
  /// this one was fastest. It is part of the file format, therefore changing it requires a new FormatVersion.
  /// </summary>
  const int SliceBytes = 1024 * 1024;

  /// <summary>
  /// Default Zstd compression level. Because the bytes are first grouped by field (see GroupBytes),
  /// higher levels are slower without making the file any smaller (measured at level 3).
  /// </summary>
  public const int DefaultCompressionLevel = 1;


  /// <summary>
  /// A contiguous block of raw memory, consisting of elements of specified size.
  /// </summary>
  readonly record struct MemoryBlock(IntPtr Address, long NumBytes, int ElementBytes)
  {
    public Span<byte> Span => new((void*)Address, checked((int)NumBytes));
  }

  /// <summary>
  /// Location of a slice within the file.
  /// </summary>
  readonly record struct StoredSlice(long FileOffset, int NumBytes);

  /// <summary>
  /// Working memory of one thread.
  /// </summary>
  sealed class SliceBuffers
  {
    public readonly byte[] Grouped = new byte[SliceBytes];
    public readonly byte[] Compressed = new byte[ZstdBlockCompress.CompressBound(SliceBytes)];
  }


  /// <summary>
  /// Writes the graph to the specified file (replacing it if already present).
  /// </summary>
  /// <param name="graph"></param>
  /// <param name="fileName"></param>
  /// <param name="compressionLevel">Zstd compression level, or 0 for none
  /// (which is also what is used if the Zstd library is not present on this computer)</param>
  /// <returns>number of bytes written</returns>
  public static long Save(Graph graph, string fileName, int compressionLevel = DefaultCompressionLevel)
  {
    ArgumentNullException.ThrowIfNull(graph);
    if (graph.HasState)
    {
      throw new NotSupportedException("GraphSnapshot does not support graphs having per-node state vectors.");
    }

    bool compressed = compressionLevel != 0 && ZstdBlockCompress.IsAvailable;
    List<MemoryBlock> slices = Slices(graph);
    StoredSlice[] storedSlices = new StoredSlice[slices.Count];
    long fileLength = PreambleBytes;

    // Write under a temporary name so an interrupted save never leaves a plausible looking file.
    string tempFileName = fileName + ".partial";
    using (SafeFileHandle file = File.OpenHandle(tempFileName, FileMode.Create, FileAccess.Write, FileShare.None))
    {
      ForEachSlice(slices.Count, compressed, (i, buffers) =>
      {
        ReadOnlySpan<byte> content = slices[i].Span;
        if (compressed)
        {
          Span<byte> grouped = buffers.Grouped.AsSpan(0, content.Length);
          GroupBytes(content, grouped, slices[i].ElementBytes);
          content = buffers.Compressed.AsSpan(0, ZstdBlockCompress.Compress(grouped, buffers.Compressed, compressionLevel));
        }

        long fileOffset = Interlocked.Add(ref fileLength, content.Length) - content.Length;
        RandomAccess.Write(file, content, fileOffset);
        storedSlices[i] = new StoredSlice(fileOffset, content.Length);
      });

      byte[] description = Description(graph, compressed, storedSlices);
      RandomAccess.Write(file, description, fileLength);

      using MemoryStream preamble = new();
      using BinaryWriter writer = new(preamble);
      writer.Write(FileMagic);
      writer.Write(FormatVersion);
      writer.Write(description.Length);
      writer.Write(fileLength);
      RandomAccess.Write(file, preamble.ToArray(), 0);
      fileLength += description.Length;
    }
    File.Move(tempFileName, fileName, overwrite: true);

    return fileLength;
  }


  /// <summary>
  /// Returns serialized form of everything other than the content of the stores.
  /// </summary>
  static byte[] Description(Graph graph, bool compressed, StoredSlice[] storedSlices)
  {
    GraphStore store = graph.Store;

    using MemoryStream stream = new();
    using BinaryWriter writer = new(stream, Encoding.UTF8);
    writer.Write(LayoutSignature());

    writer.Write(store.MaxNodes);
    writer.Write(store.HasAction);
    writer.Write(store.GraphEnabled);
    writer.Write(store.UsesPositionEquivalenceMode);
    writer.Write(store.MaintainSiblingSets);
    writer.Write(graph.NodesWithOneVisitMayHaveDifferentQ);
    writer.Write(graph.TestFlag);
    writer.Write(store.PositionHistory.FENAndMovesString);

    writer.Write(store.NodesStore.nextFreeIndex.Value);
    writer.Write(store.EdgeHeadersStore.NextFreeBlockIndex);
    writer.Write(store.EdgesStore.nextFreeBlockIndex.Value);
    writer.Write(store.ParentsStore.DetailSegments.NextFreeBlockIndex);

    writer.Write(graph.priorSearchRoot.Index);
    writer.Write(graph.NNPositionEvaluationsCount);
    writer.Write(graph.NNBatchesCount);
    writer.Write(graph.NNBatchSizeMax);
    writer.Write(graph.NumLinksToExistingNodes);

    writer.Write(compressed);
    writer.Write(storedSlices.Length);
    foreach (StoredSlice slice in storedSlices)
    {
      writer.Write(slice.FileOffset);
      writer.Write(slice.NumBytes);
    }

    writer.Flush();
    return stream.ToArray();
  }


  /// <summary>
  /// Restores a graph from the specified file.
  /// </summary>
  /// <param name="fileName"></param>
  /// <param name="maxNodes">capacity of the stores of the restored graph (default: as in the original)</param>
  /// <returns></returns>
  public static Graph Load(string fileName, int? maxNodes = null)
  {
    using SafeFileHandle file = File.OpenHandle(fileName, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.SequentialScan);

    if (RandomAccess.GetLength(file) < PreambleBytes)
    {
      throw new InvalidDataException($"Not a graph snapshot file: {fileName}");
    }
    byte[] preamble = new byte[PreambleBytes];
    ReadFully(file, preamble, 0);
    if (BitConverter.ToUInt64(preamble, 0) != FileMagic)
    {
      throw new InvalidDataException($"Not a graph snapshot file: {fileName}");
    }
    int version = BitConverter.ToInt32(preamble, 8);
    if (version != FormatVersion)
    {
      throw new InvalidDataException($"Graph snapshot {fileName} has version {version}, expected {FormatVersion}.");
    }

    byte[] description = new byte[BitConverter.ToInt32(preamble, 12)];
    ReadFully(file, description, BitConverter.ToInt64(preamble, 16));
    using BinaryReader reader = new(new MemoryStream(description), Encoding.UTF8);

    if (reader.ReadUInt64() != LayoutSignature())
    {
      throw new InvalidDataException($"Graph snapshot {fileName} was written by a build with a different graph data layout.");
    }

    int maxNodesOriginal = reader.ReadInt32();
    bool hasAction = reader.ReadBoolean();
    bool graphEnabled = reader.ReadBoolean();
    bool positionEquivalence = reader.ReadBoolean();
    bool maintainSiblingSets = reader.ReadBoolean();
    bool nodesWithOneVisitMayHaveDifferentQ = reader.ReadBoolean();
    bool testFlag = reader.ReadBoolean();
    PositionWithHistory history = PositionWithHistory.FromFENAndMovesUCI(reader.ReadString());

    int nextNodeIndex = reader.ReadInt32();
    int nextEdgeHeaderBlock = reader.ReadInt32();
    int nextEdgeBlock = reader.ReadInt32();
    int nextParentSegment = reader.ReadInt32();

    int maxNodesToUse = Math.Max(maxNodes ?? maxNodesOriginal, nextNodeIndex + 1000);
    Graph graph = new(maxNodesToUse, hasAction, hasState: false, graphEnabled, positionEquivalence,
                      MCGSParamsFixed.TryEnableLargePages, nodesWithOneVisitMayHaveDifferentQ,
                      history, testFlag, maintainSiblingSets, dictionarySizeHint: nextNodeIndex);

    graph.priorSearchRoot = new NodeIndex(reader.ReadInt32());
    graph.NNPositionEvaluationsCount = reader.ReadInt32();
    graph.NNBatchesCount = reader.ReadInt32();
    graph.NNBatchSizeMax = reader.ReadInt32();
    graph.NumLinksToExistingNodes = reader.ReadInt32();

    // Commit memory for the restored content (plus the margin which the stores always keep committed).
    GraphStore store = graph.Store;
    store.NodesStore.nextFreeIndex.Value = nextNodeIndex;
    store.EdgeHeadersStore.NextFreeBlockIndex = nextEdgeHeaderBlock;
    store.EdgesStore.nextFreeBlockIndex.Value = nextEdgeBlock;
    store.ParentsStore.DetailSegments.NextFreeBlockIndex = nextParentSegment;

    store.NodesStore.nodes.InsureAllocated((long)nextNodeIndex + (2048 * 1024) / GNodeStruct.MCGSNodeStructSizeBytes);
    store.EdgeHeadersStore.InsureAllocated(((long)nextEdgeHeaderBlock + 1) * GEdgeHeadersStore.NUM_EDGE_HEADERS_PER_BLOCK);
    store.EdgesStore.edgeStoreMemoryBuffer.InsureAllocated((long)nextEdgeBlock + 1024);
    store.ParentsStore.DetailSegments.InsureAllocated((long)nextParentSegment + 1);

    bool compressed = reader.ReadBoolean();
    List<MemoryBlock> slices = Slices(graph);
    StoredSlice[] storedSlices = new StoredSlice[reader.ReadInt32()];
    if (storedSlices.Length != slices.Count)
    {
      throw new InvalidDataException($"Graph snapshot {fileName} is inconsistent.");
    }
    for (int i = 0; i < storedSlices.Length; i++)
    {
      storedSlices[i] = new StoredSlice(reader.ReadInt64(), reader.ReadInt32());
    }

    ForEachSlice(slices.Count, compressed, (i, buffers) =>
    {
      Span<byte> content = slices[i].Span;
      if (compressed)
      {
        Span<byte> stored = buffers.Compressed.AsSpan(0, storedSlices[i].NumBytes);
        ReadFully(file, stored, storedSlices[i].FileOffset);
        Span<byte> grouped = buffers.Grouped.AsSpan(0, content.Length);
        if (ZstdBlockCompress.Decompress(stored, grouped) != content.Length)
        {
          throw new InvalidDataException($"Graph snapshot {fileName} is corrupt.");
        }
        UngroupBytes(grouped, content, slices[i].ElementBytes);
      }
      else
      {
        ReadFully(file, content, storedSlices[i].FileOffset);
      }
    });

    GraphRewriter.RebuildDictionaries(graph);

    return graph;
  }


  /// <summary>
  /// Returns the raw memory in use by the graph, divided into slices.
  /// </summary>
  static List<MemoryBlock> Slices(Graph graph)
  {
    // The first block of each store is reserved. If it is the only one then nothing was ever allocated
    // (for example no parent segments if there are no transpositions) and the memory may not be committed.
    static long BytesInUse(long nextFreeBlock, long blockBytes) => nextFreeBlock > 1 ? nextFreeBlock * blockBytes : 0;

    GraphStore store = graph.Store;
    ReadOnlySpan<MemoryBlock> blocks =
    [
      new((IntPtr)store.NodesStore.nodes.RawMemory,
          BytesInUse(store.NodesStore.nextFreeIndex.Value, sizeof(GNodeStruct)), sizeof(GNodeStruct)),
      new((IntPtr)store.EdgeHeadersStore.RawMemory,
          BytesInUse(store.EdgeHeadersStore.NextFreeBlockIndex, GEdgeHeadersStore.NUM_EDGE_HEADERS_PER_BLOCK * sizeof(GEdgeHeaderStruct)), sizeof(GEdgeHeaderStruct)),
      new((IntPtr)store.EdgesStore.RawMemory,
          BytesInUse(store.EdgesStore.nextFreeBlockIndex.Value, sizeof(GEdgeStructBlocked)), sizeof(GEdgeStruct)),
      new((IntPtr)store.ParentsStore.DetailSegments.RawMemory,
          BytesInUse(store.ParentsStore.DetailSegments.NextFreeBlockIndex, sizeof(GParentsDetailsStruct)), sizeof(GParentsHeader))
    ];

    List<MemoryBlock> slices = new();
    foreach (MemoryBlock block in blocks)
    {
      Debug.Assert(SliceBytes % block.ElementBytes == 0 && block.NumBytes % block.ElementBytes == 0);
      for (long start = 0; start < block.NumBytes; start += SliceBytes)
      {
        slices.Add(new MemoryBlock((IntPtr)((byte*)block.Address + start), Math.Min(SliceBytes, block.NumBytes - start), block.ElementBytes));
      }
    }
    return slices;
  }


  /// <summary>
  /// Processes all slices, using all processors. Every thread always takes the next slice in order,
  /// so that the file is accessed almost sequentially.
  /// </summary>
  static void ForEachSlice(int numSlices, bool compressed, Action<int, SliceBuffers> processSlice)
  {
    int lastSliceTaken = -1;
    Parallel.For(0, System.Environment.ProcessorCount, _ =>
    {
      SliceBuffers buffers = compressed ? new SliceBuffers() : null;
      int i;
      while ((i = Interlocked.Increment(ref lastSliceTaken)) < numSlices)
      {
        processSlice(i, buffers);
      }
    });
  }


  /// <summary>
  /// If the stores of two graphs have exactly the same content (for verification).
  /// </summary>
  internal static bool HaveIdenticalStores(Graph graph, Graph other)
  {
    List<MemoryBlock> slices = Slices(graph);
    List<MemoryBlock> otherSlices = Slices(other);
    return slices.Count == otherSlices.Count
        && Enumerable.Range(0, slices.Count).AsParallel().All(i => slices[i].Span.SequenceEqual(otherSlices[i].Span));
  }


  /// <summary>
  /// Reorders bytes such that the first bytes of all elements come first, then all second bytes, etc.
  /// Values of the same field (or part of a field) thereby become adjacent, and compress considerably better.
  /// </summary>
  static void GroupBytes(ReadOnlySpan<byte> elements, Span<byte> grouped, int elementBytes)
  {
    int numElements = elements.Length / elementBytes;
    fixed (byte* elementsPtr = elements, groupedPtr = grouped)
    {
      for (int b = 0; b < elementBytes; b++)
      {
        byte* source = elementsPtr + b;
        byte* target = groupedPtr + (long)b * numElements;
        for (int i = 0; i < numElements; i++)
        {
          target[i] = *source;
          source += elementBytes;
        }
      }
    }
  }


  /// <summary>
  /// Reverses GroupBytes.
  /// </summary>
  static void UngroupBytes(ReadOnlySpan<byte> grouped, Span<byte> elements, int elementBytes)
  {
    int numElements = elements.Length / elementBytes;
    fixed (byte* elementsPtr = elements, groupedPtr = grouped)
    {
      for (int b = 0; b < elementBytes; b++)
      {
        byte* source = groupedPtr + (long)b * numElements;
        byte* target = elementsPtr + b;
        for (int i = 0; i < numElements; i++)
        {
          *target = source[i];
          target += elementBytes;
        }
      }
    }
  }


  static void ReadFully(SafeFileHandle file, Span<byte> memory, long fileOffset)
  {
    int numRead = 0;
    while (numRead < memory.Length)
    {
      int numThisRead = RandomAccess.Read(file, memory.Slice(numRead), fileOffset + numRead);
      if (numThisRead == 0)
      {
        throw new EndOfStreamException("Graph snapshot file is truncated.");
      }
      numRead += numThisRead;
    }
  }


  /// <summary>
  /// Computes a hash over the names, types and order of the fields of all structs stored, their sizes,
  /// and the blocking factors, so that a file with an incompatible layout can be recognized.
  /// </summary>
  static ulong LayoutSignature()
  {
    StringBuilder description = new();
    description.Append(GEdgeStore.NUM_EDGES_PER_BLOCK).Append('/').Append(GEdgeHeadersStore.NUM_EDGE_HEADERS_PER_BLOCK);
    AppendLayout(description, typeof(GNodeStruct), sizeof(GNodeStruct));
    AppendLayout(description, typeof(GEdgeHeaderStruct), sizeof(GEdgeHeaderStruct));
    AppendLayout(description, typeof(GEdgeStruct), sizeof(GEdgeStruct));
    AppendLayout(description, typeof(GParentsDetailsStruct), sizeof(GParentsDetailsStruct));

    // FNV-1a.
    ulong hash = 14695981039346656037UL;
    foreach (char c in description.ToString())
    {
      hash = (hash ^ c) * 1099511628211UL;
    }
    return hash;
  }


  static void AppendLayout(StringBuilder description, Type type, int size)
  {
    description.Append('|').Append(type.Name).Append(':').Append(size);
    foreach (FieldInfo field in type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic))
    {
      description.Append(';').Append(field.Name).Append(' ').Append(field.FieldType.Name);
    }
  }
}
