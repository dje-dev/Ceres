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
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

using Ceres.Chess.Positions;
using Ceres.MCGS.Graphs.GEdgeHeaders;
using Ceres.MCGS.Graphs.GEdges;
using Ceres.MCGS.Graphs.GNodes;
using Ceres.MCGS.Search.Params;
using Ceres.MCGS.Utils;

#endregion

namespace Ceres.MCGS.Graphs.GraphStores;

/// <summary>
/// Builds a brand-new <see cref="Graph"/> containing only the subgraph reachable from a new search
/// root, by COPYING the reachable nodes/edges into a fresh store. This is an alternative to the
/// in-place <see cref="GraphRewriter"/> for the case where the reachable subgraph is SMALL relative
/// to the whole graph.
///
/// WHY A SEPARATE PRIMITIVE
///   The in-place rewrite is O(total old nodes): Phase 2 moves/clears every node slot of the old
///   graph regardless of how few survive. Extraction is O(reachable): it visits only the reachable
///   nodes and their edges, then disposes the old graph wholesale (an O(1) native free). When
///   retention is low, extraction is far cheaper and additionally lets us KEEP low-reachability
///   graphs that would otherwise be abandoned (discarding all their neural-network evaluations).
///
/// HOW CORRECTNESS IS SHARED, NOT REIMPLEMENTED
///   The extractor only reproduces the compacted node+edge LAYOUT that the rewriter's Phases 2-4
///   produce (nodes at contiguous indices [1..numReachable], expanded edges packed into fresh edge
///   blocks with child indices remapped). It then calls <see cref="GraphRewriter.FinalizeAfterCopy"/>
///   which runs the EXACT SAME tail phases as the in-place rewrite (parent-store rebuild, N/Q/D
///   recomputation, root/history setup, dictionary and sibling reconstruction, cleanup + DEBUG
///   Validate). All the subtle derived-state logic is therefore identical code, not a second copy.
///
/// TWO-STEP API (single BFS)
///   <see cref="EnumerateReachable"/> performs the one BFS over reachable nodes (with an early-abort
///   cap) and returns a <see cref="ReachableSet"/>. The reuse decision uses its count to decide, and
///   — if it decides to extract — passes the SAME set to <see cref="ExtractFromReachable"/> so the
///   subgraph is enumerated only once (no redundant probe-then-enumerate BFS).
///
/// PARALLELISM
///   The per-node copy (struct + edge headers + edges) is embarrassingly parallel: every node writes
///   only to its own node slot and its own freshly-allocated, disjoint header/edge blocks; the source
///   graph and the old->new index map are read-only; and block allocation is thread-safe (Interlocked
///   index bump with lock-free fast path). It is parallelized via <see cref="USE_PARALLEL_COPY"/>.
///
/// PRECONDITIONS: the graph must be quiescent (between searches: no in-flight visits, nothing
/// locked), and the root must be an evaluated node in the source graph. Works for both
/// PositionEquivalence ("Position") and PositionAndHistory modes.
/// </summary>
public static unsafe class GraphExtractor
{
  /// <summary>
  /// If true, the per-node copy loop runs in parallel (for reachable sets at or above
  /// <see cref="PARALLEL_COPY_MIN_NODES"/>). Set false to force the serial copy path
  /// (useful for A/B timing or debugging).
  /// </summary>
  const bool USE_PARALLEL_COPY = true;

  /// <summary>
  /// Minimum reachable-node count below which the copy is done serially even when
  /// <see cref="USE_PARALLEL_COPY"/> is true (avoids Parallel.For overhead on tiny graphs).
  /// </summary>
  const int PARALLEL_COPY_MIN_NODES = 2048;

  /// <summary>
  /// If true, the per-phase timing breakdown (BFS / copy / finalize sub-phases) is logged
  /// in yellow after each extraction (and the reachability BFS time for reuse/abandon decisions).
  /// Off by default; turn on to profile where the time goes.
  /// </summary>
  internal const bool LOG_EXTRACT_PHASE_TIMINGS = false;


  /// <summary>
  /// Result of <see cref="EnumerateReachable"/>: the nodes reachable from a root, in BFS order.
  /// <see cref="NewToOld"/>[k] is the old node index that becomes new index (k+1); it is null when
  /// the enumeration aborted early (<see cref="Aborted"/> == true), in which case only
  /// <see cref="Count"/> (a lower bound greater than the abort threshold) is meaningful.
  /// </summary>
  public readonly record struct ReachableSet(int Count, List<int> NewToOld, bool Aborted);


  /// <summary>
  /// Statistics describing an extraction operation (and the resulting graph), including a
  /// per-phase timing breakdown (all times in seconds). <see cref="EnumerateSeconds"/> is the
  /// single reachability BFS (performed by the caller's <see cref="EnumerateReachable"/> and passed in).
  /// </summary>
  public record ExtractResult(Graph NewGraph, int NodesBefore, int NodesAfter,
                              double ElapsedSeconds, float RetentionFraction, bool Succeeded,
                              double EnumerateSeconds, double CopySeconds, double FinalizeSeconds,
                              GraphRewriter.FinalizePhaseTimings Finalize, bool UsedParallelCopy);


  #region Prefetching

  // Both the reachability search and the copy visit nodes of the source graph in an order which is known in advance
  // but unrelated to their location in memory. The data for nodes ahead of the current one is therefore prefetched
  // in stages, each of which requires the data requested by the stage before.
  const int PrefetchDistanceNode = 24;
  const int PrefetchDistanceHeaders = 16;
  const int PrefetchDistanceEdges = 8;
  const int PrefetchDistanceChildren = 3;

  /// <summary>
  /// Prefetches data belonging to nodes which appear in a list of nodes shortly after the current position.
  /// </summary>
  /// <param name="graph"></param>
  /// <param name="nodeIndices"></param>
  /// <param name="current"></param>
  /// <param name="allHeaders">if all edge headers will be needed, or only those of expanded edges</param>
  static void PrefetchAhead(Graph graph, ReadOnlySpan<int> nodeIndices, int current, bool allHeaders)
  {
    if (current + PrefetchDistanceNode < nodeIndices.Length)
    {
      Prefetcher.PrefetchLevel1(graph.NodesBasePtr + nodeIndices[current + PrefetchDistanceNode]);
    }

    if (current + PrefetchDistanceHeaders < nodeIndices.Length)
    {
      ref readonly GNodeStruct node = ref graph.NodesBasePtr[nodeIndices[current + PrefetchDistanceHeaders]];
      int numHeaders = allHeaders ? node.NumPolicyMoves : node.NumEdgesExpanded;
      if (numHeaders > 0 && HasEdgeHeaders(in node))
      {
        byte* headers = (byte*)HeadersPtr(graph, in node);
        for (int offset = 0; offset < numHeaders * sizeof(GEdgeHeaderStruct); offset += 64)
        {
          Prefetcher.PrefetchLevel1(headers + offset);
        }
      }
    }

    if (current + PrefetchDistanceEdges < nodeIndices.Length)
    {
      ref readonly GNodeStruct node = ref graph.NodesBasePtr[nodeIndices[current + PrefetchDistanceEdges]];
      if (node.NumEdgesExpanded > 0 && HasEdgeHeaders(in node))
      {
        GEdgeHeaderStruct* headers = HeadersPtr(graph, in node);
        for (int i = 0; i < node.NumEdgesExpanded && headers[i].IsExpanded; i += GEdgeStore.NUM_EDGES_PER_BLOCK)
        {
          byte* block = (byte*)(graph.EdgeBlocksBasePtr + headers[i].EdgeStoreBlockIndex);
          Prefetcher.PrefetchLevel1(block);
          if (i + 2 < node.NumEdgesExpanded)
          {
            Prefetcher.PrefetchLevel1(block + 64);
          }
        }
      }
    }
  }


  /// <summary>
  /// Prefetches the entries of the index map for the children of a node shortly after the current position.
  /// </summary>
  static void PrefetchChildIndices(Graph graph, ReadOnlySpan<int> nodeIndices, int current, int* oldToNew)
  {
    if (current + PrefetchDistanceChildren < nodeIndices.Length)
    {
      ref readonly GNodeStruct node = ref graph.NodesBasePtr[nodeIndices[current + PrefetchDistanceChildren]];
      if (node.NumEdgesExpanded > 0 && HasEdgeHeaders(in node))
      {
        GEdgeHeaderStruct* headers = HeadersPtr(graph, in node);
        for (int i = 0; i < node.NumEdgesExpanded && headers[i].IsExpanded; i++)
        {
          GEdgeStruct* block = (GEdgeStruct*)(graph.EdgeBlocksBasePtr + headers[i].EdgeStoreBlockIndex);
          Prefetcher.PrefetchLevel1(oldToNew + block[i % GEdgeStore.NUM_EDGES_PER_BLOCK].ChildNodeIndex.Index);
        }
      }
    }
  }


  static bool HasEdgeHeaders(in GNodeStruct node) => !node.edgeHeaderBlockIndexOrDeferredNode.IsNull
                                                  && !node.edgeHeaderBlockIndexOrDeferredNode.IsNodeIndex;

  static GEdgeHeaderStruct* HeadersPtr(Graph graph, in GNodeStruct node)
    => graph.EdgeHeadersBasePtr + GEdgeHeadersStore.NUM_EDGE_HEADERS_PER_BLOCK * node.edgeHeaderBlockIndexOrDeferredNode.BlockIndexIntoEdgeHeaderStore;

  #endregion


  /// <summary>
  /// Frontiers smaller than this are expanded on the calling thread.
  /// </summary>
  const int PARALLEL_BFS_MIN_FRONTIER = 4096;


  /// <summary>
  /// Enumerates (following expanded child edges) the nodes reachable from <paramref name="rootIndex"/>
  /// - exactly the set <see cref="ExtractFromReachable"/> would retain - and assigns them their new
  /// contiguous indices (position k in the returned list becomes node k+1 of an extracted graph).
  ///
  /// The enumeration is a level-synchronous breadth-first search run on all processors: the root, then
  /// every node first reached at distance 1, then distance 2, and so on. A node is claimed by exactly one
  /// thread (interlocked test-and-set of its visited bit), so the SET returned is exactly the reachable
  /// set. Every node follows the node which discovered it, which is the only ordering property the
  /// extraction relies on; the order WITHIN a level depends on thread timing, so two extractions of the
  /// same graph can number their nodes differently (contents and statistics are identical).
  ///
  /// Stops early and returns <see cref="ReachableSet.Aborted"/> == true (with NewToOld == null) once the
  /// running count exceeds <paramref name="abortAbove"/>; the threshold is tested once per level, so the
  /// count returned can overshoot it by one level. The full old->new index map (a large int[]) is built
  /// only later, in <see cref="ExtractFromReachable"/>, i.e. only when we actually extract.
  /// </summary>
  public static ReachableSet EnumerateReachable(Graph graph, NodeIndex rootIndex, int abortAbove = int.MaxValue)
  {
    int numNodes = graph.NodesStore.NumTotalNodes;
    int[] visited = new int[(numNodes + 31) / 32];
    visited[rootIndex.Index >> 5] |= 1 << (rootIndex.Index & 31);

    List<int> newToOld = new(Math.Min(graph.NodesStore.NumUsedNodes, 1024));
    newToOld.Add(rootIndex.Index);

    int[] frontier = [rootIndex.Index];
    int frontierCount = 1;
    object mergeLock = new();
    int dop = Math.Max(1, System.Environment.ProcessorCount);
    ParallelOptions options = new() { MaxDegreeOfParallelism = dop };

    while (frontierCount > 0)
    {
      List<(int[] items, int count)> parts = new();
      int[] curFrontier = frontier;
      int curCount = frontierCount;

      void ExpandRange(int from, int to)
      {
        int[] local = new int[Math.Max(256, (to - from) * 2)];
        int localCount = 0;
        ReadOnlySpan<int> frontierNodes = curFrontier.AsSpan(0, curCount);
        for (int f = from; f < to; f++)
        {
          PrefetchAhead(graph, frontierNodes, f, allHeaders: false);
          ref GNodeStruct nr = ref graph.NodesBufferOS[curFrontier[f]];

          int numExpanded = nr.NumEdgesExpanded;
          if (numExpanded == 0
           || nr.NumPolicyMoves == 0
           || nr.edgeHeaderBlockIndexOrDeferredNode.IsNull
           || nr.edgeHeaderBlockIndexOrDeferredNode.IsNodeIndex)
          {
            continue;
          }

          int headerBlockIdx = nr.edgeHeaderBlockIndexOrDeferredNode.BlockIndexIntoEdgeHeaderStore;
          Span<GEdgeHeaderStruct> headers = graph.EdgeHeadersStore.SpanAtBlockIndex(headerBlockIdx, nr.NumPolicyMoves);

          int lastEdgeBlock = -1;
          Span<GEdgeStruct> cachedEdgeSpan = default;
          for (int i = 0; i < numExpanded; i++)
          {
            if (!headers[i].IsExpanded)
            {
              continue;
            }

            int edgeBlock = headers[i].EdgeStoreBlockIndex;
            if (edgeBlock != lastEdgeBlock)
            {
              cachedEdgeSpan = graph.EdgesStore.SpanAtBlockIndex(edgeBlock);
              lastEdgeBlock = edgeBlock;
            }
            ref GEdgeStruct edge = ref cachedEdgeSpan[i % GEdgeStore.NUM_EDGES_PER_BLOCK];

            if (edge.Type == GEdgeStruct.EdgeType.ChildEdge && !edge.ChildNodeIndex.IsNull)
            {
              int childIdx = edge.ChildNodeIndex.Index;
              ref int word = ref visited[childIdx >> 5];
              int bit = 1 << (childIdx & 31);
              if ((System.Threading.Volatile.Read(ref word) & bit) == 0
               && (System.Threading.Interlocked.Or(ref word, bit) & bit) == 0)
              {
                if (localCount == local.Length)
                {
                  Array.Resize(ref local, local.Length * 2);
                }
                local[localCount++] = childIdx;
              }
            }
          }
        }

        if (localCount > 0)
        {
          lock (mergeLock)
          {
            parts.Add((local, localCount));
          }
        }
      }

      if (curCount < PARALLEL_BFS_MIN_FRONTIER)
      {
        ExpandRange(0, curCount);
      }
      else
      {
        int chunk = Math.Max(256, curCount / (dop * 16));
        Parallel.ForEach(System.Collections.Concurrent.Partitioner.Create(0, curCount, chunk), options,
                         range => ExpandRange(range.Item1, range.Item2));
      }

      int nextCount = 0;
      foreach ((int[] items, int count) in parts)
      {
        nextCount += count;
      }

      if ((long)newToOld.Count + nextCount > abortAbove)
      {
        // Beyond the threshold the caller cares about; drop the (now useless) ordering list.
        return new ReachableSet(newToOld.Count + nextCount, null, true);
      }

      int[] next = new int[nextCount];
      int pos = 0;
      foreach ((int[] items, int count) in parts)
      {
        Array.Copy(items, 0, next, pos, count);
        pos += count;
      }
      newToOld.AddRange(next);

      frontier = next;
      frontierCount = nextCount;
    }

    return new ReachableSet(newToOld.Count, newToOld, false);
  }


  /// <summary>
  /// Builds a new Graph containing the already-enumerated reachable subgraph. On success the returned
  /// <see cref="ExtractResult.NewGraph"/> is a fully finalized graph whose graph root (index 1) is the
  /// former search root; the CALLER disposes <paramref name="oldGraph"/> after switching over.
  /// </summary>
  /// <param name="oldGraph">Source graph (read only; not modified).</param>
  /// <param name="newRootIndex">Index in <paramref name="oldGraph"/> of the node that becomes the new root.</param>
  /// <param name="priorMoves">Position+history for the new root (initializes root state/hashes).</param>
  /// <param name="reachable">The reachable set from <see cref="EnumerateReachable"/> (must not be aborted).</param>
  /// <param name="enumerateSeconds">Time already spent enumerating (for reporting in the result).</param>
  /// <param name="maxNodesTargetStore">Optionally the node capacity for the NEW graph's stores
  /// (default: same as the old graph). Used by store PROMOTION (GraphReuseManager), which copies a
  /// too-small store's graph into a larger store instead of abandoning it.</param>
  public static ExtractResult ExtractFromReachable(Graph oldGraph, NodeIndex newRootIndex,
                                                   PositionWithHistory priorMoves,
                                                   ReachableSet reachable, double enumerateSeconds,
                                                   int maxNodesTargetStore = -1,
                                                   bool carryOverDictionaries = true)
  {
    int numUsedOld = oldGraph.NodesStore.NumUsedNodes;
    int numReachable = reachable.Count;
    List<int> newToOld = reachable.NewToOld;

    if (reachable.Aborted || newToOld == null || numReachable <= 0)
    {
      // Caller should only extract a complete (non-aborted) set; decline defensively.
      return new ExtractResult(null, numUsedOld, 0, enumerateSeconds, 0f, false,
                               enumerateSeconds, 0, 0, null, false);
    }

    // A requested target store size must leave room for the copied nodes (plus modest headroom).
    Debug.Assert(maxNodesTargetStore < 0 || maxNodesTargetStore > numReachable + 1000);

    int numNodesOld = oldGraph.NodesStore.NumTotalNodes;   // includes null node at index 0

    Stopwatch swPhase = Stopwatch.StartNew();

    // ---- Phase E2/E3/E4: construct twin graph and copy the reachable subgraph ----
    // Build the old->new index map from the BFS order. This is the only large (int[numNodesOld])
    // allocation, and it happens only here on the extract path (the reuse/abandon decision used the
    // cheap BitArray inside EnumerateReachable and never reaches this point).
    int[] oldToNew = new int[numNodesOld];                 // 0 == not reachable
    Parallel.ForEach(Partitioner.Create(0, numReachable, NODES_PER_RANGE), range =>
    {
      ReadOnlySpan<int> order = CollectionsMarshal.AsSpan(newToOld);
      for (int k = range.Item1; k < range.Item2; k++)
      {
        oldToNew[order[k]] = k + 1;
      }
    });

    // The standalone dictionary can only be carried over if the new store is not larger than the prior one, because the limit
    // on its number of entries was fixed when it was created (see Graph.NewStandaloneDictionary).
    bool carryOverStandaloneDictionary = carryOverDictionaries && maxNodesTargetStore <= oldGraph.Store.MaxNodes;

    // We carry the prior graph's transposition dictionaries over to the new graph below (and Phase 6
    // of FinalizeAfterCopy refills them in place), so the new graph's own constructor-built dictionaries
    // are immediately discarded. Pass a minimal dictionarySizeHint (clamped up to the 16K floor in
    // Graph.Initialize -> a ~128-bucket throwaway) rather than numReachable: the only use of the
    // constructor dictionary is the root-node registration done during construction, which is never
    // read before Phase 6 rebuilds the dictionaries from scratch.
    Graph newGraph = new(maxNodes: maxNodesTargetStore > 0 ? maxNodesTargetStore : oldGraph.Store.MaxNodes,
                         hasAction: oldGraph.Store.HasAction,
                         hasState: oldGraph.Store.HasState,
                         graphEnabled: oldGraph.Store.GraphEnabled,
                         coalescedMode: oldGraph.Store.UsesPositionEquivalenceMode,
                         tryEnableLargePages: MCGSParamsFixed.TryEnableLargePages,
                         nodesWithOneVisitMayHaveDifferentQ: oldGraph.NodesWithOneVisitMayHaveDifferentQ,
                         priorHistory: priorMoves,
                         testFlag: oldGraph.TestFlag,
                         maintainSiblingSets: oldGraph.MaintainSiblingSets,
                         dictionarySizeHint: carryOverStandaloneDictionary ? 1 : numReachable);

    // Carry over the prior graph's transposition dictionary ALLOCATION. Extraction remaps every node
    // index, so the entry VALUES (node indices / GNodeIndexSetIndex) cannot be reused -- but the
    // allocation can: hand the prior (larger, already-grown) dictionaries to the new graph so Phase 6
    // refills them in place with zero bucket splits and future-growth headroom, instead of allocating
    // fresh. Safe to assign the stale-content dictionaries now: no rewrite phase before Phase 6 (nor
    // the copy loop below) reads them, and Phase 6 clears each one before refilling. The old graph is
    // disposed by the caller after we return; Dispose only nulls these (now-null) fields and frees the
    // native store, so the managed dictionaries live on, owned by the new graph.
    // (carryOverDictionaries == false is a benchmarking aid: the new graph keeps its own freshly
    //  allocated dictionaries, leaving the old graph fully intact and still searchable.)
    if (carryOverStandaloneDictionary)
    {
      (newGraph.transpositionsPosStandalone as IDisposable)?.Dispose();
      newGraph.transpositionsPosStandalone = oldGraph.transpositionsPosStandalone;
      oldGraph.transpositionsPosStandalone = null;
    }
    if (carryOverDictionaries)
    {
      newGraph.transpositionPositionAndSequence = oldGraph.transpositionPositionAndSequence;
      oldGraph.transpositionPositionAndSequence = null;
    }

    // Commit node-store pages for indices [0..numReachable] before any direct write. The copy loop
    // writes nodes directly (not via AllocateNext) so the node buffer never grows during the loop,
    // keeping ref-to-node-slot stable and the loop free of node-store synchronization.
    newGraph.NodesStore.MemoryBufferOSStore.InsureAllocated(numReachable + 1);

    bool hasState = oldGraph.Store.HasState && oldGraph.Store.AllStateVectors != null;

    bool useParallel = USE_PARALLEL_COPY && numReachable >= PARALLEL_COPY_MIN_NODES;
    ParentLinks parentLinks = new(numReachable);
    if (useParallel)
    {
      // Each node writes disjoint memory (its own node slot + freshly-allocated header/edge blocks);
      // block allocation is thread-safe; oldToNew and the source graph are read-only.
      // Each worker sub-allocates header/edge blocks from private runs (see CopyArena).
      Parallel.ForEach(Partitioner.Create(0, numReachable, NODES_PER_RANGE),
                       () => new CopyArena(),
                       (range, _, arena) =>
                       {
                         ReadOnlySpan<int> order = CollectionsMarshal.AsSpan(newToOld);
                         fixed (int* oldToNewPtr = oldToNew)
                         {
                           for (int k = range.Item1; k < range.Item2; k++)
                           {
                             PrefetchAhead(oldGraph, order, k, allHeaders: true);
                             PrefetchChildIndices(oldGraph, order, k, oldToNewPtr);
                             CopyNode(oldGraph, newGraph, order[k], k + 1, oldToNew, hasState, parentLinks, arena.AdditionalParents, arena);
                           }
                         }
                         return arena;
                       },
                       arena => parentLinks.AddAdditional(arena.AdditionalParents));
    }
    else
    {
      List<(int parent, int child)> additionalParents = new();
      for (int k = 0; k < numReachable; k++)
      {
        CopyNode(oldGraph, newGraph, newToOld[k], k + 1, oldToNew, hasState, parentLinks, additionalParents);
      }
      parentLinks.AddAdditional(additionalParents);
    }

    // Establish the used-node count for the new graph (null node 0 + nodes [1..numReachable]).
    newGraph.NodesStore.nextFreeIndex.Value = numReachable + 1;
    if (hasState)
    {
      newGraph.NodesStore.AllStates = newGraph.Store.AllStateVectors;
    }

    parentLinks.Install(newGraph);

    double copySeconds = swPhase.Elapsed.TotalSeconds;

    // ---- Phase E5: rebuild all derived state via the shared rewriter tail phases ----
    swPhase.Restart();
    GraphRewriter.FinalizePhaseTimings finalizeTimings = GraphRewriter.FinalizeAfterCopy(newGraph, numReachable, priorMoves, nodesComplete: true);
    double finalizeSeconds = swPhase.Elapsed.TotalSeconds;

    // Carry over the cross-graph evaluation-reuse provider (opponent graph reuse). The MCGSSearch
    // re-attach site only runs on the from-scratch branch, so we must propagate it here.
    if (carryOverDictionaries)
    {
      newGraph.ReuseGraphProvider = oldGraph.ReuseGraphProvider;
    }

    float retention = numUsedOld > 0 ? (float)numReachable / numUsedOld : 0f;
    double elapsedSeconds = enumerateSeconds + copySeconds + finalizeSeconds;
    return new ExtractResult(newGraph, numUsedOld, numReachable, elapsedSeconds, retention, true,
                             enumerateSeconds, copySeconds, finalizeSeconds, finalizeTimings, useParallel);
  }


  /// <summary>
  /// Copies a single reachable node (its struct, optional state vector, and policy/edges) from the
  /// old graph into the new graph at the given new index. Thread-safe for concurrent invocation on
  /// DISTINCT (oldIdx, newIdx) pairs: it writes only to <paramref name="newIdx"/>'s node slot and to
  /// header/edge blocks it allocates itself (allocation is thread-safe), and reads only read-only
  /// state (the source graph and <paramref name="oldToNew"/>).
  /// </summary>
  /// <summary>
  /// Private allocation runs for one copying thread. Without these, every thread bump-allocates
  /// its header and edge blocks from the single shared frontier of each store, so each fresh 4 KB
  /// page of the new graph is first written by many threads at once: all of them take a page fault
  /// for it, the kernel allocates and zeroes a page for each, and all but one are thrown away
  /// (measured: ~12 page faults per page actually needed, and ~30 of 32 cores in the kernel).
  /// </summary>
  sealed class CopyArena
  {
    public long HdrNext, HdrEnd, EdgeNext, EdgeEnd;
    public readonly List<(int parent, int child)> AdditionalParents = new();
  }


  /// <summary>
  /// Number of consecutive nodes assigned to a thread at a time.
  /// </summary>
  const int NODES_PER_RANGE = 4096;


  /// <summary>
  /// Collects the parent links of the new graph while its nodes are being copied (concurrently, in any order).
  ///
  /// The first parent of each node must be such that following first parents always leads to the root
  /// (see GraphRewriter.Phase5RebuildParentStore). Here it is the parent with the smallest new index. This has the
  /// required property because new indices were assigned in breadth first order: the node from which a node was
  /// discovered has a smaller index than the node itself, therefore so does its parent with the smallest index.
  /// </summary>
  sealed class ParentLinks
  {
    /// <summary>
    /// For each node (by new index) its parent with the smallest index so far seen, or 0 if none.
    /// </summary>
    readonly int[] firstParent;

    /// <summary>
    /// All other parents (which only transposition nodes have).
    /// </summary>
    readonly List<List<(int parent, int child)>> additional = new();


    public ParentLinks(int numNodes) => firstParent = new int[numNodes + 1];


    /// <summary>
    /// Records a link. If this is not the first one for the child then the
    /// parent having the larger index is appended to the list of the calling thread.
    /// </summary>
    public void Add(int parent, int child, List<(int parent, int child)> additionalParents)
    {
      ref int slot = ref firstParent[child];
      int existing = Interlocked.CompareExchange(ref slot, parent, 0);
      while (existing != 0)
      {
        if (parent >= existing)
        {
          additionalParents.Add((parent, child));
          return;
        }

        int seen = Interlocked.CompareExchange(ref slot, parent, existing);
        if (seen == existing)
        {
          additionalParents.Add((existing, child));
          return;
        }
        existing = seen;
      }
    }


    /// <summary>
    /// Contributes a list of additional parents filled by one thread.
    /// </summary>
    public void AddAdditional(List<(int parent, int child)> additionalParents)
    {
      lock (additional)
      {
        additional.Add(additionalParents);
      }
    }


    /// <summary>
    /// Creates all links in the new graph (to which there must be no concurrent access).
    /// </summary>
    public void Install(Graph graph)
    {
      Parallel.ForEach(Partitioner.Create(GraphStore.ROOT_NODE_INDEX, firstParent.Length, 16 * NODES_PER_RANGE), range =>
      {
        for (int i = range.Item1; i < range.Item2; i++)
        {
          if (firstParent[i] != 0)
          {
            graph.NodesBasePtr[i].ParentsHeader = firstParent[i];
          }
        }
      });

      // The links of any one child must all be created by the same thread.
      graph.Store.IsRewriting = true;
      int numPartitions = System.Environment.ProcessorCount;
      Parallel.For(0, numPartitions, partition =>
      {
        foreach (List<(int parent, int child)> links in additional)
        {
          foreach ((int parent, int child) in links)
          {
            if (child % numPartitions == partition)
            {
              graph.ParentsStore.CreateParentEdge(new NodeIndex(parent), new NodeIndex(child));
            }
          }
        }
      });
      graph.Store.IsRewriting = false;
    }
  }

  const int ARENA_HDR_BLOCKS = 8192;
  const int ARENA_EDGE_BLOCKS = 16384;


  static void CopyNode(Graph oldGraph, Graph newGraph, int oldIdx, int newIdx, int[] oldToNew, bool hasState,
                       ParentLinks parentLinks, List<(int parent, int child)> additionalParents,
                       CopyArena arena = null)
  {
    ref GNodeStruct srcRef = ref oldGraph.NodesBufferOS[oldIdx];

    // Whole-struct copy (carries N/Q/D/WinP/LossP/Hash/Terminal/pieces/uncertainty/MRaw/miscFields).
    newGraph.NodesBufferOS[newIdx] = srcRef;
    ref GNodeStruct dstRef = ref newGraph.NodesBufferOS[newIdx];

    // Parent linkage is created by ParentLinks.Install; the flags of the new root are set in Phase 5b.
    dstRef.ParentsHeader = default;
    dstRef.miscFields.IsGraphRoot = false;
    dstRef.miscFields.IsSearchRoot = false;

    // Carry over the per-node state vector reference, if any.
    if (hasState && oldIdx < oldGraph.Store.AllStateVectors.Length)
    {
      newGraph.Store.AllStateVectors[newIdx] = oldGraph.Store.AllStateVectors[oldIdx];
    }

    int nPol = srcRef.NumPolicyMoves;

    if (srcRef.edgeHeaderBlockIndexOrDeferredNode.IsNodeIndex)
    {
      // Deferred-policy leaf: its policy lives on another (materialized) node in the OLD graph.
      // Follow the deferral chain to the source and materialize the policy into the new node.
      GNode source = oldGraph[srcRef.edgeHeaderBlockIndexOrDeferredNode.NodeIndex];
      while (source.NodeRef.edgeHeaderBlockIndexOrDeferredNode.IsNodeIndex)
      {
        source = oldGraph[source.NodeRef.edgeHeaderBlockIndexOrDeferredNode.NodeIndex];
      }

      dstRef.edgeHeaderBlockIndexOrDeferredNode.Clear();
      dstRef.NumPolicyMoves = 0;               // AllocateAndCopyPolicyValues requires these preconditions
      dstRef.NumEdgesExpanded = 0;             // deferred nodes are always leaves

      GNode dstNode = newGraph[newIdx];
      using (new NodeLockBlock(dstNode))       // AllocatedEdgeHeaders asserts the target node is locked
      {
        Graph.AllocateAndCopyPolicyValues(source, dstNode);
      }
    }
    else if (nPol == 0)
    {
      // No policy (e.g. terminal or not-yet-evaluated leaf): no edge headers.
      dstRef.edgeHeaderBlockIndexOrDeferredNode.Clear();
      dstRef.NumEdgesExpanded = 0;
    }
    else
    {
      // Materialized node: copy edge headers, and copy each expanded edge into fresh edge blocks.
      int numExp = srcRef.NumEdgesExpanded;
      int srcHdrBlock = srcRef.edgeHeaderBlockIndexOrDeferredNode.BlockIndexIntoEdgeHeaderStore;
      Span<GEdgeHeaderStruct> srcHeaders = oldGraph.EdgeHeadersStore.SpanAtBlockIndex(srcHdrBlock, (byte)nPol);

      int dstHdrBlock;
      if (arena != null)
      {
        int hdrBlocksNeeded = newGraph.EdgeHeadersStore.NumBlocksReservedForNumItems(nPol);
        if (arena.HdrNext + hdrBlocksNeeded > arena.HdrEnd)
        {
          arena.HdrNext = newGraph.EdgeHeadersStore.AllocateEntriesStartBlock(ARENA_HDR_BLOCKS * (int)GEdgeHeadersStore.NUM_EDGE_HEADERS_PER_BLOCK);
          arena.HdrEnd = arena.HdrNext + ARENA_HDR_BLOCKS;
        }
        dstHdrBlock = (int)arena.HdrNext;
        arena.HdrNext += hdrBlocksNeeded;
      }
      else
      {
        dstHdrBlock = (int)newGraph.EdgeHeadersStore.AllocateEntriesStartBlock(nPol);
      }
      dstRef.edgeHeaderBlockIndexOrDeferredNode = new EdgeHeaderBlockIndexOrNodeIndex(dstHdrBlock);
      Span<GEdgeHeaderStruct> dstHeaders = newGraph.EdgeHeadersStore.SpanAtBlockIndex(dstHdrBlock, (byte)nPol);

      // Copy all headers verbatim. For unexpanded headers this carries (move, P) in the existing
      // non-ascending-P order; for expanded headers it carries the OLD edge-block index which is
      // corrected by ForceSetEdgeBlockIndex below.
      srcHeaders.CopyTo(dstHeaders);

      // Copy expanded edges. Edge at header index i lives at offset (i % 4) of the block for
      // group (i / 4); all four headers of a group share one edge block (matches InitializeNewEdge
      // and the layout the validator enforces). In a valid quiescent graph headers [0..numExp) are
      // a contiguous expanded prefix, so a new block is allocated exactly at each group start.
      int newEdgeBlock = 0;
      for (int i = 0; i < numExp; i++)
      {
        Debug.Assert(srcHeaders[i].IsExpanded, "Expanded prefix invariant violated in source graph");

        int offset = i % GEdgeStore.NUM_EDGES_PER_BLOCK;
        if (offset == 0)
        {
          if (arena != null)
          {
            if (arena.EdgeNext >= arena.EdgeEnd)
            {
              arena.EdgeNext = newGraph.EdgesStore.AllocateBlocks(ARENA_EDGE_BLOCKS);
              arena.EdgeEnd = arena.EdgeNext + ARENA_EDGE_BLOCKS;
            }
            newEdgeBlock = (int)arena.EdgeNext++;
          }
          else
          {
            newEdgeBlock = (int)newGraph.EdgesStore.AllocatedNewBlock();   // fresh block: trailing slots are zero
          }
        }

        int srcEdgeBlock = srcHeaders[i].EdgeStoreBlockIndex;
        GEdgeStruct edgeCopy = oldGraph.EdgesStore.SpanAtBlockIndex(srcEdgeBlock)[offset];

        // No visits may be in flight in a quiescent graph; clear defensively.
        edgeCopy.NumInFlight0 = 0;
        edgeCopy.NumInFlight1 = 0;

        // Remap the child index. ChildEdge children are always reachable (BFS), so map > 0.
        // Terminal edges may carry a stale/unreachable child pointer (never dereferenced); null it.
        if (!edgeCopy.ChildNodeIndex.IsNull)
        {
          int oc = edgeCopy.ChildNodeIndex.Index;
          int nc = (oc > 0 && oc < oldToNew.Length) ? oldToNew[oc] : 0;
          edgeCopy.ChildNodeIndex = nc > 0 ? new NodeIndex(nc) : default;

          if (nc > 0 && edgeCopy.Type == GEdgeStruct.EdgeType.ChildEdge)
          {
            parentLinks.Add(newIdx, nc, additionalParents);
          }
        }

        newGraph.EdgesStore.SpanAtBlockIndex(newEdgeBlock)[offset] = edgeCopy;
        dstHeaders[i].ForceSetEdgeBlockIndex(newEdgeBlock);
      }
    }
  }
}
