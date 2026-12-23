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
using System.Threading;

using Ceres.Base.Misc;
using Ceres.Base.OperatingSystem;
using Ceres.Chess;
using Ceres.Chess.Positions;
using Ceres.MCGS.Graphs;
using Ceres.MCGS.Graphs.GNodes;
using Ceres.MCGS.Graphs.GraphStores;
using Ceres.MCGS.Search.Params;

#endregion

namespace Ceres.MCGS.Search.Coordination;

/// <summary>
/// Manages graph reuse decisions for MCGS search. When a prior graph can be carried forward to the
/// current position, decides whether to:
///   - REUSE   it unchanged (search descends from the search root), or
///   - EXTRACT the subgraph still reachable from the search root into a fresh, smaller graph, or
///   - ABANDON it and search from scratch.
///
/// Reuse is free and loses nothing, so the other actions are taken only to manage memory
/// (see <see cref="DecideAction"/> for the policy).
/// </summary>
public static class GraphReuseManager
{
  #region Constants

  /// <summary>
  /// A reused graph containing fewer than this many nodes is "trivially small":
  /// it is always reused as-is (never extracted or abandoned), since its memory footprint
  /// (well under 1 GB) is not worth reclaiming. This is deliberately based on the node count
  /// rather than root visits (N): visits can grow almost without bound while the node count
  /// stays tiny (e.g. when repeated visits to nearby terminal/mate nodes dominate the search),
  /// and N is not a measure of graph size or memory.
  /// </summary>
  public const int TRIVIALLY_SMALL_NUM_NODES = 1_000_000;

  #endregion

  #region Action

  /// <summary>
  /// The action chosen for a reusable graph.
  /// </summary>
  private enum GraphReuseAction
  {
    /// <summary>Keep the existing graph unchanged (search descends from the search root).</summary>
    Reuse,

    /// <summary>Copy the subgraph reachable from the search root into a fresh, smaller graph.</summary>
    Extract,

    /// <summary>
    /// Copy the subgraph reachable from the search root into a fresh graph with LARGER stores,
    /// because the current (small-tier) stores cannot accommodate the upcoming search.
    /// Same mechanism as Extract (all evaluations reachable from the search root are preserved);
    /// only the target store size differs.
    /// </summary>
    Promote,

    /// <summary>Discard the graph; the next search starts from scratch.</summary>
    Abandon
  }

  /// <summary>
  /// Outcome of <see cref="DecideAction"/>: the chosen action, an explanation (null for plain reuse),
  /// and instrumentation from the reachability check. <see cref="ReachableNodes"/> is -1 when the
  /// decision short-circuited without running the BFS (trivially-small or low-memory graph).
  /// </summary>
  private readonly record struct ReuseDecision(GraphReuseAction Action, string Reason,
                                               double ReachabilityCheckSeconds, int ReachableNodes,
                                               GraphExtractor.ReachableSet Reachable);

  #endregion

  #region Diagnostic counters

  // Cumulative (process-wide) tallies of what happened to reusable graphs, so a long run can be
  // summarized without parsing the per-decision log lines below. Every decision path increments
  // exactly one counter. Purely diagnostic - nothing reads these to make decisions.

  static long numReuse;
  static long numExtract;
  static long numPromote;
  static long numAbandonPolicy;
  static long numAbandonExtractFailed;
  static long numNotContinuable;

  /// <summary>Graphs carried forward unchanged.</summary>
  public static long NumReuse => Volatile.Read(ref numReuse);

  /// <summary>Graphs replaced by a smaller extracted copy of the reachable subgraph.</summary>
  public static long NumExtract => Volatile.Read(ref numExtract);

  /// <summary>Graphs copied into LARGER stores because the original (small-tier) stores were too
  /// small for the upcoming search (all reachable evaluations preserved; nothing discarded).</summary>
  public static long NumPromote => Volatile.Read(ref numPromote);

  /// <summary>Graphs discarded by the memory/utilization policy (see DecideAction).</summary>
  public static long NumAbandonPolicy => Volatile.Read(ref numAbandonPolicy);

  /// <summary>Graphs discarded because a decided extraction (or promotion) did not complete.</summary>
  public static long NumAbandonExtractFailed => Volatile.Read(ref numAbandonExtractFailed);

  /// <summary>
  /// Graphs dropped before any reuse decision because they did not continue the current position
  /// (history mismatch, reuse disabled, or an unevaluated root) - not a policy abandonment.
  /// </summary>
  public static long NumNotContinuable => Volatile.Read(ref numNotContinuable);

  /// <summary>Total graphs discarded, by any route.</summary>
  public static long NumAbandonTotal => NumAbandonPolicy + NumAbandonExtractFailed;


  /// <summary>
  /// Resets all counters. Call at the start of a run if per-run rather than per-process figures
  /// are wanted (they are never reset automatically).
  /// </summary>
  public static void ResetStats()
  {
    Volatile.Write(ref numReuse, 0);
    Volatile.Write(ref numExtract, 0);
    Volatile.Write(ref numPromote, 0);
    Volatile.Write(ref numAbandonPolicy, 0);
    Volatile.Write(ref numAbandonExtractFailed, 0);
    Volatile.Write(ref numNotContinuable, 0);
  }


  /// <summary>
  /// Returns a one-line summary of the cumulative outcome counts.
  /// </summary>
  public static string StatsSummary()
    => $"[reuse={NumReuse:N0} extract={NumExtract:N0} promote={NumPromote:N0} abandon={NumAbandonTotal:N0}"
     + $"(policy={NumAbandonPolicy:N0},extractFailed={NumAbandonExtractFailed:N0})"
     + $" notContinuable={NumNotContinuable:N0}]";

  #endregion

  #region Benchmark hooks (used by the REUSEBENCH harness)

  /// <summary>
  /// Benchmarking aid: when non-null, bypasses the policy in DecideAction (except for the
  /// mandatory store-capacity promotion). 0 = always reuse, 1 = always extract, 2 = always abandon.
  /// </summary>
  public static int? BenchForcedAction = System.Environment.GetEnvironmentVariable("CERES_REUSE_FORCE") switch
  {
    "reuse" => 0,
    "extract" => 1,
    "abandon" => 2,
    _ => null
  };

  /// <summary>
  /// Benchmarking aid: timing/outcome of the most recent PrepareGraphToUse call.
  /// </summary>
  public record BenchPrepareStats(string Action, string Reason, double DecideSeconds, double BFSSeconds,
                                  int ReachableNodes, int NodesBefore, int NodesAfter,
                                  double ExtractCopySeconds, double ExtractFinalizeSeconds,
                                  double DisposeOldSeconds, double TotalSeconds,
                                  double MemoryUsedFraction, long MemoryUsedBytes,
                                  GraphExtractor.ExtractResult Extract);

  public static BenchPrepareStats BenchLastPrepare;

  [ThreadStatic] static double benchLastMemFraction;
  [ThreadStatic] static long benchLastMemBytes;

  #endregion

  #region Graph Reuse Decision

  /// <summary>
  /// Determines if a prior graph can be reused for the current search.
  /// Returns the graph if reusable, null otherwise (disposing the graph if not reusable).
  /// </summary>
  public static Graph TryReuseGraph(ParamsSearch paramsSearch,
                                    PositionWithHistory priorMoves,
                                    Graph graphToPossiblyReuse,
                                    out GraphRootToSearchRootNodeInfo searchRootNodeInfo,
                                    out List<GraphRootToSearchRootNodeInfo> searchRootPathFromGraphRoot)
  {
    searchRootNodeInfo = default;
    searchRootPathFromGraphRoot = null;

    // No graph to reuse
    if (graphToPossiblyReuse == null)
    {
      return null;
    }

    // Graph reuse disabled or no valid continuation
    if (!paramsSearch.GraphReuseEnabled
     || !graphToPossiblyReuse.Store.PositionHistory.HasContinuationOf(priorMoves))
    {
      Interlocked.Increment(ref numNotContinuable);
      graphToPossiblyReuse.Dispose();
      return null;
    }

    // Try to find path from graph root to search root
    searchRootPathFromGraphRoot = graphToPossiblyReuse.GuardedFindPathAlongPositionWithHistory(priorMoves);
    if (searchRootPathFromGraphRoot == null)
    {
      // History prefix mismatch (or path lookup failed); cannot reuse.
      Interlocked.Increment(ref numNotContinuable);
      graphToPossiblyReuse.Dispose();
      return null;
    }

    // Identical position: the new search root IS the graph root (path has no moves below the root).
    // Reuse the whole graph as-is. MCGSEngine sets SearchRootNode = graph root when the path is empty
    // (exactly as for a freshly created graph), so leaving the path empty resumes the existing root.
    // Only searchRootNodeInfo.ChildNode is consumed downstream in this case (graph-rewrite decision and
    // per-game time allocation); the remaining fields are unused here and passed as default.
    if (searchRootPathFromGraphRoot.Count == 0)
    {
      GNode rootNode = graphToPossiblyReuse.GraphRootNode;
      if (!rootNode.IsEvaluated)
      {
        Interlocked.Increment(ref numNotContinuable);
        graphToPossiblyReuse.Dispose();
        searchRootPathFromGraphRoot = null;
        return null;
      }

      searchRootNodeInfo = new GraphRootToSearchRootNodeInfo(rootNode, default, default, default, default, false);
      graphToPossiblyReuse.SetSearchRootNode(rootNode.Index);
      return graphToPossiblyReuse;
    }

    // Search root is one or more plies below the graph root: reuse the subtree rooted at it.
    // (Count == 1 — a single-ply advance — is reused too; this is what lets sequential
    // position-by-position analysis, e.g. the game-analyze move range, continue the prior
    // search. All SearchRootPathFromGraphRoot consumers handle a length-1 path generically.)
    searchRootNodeInfo = searchRootPathFromGraphRoot[^1];

    // Search root node must be evaluated
    if (!searchRootNodeInfo.ChildNode.IsEvaluated)
    {
      Interlocked.Increment(ref numNotContinuable);
      graphToPossiblyReuse.Dispose();
      searchRootNodeInfo = default;
      searchRootPathFromGraphRoot = null;
      return null;
    }

    // Graph is reusable
    graphToPossiblyReuse.SetSearchRootNode(searchRootNodeInfo.ChildNode.Index);
    return graphToPossiblyReuse;
  }


  /// <summary>
  /// Decides what to do with a reusable graph (reuse / extract / promote / abandon) and carries out
  /// the decision (disposing the old graph when it is replaced or abandoned). Returns the graph to
  /// use for the upcoming search: the original graph (reuse), a freshly-extracted graph (extract:
  /// smaller stores' content; promote: larger stores), or null (abandon, or no graph to process).
  /// </summary>
  /// <param name="graph">The reusable graph (its search root is already set), or null.</param>
  /// <param name="searchRootNodeInfo">Info about the search root node.</param>
  /// <param name="searchRootPathFromGraphRoot">Path graph-root → search-root; cleared if the graph is replaced/abandoned.</param>
  /// <param name="paramsSearch">Search parameters (for the memory budget).</param>
  /// <param name="searchLimit">Current search limit (for the time budget).</param>
  /// <param name="priorMoves">Position+history for the new search root.</param>
  /// <param name="minStoreNodesNeeded">Estimated node capacity (with headroom) the upcoming search
  /// requires of the store; 0 to skip the capacity check.</param>
  /// <param name="promoteTargetMaxNodes">Store size (nodes) to promote to if the store's capacity
  /// is below <paramref name="minStoreNodesNeeded"/> (normally the full-tier size).</param>
  public static Graph PrepareGraphToUse(Graph graph,
                                        GraphRootToSearchRootNodeInfo searchRootNodeInfo,
                                        ref List<GraphRootToSearchRootNodeInfo> searchRootPathFromGraphRoot,
                                        ParamsSearch paramsSearch,
                                        SearchLimit searchLimit,
                                        PositionWithHistory priorMoves,
                                        long minStoreNodesNeeded = 0,
                                        int promoteTargetMaxNodes = 0)
  {
    if (graph == null)
    {
      BenchLastPrepare = null;
      return null;
    }

    Stopwatch swBench = Stopwatch.StartNew();
    int benchNodesBefore = graph.Store.NodesStore.NumUsedNodes;
    benchLastMemFraction = double.NaN;
    benchLastMemBytes = 0;
    ReuseDecision decision = DecideAction(graph, searchRootNodeInfo, searchRootPathFromGraphRoot, paramsSearch, searchLimit,
                                          minStoreNodesNeeded, promoteTargetMaxNodes);
    double benchDecideSeconds = swBench.Elapsed.TotalSeconds;
    string reason = decision.Reason;

    if (decision.Action == GraphReuseAction.Reuse)
    {
      Interlocked.Increment(ref numReuse);
      MaybeLogReachabilityCheck("REUSE", decision, graph);
      BenchLastPrepare = new BenchPrepareStats("Reuse", reason, benchDecideSeconds, decision.ReachabilityCheckSeconds,
                                               decision.ReachableNodes, benchNodesBefore, benchNodesBefore, 0, 0, 0,
                                               swBench.Elapsed.TotalSeconds, benchLastMemFraction, benchLastMemBytes, null);
      return graph;
    }

    bool extractionFellThrough = false;
    if (decision.Action == GraphReuseAction.Extract
     || decision.Action == GraphReuseAction.Promote)
    {
      bool isPromotion = decision.Action == GraphReuseAction.Promote;

      // Reuse the reachable set the decision already enumerated — single BFS, no re-enumeration.
      // A promotion targets larger stores (the whole point); an ordinary extract keeps the same size.
      GraphExtractor.ExtractResult ex = GraphExtractor.ExtractFromReachable(
        graph, searchRootNodeInfo.ChildNode.Index, priorMoves, decision.Reachable, decision.ReachabilityCheckSeconds,
        maxNodesTargetStore: isPromotion ? promoteTargetMaxNodes : -1);
      if (ex.Succeeded)
      {
        if (isPromotion)
        {
          Interlocked.Increment(ref numPromote);
        }
        else
        {
          Interlocked.Increment(ref numExtract);
        }
        LogExtraction(ex, searchRootNodeInfo.ChildNode.N, reason,
                      graph.Store.NodesStore.MaxNodes,
                      isPromotion ? promoteTargetMaxNodes : -1);

        // Switch over to the new graph and dispose the old one. Returning a different
        // Graph object is contract-compatible with the caller (it installs whatever is returned);
        // the search root is now the graph root, so clear the path.
        int recentNodesPerSearch = graph.ReuseRecentNodesPerSearch;
        int recentMemoryGrowthNodes = graph.ReuseRecentMemoryGrowthNodes;
        Stopwatch swDispose = Stopwatch.StartNew();
        DisposeGraphNoLongerInUse(graph);
        double disposeSeconds = swDispose.Elapsed.TotalSeconds;
        searchRootPathFromGraphRoot = null;

        // Every node of the new graph is reachable from its root (which is the search root).
        ex.NewGraph.ReuseRecentNodesPerSearch = recentNodesPerSearch;
        ex.NewGraph.ReuseRecentMemoryGrowthNodes = recentMemoryGrowthNodes;
        ex.NewGraph.ReuseLiveUpperBound = ex.NodesAfter;
        ex.NewGraph.ReuseLiveLowerBound = ex.NodesAfter;
        ex.NewGraph.ReuseNodesAtLastDecision = ex.NodesAfter;
        ex.NewGraph.ReusePathLengthAtLastDecision = 0;
        NoteExtractionSpeed(ex.NewGraph, ex.ElapsedSeconds + disposeSeconds);
        BenchLastPrepare = new BenchPrepareStats(isPromotion ? "Promote" : "Extract", reason, benchDecideSeconds,
                                                 decision.ReachabilityCheckSeconds, decision.ReachableNodes,
                                                 benchNodesBefore, ex.NodesAfter, ex.CopySeconds, ex.FinalizeSeconds,
                                                 disposeSeconds, swBench.Elapsed.TotalSeconds,
                                                 benchLastMemFraction, benchLastMemBytes, ex);
        return ex.NewGraph;
      }

      // Extraction unexpectedly failed: fall through to abandonment rather than carry an over-budget
      // (or too-small) graph. For the too-small case the caller (MCGSSearch) then creates a fresh
      // graph sized for the current limits, so capacity is restored either way.
      extractionFellThrough = true;
      reason = (isPromotion ? "promotion (enlarging copy) did not complete; " : "extraction did not complete; ") + reason;
    }

    // Abandon (decided, or extraction fell through).
    if (extractionFellThrough)
    {
      Interlocked.Increment(ref numAbandonExtractFailed);
    }
    else
    {
      Interlocked.Increment(ref numAbandonPolicy);
    }

    LogAbandon(graph, searchRootNodeInfo, reason);
    MaybeLogReachabilityCheck("ABANDON", decision, graph);
    Stopwatch swDisposeAbandon = Stopwatch.StartNew();
    DisposeGraphNoLongerInUse(graph);
    double disposeAbandonSeconds = swDisposeAbandon.Elapsed.TotalSeconds;
    searchRootPathFromGraphRoot = null;
    BenchLastPrepare = new BenchPrepareStats(extractionFellThrough ? "AbandonExtractFailed" : "Abandon", reason,
                                             benchDecideSeconds, decision.ReachabilityCheckSeconds, decision.ReachableNodes,
                                             benchNodesBefore, 0, 0, 0, disposeAbandonSeconds,
                                             swBench.Elapsed.TotalSeconds, benchLastMemFraction, benchLastMemBytes, null);
    return null;
  }


  #region Policy constants

  /// <summary>
  /// Planning figure for resident memory per graph node (native stores plus transposition dictionary).
  /// Measured Nov 2026: 361-366 bytes in the stores, about 28 in the dictionary, 375-470 all-in.
  /// </summary>
  const double BYTES_PER_NODE = 425;

  /// <summary>
  /// While an extraction runs, the old and the new graph coexist; the new one needs this multiple of
  /// its node count times BYTES_PER_NODE (temporaries of the copy included).
  /// </summary>
  const double COPY_MEMORY_OVERHEAD = 1.10;

  /// <summary>
  /// Room (in moves of search) which must remain in the node store and in the memory budget.
  /// With less than this the graph must be compacted now, or else abandoned.
  /// </summary>
  const double MOVES_OF_HEADROOM_REQUIRED = 2.0;

  /// <summary>
  /// How many moves ahead the guarded extraction looks: it is taken once a copy of the live part of
  /// the graph would no longer fit in memory this many moves from now. Deliberately further ahead than
  /// MOVES_OF_HEADROOM_REQUIRED: the interval in which a copy still fits but soon will not must be wide
  /// enough that a decision is certain to fall inside it (otherwise the graph ends up abandoned).
  /// </summary>
  const double GUARD_MOVES_LOOKAHEAD = 4.0;

  /// <summary>
  /// Below this share of the memory budget (and of the node store) nothing is done at all:
  /// no reachability count, no extraction. Reusing the graph as it stands costs nothing and
  /// (measured) searches no slower than a compacted one, so compaction is purely memory management.
  /// </summary>
  public const double OPPORTUNISTIC_MIN_PRESSURE = 0.50;

  /// <summary>
  /// Opportunistic extraction: taken when no more than this fraction of the graph is still reachable
  /// and the extraction is estimated to take no more than this fraction of the time for the move.
  /// </summary>
  public const double OPPORTUNISTIC_MAX_LIVE_FRACTION = 0.25;
  public const double OPPORTUNISTIC_MAX_TIME_FRACTION = 0.10;

  /// <summary>
  /// Guarded extraction: once a copy of everything still reachable would no longer fit within the memory
  /// budget two moves from now, extract while it still does, on more generous terms.
  ///
  /// Declining here usually means that the graph has to be abandoned a few moves later, because by then a copy no
  /// longer fits. The cost of an extraction per move of room which it gains is proportional to live / (1 - live)
  /// and inversely proportional to the extraction speed. As extraction became at least 3 times faster (Dec 2026)
  /// the limit was raised from 0.50 to 0.75, at which this cost is the same as it was before.
  /// </summary>
  public const double GUARD_MAX_LIVE_FRACTION = 0.75;
  public const double GUARD_MAX_TIME_FRACTION = 0.25;

  /// <summary>
  /// Obligatory extraction (room for fewer than MOVES_OF_HEADROOM_REQUIRED moves): the last terms on which
  /// extraction is preferred to abandoning the graph.
  /// </summary>
  public const double OBLIGATORY_MAX_LIVE_FRACTION = 0.85;
  public const double OBLIGATORY_MAX_TIME_FRACTION = 0.50;

  /// <summary>
  /// Graphs smaller than this are never extracted opportunistically (not worth the bother).
  /// </summary>
  public const int MIN_NODES_FOR_OPPORTUNISTIC_EXTRACT = 5_000_000;

  /// <summary>
  /// A count which stopped at its threshold is not repeated until the threshold has grown by this factor
  /// (or an irreversible move has been played).
  /// </summary>
  const double RECOUNT_THRESHOLD_GROWTH = 1.10;

  /// <summary>
  /// Rate at which a discarded graph's memory is returned to the operating system (measured 12-22 GB/sec).
  /// </summary>
  const double DISPOSE_BYTES_PER_SEC = 12e9;

  /// <summary>
  /// Extraction speed (retained nodes per second, enumeration and disposal included) used to estimate
  /// the cost of an extraction. Starts at a conservative figure and thereafter tracks what this process
  /// actually achieves. Measured Dec 2026 with 7.5 million nodes retained: on 10 cores 10-13M for the first
  /// extraction of a process and then 18-20M, on 2 cores 8M and then 12M.
  /// </summary>
  static double extractNodesPerSecond = 7_500_000;

  /// <summary>
  /// Same, for graphs which also have a dictionary of positions with their history.
  /// Rebuilding this takes most of the time (about 4M measured on 10 cores).
  /// </summary>
  static double extractNodesPerSecondWithHistory = 2_500_000;

  static ref double ExtractNodesPerSecond(Graph graph)
    => ref graph.HasPositionAndSequenceDictionary ? ref extractNodesPerSecondWithHistory : ref extractNodesPerSecond;

  /// <summary>
  /// If a graph which has been replaced (by an extracted copy) or abandoned is released on a background
  /// thread instead of before the search starts. Returning its memory to the operating system takes
  /// 2-5 seconds at 100-200M nodes, which would otherwise come out of the time for the move.
  /// Nothing refers to the old graph any more at that point. CERES_SYNC_DISPOSE=1 restores the
  /// synchronous release (for measurement only).
  /// </summary>
  static readonly bool DISPOSE_IN_BACKGROUND = System.Environment.GetEnvironmentVariable("CERES_SYNC_DISPOSE") != "1";

  /// <summary>
  /// Releases a graph which is no longer in use, on a background thread (see DISPOSE_IN_BACKGROUND).
  /// </summary>
  static void DisposeGraphNoLongerInUse(Graph graph)
  {
    if (!DISPOSE_IN_BACKGROUND)
    {
      graph.Dispose();
      return;
    }

    Thread thread = new(() =>
    {
      try
      {
        graph.Dispose();
      }
      catch (Exception exc)
      {
        ConsoleUtils.WriteLineColored(ConsoleColor.Red, "Background release of graph failed: " + exc.Message);
      }
    })
    { IsBackground = true, Name = "CeresGraphDispose", Priority = ThreadPriority.BelowNormal };
    thread.Start();
  }


  static void NoteExtractionSpeed(Graph newGraph, double seconds)
  {
    // (Small extractions are dominated by fixed costs and would make large ones appear too slow.)
    int nodesRetained = newGraph.Store.NodesStore.NumUsedNodes;
    if (nodesRetained >= 1_000_000)
    {
      double observed = Math.Clamp(nodesRetained / seconds, 200_000, 50_000_000);
      ref double nodesPerSecond = ref ExtractNodesPerSecond(newGraph);
      nodesPerSecond = 0.5 * nodesPerSecond + 0.5 * observed;
    }
  }

  #endregion


  /// <summary>
  /// Decides what to do with a reusable graph.
  ///
  /// Reusing the graph unchanged is free and loses nothing, and a compacted graph searches no faster
  /// (measured), so compaction is treated purely as memory management:
  ///
  ///   1. Store too small for the search and a larger one is permitted          -> promote (as before).
  ///   2. Graph trivially small, or memory and node store both less than half used -> reuse; nothing is measured.
  ///   3. Otherwise, extract if the part of the graph still reachable from the search root is
  ///        - at most 25% of it and costs at most 10% of the move                         (opportunistic), or
  ///        - at most 75% / 25% of the move, when a copy would no longer fit four moves from now (guarded), or
  ///        - at most 85% / 50% of the move, when room for fewer than two more moves remains (obligatory);
  ///      and only if old and new graph together fit within the memory budget.
  ///   4. If room for fewer than two moves remains and extraction does not qualify  -> abandon (logged in red).
  ///   5. Otherwise -> reuse.
  ///
  /// How much is still reachable is tracked rather than recounted every move. The search root only ever
  /// moves to a descendant, so what is reachable from it is at most what was reachable before plus the nodes
  /// added since; and (measured on complete games) it falls materially below that only when a capture,
  /// pawn move or change of castling rights has been played. A count is therefore made only when it
  /// could change the decision: after such a move, or when the threshold has moved. The count stops as soon
  /// as it exceeds the largest live set that would still be extracted, and its result is reused by the extraction.
  /// </summary>
  private static ReuseDecision DecideAction(
    Graph graph,
    GraphRootToSearchRootNodeInfo searchRootNodeInfo,
    List<GraphRootToSearchRootNodeInfo> searchRootPathFromGraphRoot,
    ParamsSearch paramsSearch,
    SearchLimit searchLimit,
    long minStoreNodesNeeded,
    int promoteTargetMaxNodes)
  {
    GNodeStore nodesStore = graph.Store.NodesStore;
    int totalNodes = nodesStore.NumUsedNodes;
    bool storeTooSmall = minStoreNodesNeeded > 0 && graph.Store.MaxNodes < minStoreNodesNeeded;

    // 1. A store which can never hold the search is promoted (copied into a larger one) whenever
    //    a larger one is permitted, however small or cheap the graph is.
    if (storeTooSmall && promoteTargetMaxNodes > graph.Store.MaxNodes)
    {
      Stopwatch swPromote = Stopwatch.StartNew();
      GraphExtractor.ReachableSet reachablePromote =
        GraphExtractor.EnumerateReachable(graph, searchRootNodeInfo.ChildNode.Index, int.MaxValue);
      return new ReuseDecision(GraphReuseAction.Promote,
        $"store capacity {graph.Store.MaxNodes:N0} nodes < ~{minStoreNodesNeeded:N0} needed; "
      + $"promoting to {promoteTargetMaxNodes:N0}",
        swPromote.Elapsed.TotalSeconds, reachablePromote.Count, reachablePromote);
    }

    // Benchmark override of the policy (REUSEBENCH harness).
    if (BenchForcedAction is int forcedAction)
    {
      if (forcedAction == 2)
      {
        return new ReuseDecision(GraphReuseAction.Abandon, "forced (bench)", 0.0, -1, default);
      }
      else if (forcedAction == 1)
      {
        Stopwatch swForced = Stopwatch.StartNew();
        GraphExtractor.ReachableSet reachableForced =
          GraphExtractor.EnumerateReachable(graph, searchRootNodeInfo.ChildNode.Index, int.MaxValue);
        return new ReuseDecision(GraphReuseAction.Extract, "forced (bench)",
                                 swForced.Elapsed.TotalSeconds, reachableForced.Count, reachableForced);
      }
    }

    // Bounds on the live (still reachable) part of the graph, carried over from the previous decision.
    int pathLength = searchRootPathFromGraphRoot?.Count ?? 0;
    long nodesAddedSince = Math.Max(0, totalNodes - graph.ReuseNodesAtLastDecision);
    long liveUpper = Math.Min(totalNodes, (long)graph.ReuseLiveUpperBound + nodesAddedSince);
    long liveLower = graph.ReuseLiveLowerBound;
    bool irreversibleMovePlayed = pathLength < graph.ReusePathLengthAtLastDecision;
    for (int i = graph.ReusePathLengthAtLastDecision; i < pathLength && !irreversibleMovePlayed; i++)
    {
      irreversibleMovePlayed = searchRootPathFromGraphRoot[i].MoveToChildIrreversible;
    }
    if (irreversibleMovePlayed)
    {
      liveLower = 0;   // the reachable set may have collapsed; nothing is known until it is counted
    }

    // Local helper: records the bounds on the graph (which stays in use) and returns a reuse decision.
    long usedBytesMeasured = -1;
    ReuseDecision Reuse(double countSeconds = 0.0, int nodesCounted = -1)
    {
      if (usedBytesMeasured >= 0)
      {
        graph.ReuseUsedBytesAtLastDecision = usedBytesMeasured;
      }
      graph.ReuseLiveUpperBound = (int)liveUpper;
      graph.ReuseLiveLowerBound = (int)Math.Min(liveLower, liveUpper);
      graph.ReuseNodesAtLastDecision = totalNodes;
      graph.ReusePathLengthAtLastDecision = pathLength;
      return new ReuseDecision(GraphReuseAction.Reuse, null, countSeconds, nodesCounted, default);
    }

    if (BenchForcedAction is int)
    {
      return Reuse();   // forced reuse (bench)
    }

    // 2a. Trivially small graph: always reuse.
    if (totalNodes < TRIVIALLY_SMALL_NUM_NODES)
    {
      return Reuse();
    }

    // How much room is left, in nodes: in the store, and within the memory budget.
    long maxMemoryBytes = paramsSearch.MaxMemoryBytes;
    long usedBytes = ResidentMemoryBytes();
    usedBytesMeasured = usedBytes;
    benchLastMemBytes = usedBytes;
    benchLastMemFraction = maxMemoryBytes > 0 ? usedBytes / (double)maxMemoryBytes : 0;

    long storeRoomNodes = graph.Store.MaxNodes - nodesStore.NumTotalNodes;
    long memoryRoomNodes = maxMemoryBytes > 0 ? (long)((maxMemoryBytes - usedBytes) / BYTES_PER_NODE) : long.MaxValue;
    long roomNodes = Math.Min(storeRoomNodes, memoryRoomNodes);

    // Nodes a move's search is expected to add. What recent searches on this graph actually added is the
    // basis (largest of the last few, decaying). The estimate MCGSSearch made from the search limit
    // (minStoreNodesNeeded = nodes in graph + 2 * estimate + 10,000) can be many times too high (it assumes
    // the backend's nominal speed), so it only raises the figure, and by no more than a factor of two;
    // it is used as it stands only when nothing has been observed yet.
    long estimatedSearchNodes = minStoreNodesNeeded > 0
      ? Math.Max(0, (minStoreNodesNeeded - nodesStore.NumTotalNodes - 10_000) / 2)
      : 0;
    long observedNodesPerSearch = Math.Max(nodesAddedSince, (long)(0.7 * graph.ReuseRecentNodesPerSearch));
    graph.ReuseRecentNodesPerSearch = (int)Math.Min(int.MaxValue, observedNodesPerSearch);
    long nodesPerMove = observedNodesPerSearch > 0
      ? Math.Max(observedNodesPerSearch, Math.Min(estimatedSearchNodes, 2 * observedNodesPerSearch))
      : Math.Max(1, estimatedSearchNodes);

    // How fast the memory budget is actually being consumed per move of this engine. Other users of the
    // same budget (notably the graph of a second engine in the same process) fill it too, so the growth
    // of the process between two decisions on this graph is used whenever it exceeds this graph's own.
    long memoryGrowthNodes = graph.ReuseUsedBytesAtLastDecision > 0
      ? (long)(Math.Max(0, usedBytes - graph.ReuseUsedBytesAtLastDecision) / BYTES_PER_NODE)
      : 0;
    memoryGrowthNodes = Math.Max(memoryGrowthNodes, (long)(0.7 * graph.ReuseRecentMemoryGrowthNodes));
    graph.ReuseRecentMemoryGrowthNodes = (int)Math.Min(int.MaxValue, memoryGrowthNodes);
    long memoryNodesPerMove = Math.Max(nodesPerMove, memoryGrowthNodes);

    double pressure = Math.Max(maxMemoryBytes > 0 ? usedBytes / (double)maxMemoryBytes : 0.0,
                               nodesStore.NumTotalNodes / (double)graph.Store.MaxNodes);

    // Memory is a reason to act only if this graph is a material part of what is in use: if the budget is
    // exceeded for other reasons (e.g. a budget set below what the neural network alone occupies),
    // discarding the graph move after move would cost everything and solve nothing.
    bool graphIsMaterial = maxMemoryBytes <= 0 || totalNodes * BYTES_PER_NODE >= 0.05 * maxMemoryBytes;
    bool storeNearlyFull = storeTooSmall || storeRoomNodes < MOVES_OF_HEADROOM_REQUIRED * nodesPerMove;
    bool memoryNearlyFull = graphIsMaterial && memoryRoomNodes < MOVES_OF_HEADROOM_REQUIRED * memoryNodesPerMove;
    bool mustAct = storeNearlyFull || memoryNearlyFull;

    // Largest copy which fits in memory beside the existing graph.
    long copyRoomNodes = maxMemoryBytes > 0 ? (long)(Math.Max(0, memoryRoomNodes) / COPY_MEMORY_OVERHEAD) : long.MaxValue;
    bool copyWillSoonNotFit = maxMemoryBytes > 0
                           && copyRoomNodes < liveUpper + GUARD_MOVES_LOOKAHEAD * memoryNodesPerMove;

    // 2b. Plenty of room: reuse without measuring anything.
    if (!mustAct && !copyWillSoonNotFit && pressure < OPPORTUNISTIC_MIN_PRESSURE)
    {
      return Reuse();
    }

    // 3. On which terms would an extraction be taken now?
    double maxLiveFraction, maxTimeFraction;
    string terms;
    if (mustAct)
    {
      (maxLiveFraction, maxTimeFraction) = (OBLIGATORY_MAX_LIVE_FRACTION, OBLIGATORY_MAX_TIME_FRACTION);
      terms = storeNearlyFull ? "node store nearly full" : "memory nearly full";
    }
    else if (copyWillSoonNotFit)
    {
      (maxLiveFraction, maxTimeFraction) = (GUARD_MAX_LIVE_FRACTION, GUARD_MAX_TIME_FRACTION);
      terms = "a copy would soon not fit in memory";
    }
    else
    {
      (maxLiveFraction, maxTimeFraction) = (OPPORTUNISTIC_MAX_LIVE_FRACTION, OPPORTUNISTIC_MAX_TIME_FRACTION);
      terms = "little of the graph still reachable";
    }

    // The largest live set that would be extracted on those terms.
    double availableTime = searchLimit.IsTimeLimit ? searchLimit.Value : double.MaxValue;
    double nodesPerSecond = ExtractNodesPerSecond(graph);
    double maxLive = maxLiveFraction * totalNodes;
    if (availableTime < double.MaxValue)
    {
      // (Releasing the old graph costs the move nothing when it is done in the background.)
      double disposeSeconds = DISPOSE_IN_BACKGROUND ? 0.0 : totalNodes * BYTES_PER_NODE / DISPOSE_BYTES_PER_SEC;
      maxLive = Math.Min(maxLive, (maxTimeFraction * availableTime - disposeSeconds) * nodesPerSecond);
    }
    maxLive = Math.Min(maxLive, copyRoomNodes);                                    // both graphs must fit
    if (mustAct)
    {
      // ... and the extraction must actually leave room for the moves to come.
      maxLive = Math.Min(maxLive, totalNodes + roomNodes - MOVES_OF_HEADROOM_REQUIRED * memoryNodesPerMove);
    }

    string Situation() =>
      $"{terms}: {totalNodes:N0} nodes, memory {MemoryGBString(usedBytes, maxMemoryBytes)} ({pressure:P0} pressure), "
    + $"room for {Math.Min(storeRoomNodes / (double)nodesPerMove, memoryRoomNodes / (double)memoryNodesPerMove):F1} moves";

    // Is a count worth making? Only if the live set could be within the limit: it is known to exceed
    // liveLower, and (having exceeded an earlier threshold) is not counted again until the threshold has grown.
    bool smallEnoughToBother = mustAct || totalNodes >= MIN_NODES_FOR_OPPORTUNISTIC_EXTRACT;
    bool couldQualify = maxLive >= 1
                     && smallEnoughToBother
                     && (liveLower == 0 || liveLower * RECOUNT_THRESHOLD_GROWTH <= maxLive);
    if (!couldQualify)
    {
      return mustAct
        ? new ReuseDecision(GraphReuseAction.Abandon,
            maxLive < 1
              ? $"{Situation()}; no extraction could make enough room in the time and memory available"
              : $"{Situation()}; extraction not possible (at least {liveLower:N0} nodes still reachable, "
              + $"limit {maxLive:N0})", 0.0, -1, default)
        : Reuse();
    }

    // Count what is reachable, stopping once it exceeds the limit. (The result is reused by the extraction.)
    Stopwatch sw = Stopwatch.StartNew();
    GraphExtractor.ReachableSet reachable =
      GraphExtractor.EnumerateReachable(graph, searchRootNodeInfo.ChildNode.Index, (int)Math.Min(int.MaxValue, maxLive));
    double countSecs = sw.Elapsed.TotalSeconds;

    if (!reachable.Aborted && !mustAct && copyWillSoonNotFit)
    {
      // The guarded terms were entered on the strength of an UPPER BOUND on the live set. Now that it has
      // been counted: if a copy of what is actually reachable will still fit two moves from now there is
      // no urgency after all, and the extraction is taken only if it also meets the opportunistic terms.
      bool stillAtRisk = copyRoomNodes < reachable.Count + GUARD_MOVES_LOOKAHEAD * memoryNodesPerMove;
      if (!stillAtRisk)
      {
        double opportunisticMaxLive = OPPORTUNISTIC_MAX_LIVE_FRACTION * totalNodes;
        if (availableTime < double.MaxValue)
        {
          opportunisticMaxLive = Math.Min(opportunisticMaxLive,
                                          OPPORTUNISTIC_MAX_TIME_FRACTION * availableTime * nodesPerSecond);
        }

        bool meetsOpportunisticTerms = pressure >= OPPORTUNISTIC_MIN_PRESSURE
                                    && totalNodes >= MIN_NODES_FOR_OPPORTUNISTIC_EXTRACT
                                    && reachable.Count <= opportunisticMaxLive;
        if (!meetsOpportunisticTerms)
        {
          // Keep the graph; the exact count makes the bounds tight for the moves which follow.
          liveUpper = reachable.Count;
          liveLower = reachable.Count;
          return Reuse(countSecs, reachable.Count);
        }
        terms = "little of the graph still reachable";
      }
    }

    if (!reachable.Aborted)
    {
      return new ReuseDecision(GraphReuseAction.Extract,
        $"{Situation()}; {reachable.Count:N0} reachable ({(double)reachable.Count / totalNodes:P0}, "
      + $"~{reachable.Count / nodesPerSecond:F1}s)",
        countSecs, reachable.Count, reachable);
    }

    // More is reachable than would be extracted.
    liveLower = reachable.Count;
    return mustAct
      ? new ReuseDecision(GraphReuseAction.Abandon,
          $"{Situation()}; extraction not possible (more than {maxLive:N0} nodes still reachable)",
          countSecs, reachable.Count, default)
      : Reuse(countSecs, reachable.Count);
  }


  /// <summary>
  /// Resident memory of this process in bytes (what the operating system and an operator see).
  /// Read directly from /proc on Linux (one small read; no garbage collection is forced).
  /// </summary>
  static long ResidentMemoryBytes()
  {
    try
    {
      if (OperatingSystem.IsLinux())
      {
        // /proc/self/statm: size resident shared text lib data dt (in pages)
        string statm = System.IO.File.ReadAllText("/proc/self/statm");
        int firstSpace = statm.IndexOf(' ');
        int secondSpace = statm.IndexOf(' ', firstSpace + 1);
        if (firstSpace > 0 && secondSpace > firstSpace
         && long.TryParse(statm.AsSpan(firstSpace + 1, secondSpace - firstSpace - 1), out long residentPages))
        {
          return residentPages * System.Environment.SystemPageSize;
        }
      }
    }
    catch (Exception)
    {
    }

    return HardwareManager.GetProcessMemoryInfo().WorkingSetBytes;
  }


  #endregion

  #region Memory + Logging

  /// <summary>
  /// Formats a used/max memory pair as "used/max GB" (binary GiB, matching how MaxMemoryBytes is configured).
  /// </summary>
  private static string MemoryGBString(long usedBytes, long maxBytes)
  {
    const double BYTES_PER_GB = 1024.0 * 1024.0 * 1024.0;
    return $"{usedBytes / BYTES_PER_GB:F1}/{maxBytes / BYTES_PER_GB:F1} GB";
  }


  /// <summary>
  /// Logs (unconditionally, in yellow) a one-line summary of a graph EXTRACT or PROMOTE decision
  /// and its stats. When GraphExtractor.LOG_EXTRACT_PHASE_TIMINGS is enabled, also logs a per-phase
  /// timing breakdown.
  /// </summary>
  /// <param name="storeMaxNodes">Old node store capacity, so the log shows how much headroom the
  /// extraction actually recovered.</param>
  /// <param name="promotedStoreMaxNodes">For a promotion, the NEW (larger) store capacity; -1 for
  /// an ordinary extraction (capacity unchanged).</param>
  private static void LogExtraction(GraphExtractor.ExtractResult ex, int searchRootN, string reason,
                                    int storeMaxNodes, int promotedStoreMaxNodes = -1)
  {
    bool isPromotion = promotedStoreMaxNodes > 0;
    ConsoleUtils.WriteLineColored(ConsoleColor.Yellow,
      $"Graph {(isPromotion ? "PROMOTE" : "EXTRACT")}: {reason}; searchRootN={searchRootN:N0}, "
    + $"{ex.NodesBefore:N0} -> {ex.NodesAfter:N0} nodes ({ex.RetentionFraction:P1}), {ex.ElapsedSeconds * 1000:F0}ms, "
    + (isPromotion
        ? $"store cap {storeMaxNodes:N0} -> {promotedStoreMaxNodes:N0} "
        + $"({FractionString(ex.NodesAfter, promotedStoreMaxNodes)} full) "
        : $"store cap {storeMaxNodes:N0} ({FractionString(ex.NodesBefore, storeMaxNodes)} -> "
        + $"{FractionString(ex.NodesAfter, storeMaxNodes)} full) ")
    + StatsSummary());

    if (GraphExtractor.LOG_EXTRACT_PHASE_TIMINGS)
    {
      GraphRewriter.FinalizePhaseTimings f = ex.Finalize;
      // bfs = the single reachability BFS (shared by the decision and extraction; no longer doubled).
      ConsoleUtils.WriteLineColored(ConsoleColor.Yellow,
        $"  EXTRACT timings (ms): bfs={ex.EnumerateSeconds * 1000:F1}, "
      + $"copy={ex.CopySeconds * 1000:F1} [{(ex.UsedParallelCopy ? "parallel" : "serial")}], "
      + $"finalize={ex.FinalizeSeconds * 1000:F1} "
      + $"(p5_parents={f.Phase5Parents * 1000:F1}, "
      + $"p5a(scale={f.Phase5aScale * 1000:F1}, fixup={f.Phase5aFixup * 1000:F1} [{f.Phase5aFixupPasses} pass], qd={f.Phase5aQD * 1000:F1}), "
      + $"p5b_root={f.Phase5bRoot * 1000:F1}, p6_dicts={f.Phase6Dicts * 1000:F1}, "
      + $"p6c_siblings={f.Phase6cSiblings * 1000:F1}, p7_cleanup={f.Phase7Cleanup * 1000:F1})");
    }
  }


  /// <summary>
  /// When phase timing is enabled (GraphExtractor.LOG_EXTRACT_PHASE_TIMINGS), logs the time spent in
  /// the reachability BFS check for a non-extract decision (reuse / abandon) — the case where that BFS
  /// cost is otherwise invisible. No-op when timing is disabled or no BFS ran (trivially-small or
  /// low-memory short-circuit, indicated by ReachableNodes &lt; 0).
  /// </summary>
  private static void MaybeLogReachabilityCheck(string outcome, ReuseDecision decision, Graph graph)
  {
    if (!GraphExtractor.LOG_EXTRACT_PHASE_TIMINGS || decision.ReachableNodes < 0)
    {
      return;
    }

    ConsoleUtils.WriteLineColored(ConsoleColor.Yellow,
      $"  reachability check ({outcome}): {decision.ReachabilityCheckSeconds * 1000:F1}ms "
    + $"(reachable {decision.ReachableNodes:N0} of {graph.Store.NodesStore.NumUsedNodes:N0})");
  }


  /// <summary>
  /// Logs (unconditionally, in yellow) a one-line explanation of a graph ABANDON decision,
  /// including node store occupancy (the dimension the memory-based reason does not show).
  /// </summary>
  private static void LogAbandon(Graph graph, GraphRootToSearchRootNodeInfo searchRootNodeInfo, string reason)
  {
    GNodeStore nodesStore = graph.Store.NodesStore;
    // In red: abandoning discards every evaluation in the graph, so it should never pass unnoticed.
    ConsoleUtils.WriteLineColored(ConsoleColor.Red,
      $"*** GRAPH ABANDONED *** {reason} "
    + $"(graphRootN={graph.GraphRootNode.N:N0}, searchRootN={searchRootNodeInfo.ChildNode.N:N0}, "
    + $"store {nodesStore.NumTotalNodes:N0}/{nodesStore.MaxNodes:N0} nodes "
    + $"{FractionString(nodesStore.NumTotalNodes, nodesStore.MaxNodes)} full) {StatsSummary()}");
  }


  /// <summary>
  /// Formats numerator/denominator as a percentage (guarding against a zero denominator).
  /// </summary>
  private static string FractionString(long numerator, long denominator)
    => denominator <= 0 ? "n/a" : ((double)numerator / denominator).ToString("P0");

  #endregion
}
