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
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

using Ceres.Base.DataTypes;
using Ceres.Base.OperatingSystem;
using Ceres.Chess;
using Ceres.Chess.MoveGen;
using Ceres.Chess.NNEvaluators;
using Ceres.Chess.NNEvaluators.Defs;
using Ceres.Chess.Positions;
using Ceres.MCGS.GameEngines;
using Ceres.MCGS.Graphs;
using Ceres.MCGS.Graphs.GEdgeHeaders;
using Ceres.MCGS.Graphs.GEdges;
using Ceres.MCGS.Graphs.GNodes;
using Ceres.MCGS.Graphs.GParents;
using Ceres.MCGS.Graphs.GraphStores;
using Ceres.MCGS.Search.Coordination;
using Ceres.MCGS.Search.Params;
using Ceres.MCGS.Search.Phases;
using Ceres.MCGS.Utils;

#endregion

namespace Ceres.MCGS.Diagnostics;

/// <summary>
/// Benchmark of the CPU side of the search on large graphs, where the cost is dominated by memory latency.
///
/// Modes (all arguments are of the form key=value; node and visit counts are in millions):
///   grow   grows a graph (new, or continuing from load=file) to nodes=N using the evaluator
///          eval=synth|replay|(net spec), reporting speed along the way, and optionally saves it with save=file
///   run    loads a graph with load=file and continues the search for chunks=C times visits=V,
///          reporting the time spent in each phase per visit
///   extract  loads a graph with load=file and times extraction of the subgraph below the position plies=P
///          (default 2) further down the line having most visits, exactly as done between moves of a game
///   snapshot loads a graph with load=file, saves it to save=file at each of the compression levels=L1,L2,...
///          and loads it again, reporting times and file sizes and verifying that nothing has changed
///   check  loads a graph and continues the search fully serially and deterministically,
///          then reports a checksum over the complete graph (to verify that a change is behavior neutral)
/// </summary>
public static class GraphMemBench
{
  // Same position as used by GraphReuseBench: a middlegame (closed Ruy Lopez) reached by moves.
  const string DefaultMoves = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8 h2h3 c6a5 b3c2 c7c5 d2d4 d8c7";

  static readonly Stopwatch wallClock = Stopwatch.StartNew();

  static Dictionary<string, string> arguments;

  static string Str(string key, string defaultValue) => arguments.TryGetValue(key, out string value) ? value : defaultValue;
  static double Dbl(string key, double defaultValue) => arguments.TryGetValue(key, out string value) ? double.Parse(value, CultureInfo.InvariantCulture) : defaultValue;
  static int Int(string key, int defaultValue) => (int)Dbl(key, defaultValue);


  static void Emit(string tag, params (string key, object value)[] fields)
  {
    StringBuilder line = new();
    line.Append("BENCH\t").Append(tag).Append("\twall=").Append(wallClock.Elapsed.TotalSeconds.ToString("F1", CultureInfo.InvariantCulture));
    foreach ((string key, object value) in fields)
    {
      string text = value is double number ? number.ToString("G5", CultureInfo.InvariantCulture)
                                           : Convert.ToString(value, CultureInfo.InvariantCulture);
      line.Append('\t').Append(key).Append('=').Append(text);
    }
    Console.WriteLine(line.ToString());
  }


  /// <summary>
  /// Entry point (called from the command dispatcher).
  /// </summary>
  public static void Run(string argString)
  {
    arguments = new(StringComparer.OrdinalIgnoreCase);
    foreach (string part in (argString ?? "").Split(' ', StringSplitOptions.RemoveEmptyEntries))
    {
      int equals = part.IndexOf('=');
      if (equals > 0)
      {
        arguments[part.Substring(0, equals)] = part.Substring(equals + 1);
      }
    }

    Emit("START", ("args", argString), ("procs", System.Environment.ProcessorCount),
                  ("prefetch", Prefetcher.IsPrefetchSupported),
                  ("thp", RawMemoryManagerIncrementalLinuxStats.UseTransparentHugePages));

    string mode = Str("mode", "run").ToLowerInvariant();
    switch (mode)
    {
      case "grow":
        RunGrow();
        break;
      case "run":
        RunContinue(false);
        break;
      case "check":
        RunContinue(true);
        break;
      case "extract":
        RunExtract();
        break;
      case "snapshot":
        RunSnapshot();
        break;
      default:
        throw new Exception("mode must be grow, run, check, extract or snapshot");
    }
    Emit("DONE");
  }


  #region Setup

  static GameEngineCeresMCGSInProcess CreateEngine(bool deterministic)
  {
    string eval = Str("eval", "synth");
    NNEvaluatorDef evaluatorDef;
    bool isReplay = eval.Equals("replay", StringComparison.OrdinalIgnoreCase);
    if (isReplay || eval.Equals("synth", StringComparison.OrdinalIgnoreCase))
    {
      NNEvaluatorSynthetic.Settings defaults = new();
      NNEvaluatorSynthetic.Settings settings = new((float)Dbl("sharp", defaults.PolicySharpness), (float)Dbl("scale", defaults.ValueScale),
                                                   (float)Dbl("noise", defaults.ValueNoise),
                                                   Dbl("gpunps", defaults.PositionsPerSecond), Dbl("gpubase", defaults.BatchOverheadMicroseconds));
      Graph replayGraph = null;
      if (isReplay)
      {
        replayGraph = GraphSnapshot.Load(Str("ref", null) ?? throw new Exception("eval=replay requires ref=file"));
        Emit("REPLAYREF", ("nodes", replayGraph.Store.NodesStore.NumUsedNodes));
      }
      NNEvaluatorFactory.Custom1Factory = (netID, gpuID, referenceEvaluator, options, optionsDict)
        => isReplay ? new NNEvaluatorReplay(replayGraph, new ParamsSelect().PolicySoftmax, settings) : new NNEvaluatorSynthetic(settings);
      NNEvaluatorFactory.Custom1Options = new NNEvaluatorOptions();
      evaluatorDef = NNEvaluatorDef.FromSpecification("CUSTOM1:" + eval, "GPU:0");
    }
    else
    {
      evaluatorDef = NNEvaluatorDef.FromSpecification(eval, Str("device", "GPU:0#TensorRTNative"));
    }

    ParamsSearch paramsSearch = new()
    {
      FutilityPruningStopSearchEnabled = false,
      MaxMemoryBytes = 0,
      EnableTablebases = false
    };
    if (Str("pathmode", "position").StartsWith("hist", StringComparison.OrdinalIgnoreCase))
    {
      paramsSearch.PathTranspositionMode = PathMode.PositionAndHistoryEquivalence;
    }
    int maxBatch = Int("maxbatch", 0);
    if (maxBatch > 0)
    {
      paramsSearch.Execution.MaxBatchSize = maxBatch;
    }
    paramsSearch.BatchSizeMultiplier = (float)Dbl("batchmult", 1);
    paramsSearch.Execution.SelectOperationParallelThresholdNumVisits = Int("parthresh", paramsSearch.Execution.SelectOperationParallelThresholdNumVisits);

    if (deterministic)
    {
      paramsSearch.RedescentStochasticProbability = 0;
      paramsSearch.Execution.DualOverlappedIterators = false;
      paramsSearch.Execution.DualEvaluators = false;
      paramsSearch.Execution.SelectOperationParallelThresholdNumVisits = int.MaxValue;
      paramsSearch.Execution.BackupMode = BackupMethodEnum.ReductionSingleThread;
    }
    else if (Int("serialselect", 0) != 0)
    {
      paramsSearch.Execution.SelectOperationParallelThresholdNumVisits = int.MaxValue;
      paramsSearch.Execution.BackupMode = BackupMethodEnum.ReductionSingleThread;
    }

    GraphReuseManager.BenchForcedAction = 0; // always continue the existing graph as is
    GameEngineCeresMCGSInProcess engine = new("membench", evaluatorDef, paramsSearch, disposeGraphAfterSearch: false);
    engine.Warmup();
    engine.ResetGame();
    return engine;
  }


  static PositionWithHistory StartPosition()
  {
    string fen = Str("fen", null)?.Replace('_', ' ') ?? Position.StartPosition.FEN;
    string moves = arguments.ContainsKey("fen") ? "" : DefaultMoves;
    return PositionWithHistory.FromFENAndMovesUCI(fen, Str("moves", moves).Replace(',', ' '));
  }

  #endregion

  #region Search and measurement

  /// <summary>
  /// Continues the search by the specified number of visits and emits the time used by phase.
  /// </summary>
  static Graph SearchAndReport(GameEngineCeresMCGSInProcess engine, PositionWithHistory position, long numVisits, string tag)
  {
    NNEvaluatorReplay.NumHits = 0;
    NNEvaluatorReplay.NumMisses = 0;
    Process process = Process.GetCurrentProcess();
    process.Refresh();
    TimeSpan cpuStart = process.TotalProcessorTime;
    double gcPauseStart = GC.GetTotalPauseDuration().TotalSeconds;
    int minorFaultsStart = MinorFaults();
    int nodesStart = engine.Search == null || engine.Search.Manager.Engine.Graph.Store.IsDisposed ? 0 : engine.Search.Manager.Engine.Graph.Store.NodesStore.NumUsedNodes;
    Stopwatch stopwatch = Stopwatch.StartNew();

    PerfControl("enable");
    engine.SearchCeres(position, SearchLimit.NodesPerMove((int)numVisits));
    PerfControl("disable");

    double seconds = stopwatch.Elapsed.TotalSeconds;
    process.Refresh();
    double cpuSeconds = (process.TotalProcessorTime - cpuStart).TotalSeconds;

    MCGSManager manager = engine.Search.Manager;
    Graph graph = manager.Engine.Graph;
    PhaseCoordinator coordinator = manager.Engine.Coordinator;
    int nodesEnd = graph.Store.NodesStore.NumUsedNodes;
    double visits = Math.Max(1, manager.Engine.SearchRootNode.N - manager.RootNWhenSearchStarted);
    double batches = Math.Max(1, coordinator.PhaseBatchCount);

    double PerVisit(long ticks) => ticks * 1e9 / Stopwatch.Frequency / visits;

    long selectTicks = coordinator.PhaseTicksSelect - coordinator.ExclWaitSelectTicks;
    long backupTicks = coordinator.PhaseTicksBackup - coordinator.ExclWaitBackupTicks;
    long encodeTicks = manager.EvaluatorNN0.Stats.EncodeTicks;
    long writeTicks = manager.EvaluatorNN0.Stats.WriteBackTicks;
    if (manager.EvaluatorNN1 != null && manager.EvaluatorNN1 != manager.EvaluatorNN0)
    {
      encodeTicks += manager.EvaluatorNN1.Stats.EncodeTicks;
      writeTicks += manager.EvaluatorNN1.Stats.WriteBackTicks;
    }

    Emit(tag, ("nodesM", Math.Round(nodesEnd / 1e6, 3)), ("rootNM", Math.Round(manager.Engine.SearchRootNode.N / 1e6, 3)),
              ("secs", seconds), ("visitsPerSec", Math.Round(visits / seconds)), ("evalsPerSec", Math.Round(manager.NumEvalsThisSearch / seconds)),
              ("selectNs", Math.Round(PerVisit(selectTicks), 1)), ("backupNs", Math.Round(PerVisit(backupTicks), 1)),
              ("encodeNs", Math.Round(PerVisit(encodeTicks), 1)), ("writebackNs", Math.Round(PerVisit(writeTicks), 1)),
              ("cpuUsPerVisit", Math.Round(cpuSeconds * 1e6 / visits, 3)),
              ("batch", Math.Round(visits / batches)), ("avgDepth", Math.Round(manager.Engine.AvgPathDepth, 2)),
              ("replayHitFrac", Math.Round(NNEvaluatorReplay.NumHits / Math.Max(1.0, NNEvaluatorReplay.NumHits + NNEvaluatorReplay.NumMisses), 4)),
              ("rssGB", Math.Round(process.WorkingSet64 / 1e9, 2)), ("newNodes", nodesEnd - nodesStart), ("faults", MinorFaults() - minorFaultsStart),
              ("gcPause", GC.GetTotalPauseDuration().TotalSeconds - gcPauseStart));
    if (Int("hist", 0) != 0)
    {
      Console.WriteLine(coordinator.PhaseTimingSummary());
    }
    return graph;
  }


  /// <summary>
  /// Turns event collection by an attached "perf record/stat --control=fifo:NAME" on or off,
  /// so that only the measured part of the run is profiled.
  /// </summary>
  static void PerfControl(string command)
  {
    string fifo = Str("perffifo", null);
    if (fifo != null)
    {
      using FileStream stream = new(fifo, FileMode.Open, FileAccess.Write);
      stream.Write(Encoding.ASCII.GetBytes(command + "\n"));
    }
  }


  static int MinorFaults()
  {
    if (!SoftwareManager.IsLinux)
    {
      return 0;
    }
    string stat = File.ReadAllText("/proc/self/stat");
    return (int)long.Parse(stat.Substring(stat.LastIndexOf(')') + 2).Split(' ')[7], CultureInfo.InvariantCulture);
  }


  static void EmitShape(Graph graph)
  {
    int numTotal = graph.NodesStore.NumTotalNodes;
    int[] bounds = [1, 2, 3, 7, 15, 63, int.MaxValue];
    long[] counts = new long[bounds.Length];
    long numExpandedEdges = 0;
    long numMultiParent = 0;
    for (int i = 1; i < numTotal; i++)
    {
      GNode node = graph[i];
      int bucket = 0;
      while (node.N > bounds[bucket])
      {
        bucket++;
      }
      counts[bucket]++;
      numExpandedEdges += node.NumEdgesExpanded;
      numMultiParent += node.NumParentsMoreThanOne ? 1 : 0;
    }
    double total = numTotal - 1;
    double links = graph.NumLinksToExistingNodes;
    Emit("SHAPE", ("nodes", numTotal - 1), ("N1", counts[0] / total), ("N2", counts[1] / total), ("N3", counts[2] / total),
                  ("N4to7", counts[3] / total), ("N8to15", counts[4] / total), ("N16to63", counts[5] / total), ("N64plus", counts[6] / total),
                  ("edgesPerNode", numExpandedEdges / total), ("multiParent", numMultiParent / total),
                  ("linkDensity", links / (links + total)), ("nodesPerVisit", total / graph.GraphRootNode.N));
  }

  #endregion

  #region Modes

  static void RunGrow()
  {
    GameEngineCeresMCGSInProcess engine = CreateEngine(false);
    PositionWithHistory position = StartPosition();
    if (Str("load", null) != null)
    {
      Graph startGraph = GraphSnapshot.Load(Str("load", null));
      position = new(startGraph.Store.PositionHistory);
      engine.SetGraphForNextSearch(startGraph);
    }
    double prewarmVisits = Dbl("prewarm", 0) * 1e6;
    if (prewarmVisits > 0)
    {
      // Get the code JIT compiled, so that the speed at small sizes is not distorted by it.
      SearchAndReport(engine, position, (long)prewarmVisits, "PREWARM");
      engine.ResetGame();
    }
    double targetNodes = Dbl("nodes", 1) * 1e6;
    long chunk = (long)(Dbl("chunk", Math.Max(0.5, targetNodes / 1e6 / 10)) * 1e6);
    Graph graph;
    do
    {
      graph = SearchAndReport(engine, position, chunk, "GROW");
    }
    while (graph.Store.NodesStore.NumUsedNodes < targetNodes);

    EmitShape(graph);
    if (Int("rootdump", 0) != 0)
    {
      StringBuilder visits = new();
      foreach (GEdge edge in graph.GraphRootNode.ChildEdgesExpanded)
      {
        visits.Append(visits.Length == 0 ? "" : ",").Append(edge.Move).Append(':').Append(edge.N);
      }
      Emit("ROOTVISITS", ("rootQ", graph.GraphRootNode.Q), ("visits", visits));
    }
    if (Int("integrity", 0) != 0)
    {
      EmitIntegrity(graph);
    }

    string fileName = Str("save", null);
    if (fileName != null)
    {
      Stopwatch stopwatch = Stopwatch.StartNew();
      int level = Int("level", GraphSnapshot.DefaultCompressionLevel);
      long numBytes = GraphSnapshot.Save(graph, fileName, level);
      Emit("SAVE", ("file", fileName), ("level", level), ("GB", numBytes / 1e9), ("secs", stopwatch.Elapsed.TotalSeconds));
      if (Int("verify", 1) != 0)
      {
        ulong original = Checksum(graph);
        using Graph restored = GraphSnapshot.Load(fileName);
        ulong reloaded = Checksum(restored);
        Emit("VERIFY", ("checksum", original.ToString("X16")), ("match", original == reloaded),
                       ("dictOriginal", graph.TranspositionCounts), ("dictRestored", restored.TranspositionCounts),
                       ("standaloneMismatches", CountMismatches(graph.transpositionsPosStandalone, restored.transpositionsPosStandalone)),
                       ("sequenceMismatches", CountMismatches(graph.transpositionPositionAndSequence, restored.transpositionPositionAndSequence)));
      }
    }
  }


  /// <summary>
  /// Returns the number of entries which are absent from (or have a different value in) another dictionary.
  /// </summary>
  static long CountMismatches<K, V>(IConcurrentDictionary<K, V> dictionary, IConcurrentDictionary<K, V> other) where K : IEquatable<K>
  {
    long count = 0;
    if (dictionary != null)
    {
      foreach (KeyValuePair<K, V> entry in dictionary)
      {
        if (!other.TryGetValue(entry.Key, out V value) || !EqualityComparer<V>.Default.Equals(value, entry.Value))
        {
          count++;
        }
      }
    }
    return count;
  }


  static void RunContinue(bool deterministic)
  {
    GameEngineCeresMCGSInProcess engine = CreateEngine(deterministic);
    Stopwatch stopwatch = Stopwatch.StartNew();
    Graph graph = GraphSnapshot.Load(Str("load", null) ?? throw new Exception("load=file is required"));
    Emit("LOAD", ("nodes", graph.Store.NodesStore.NumUsedNodes), ("secs", stopwatch.Elapsed.TotalSeconds),
                 ("nativeGB", RawMemoryManagerIncrementalLinuxStats.BytesCurrentlyAllocated / 1e9),
                 ("anonHugeGB", AnonHugePagesGB()));

    PositionWithHistory position = new(graph.Store.PositionHistory);
    engine.SetGraphForNextSearch(graph);

    long visits = (long)(Dbl("visits", 1) * 1e6);
    long warmupVisits = (long)(Dbl("warmup", deterministic ? 0 : 0.5) * 1e6);
    if (warmupVisits > 0)
    {
      string fifo = Str("perffifo", null);
      arguments.Remove("perffifo");
      SearchAndReport(engine, position, warmupVisits, "WARMUP");
      if (fifo != null)
      {
        arguments["perffifo"] = fifo;
      }
    }

    for (int i = 0; i < Int("chunks", 1); i++)
    {
      graph = SearchAndReport(engine, position, visits, deterministic ? "CHECKRUN" : "RUN");
    }

    EmitAddressMap(graph);

    if (Int("integrity", 0) != 0)
    {
      EmitIntegrity(graph);
    }

    if (Int("validate", 0) != 0)
    {
      graph.Validate(true); // throws if any inconsistency
      Emit("VALIDATED");
    }

    if (deterministic)
    {
      Emit("CHECKSUM", ("value", Checksum(graph).ToString("X16")), ("nodes", graph.Store.NodesStore.NumUsedNodes),
                       ("rootQ", graph.GraphRootNode.Q.ToString("R", CultureInfo.InvariantCulture)));
    }
  }


  /// <summary>
  /// Emits the address ranges of the graph stores, allowing sampled data addresses
  /// (e.g. from "perf record -e arm_spe// or -e mem-loads") to be attributed to data structures.
  /// </summary>
  static unsafe void EmitAddressMap(Graph graph)
  {
    GraphStore store = graph.Store;

    static string Range(void* start, long numBytes) => $"{(ulong)start:x}-{(ulong)start + (ulong)numBytes:x}";

    Emit("MAP", ("nodes", Range(store.NodesStore.nodes.RawMemory, store.NodesStore.nodes.NumItemsAllocated * sizeof(GNodeStruct))),
                ("headers", Range(store.EdgeHeadersStore.RawMemory, store.EdgeHeadersStore.MemoryBufferOSStore.NumItemsAllocated * sizeof(GEdgeHeaderStruct))),
                ("edges", Range(store.EdgesStore.RawMemory, store.EdgesStore.edgeStoreMemoryBuffer.NumItemsAllocated * sizeof(GEdgeStructBlocked))),
                ("parents", Range(store.ParentsStore.DetailSegments.RawMemory, store.ParentsStore.MemoryBufferOSStore.NumItemsAllocated * sizeof(GParentsDetailsStruct))));
  }


  static void RunExtract()
  {
    string fileName = Str("load", null) ?? throw new Exception("load=file is required");
    for (int repeat = 0; repeat < Int("repeats", 3); repeat++)
    {
      // Reload each time, because extraction hands the transposition tables of the old graph over to the new one.
      Graph graph = GraphSnapshot.Load(fileName);
      PositionWithHistory position = new(graph.Store.PositionHistory);
      GNode newRoot = graph.GraphRootNode;
      for (int ply = 0; ply < Int("plies", 2); ply++)
      {
        List<(MGMove move, GNode child, int n)> children = GraphReuseBench.ChildrenByN(newRoot);
        if (children.Count == 0)
        {
          break;
        }
        position.AppendMove(children[0].move);
        newRoot = children[0].child;
      }

      double residentBefore = ProcessStatusBytes("VmRSS:");
      if (SoftwareManager.IsLinux)
      {
        File.WriteAllText("/proc/self/clear_refs", "5"); // reset the peak resident size (VmHWM)
      }

      Stopwatch stopwatch = Stopwatch.StartNew();
      GraphExtractor.ReachableSet reachable = GraphExtractor.EnumerateReachable(graph, newRoot.Index);
      double enumerateSeconds = stopwatch.Elapsed.TotalSeconds;
      GraphExtractor.ExtractResult result = GraphExtractor.ExtractFromReachable(graph, newRoot.Index, position, reachable, enumerateSeconds);
      double totalSeconds = stopwatch.Elapsed.TotalSeconds;

      Emit("EXTRACT", ("nodesM", Math.Round(result.NodesBefore / 1e6, 2)), ("retainedM", Math.Round(result.NodesAfter / 1e6, 2)),
                      ("retained", result.NodesAfter), ("totalSecs", totalSeconds), ("enumerate", enumerateSeconds), ("copy", result.CopySeconds),
                      ("parents", result.Finalize.Phase5Parents), ("root", result.Finalize.Phase5bRoot), ("dictionaries", result.Finalize.Phase6Dicts), ("cleanup", result.Finalize.Phase7Cleanup),
                      ("nsPerNode", totalSeconds * 1e9 / result.NodesAfter),
                      ("peakBytesPerNode", (ProcessStatusBytes("VmHWM:") - residentBefore) / result.NodesAfter),
                      ("finalBytesPerNode", (ProcessStatusBytes("VmRSS:") - residentBefore) / result.NodesAfter));

      graph.Dispose();
      if (repeat == 0 && Int("integrity", 1) != 0)
      {
        Emit("CHECKSUM", ("value", Checksum(result.NewGraph).ToString("X16")));
        EmitIntegrity(result.NewGraph);
      }
      result.NewGraph.Dispose();
    }
  }


  static void RunSnapshot()
  {
    Stopwatch stopwatch = Stopwatch.StartNew();
    using Graph graph = GraphSnapshot.Load(Str("load", null) ?? throw new Exception("load=file is required"));
    Emit("LOAD", ("nodesM", graph.NodesStore.NumTotalNodes / 1e6), ("secs", stopwatch.Elapsed.TotalSeconds));

    string fileName = Str("save", null);
    if (fileName != null)
    {
      foreach (string level in Str("levels", GraphSnapshot.DefaultCompressionLevel.ToString()).Split(','))
      {
        for (int repeat = 0; repeat < Int("repeats", 3); repeat++)
        {
          stopwatch.Restart();
          long numBytes = GraphSnapshot.Save(graph, fileName, int.Parse(level, CultureInfo.InvariantCulture));
          double saveSeconds = stopwatch.Elapsed.TotalSeconds;

          stopwatch.Restart();
          using Graph restored = GraphSnapshot.Load(fileName);
          Emit("SNAPSHOT", ("level", level), ("GB", numBytes / 1e9), ("saveSecs", saveSeconds), ("loadSecs", stopwatch.Elapsed.TotalSeconds),
                           ("identical", GraphSnapshot.HaveIdenticalStores(graph, restored) && Checksum(graph) == Checksum(restored)));
        }
      }
    }
  }


  /// <summary>
  /// Returns specified memory statistic of this process (or 0 if not available on this operating system).
  /// </summary>
  static double ProcessStatusBytes(string key)
  {
    if (SoftwareManager.IsLinux)
    {
      foreach (string line in File.ReadLines("/proc/self/status"))
      {
        if (line.StartsWith(key))
        {
          return 1024.0 * long.Parse(line.Substring(key.Length).Replace("kB", "").Trim(), CultureInfo.InvariantCulture);
        }
      }
    }
    return 0;
  }


  static double AnonHugePagesGB()
  {
    if (SoftwareManager.IsLinux)
    {
      foreach (string line in File.ReadLines("/proc/self/smaps_rollup"))
      {
        if (line.StartsWith("AnonHugePages:"))
        {
          return long.Parse(line.Split(' ', StringSplitOptions.RemoveEmptyEntries)[1], CultureInfo.InvariantCulture) / 1e6;
        }
      }
    }
    return 0;
  }


  /// <summary>
  /// Counts violations of the invariants of a quiescent graph (all expected to be zero). Unlike
  /// Graph.Validate this does not stop at the first, so that runs can be compared quantitatively.
  /// </summary>
  static void EmitIntegrity(Graph graph)
  {
    long numChildEdges = 0, numParentLinks = 0, numBadTreeParent = 0;
    long numBadVisitSum = 0, numInFlight = 0, numLocked = 0, numEdgeExceedsChild = 0, numMissingParent = 0, numNotInDictionary = 0, numOrphans = 0;
    bool isPositionMode = graph.Store.UsesPositionEquivalenceMode;
    int numTotal = graph.NodesStore.NumTotalNodes;
    Parallel.For(1, numTotal, i =>
    {
      GNode node = graph[i];
      if (node.NodeRef.IsOldGeneration)
      {
        Interlocked.Increment(ref numOrphans); // lost the race to create this position (legitimate)
        return;
      }

      if (node.IsLocked)
      {
        Interlocked.Increment(ref numLocked);
      }

      if (isPositionMode)
      {
        GNode found = graph.TryLookupNode(MGPositionHashing.Hash64WithMove50AndRepsAdded(node.HashStandalone, 0, default));
        if (found.IsNull || found.Index != node.Index)
        {
          Interlocked.Increment(ref numNotInDictionary);
        }
      }

      // The first parent must have been created before (have a smaller index than) the child,
      // which guarantees that following first parents always leads to the root.
      int numParentsThisNode = 0;
      foreach (int parentIndex in graph.ParentsStore.NodeParentsInfo(node.Index))
      {
        if (numParentsThisNode++ == 0 && i != GraphStore.ROOT_NODE_INDEX && parentIndex >= i)
        {
          Interlocked.Increment(ref numBadTreeParent);
        }
      }
      // (An extracted graph deliberately has no parent links for its root.)
      Interlocked.Add(ref numParentLinks, i == GraphStore.ROOT_NODE_INDEX ? 0 : numParentsThisNode);

      if (node.BlockIndexIntoEdgeHeaderStoreIsDeferred || node.NumEdgesExpanded == 0)
      {
        return;
      }

      long sumEdgeN = 0;
      for (int k = 0; k < node.NumEdgesExpanded; k++)
      {
        GEdge edge = node.ChildEdgeAtIndex(k);
        sumEdgeN += edge.N;
        if (edge.NumInFlight0 != 0 || edge.NumInFlight1 != 0)
        {
          Interlocked.Increment(ref numInFlight);
        }
        if (edge.Type == GEdgeStruct.EdgeType.ChildEdge)
        {
          if (edge.N - edge.NDrawByRepetition > edge.ChildNode.N)
          {
            Interlocked.Increment(ref numEdgeExceedsChild);
          }

          if (edge.ChildNodeIndex.Index == GraphStore.ROOT_NODE_INDEX)
          {
            continue;
          }
          Interlocked.Increment(ref numChildEdges);
          bool foundParent = false;
          foreach (int parentIndex in graph.ParentsStore.NodeParentsInfo(edge.ChildNodeIndex))
          {
            foundParent |= parentIndex == i;
          }
          if (!foundParent)
          {
            Interlocked.Increment(ref numMissingParent);
          }
        }
      }
      if (node.N != sumEdgeN + 1)
      {
        Interlocked.Increment(ref numBadVisitSum);
      }
    });

    Emit("INTEGRITY", ("nodes", numTotal - 1), ("badVisitSum", numBadVisitSum), ("residualInFlight", numInFlight), ("locked", numLocked),
                      ("missingParentLink", numMissingParent), ("surplusParentLinks", numParentLinks - numChildEdges), ("badTreeParent", numBadTreeParent), ("notInDictionaryOrDuplicate", numNotInDictionary),
                      ("edgeNExceedsChildN", numEdgeExceedsChild), ("orphans", numOrphans));
  }


  /// <summary>
  /// Computes an order independent checksum over the content of all nodes and expanded edges.
  /// Refers to related nodes by position hash rather than index or address, so it is
  /// insensitive to how the graph is laid out in memory.
  /// </summary>
  static ulong Checksum(Graph graph)
  {
    long sum = 0;
    int numTotal = graph.NodesStore.NumTotalNodes;
    const int BlockSize = 65536;
    Parallel.For(0, (numTotal + BlockSize - 1) / BlockSize, block =>
    {
      ulong blockSum = 0;
      for (int i = Math.Max(1, block * BlockSize); i < Math.Min(numTotal, (block + 1) * BlockSize); i++)
      {
        GNode node = graph[i];
        ulong hash = node.HashStandalone.Hash;
        hash = Combine(hash, (ulong)node.N);
        hash = Combine(hash, (ulong)BitConverter.DoubleToInt64Bits(node.Q));
        hash = Combine(hash, (ulong)BitConverter.DoubleToInt64Bits(node.NodeRef.D));
        hash = Combine(hash, ((ulong)node.NumPolicyMoves << 8) | node.NumEdgesExpanded);
        if (!node.BlockIndexIntoEdgeHeaderStoreIsDeferred && node.NumPolicyMoves > 0)
        {
          for (int k = 0; k < node.NumEdgesExpanded; k++)
          {
            GEdge edge = node.ChildEdgeAtIndex(k);
            hash = Combine(hash, ((ulong)(uint)edge.N << 32) | (uint)edge.NDrawByRepetition);
            hash = Combine(hash, (ulong)BitConverter.DoubleToInt64Bits(edge.Q));
            hash = Combine(hash, edge.Type == GEdgeStruct.EdgeType.ChildEdge ? edge.ChildNode.HashStandalone.Hash : (ulong)edge.Type);
            hash = Combine(hash, (ulong)(uint)edge.Move.GetHashCode());
          }
        }
        blockSum += hash;
      }
      Interlocked.Add(ref sum, (long)blockSum);
    });
    return (ulong)sum;
  }


  static ulong Combine(ulong hash, ulong value)
  {
    hash = (hash ^ value) * 0x9E3779B97F4A7C15UL;
    return hash ^ (hash >> 29);
  }

  #endregion
}
