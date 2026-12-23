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
using System.Linq;
using System.Runtime.CompilerServices;
using System.Text;

using Ceres.Base.OperatingSystem;
using Ceres.Chess;
using Ceres.Chess.GameEngines;
using Ceres.Chess.MoveGen;
using Ceres.Chess.NNEvaluators.Defs;
using Ceres.Chess.Positions;
using Ceres.MCGS.GameEngines;
using Ceres.MCGS.Graphs;
using Ceres.MCGS.Graphs.GEdgeHeaders;
using Ceres.MCGS.Graphs.GEdges;
using Ceres.MCGS.Graphs.GNodes;
using Ceres.MCGS.Graphs.GraphStores;
using Ceres.MCGS.Search.Coordination;
using Ceres.MCGS.Search.Params;

#endregion

namespace Ceres.MCGS.Diagnostics;

/// <summary>
/// Study harness for the graph reuse primitives (enumerate reachable / extract / dispose / in-place
/// rewrite) and for the memory accounting used by GraphReuseManager.
///
/// Two modes:
///   PRIM  grows a single large graph (one position) to a series of target node counts and, at each,
///         times the primitives against many candidate new roots (non-destructively).
///   GAME  self-plays a game on a (scaled) clock with two engines and logs, per move, the size of the
///         graph, the number of nodes reachable from the new root, and what was spent on reuse.
///
/// Output is one tab separated record per line: TAG then key=value fields.
/// </summary>
public static class GraphReuseBench
{
  #region Output

  static TextWriter outFile;
  static readonly Stopwatch wallClock = Stopwatch.StartNew();

  static void Emit(string tag, params (string key, object value)[] fields)
  {
    StringBuilder sb = new();
    sb.Append("BENCH\t").Append(tag).Append('\t').Append("wall=").Append(wallClock.Elapsed.TotalSeconds.ToString("F1", CultureInfo.InvariantCulture));
    foreach ((string key, object value) in fields)
    {
      string str = value switch
      {
        double d => d.ToString("G6", CultureInfo.InvariantCulture),
        float f => f.ToString("G6", CultureInfo.InvariantCulture),
        null => "",
        _ => Convert.ToString(value, CultureInfo.InvariantCulture)
      };
      sb.Append('\t').Append(key).Append('=').Append(str);
    }
    string line = sb.ToString();
    Console.WriteLine(line);
    if (outFile != null)
    {
      outFile.WriteLine(line);
      outFile.Flush();
    }
  }

  #endregion

  #region Memory snapshot

  static readonly Process process = Process.GetCurrentProcess();

  static long ProcStatusKB(Dictionary<string, long> d, string key) => d.TryGetValue(key, out long v) ? v : -1;

  static Dictionary<string, long> ReadProcStatus()
  {
    Dictionary<string, long> d = new();
    try
    {
      foreach (string line in File.ReadLines("/proc/self/status"))
      {
        int colon = line.IndexOf(':');
        if (colon <= 0 || !line.EndsWith("kB"))
        {
          continue;
        }
        string num = line.Substring(colon + 1, line.Length - colon - 3).Trim();
        if (long.TryParse(num, out long kb))
        {
          d[line.Substring(0, colon)] = kb;
        }
      }
    }
    catch (Exception)
    {
    }
    return d;
  }

  const double GB = 1024.0 * 1024.0 * 1024.0;

  static double KBToGB(long kb) => kb < 0 ? double.NaN : Math.Round(kb / (1024.0 * 1024.0), 3);
  static double ToGB(long bytes) => Math.Round(bytes / GB, 3);

  /// <summary>
  /// Emits a MEM record containing every memory measure of interest.
  /// </summary>
  static void EmitMem(string label, Graph graph = null)
  {
    Dictionary<string, long> st = ReadProcStatus();
    process.Refresh();
    GCMemoryInfo gi = GC.GetGCMemoryInfo(GCKind.Any);

    List<(string, object)> f = new()
    {
      ("label", label),
      ("VmRSS", KBToGB(ProcStatusKB(st, "VmRSS"))),
      ("RssAnon", KBToGB(ProcStatusKB(st, "RssAnon"))),
      ("RssFile", KBToGB(ProcStatusKB(st, "RssFile"))),
      ("RssShmem", KBToGB(ProcStatusKB(st, "RssShmem"))),
      ("VmData", KBToGB(ProcStatusKB(st, "VmData"))),
      ("VmSize", KBToGB(ProcStatusKB(st, "VmSize"))),
      ("VmHWM", KBToGB(ProcStatusKB(st, "VmHWM"))),
      ("PrivateBytes", ToGB(process.PrivateMemorySize64)),
      ("WorkingSet", ToGB(process.WorkingSet64)),
      ("GCTotalMem", ToGB(GC.GetTotalMemory(false))),
      ("GCHeapSize", ToGB(gi.HeapSizeBytes)),
      ("GCCommitted", ToGB(gi.TotalCommittedBytes)),
      ("GCFragmented", ToGB(gi.FragmentedBytes)),
      ("GCLastGen", gi.Generation),
      ("gen0", GC.CollectionCount(0)),
      ("gen1", GC.CollectionCount(1)),
      ("gen2", GC.CollectionCount(2)),
      ("GCPauseSecs", GC.GetTotalPauseDuration().TotalSeconds),
      ("AllocGB", ToGB(GC.GetTotalAllocatedBytes(false))),
      ("NativeStores", ToGB(RawMemoryManagerIncrementalLinuxStats.BytesCurrentlyAllocated)),
    };

    if (graph != null && !graph.IsDisposed)
    {
      GraphStore s = graph.Store;
      long nodes = s.NodesStore.NumUsedNodes;
      long bNodes = Bytes(s.NodesStore.MemoryBufferOSStore);
      long bHdrs = Bytes(s.EdgeHeadersStore.MemoryBufferOSStore);
      long bEdges = Bytes(s.EdgesStore.MemoryBufferOSStore);
      long bParents = Bytes(s.ParentsStore.MemoryBufferOSStore);
      long bSets = Bytes(s.NodeIndexSetStore.MemoryBufferOSStore);
      long bGraph = bNodes + bHdrs + bEdges + bParents + bSets;
      f.Add(("graphNodes", nodes));
      f.Add(("graphGB", ToGB(bGraph)));
      f.Add(("nodesGB", ToGB(bNodes)));
      f.Add(("hdrsGB", ToGB(bHdrs)));
      f.Add(("edgesGB", ToGB(bEdges)));
      f.Add(("parentsGB", ToGB(bParents)));
      f.Add(("setsGB", ToGB(bSets)));
      f.Add(("graphBytesPerNode", nodes > 0 ? Math.Round((double)bGraph / nodes, 1) : 0));
      (int numPosSeq, int numStandalone) = graph.TranspositionCounts;
      f.Add(("dictStandalone", numStandalone));
      f.Add(("dictPosSeq", numPosSeq));
    }

    Emit("MEM", f.ToArray());
  }

  static long Bytes<T>(MemoryBufferOS<T> buffer) where T : unmanaged => buffer.NumItemsAllocated * Unsafe.SizeOf<T>();

  static long GraphCommittedBytes(Graph graph)
  {
    GraphStore s = graph.Store;
    return Bytes(s.NodesStore.MemoryBufferOSStore) + Bytes(s.EdgeHeadersStore.MemoryBufferOSStore)
         + Bytes(s.EdgesStore.MemoryBufferOSStore) + Bytes(s.ParentsStore.MemoryBufferOSStore)
         + Bytes(s.NodeIndexSetStore.MemoryBufferOSStore);
  }

  #endregion

  #region Arguments

  sealed class Args
  {
    readonly Dictionary<string, string> d = new(StringComparer.OrdinalIgnoreCase);

    public Args(string argString)
    {
      foreach (string part in (argString ?? "").Split(' ', StringSplitOptions.RemoveEmptyEntries))
      {
        int eq = part.IndexOf('=');
        if (eq > 0)
        {
          d[part.Substring(0, eq)] = part.Substring(eq + 1);
        }
      }
    }

    public string Str(string key, string def) => d.TryGetValue(key, out string v) ? v : def;
    public int Int(string key, int def) => d.TryGetValue(key, out string v) ? int.Parse(v, CultureInfo.InvariantCulture) : def;
    public double Dbl(string key, double def) => d.TryGetValue(key, out string v) ? double.Parse(v, CultureInfo.InvariantCulture) : def;
    public long[] Longs(string key, string def)
      => Str(key, def).Split(',', StringSplitOptions.RemoveEmptyEntries)
                      .Select(s => (long)(double.Parse(s, CultureInfo.InvariantCulture) * 1_000_000)).ToArray();
  }

  // A reasonably rich middlegame (Ruy Lopez closed) reached by moves, so that history is present.
  const string DEFAULT_MOVES = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6 c2c3 e8g8 h2h3 c6a5 b3c2 c7c5 d2d4 d8c7";

  static PositionWithHistory StartPosition(Args a)
  {
    string moves = a.Str("moves", DEFAULT_MOVES).Replace(',', ' ');
    string fen = a.Str("fen", null)?.Replace('_', ' ');
    return fen != null ? PositionWithHistory.FromFENAndMovesUCI(fen, moves == "none" ? "" : moves)
                       : PositionWithHistory.FromFENAndMovesUCI(Position.StartPosition.FEN, moves == "none" ? "" : moves);
  }

  static ParamsSearch MakeParamsSearch(Args a)
  {
    ParamsSearch ps = new();
    double maxMemGB = a.Dbl("maxmemgb", 0);
    if (maxMemGB > 0)
    {
      ps.MaxMemoryBytes = (long)(maxMemGB * GB);
    }
    ps.ReusePositionEvaluationsFromOtherGraph = false;
    if (a.Str("pathmode", "position").ToLowerInvariant().StartsWith("hist"))
    {
      ps.PathTranspositionMode = PathMode.PositionAndHistoryEquivalence;
    }
    if (a.Int("blend", 0) != 0)
    {
      ps.EnablePseudoTranspositionBlendingInPositionAndEquivalenceMode = true;
    }
    return ps;
  }

  static int? ParsePolicy(string policy) => policy.ToLowerInvariant() switch
  {
    "reuse" => 0,
    "extract" => 1,
    "abandon" => 2,
    "production" => null,
    _ => throw new Exception("policy must be one of reuse, extract, abandon, production")
  };

  #endregion

  /// <summary>
  /// Entry point (called from the command dispatcher).
  /// </summary>
  public static void Run(string argString)
  {
    Args a = new(argString);
    string outPath = a.Str("out", null);
    if (outPath != null)
    {
      outFile = new StreamWriter(outPath, append: false);
    }

    Emit("START", ("args", argString),
                  ("serverGC", System.Runtime.GCSettings.IsServerGC),
                  ("latency", System.Runtime.GCSettings.LatencyMode.ToString()),
                  ("procCount", System.Environment.ProcessorCount),
                  ("DATAS", AppContext.GetData("System.GC.DynamicAdaptationMode")?.ToString() ?? "n/a"),
                  ("envDATAS", System.Environment.GetEnvironmentVariable("DOTNET_GCDynamicAdaptationMode") ?? ""),
                  ("envConserve", System.Environment.GetEnvironmentVariable("DOTNET_GCConserveMemory") ?? ""),
                  ("envGen0", System.Environment.GetEnvironmentVariable("DOTNET_GCgen0size") ?? ""),
                  ("envGen0Max", System.Environment.GetEnvironmentVariable("DOTNET_GCgen0MaxBudget") ?? ""),
                  ("envHeapCount", System.Environment.GetEnvironmentVariable("DOTNET_GCHeapCount") ?? ""));
    EmitMem("start");

    string mode = a.Str("mode", "prim").ToLowerInvariant();
    if (mode == "prim")
    {
      RunPrim(a);
    }
    else if (mode == "game")
    {
      RunGame(a);
    }
    else
    {
      throw new Exception("mode must be prim or game");
    }

    EmitMem("end");
    Emit("DONE");
    outFile?.Dispose();
  }


  #region Candidate roots

  readonly record struct Candidate(string Desc, int Depth, List<MGMove> Moves, GNode Node);

  internal static List<(MGMove move, GNode child, int n)> ChildrenByN(GNode node)
  {
    List<(MGMove, GNode, int)> list = new();
    if (node.NumEdgesExpanded == 0)
    {
      return list;
    }

    MGPosition pos = node.CalcPosition();
    foreach (GEdge e in node.ChildEdgesExpanded)
    {
      if (e.Type == GEdgeStruct.EdgeType.ChildEdge && !e.ChildNodeIndex.IsNull)
      {
        GNode child = e.ChildNode;
        if (child.IsEvaluated && child.N > 0)
        {
          list.Add((e.MoveMGFromPos(in pos), child, e.N));
        }
      }
    }
    list.Sort((x, y) => y.Item3.CompareTo(x.Item3));
    return list;
  }


  static List<Candidate> BuildCandidates(GNode root, int topMoves, int topReplies)
  {
    List<Candidate> cands = new();
    List<(MGMove move, GNode child, int n)> first = ChildrenByN(root);

    for (int i = 0; i < Math.Min(topMoves, first.Count); i++)
    {
      List<(MGMove move, GNode child, int n)> replies = ChildrenByN(first[i].child);
      HashSet<int> ranks = new();
      for (int j = 0; j < Math.Min(topReplies, replies.Count); j++)
      {
        ranks.Add(j);
      }
      if (i == 0)
      {
        // Also a mid-ranked and the lowest-ranked reply (the opponent surprises us).
        if (replies.Count > 5) ranks.Add(5);
        if (replies.Count > 1) ranks.Add(replies.Count - 1);
      }

      foreach (int j in ranks.OrderBy(r => r))
      {
        cands.Add(new Candidate($"d2_m{i}_r{j}", 2, [first[i].move, replies[j].move], replies[j].child));
      }
    }

    // Deeper along the principal variation (the graph root lags further behind the search root).
    GNode cur = root;
    List<MGMove> pv = new();
    for (int depth = 1; depth <= 6; depth++)
    {
      List<(MGMove move, GNode child, int n)> ch = ChildrenByN(cur);
      if (ch.Count == 0)
      {
        break;
      }
      pv.Add(ch[0].move);
      cur = ch[0].child;
      if (depth == 1 || depth == 4 || depth == 6)
      {
        cands.Add(new Candidate($"pv_d{depth}", depth, [.. pv], cur));
      }
    }

    return cands;
  }

  #endregion

  #region Statistics comparison and node histogram

  sealed class CmpAcc
  {
    public long Nodes, NChanged, QChanged, DChanged, SumNOld, SumNNew;
    public double MaxDQ, SumAbsDQ, MaxDQBigN;
  }

  /// <summary>
  /// Compares the search statistics (N, Q, D) of every extracted node with those of the node it was
  /// copied from: tells exactly how much an extraction changes what the next search will see.
  /// </summary>
  static void EmitStatCompare(Graph oldGraph, Graph newGraph, List<int> newToOld, string label, string cand)
  {
    int r = newToOld.Count;
    CmpAcc total = new();
    object mergeLock = new();
    System.Threading.Tasks.Parallel.For(0, r, () => new CmpAcc(), (k, _, acc) =>
    {
      ref GNodeStruct o = ref oldGraph.NodesBufferOS[newToOld[k]];
      ref GNodeStruct n = ref newGraph.NodesBufferOS[k + 1];
      int nOld = o.N, nNew = n.N;
      double dq = Math.Abs(o.Q - n.Q);
      acc.Nodes++;
      acc.SumNOld += nOld;
      acc.SumNNew += nNew;
      if (nOld != nNew) acc.NChanged++;
      if (dq > 1e-12) acc.QChanged++;
      if (Math.Abs(o.D - n.D) > 1e-12) acc.DChanged++;
      acc.SumAbsDQ += dq;
      if (dq > acc.MaxDQ) acc.MaxDQ = dq;
      if (nOld >= 1000 && dq > acc.MaxDQBigN) acc.MaxDQBigN = dq;
      return acc;
    },
    acc =>
    {
      lock (mergeLock)
      {
        total.Nodes += acc.Nodes; total.NChanged += acc.NChanged; total.QChanged += acc.QChanged; total.DChanged += acc.DChanged;
        total.SumNOld += acc.SumNOld; total.SumNNew += acc.SumNNew; total.SumAbsDQ += acc.SumAbsDQ;
        total.MaxDQ = Math.Max(total.MaxDQ, acc.MaxDQ); total.MaxDQBigN = Math.Max(total.MaxDQBigN, acc.MaxDQBigN);
      }
    });

    // Detail on the well-visited nodes whose Q moved most: which kinds of edges they have.
    System.Collections.Concurrent.ConcurrentBag<(double dq, int k)> big = new();
    System.Threading.Tasks.Parallel.For(0, r, k =>
    {
      ref GNodeStruct o = ref oldGraph.NodesBufferOS[newToOld[k]];
      if (o.N >= 1000)
      {
        double dq = Math.Abs(o.Q - newGraph.NodesBufferOS[k + 1].Q);
        if (dq > 0.02)
        {
          big.Add((dq, k));
        }
      }
    });
    List<(double dq, int k)> bigList = big.OrderByDescending(x => x.dq).ToList();
    int withTermDecisive = 0, withRepDraws = 0, withFlags = 0;
    int shown = 0;
    foreach ((double dq, int k) in bigList)
    {
      GNode oldNode = oldGraph[newToOld[k]];
      ref GNodeStruct o = ref oldGraph.NodesBufferOS[newToOld[k]];
      ref GNodeStruct n = ref newGraph.NodesBufferOS[k + 1];
      long nChild = 0, nTermDec = 0, nTermDraw = 0, nRep = 0;
      double wChild = 0, wTermDec = 0;
      foreach (GEdge e in oldNode.ChildEdgesExpanded)
      {
        nRep += e.NDrawByRepetition;
        if (e.Type == GEdgeStruct.EdgeType.ChildEdge) { nChild += e.N; wChild += -e.Q * e.N; }
        else if (e.Type == GEdgeStruct.EdgeType.TerminalEdgeDecisive) { nTermDec += e.N; wTermDec += -e.Q * e.N; }
        else if (e.Type == GEdgeStruct.EdgeType.TerminalEdgeDrawn) { nTermDraw += e.N; }
      }
      if (nTermDec > 0) withTermDecisive++;
      if (nRep > 0) withRepDraws++;
      if (o.CheckmateKnownToExistAmongChildren || o.DrawKnownToExistAmongChildren) withFlags++;
      if (shown < 6)
      {
        shown++;
        double v = (float)o.WinP - (float)o.LossP;
        Emit("STATWORST", ("cand", cand), ("dq", dq), ("N", o.N), ("NNew", n.N), ("QOld", o.Q), ("QNew", n.Q), ("V", v),
                          ("nChild", nChild), ("nTermDecisive", nTermDec), ("nTermDrawn", nTermDraw), ("nRepDraw", nRep),
                          ("QfromAllEdges", (v + wChild + wTermDec) / o.N), ("QfromChildEdgesOnly", (v + wChild) / o.N),
                          ("mateKnown", o.CheckmateKnownToExistAmongChildren), ("drawKnown", o.DrawKnownToExistAmongChildren));
      }
    }
    Emit("STATBIG", ("cand", cand), ("nodesN1000plus_dqOver0.02", bigList.Count), ("withTerminalDecisiveEdges", withTermDecisive),
                    ("withRepetitionDraws", withRepDraws), ("withMateOrDrawKnownFlag", withFlags));

    ref GNodeStruct rootOld = ref oldGraph.NodesBufferOS[newToOld[0]];
    ref GNodeStruct rootNew = ref newGraph.NodesBufferOS[1];
    Emit("STATCMP", ("label", label), ("cand", cand), ("R", r),
                    ("nodesNChanged", total.NChanged), ("fracNChanged", (double)total.NChanged / r),
                    ("nodesQChanged", total.QChanged), ("fracQChanged", (double)total.QChanged / r),
                    ("nodesDChanged", total.DChanged),
                    ("sumNOld", total.SumNOld), ("sumNNew", total.SumNNew),
                    ("visitMassKept", total.SumNOld > 0 ? (double)total.SumNNew / total.SumNOld : 1.0),
                    ("maxAbsDQ", total.MaxDQ), ("maxAbsDQ_N1000plus", total.MaxDQBigN), ("meanAbsDQ", total.SumAbsDQ / r),
                    ("rootNOld", rootOld.N), ("rootNNew", rootNew.N), ("rootQOld", rootOld.Q), ("rootQNew", rootNew.Q));
  }


  /// <summary>
  /// Emits how the nodes (and the bytes they occupy) are distributed over visit counts.
  /// </summary>
  static void EmitNHistogram(Graph graph, string label)
  {
    int numTotal = graph.NodesStore.NumTotalNodes;
    int[] bounds = [1, 2, 3, 7, 15, 63, int.MaxValue];
    long[] counts = new long[bounds.Length];
    long[] bytes = new long[bounds.Length];
    long hdrBlockBytes = GEdgeHeadersStore.NUM_EDGE_HEADERS_PER_BLOCK * Unsafe.SizeOf<GEdgeHeaderStruct>();
    long edgeBlockBytes = Unsafe.SizeOf<GEdgeStructBlocked>();
    long leavesNoChildren = 0;
    for (int i = 1; i < numTotal; i++)
    {
      ref GNodeStruct nr = ref graph.NodesBufferOS[i];
      int n = nr.N;
      int b = 0;
      while (n > bounds[b]) b++;
      counts[b]++;
      long sz = 64;
      if (nr.NumPolicyMoves > 0 && !nr.edgeHeaderBlockIndexOrDeferredNode.IsNull && !nr.edgeHeaderBlockIndexOrDeferredNode.IsNodeIndex)
      {
        sz += graph.EdgeHeadersStore.NumBlocksReservedForNumItems(nr.NumPolicyMoves) * hdrBlockBytes;
        sz += (nr.NumEdgesExpanded + GEdgeStore.NUM_EDGES_PER_BLOCK - 1) / GEdgeStore.NUM_EDGES_PER_BLOCK * edgeBlockBytes;
      }
      bytes[b] += sz;
      if (nr.NumEdgesExpanded == 0) leavesNoChildren++;
    }
    // How full are the edge header blocks, and what would other block sizes cost?
    long sumMoves = 0, nodesWithPolicy = 0, slots32 = 0, slots16 = 0, slots8 = 0, slots4 = 0, n1Moves = 0, n1Nodes = 0;
    long[] movesHist = new long[5];   // 0, 1-16, 17-32, 33-48, 49+
    for (int i = 1; i < numTotal; i++)
    {
      ref GNodeStruct nr = ref graph.NodesBufferOS[i];
      int m = nr.NumPolicyMoves;
      if (m == 0 || nr.edgeHeaderBlockIndexOrDeferredNode.IsNull || nr.edgeHeaderBlockIndexOrDeferredNode.IsNodeIndex)
      {
        movesHist[0]++;
        continue;
      }
      nodesWithPolicy++;
      sumMoves += m;
      slots32 += (m + 31) / 32 * 32; slots16 += (m + 15) / 16 * 16; slots8 += (m + 7) / 8 * 8; slots4 += (m + 3) / 4 * 4;
      movesHist[m <= 16 ? 1 : m <= 32 ? 2 : m <= 48 ? 3 : 4]++;
      if (nr.N == 1) { n1Moves += m; n1Nodes++; }
    }
    long hdrSize = Unsafe.SizeOf<GEdgeHeaderStruct>();
    Emit("HDRFILL", ("label", label), ("headerBytes", hdrSize), ("nodes", numTotal - 1), ("nodesWithPolicy", nodesWithPolicy),
                    ("avgMoves", (double)sumMoves / Math.Max(1, nodesWithPolicy)),
                    ("fracNoPolicy", (double)movesHist[0] / (numTotal - 1)), ("frac1to16", (double)movesHist[1] / (numTotal - 1)),
                    ("frac17to32", (double)movesHist[2] / (numTotal - 1)), ("frac33to48", (double)movesHist[3] / (numTotal - 1)),
                    ("frac49plus", (double)movesHist[4] / (numTotal - 1)),
                    ("bytesPerNode_exact", (double)sumMoves * hdrSize / (numTotal - 1)),
                    ("bytesPerNode_block32", (double)slots32 * hdrSize / (numTotal - 1)),
                    ("bytesPerNode_block16", (double)slots16 * hdrSize / (numTotal - 1)),
                    ("bytesPerNode_block8", (double)slots8 * hdrSize / (numTotal - 1)),
                    ("bytesPerNode_block4", (double)slots4 * hdrSize / (numTotal - 1)),
                    ("fillOfBlock32", (double)sumMoves / Math.Max(1, slots32)),
                    ("n1AvgMoves", (double)n1Moves / Math.Max(1, n1Nodes)));

    long totalCount = counts.Sum(), totalBytes = bytes.Sum();
    List<(string, object)> f = [("label", label), ("nodes", totalCount), ("fracNoExpandedEdges", (double)leavesNoChildren / totalCount)];
    string[] names = ["N1", "N2", "N3", "N4_7", "N8_15", "N16_63", "N64plus"];
    for (int b = 0; b < bounds.Length; b++)
    {
      f.Add((names[b] + "_nodes", Math.Round((double)counts[b] / totalCount, 4)));
      f.Add((names[b] + "_bytes", Math.Round((double)bytes[b] / totalBytes, 4)));
    }
    Emit("NHIST", f.ToArray());
  }

  #endregion

  #region Primitive measurement

  static readonly List<int> measuredR = new();
  static bool statCompare = false;

  static void MeasureCandidate(Graph graph, PositionWithHistory rootPwh, GNode searchRoot, Candidate cand,
                               string label, long maxExtractNodes)
  {
    PositionWithHistory pwh = new(rootPwh);
    foreach (MGMove m in cand.Moves)
    {
      pwh.AppendMove(m);
    }

    int usedNodes = graph.Store.NodesStore.NumUsedNodes;

    long alloc0 = GC.GetTotalAllocatedBytes(false);
    Stopwatch sw = Stopwatch.StartNew();
    GraphExtractor.ReachableSet reachable = GraphExtractor.EnumerateReachable(graph, cand.Node.Index, int.MaxValue);
    double bfsSecs = sw.Elapsed.TotalSeconds;
    long allocBFS = GC.GetTotalAllocatedBytes(false) - alloc0;

    int r = reachable.Count;

    Emit("CAND", ("label", label), ("cand", cand.Desc), ("depth", cand.Depth),
                 ("moves", string.Join(",", cand.Moves.Select(m => m.MoveStr(MGMoveNotationStyle.Coordinates)))),
                 ("T", usedNodes), ("R", r), ("frac", (double)r / usedNodes),
                 ("candN", cand.Node.N), ("rootN", searchRoot.N), ("visitFrac", (double)cand.Node.N / Math.Max(1, searchRoot.N)),
                 ("bfsSecs", bfsSecs), ("bfsMnps", r / bfsSecs / 1e6), ("bfsAllocGB", ToGB(allocBFS)));

    // Skip the (slow) extraction when an essentially identical reachable count was already measured
    // for this graph (move-order transpositions make many candidates reach the same set).
    bool duplicate = false;
    foreach (int prior in measuredR)
    {
      if (Math.Abs(prior - r) <= 0.03 * Math.Max(prior, r))
      {
        duplicate = true;
      }
    }

    if (r <= maxExtractNodes && r > 1 && !duplicate)
    {
      measuredR.Add(r);
      long native0 = RawMemoryManagerIncrementalLinuxStats.BytesCurrentlyAllocated;
      alloc0 = GC.GetTotalAllocatedBytes(false);
      sw.Restart();
      GraphExtractor.ExtractResult ex = GraphExtractor.ExtractFromReachable(graph, cand.Node.Index, pwh, reachable, bfsSecs,
                                                                           maxNodesTargetStore: -1, carryOverDictionaries: false);
      double exSecs = sw.Elapsed.TotalSeconds;
      long allocEx = GC.GetTotalAllocatedBytes(false) - alloc0;

      if (ex.Succeeded)
      {
        long newBytes = GraphCommittedBytes(ex.NewGraph);
        long nativeDelta = RawMemoryManagerIncrementalLinuxStats.BytesCurrentlyAllocated - native0;
        GraphRewriter.FinalizePhaseTimings f = ex.Finalize;
        if (statCompare)
        {
          EmitStatCompare(graph, ex.NewGraph, reachable.NewToOld, label, cand.Desc);
        }

        sw.Restart();
        ex.NewGraph.Dispose();
        double disposeSecs = sw.Elapsed.TotalSeconds;

        Emit("EXTRACT", ("label", label), ("cand", cand.Desc), ("T", usedNodes), ("R", r),
                        ("exSecs", exSecs), ("copySecs", ex.CopySeconds), ("finalizeSecs", ex.FinalizeSeconds),
                        ("totalSecs", bfsSecs + exSecs),
                        ("mnpsTotal", r / (bfsSecs + exSecs) / 1e6),
                        ("p5Parents", f.Phase5Parents), ("p5aScale", f.Phase5aScale), ("p5aFixup", f.Phase5aFixup),
                        ("p5aFixupPasses", f.Phase5aFixupPasses), ("p5aQD", f.Phase5aQD), ("p5bRoot", f.Phase5bRoot),
                        ("p6Dicts", f.Phase6Dicts), ("p6cSiblings", f.Phase6cSiblings), ("p7Cleanup", f.Phase7Cleanup),
                        ("newGraphGB", ToGB(newBytes)), ("newBytesPerNode", (double)newBytes / r),
                        ("nativeDeltaGB", ToGB(nativeDelta)), ("allocGB", ToGB(allocEx)),
                        ("disposeNewSecs", disposeSecs), ("disposeGBps", newBytes / GB / disposeSecs));
      }
      else
      {
        Emit("EXTRACT_FAILED", ("label", label), ("cand", cand.Desc), ("R", r));
      }
    }
  }

  #endregion

  #region PRIM mode

  static void RunPrim(Args a)
  {
    string net = a.Str("net", "~T75");
    string device = a.Str("device", "GPU:0#TensorRTNative");
    long[] targets = a.Longs("targets", "5,20");
    double chunkMax = a.Dbl("chunk", 30);
    long maxExtractNodes = (long)(a.Dbl("maxextract", 400) * 1_000_000);
    string final = a.Str("final", "extract").ToLowerInvariant();
    double finalSecs = a.Dbl("finalsecs", 20);
    int topMoves = a.Int("topmoves", 3);
    int topReplies = a.Int("topreplies", 3);
    statCompare = a.Int("statcmp", 0) != 0;
    string finalCand = a.Str("finalcand", null);
    bool nHist = a.Int("nhist", 0) != 0;

    NNEvaluatorDef def = NNEvaluatorDef.FromSpecification(net, device);
    ParamsSearch ps = MakeParamsSearch(a);
    ps.FutilityPruningStopSearchEnabled = false;

    GraphReuseManager.BenchForcedAction = 0;
    GameEngineCeresMCGSInProcess engine = new("bench", def, ps, disposeGraphAfterSearch: false);
    engine.Warmup();
    engine.ResetGame();
    EmitMem("afterWarmup");

    PositionWithHistory pwh = StartPosition(a);
    Emit("POSITION", ("fen", pwh.FinalPosition.FEN), ("maxMemGB", ToGB(ps.MaxMemoryBytes)));

    Graph graph = null;
    GNode searchRoot = default;
    double chunk = Math.Min(5, chunkMax);
    foreach (long target in targets)
    {
      // Grow the graph (same position, repeated continuation searches) up to the target node count.
      while (true)
      {
        int usedBefore = graph == null ? 0 : graph.Store.NodesStore.NumUsedNodes;
        Stopwatch sw = Stopwatch.StartNew();
        GameEngineSearchResultCeresMCGS res = engine.SearchCeres(pwh, SearchLimit.SecondsPerMove((float)chunk));
        double secs = sw.Elapsed.TotalSeconds;

        graph = engine.Search.Manager.Engine.Graph;
        searchRoot = engine.Search.Manager.Engine.SearchRootNode;
        int used = graph.Store.NodesStore.NumUsedNodes;
        double nodeRate = (used - usedBefore) / secs;
        Emit("GROW", ("target", target), ("T", used), ("rootN", searchRoot.N), ("secs", secs),
                     ("nodesPerSec", nodeRate), ("visitsPerSec", res.Visits / secs), ("eps", res.EPS),
                     ("searchSecs", res.TimingStats.ElapsedTimeSecs),
                     ("NativeStoresGB", ToGB(RawMemoryManagerIncrementalLinuxStats.BytesCurrentlyAllocated)),
                     ("store", graph.Store.MaxNodes));
        if (used >= target)
        {
          break;
        }
        chunk = Math.Clamp((target - used) / Math.Max(1.0, nodeRate) * 1.03, 2, chunkMax);
      }

      string label = $"T{target / 1_000_000}M";
      EmitMem(label + "_grown", graph);
      if (nHist)
      {
        EmitNHistogram(graph, label);
      }

      measuredR.Clear();
      List<Candidate> cands = BuildCandidates(searchRoot, topMoves, topReplies);
      foreach (Candidate cand in cands)
      {
        MeasureCandidate(graph, pwh, searchRoot, cand, label, maxExtractNodes);
      }
      EmitMem(label + "_afterCands", graph);

      Stopwatch swGC = Stopwatch.StartNew();
      GC.Collect();
      Emit("FULLGC", ("label", label), ("secs", swGC.Elapsed.TotalSeconds));
      EmitMem(label + "_afterFullGC", graph);
    }

    // ---- Final (destructive) phase: the production path, from the PV position two plies down ----
    List<(MGMove move, GNode child, int n)> first = ChildrenByN(searchRoot);
    List<(MGMove move, GNode child, int n)> second = first.Count > 0 ? ChildrenByN(first[0].child) : new();
    if (final == "none" || second.Count == 0)
    {
      return;
    }

    PositionWithHistory pwh2 = new(pwh);
    GNode finalNode = second[0].child;
    if (finalCand != null)
    {
      // Use a named candidate (e.g. d2_m1_r0) as the position for the final phase.
      Candidate chosen = BuildCandidates(searchRoot, topMoves, topReplies).FirstOrDefault(c => c.Desc == finalCand);
      if (chosen.Moves == null)
      {
        Emit("FINALCAND_NOT_FOUND", ("cand", finalCand));
        return;
      }
      foreach (MGMove m in chosen.Moves)
      {
        pwh2.AppendMove(m);
      }
      finalNode = chosen.Node;
    }
    else
    {
      pwh2.AppendMove(first[0].move);
      pwh2.AppendMove(second[0].move);
    }

    if (final == "inplace")
    {
      // The in-place rewriter (GraphRewriter.MakeChildNewRoot): no longer called by the engine, timed
      // here for comparison against the copying extractor.
      int tBefore = graph.Store.NodesStore.NumUsedNodes;
      EmitMem("inplace_before", graph);
      try
      {
        Stopwatch sw = Stopwatch.StartNew();
        GraphRewriter.RewriteResult rr = GraphRewriter.MakeChildNewRoot(graph, finalNode.Index, pwh2, 1.0f);
        double secs = sw.Elapsed.TotalSeconds;
        GraphRewriter.PhaseTimings t = rr.Timings;
        Emit("INPLACE", ("T", tBefore), ("R", rr.NodesAfterRewrite), ("outcome", rr.Outcome.ToString()), ("secs", secs),
                        ("p1BFS", t.Phase1BFS), ("p0Mat", t.Phase0Materialize), ("p2Nodes", t.Phase2CompactNodes),
                        ("p3Hdrs", t.Phase3CompactEdgeHeaders), ("p4Edges", t.Phase4CompactEdges),
                        ("p5Parents", t.Phase5RebuildParents), ("p5aN", t.Phase5aRecalcN), ("p5bRoot", t.Phase5bSetupRoot),
                        ("p6Dicts", t.Phase6RebuildDicts), ("p6cSib", t.Phase6cSiblings), ("p7", t.Phase7Cleanup));
        EmitMem("inplace_after", graph);
      }
      catch (Exception exc)
      {
        Emit("INPLACE_FAILED", ("msg", exc.Message.Replace('\n', ' ').Replace('\t', ' ')));
        return;
      }
    }

    void Continue(string what, int? forcedAction)
    {
      GraphReuseManager.BenchForcedAction = forcedAction;
      int tBefore = engine.Search.Manager.Engine.Graph.IsDisposed ? 0 : engine.Search.Manager.Engine.Graph.Store.NodesStore.NumUsedNodes;
      Stopwatch sw = Stopwatch.StartNew();
      GameEngineSearchResultCeresMCGS res = engine.SearchCeres(pwh2, SearchLimit.SecondsPerMove((float)finalSecs));
      double secs = sw.Elapsed.TotalSeconds;
      Graph g = engine.Search.Manager.Engine.Graph;
      GraphReuseManager.BenchPrepareStats p = GraphReuseManager.BenchLastPrepare;
      int tAfter = g.Store.NodesStore.NumUsedNodes;
      double searchSecs = res.TimingStats.ElapsedTimeSecs;
      Emit("CONT", ("what", what), ("Tbefore", tBefore), ("Tafter", tAfter), ("wallSecs", secs),
                   ("searchSecs", searchSecs), ("startN", res.StartingN), ("finalN", res.FinalN),
                   ("visitsPerSec", res.Visits / Math.Max(1e-6, searchSecs)), ("eps", res.EPS),
                   ("action", p?.Action), ("prepSecs", p?.TotalSeconds ?? 0), ("bfsSecs", p?.BFSSeconds ?? 0),
                   ("R", p?.ReachableNodes ?? -1), ("copySecs", p?.ExtractCopySeconds ?? 0),
                   ("finalizeSecs", p?.ExtractFinalizeSeconds ?? 0), ("disposeOldSecs", p?.DisposeOldSeconds ?? 0),
                   ("p6Dicts", p?.Extract?.Finalize?.Phase6Dicts ?? 0));
      EmitMem("cont_" + what, g);
    }

    Continue("reuse_bloated_1", 0);
    Continue("reuse_bloated_2", 0);
    if (final == "extract")
    {
      Continue("extract", 1);
    }
    Continue("reuse_compact_1", 0);
    Continue("reuse_compact_2", 0);
    Continue("abandon", 2);
    Continue("fresh_2", 0);

    Stopwatch swGC2 = Stopwatch.StartNew();
    GC.Collect();
    Emit("FULLGC", ("label", "final"), ("secs", swGC2.Elapsed.TotalSeconds));
    EmitMem("final_afterFullGC", engine.Search.Manager.Engine.Graph);
  }

  #endregion

  #region GAME mode

  static void RunGame(Args a)
  {
    string net = a.Str("net", "~T75");
    string deviceW = a.Str("device", "GPU:0#TensorRTNative");
    string deviceB = a.Str("device2", deviceW);
    double baseSecs = a.Dbl("base", 900);
    double incSecs = a.Dbl("inc", 1.5);
    int? policy = ParsePolicy(a.Str("policy", "reuse"));
    int dryRunEvery = a.Int("dryrun", 0);
    long maxExtractNodes = (long)(a.Dbl("maxextract", 400) * 1_000_000);
    int maxPlies = a.Int("maxplies", 400);
    bool adjudicate = a.Int("adjudicate", 1) != 0;
    bool measureReach = a.Int("reach", 1) != 0;

    GameEngineCeresMCGSInProcess[] engines = new GameEngineCeresMCGSInProcess[2];
    string[] names = ["W", "B"];
    for (int i = 0; i < 2; i++)
    {
      NNEvaluatorDef def = NNEvaluatorDef.FromSpecification(net, i == 0 ? deviceW : deviceB);
      ParamsSearch ps = MakeParamsSearch(a);
      engines[i] = new GameEngineCeresMCGSInProcess(names[i], def, ps, disposeGraphAfterSearch: false);
      engines[i].Warmup();
      engines[i].ResetGame();
    }
    EmitMem("afterWarmup");

    PositionWithHistory pwh = StartPosition(a);
    Emit("POSITION", ("fen", pwh.FinalPosition.FEN), ("base", baseSecs), ("inc", incSecs),
                     ("policy", a.Str("policy", "reuse")), ("maxMemGB", ToGB(engines[0].SearchParams.MaxMemoryBytes)));

    double[] clock = [baseSecs, baseSecs];
    double[] consumed = [0, 0];
    List<GameMoveStat> history = new();
    int winStreak = 0;
    int drawStreak = 0;
    string result = "unfinished";

    for (int ply = 0; ply < maxPlies; ply++)
    {
      Position pos = pwh.FinalPosition;
      GameResult terminal = pos.CalcTerminalStatus();
      if (terminal != GameResult.Unknown)
      {
        result = terminal.ToString();
        break;
      }
      if (pwh.NumOccurences(in pos) >= 3)
      {
        result = "repetition";
        break;
      }
      if (pos.MiscInfo.Move50Count >= 100)
      {
        result = "move50";
        break;
      }
      if (adjudicate && pos.PieceCount <= 6)
      {
        result = "tablebase";
        break;
      }

      int side = pos.IsWhite ? 0 : 1;
      GameEngineCeresMCGSInProcess engine = engines[side];

      // ---- Off-clock: what does the retained graph look like relative to the new root? ----
      int tBefore = 0, rBefore = -1, nodeNBefore = 0, graphRootN = 0, pathLen = -1;
      double bfsSecs = 0;
      Graph g = engine.Search?.Manager.Engine.Graph;
      if (g != null && !g.IsDisposed && measureReach)
      {
        tBefore = g.Store.NodesStore.NumUsedNodes;
        graphRootN = g.GraphRootNode.N;
        if (g.Store.PositionHistory.HasContinuationOf(pwh))
        {
          List<GraphRootToSearchRootNodeInfo> path = g.GuardedFindPathAlongPositionWithHistory(pwh);
          if (path != null)
          {
            pathLen = path.Count;
            GNode node = path.Count == 0 ? g.GraphRootNode : path[^1].ChildNode;
            if (node.IsEvaluated)
            {
              nodeNBefore = node.N;
              Stopwatch swBFS = Stopwatch.StartNew();
              GraphExtractor.ReachableSet reachable = GraphExtractor.EnumerateReachable(g, node.Index, int.MaxValue);
              bfsSecs = swBFS.Elapsed.TotalSeconds;
              rBefore = reachable.Count;

              if (dryRunEvery > 0 && (ply / 2) % dryRunEvery == 0 && rBefore <= maxExtractNodes && rBefore > 1)
              {
                Stopwatch swEx = Stopwatch.StartNew();
                GraphExtractor.ExtractResult ex = GraphExtractor.ExtractFromReachable(g, node.Index, pwh, reachable, bfsSecs,
                                                                                     maxNodesTargetStore: -1, carryOverDictionaries: false);
                double exSecs = swEx.Elapsed.TotalSeconds;
                if (ex.Succeeded)
                {
                  long newBytes = GraphCommittedBytes(ex.NewGraph);
                  GraphRewriter.FinalizePhaseTimings f = ex.Finalize;
                  swEx.Restart();
                  ex.NewGraph.Dispose();
                  double disposeSecs = swEx.Elapsed.TotalSeconds;
                  Emit("EXTRACT", ("label", "game"), ("cand", $"ply{ply}{names[side]}"), ("T", tBefore), ("R", rBefore),
                                  ("exSecs", exSecs), ("copySecs", ex.CopySeconds), ("finalizeSecs", ex.FinalizeSeconds),
                                  ("totalSecs", bfsSecs + exSecs), ("mnpsTotal", rBefore / (bfsSecs + exSecs) / 1e6),
                                  ("p5Parents", f.Phase5Parents), ("p5aScale", f.Phase5aScale), ("p5aFixup", f.Phase5aFixup),
                                  ("p5aFixupPasses", f.Phase5aFixupPasses), ("p5aQD", f.Phase5aQD), ("p5bRoot", f.Phase5bRoot),
                                  ("p6Dicts", f.Phase6Dicts), ("p6cSiblings", f.Phase6cSiblings), ("p7Cleanup", f.Phase7Cleanup),
                                  ("newGraphGB", ToGB(newBytes)), ("newBytesPerNode", (double)newBytes / rBefore),
                                  ("disposeNewSecs", disposeSecs), ("disposeGBps", newBytes / GB / disposeSecs));
                }
              }
            }
          }
        }
      }

      // ---- On-clock: the search itself (including whatever the reuse manager decides to do) ----
      GraphReuseManager.BenchForcedAction = policy;
      SearchLimit limit = SearchLimit.SecondsForAllMoves((float)clock[side], (float)incSecs);
      Stopwatch sw = Stopwatch.StartNew();
      GameEngineSearchResultCeresMCGS res = engine.SearchCeres(pwh, limit, history);
      double elapsed = sw.Elapsed.TotalSeconds;
      GraphReuseManager.BenchPrepareStats p = GraphReuseManager.BenchLastPrepare;

      Graph gAfter = engine.Search.Manager.Engine.Graph;
      int tAfter = gAfter.Store.NodesStore.NumUsedNodes;
      double searchSecs = res.TimingStats.ElapsedTimeSecs;
      int tStartSearch = p == null ? 0 : p.NodesAfter;   // nodes in graph when the search proper began

      Dictionary<string, long> st = ReadProcStatus();
      Emit("MOVE", ("ply", ply), ("side", names[side]), ("move", res.MoveString), ("q", res.ScoreQ),
                   ("pieces", pos.PieceCount),
                   ("clock", clock[side]), ("elapsed", elapsed), ("searchSecs", searchSecs),
                   ("limitSecs", engine.Search.Manager.SearchLimit.Value),
                   ("Tbefore", tBefore), ("R", rBefore), ("frac", tBefore > 0 && rBefore >= 0 ? (double)rBefore / tBefore : double.NaN),
                   ("pathLen", pathLen), ("nodeN", nodeNBefore), ("graphRootN", graphRootN),
                   ("bfsSecsOffClock", bfsSecs),
                   ("action", p?.Action ?? "None"), ("prepSecs", p?.TotalSeconds ?? 0), ("prepBfsSecs", p?.BFSSeconds ?? 0),
                   ("prepCopySecs", p?.ExtractCopySeconds ?? 0), ("prepFinalizeSecs", p?.ExtractFinalizeSeconds ?? 0),
                   ("prepDisposeSecs", p?.DisposeOldSeconds ?? 0),
                   ("memFrac", p?.MemoryUsedFraction ?? double.NaN), ("reason", p?.Reason?.Replace('\t', ' ')),
                   ("Tstart", tStartSearch), ("Tafter", tAfter), ("newNodes", tAfter - tStartSearch),
                   ("startN", res.StartingN), ("finalN", res.FinalN),
                   ("visitsPerSec", res.Visits / Math.Max(1e-6, searchSecs)), ("eps", res.EPS),
                   ("graphGB", ToGB(GraphCommittedBytes(gAfter))),
                   ("NativeStores", ToGB(RawMemoryManagerIncrementalLinuxStats.BytesCurrentlyAllocated)),
                   ("VmRSS", KBToGB(ProcStatusKB(st, "VmRSS"))), ("RssAnon", KBToGB(ProcStatusKB(st, "RssAnon"))),
                   ("VmData", KBToGB(ProcStatusKB(st, "VmData"))),
                   ("GCHeap", ToGB(GC.GetGCMemoryInfo(GCKind.Any).HeapSizeBytes)),
                   ("GCCommitted", ToGB(GC.GetGCMemoryInfo(GCKind.Any).TotalCommittedBytes)),
                   ("gen2", GC.CollectionCount(2)), ("GCPauseSecs", GC.GetTotalPauseDuration().TotalSeconds));

      if (ply % 10 == 0)
      {
        EmitMem($"ply{ply}", gAfter);
      }

      history.Add(new GameMoveStat(ply, pos.SideToMove, pos, res.ScoreQ, res.ScoreCentipawns, (float)consumed[side],
                                   pos.PieceCount, res.MAvg, res.FinalN, res.Visits,
                                   engine.Search.Manager.SearchLimit, (float)elapsed));
      consumed[side] += elapsed;
      clock[side] = clock[side] - elapsed + incSecs;
      if (clock[side] <= 0)
      {
        result = "timeforfeit_" + names[side];
        break;
      }

      // Adjudication (roughly TCEC-like).
      float q = res.ScoreQ;
      winStreak = MathF.Abs(q) > 0.93f ? winStreak + 1 : 0;
      drawStreak = (MathF.Abs(q) < 0.04f && ply >= 70 && pos.MiscInfo.Move50Count >= 10) ? drawStreak + 1 : 0;
      pwh.AppendMove(res.BestMoveInfo.BestMove);
      if (adjudicate && winStreak >= 10)
      {
        result = "adjudicated_win";
        break;
      }
      if (adjudicate && drawStreak >= 10)
      {
        result = "adjudicated_draw";
        break;
      }
    }

    Emit("GAMEEND", ("result", result), ("plies", history.Count), ("clockW", clock[0]), ("clockB", clock[1]),
                    ("reuseStats", GraphReuseManager.StatsSummary()));
    EmitMem("gameEnd_W", engines[0].Search?.Manager.Engine.Graph);
    EmitMem("gameEnd_B", engines[1].Search?.Manager.Engine.Graph);
  }

  #endregion
}
