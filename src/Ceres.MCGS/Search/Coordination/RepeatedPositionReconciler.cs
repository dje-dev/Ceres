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

using Ceres.Chess;
using Ceres.Chess.MoveGen;
using Ceres.MCGS.Graphs;
using Ceres.MCGS.Graphs.GEdges;
using Ceres.MCGS.Graphs.GNodes;
using Ceres.MCGS.Search.Params;
using Ceres.MCGS.Search.Paths;

#endregion

namespace Ceres.MCGS.Search.Coordination;

/// <summary>
/// (PositionEquivalence mode only) Before a search: sets every move that leads to a position which has already
/// been on the board twice to a draw, wherever it is in the graph, and refreshes the values above it.
///
/// Why this is needed: nodes are shared by position and reused from move to move. A move that would complete a
/// threefold repetition NOW may have many visits from earlier searches, when it was no draw yet. In the average
/// these visits outweigh the draw, and the engine walks into the repetition with its evaluation unchanged.
///
/// Only repetitions within the game itself count (graph root -> search root path and the positions before). They
/// are a draw on every path below the search root, so that the whole edge can be converted although nodes have
/// several parents. Repetitions within the search tree depend on the path; the select phase handles them.
///
/// The work starts at the repeated positions, of which a game has only a few, and proceeds towards the root as
/// long as values change, the largest changes first (prioritized sweeping). Therefore the cost does not grow
/// with the distance of the repetition from the root.
/// </summary>
internal static class RepeatedPositionReconciler
{
  /// <summary>
  /// A node is recomputed if its Q probably changes by at least this (otherwise it learns of the change with its next visit).
  /// </summary>
  const double MIN_CHANGE_Q = 0.002;

  /// <summary>
  /// Limit for the number of recomputed nodes (safety only, about 60 milliseconds).
  /// </summary>
  const int MAX_NODES = 50_000;


  /// <summary>
  /// Converts the edges and refreshes the values. Must be called while no iterator is active.
  /// Does nothing if no position of the present reversible run has occurred twice.
  /// </summary>
  /// <param name="engine"></param>
  /// <param name="graphRootToSearchRoot"></param>
  /// <returns>number of edges converted, number of nodes recomputed</returns>
  internal static (int NumEdges, int NumNodes) Reconcile(MCGSEngine engine, ReadOnlySpan<GraphRootToSearchRootNodeInfo> graphRootToSearchRoot)
  {
    Graph graph = engine.Graph;
    HashSet<PosHash64> repeated = MCGSPath.PositionsWithDrawAtNextOccurrence(graph, graphRootToSearchRoot);
    if (repeated == null)
    {
      return (0, 0);
    }

    // Otherwise set only at the start of the first batch (MCGSIterator); needed to recompute the values.
    engine.ColdPosteriorStrength = engine.Manager.ParamsSearch.ColdPosteriorStrength(engine.SearchRootNode.N);

    // For each node the estimated change of its sum of values (change of Q times visits) which it has not taken over yet.
    // The largest changes are processed first; if the limit is reached, only small ones are left.
    Dictionary<int, double> pending = new();
    PriorityQueue<GNode, double> toRecompute = new();
    void AddChange(GNode node, double change)
    {
      if (!node.IsOldGeneration)
      {
        int index = node.Index.Index;
        double sum = pending.GetValueOrDefault(index) + change;
        pending[index] = sum;
        if (sum >= MIN_CHANGE_Q * node.N)
        {
          toRecompute.Enqueue(node, -sum);
        }
      }
    }

    int numEdges = 0;
    foreach (PosHash64 hash in repeated)
    {
      // In PositionEquivalence mode the keys contain neither repetition count nor 50 move category.
      GNode node = graph.TryLookupNode(MGPositionHashing.Hash64WithMove50AndRepsAdded(hash, 0, default));
      if (node.IsNull)
      {
        continue;
      }

      foreach (GEdge edge in node.ParentEdges)
      {
        if (edge.Type == GEdgeStruct.EdgeType.ChildEdge && edge.N > 0 && edge.NDrawByRepetition < edge.N)
        {
          double change = Math.Abs(edge.Q) * edge.N;
          edge.NDrawByRepetition = edge.N;
          numEdges++;
          AddChange(edge.ParentNode, change);
        }
      }
    }

    int numNodes = 0;
    ParamsSelect paramsSelect = engine.Manager.ParamsSelect;

    // Recomputes a node if a change is pending for it, and tells its parents.
    void TakeOver(GNode node)
    {
      if (!pending.Remove(node.Index.Index) || !QRecomputeHelper.IsEligibleForRecompute(node))
      {
        return;
      }

      numNodes++;
      double priorQ = node.Q;
      double change = Math.Abs(QRecomputeHelper.RecomputeNodeQ(node, ReadOnlySpan<double>.Empty, paramsSelect, engine) - priorQ);
      if (change > 0)
      {
        foreach (GEdge edge in node.ParentEdges)
        {
          if (edge.Type == GEdgeStruct.EdgeType.ChildEdge && edge.N > edge.NDrawByRepetition)
          {
            AddChange(edge.ParentNode, change * (edge.N - edge.NDrawByRepetition));
          }
        }
      }
    }

    // (A node can be in the queue several times; the first time it takes over all changes.)
    while (numNodes < MAX_NODES && toRecompute.TryDequeue(out GNode node, out _))
    {
      TakeOver(node);
    }

    // The choice of the move must not rest on old values: regardless of limit and threshold
    // the moves at the root and the root itself take over what is still pending.
    GNode root = engine.SearchRootNode;
    foreach (GEdge edge in root.ChildEdgesExpanded)
    {
      if (edge.Type == GEdgeStruct.EdgeType.ChildEdge)
      {
        TakeOver(edge.ChildNode);
      }
    }
    TakeOver(root);

    return (numEdges, numNodes);
  }
}
