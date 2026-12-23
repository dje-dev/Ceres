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
using System.Threading;

using Ceres.Base.DataTypes;
using Ceres.Chess;
using Ceres.Chess.EncodedPositions;
using Ceres.Chess.EncodedPositions.Basic;
using Ceres.Chess.LC0.Batches;
using Ceres.Chess.MoveGen;
using Ceres.Chess.NNEvaluators;
using Ceres.MCGS.Graphs;
using Ceres.MCGS.Graphs.GEdgeHeaders;
using Ceres.MCGS.Graphs.GEdges;
using Ceres.MCGS.Graphs.GNodes;

#endregion

namespace Ceres.MCGS.Diagnostics;

/// <summary>
/// Evaluator which replays evaluations made earlier by a real network, retrieving them from a graph.
///
/// When continuing a search from a snapshot of a graph (with a graph which was grown further from the same
/// snapshot) this reproduces the behavior of the real network, but at the speed of a memory access. For any position
/// not found the value is derived from that of its parent position (if found) and the policy is synthetic.
/// </summary>
public sealed class NNEvaluatorReplay : NNEvaluatorSynthetic
{
  /// <summary>
  /// Number of positions found, and not found, in the graph.
  /// </summary>
  public static long NumHits;
  public static long NumMisses;

  readonly Graph graph;
  readonly float policySoftmax;

  public override InputTypes InputsRequired => base.InputsRequired | InputTypes.CompactHistories;


  /// <summary>
  /// Constructor.
  /// </summary>
  /// <param name="graph">graph from which the evaluations are retrieved</param>
  /// <param name="policySoftmax">policy softmax temperature which was applied to the policies stored in the graph
  /// (inverted here since the search will apply it again)</param>
  /// <param name="settings"></param>
  public NNEvaluatorReplay(Graph graph, float policySoftmax, Settings settings = null) : base(settings)
  {
    this.graph = graph;
    this.policySoftmax = policySoftmax;
  }


  GNode RecordedNode(PosHash64 standaloneHash)
  {
    GNode node = graph.TryLookupNode(MGPositionHashing.Hash64WithMove50AndRepsAdded(standaloneHash, 0, default));
    return !node.IsNull && node.IsEvaluated ? node : default;
  }


  /// <summary>
  /// Copies the evaluation recorded in the specified node.
  /// </summary>
  void CopyEvaluation(GNode node, bool blackToMove, int index)
  {
    winP[index] = node.NodeRef.WinP;
    lossP[index] = node.NodeRef.LossP;
    uncertaintyV[index] = node.NodeRef.UncertaintyValue;
    uncertaintyP[index] = node.NodeRef.UncertaintyPolicy;

    int numMoves = node.NumPolicyMoves;
    int numExpanded = node.NumEdgesExpanded;
    Span<GEdgeHeaderStruct> headers = node.EdgeHeadersSpan;
    Span<float> probabilities = stackalloc float[numMoves];
    Span<int> indices = stackalloc int[numMoves];
    float sum = 0;
    for (int i = 0; i < numMoves; i++)
    {
      EncodedMove move;
      float probability;
      if (i < numExpanded)
      {
        GEdge edge = node.ChildEdgeAtIndex(i);
        move = edge.Move;
        probability = edge.P;
      }
      else
      {
        move = headers[i].Move;
        probability = headers[i].P;
      }
      probabilities[i] = MathF.Pow(probability, policySoftmax);
      indices[i] = move.IndexNeuralNet;
      sum += probabilities[i];
    }
    for (int i = 0; i < numMoves; i++)
    {
      probabilities[i] /= sum;
    }

    probabilities.Sort(indices, static (a, b) => b.CompareTo(a));
    policies[index] = default;
    CompressedPolicyVector.Initialize(ref policies[index], blackToMove ? SideType.Black : SideType.White,
                                      indices, probabilities, alreadySorted: true);
  }


  protected override void EvaluatePosition(IEncodedPositionBatchFlat batch, int index)
  {
    PosHash64 hash = MGPositionHashing.Hash64(in batch.Positions.Span[index]);
    GNode node = RecordedNode(hash);
    if (!node.IsNull && node.NumPolicyMoves > 0 && !node.IsPendingPolicyCopy)
    {
      Interlocked.Increment(ref NumHits);
      CopyEvaluation(node, batch.Positions.Span[index].BlackToMove, index);
      return;
    }

    Interlocked.Increment(ref NumMisses);
    base.EvaluatePosition(batch, index);

    ref readonly MGPositionHistoryCompact history = ref batch.CompactHistories.Span[index];
    if (history.NumPositions >= 2)
    {
      MGPosition parentPosition = history.Positions[history.NumPositions - 2];
      GNode parentNode = RecordedNode(MGPositionHashing.Hash64(in parentPosition));
      if (!parentNode.IsNull)
      {
        float v = Math.Clamp(-parentNode.V + 0.05f * Noise(hash.Hash), -0.99f, 0.99f);
        SetValue(index, v, Math.Min(parentNode.NodeRef.DrawP, 1 - MathF.Abs(v)));
      }
    }
  }


  public override bool IsEquivalentTo(NNEvaluator evaluator)
    => base.IsEquivalentTo(evaluator) && ((NNEvaluatorReplay)evaluator).graph == graph;
}
