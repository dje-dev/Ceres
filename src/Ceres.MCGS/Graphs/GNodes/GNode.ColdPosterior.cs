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

using Ceres.Base.DataTypes;
using Ceres.Chess;
using Ceres.MCGS.Graphs.GEdges;
using Ceres.MCGS.Search.Params;

#endregion

namespace Ceres.MCGS.Graphs.GNodes;

/// <summary>
/// Cold Posterior Backup (ParamsSearch.EnableColdPosteriorBackup): node values in place of the plain average over visits. 
/// A mixture of
///   - an average in which every network evaluation has the weight scale / (value uncertainty + floor) instead of 1,
///     similar to KataGo's uncertainty-weighted playouts. 
///     Exact results (terminal edges, draws by repetition) have weight 1; and
///   - the value of the "cold posterior", the policy proportional to P * exp(Q * sqrt(N) / temperature) 
///     over the visited children:
///     prior times evidence, with the evidence counted about 8 times more than PUCT counts it when it explores. 
///     Moves which were only explored then dilute the value of the node less. 
///     This policy maximizes sum(policy * Q) - temperature / sqrt(N) * KL(policy || P),
///     compare "Monte-Carlo tree search as regularized policy optimization" (Grill et al. 2020) and the notes in Search/TPS.
///     The name follows the "cold posteriors" of Bayesian deep learning (Wenzel et al. 2020). 
///     Only the evidence is sharpened here,
///     not the prior.
///
/// Visit counts are not affected. Each node stores the mean weight per visit of everything below it. Q is always recomputed from
/// all edges of the node (with the child values cached on the edges, as in the select phase), never incrementally.
/// The Cold Posterior Backup can fade out in long searches (ParamsSearch.ColdPosteriorFadeStartN).
/// </summary>
public partial struct GNode
{
  const double MEAN_WEIGHT_SCALE = 8192;

  /// <summary>Weight of a single network evaluation (a = 0: no weighting).</summary>
  internal static double EvaluationWeight(FP16 uncertaintyV, float a, float b)
    => a <= 0 || FP16.IsNaN(uncertaintyV) ? 1.0 : a / (Math.Max(0f, (float)uncertaintyV) + (double)b);

  /// <summary>Mean weight per visit of this node (the weight of its own evaluation if nothing was stored yet).</summary>
  internal readonly double MeanWeightPerVisit(float a, float b)
  {
    ushort raw = NodeRef.MeanWeightRaw;
    return raw != 0 ? raw * (1.0 / MEAN_WEIGHT_SCALE) : EvaluationWeight(UncertaintyValue, a, b);
  }

  internal void SetMeanWeightPerVisit(double meanWeight)
    => NodeRef.MeanWeightRaw = (ushort)Math.Clamp((int)Math.Round(MEAN_WEIGHT_SCALE * meanWeight), 1, ushort.MaxValue);

  [ThreadStatic] static double[] childValues;
  [ThreadStatic] static double[] childLogPriors;

  /// <summary>
  /// Recomputes Q and the mean weight from this node's own evaluation and all visited edges.
  /// strength: see ParamsSearch.ColdPosteriorStrength, uncertaintyScale: see MCGSEngine.ColdPosteriorUncertaintyScale.
  /// The caller must hold the lock of this node.
  /// </summary>
  internal void ResetQColdPosterior(ParamsSearch paramsSearch, float strength, float uncertaintyScale,
                                    bool refreshSiblingContribution)
  {
    if (N == 0 || Terminal.IsTerminal())
    {
      return;
    }

    float a = uncertaintyScale;
    float b = paramsSearch.ColdPosteriorUncertaintyFloor;
    // The stored mean weights are always those of full strength; in the averages a weight w counts as 1 + strength * (w - 1).
    double ownWeight = EvaluationWeight(UncertaintyValue, a, b);
    double sumWeightsStored = ownWeight;
    ownWeight = 1 + strength * (ownWeight - 1);
    double sumWeights = ownWeight;
    double sumWeightedV = ownWeight * V;
    double share = strength * paramsSearch.ColdPosteriorShare;

    int numEdges = NumEdgesExpanded;
    bool regularize = share > 0 && numEdges > 0;
    if (regularize)
    {
      childValues ??= new double[256];
      childLogPriors ??= new double[256];
    }

    int numVisited = 0;
    for (int i = 0; i < numEdges; i++)
    {
      GEdge edge = ChildEdgeAtIndex(i);
      int n = edge.N;
      if (n == 0)
      {
        continue;
      }

      double value; // value of the move as seen by this node (visits which were draws by repetition count 0)
      if (edge.Type == GEdgeStruct.EdgeType.ChildEdge)
      {
        int numRepetition = edge.NDrawByRepetition; // exact results: weight 1, value 0
        sumWeightsStored += numRepetition;
        sumWeights += numRepetition;
        value = 0;

        // If all visits were draws by repetition, the child may be an unevaluated placeholder (QChild = NaN, compare GEdgeStruct.Q).
        int numOther = n - numRepetition;
        if (numOther > 0)
        {
          double meanWeight = edge.ChildNode.MeanWeightPerVisit(a, b);
          sumWeightsStored += numOther * meanWeight;
          double w = numOther * (1 + strength * (meanWeight - 1));
          sumWeights += w;
          sumWeightedV -= w * edge.QChild;
          value = -edge.QChild * numOther / n;
        }
      }
      else
      {
        sumWeightsStored += n;
        sumWeights += n;
        sumWeightedV -= n * edge.QChild;
        value = -edge.QChild;
      }

      if (regularize)
      {
        childValues[numVisited] = value;
        childLogPriors[numVisited] = Math.Log(Math.Max(1E-4, (float)edge.P));
      }
      numVisited++;
    }

    SetMeanWeightPerVisit(sumWeightsStored / N);

    double q = sumWeightedV / sumWeights;
    if (regularize && numVisited > 0)
    {
      double factor = Math.Sqrt(N) / paramsSearch.ColdPosteriorTemperature;
      double maxExponent = double.MinValue;
      for (int i = 0; i < numVisited; i++)
      {
        maxExponent = Math.Max(maxExponent, factor * childValues[i] + childLogPriors[i]);
      }

      double sumPolicy = 0;
      double sumPolicyV = 0;
      for (int i = 0; i < numVisited; i++)
      {
        double policy = Math.Exp(factor * childValues[i] + childLogPriors[i] - maxExponent);
        sumPolicy += policy;
        sumPolicyV += policy * childValues[i];
      }

      q = (1 - share) * q + share * (sumPolicyV / sumPolicy);
    }

    ResetNodeQUsingNewQPure(q, refreshSiblingContribution);
  }
}
