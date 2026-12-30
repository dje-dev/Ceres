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
using System.Numerics;
using System.Runtime.CompilerServices;

using Ceres.Base.DataTypes;
using Ceres.Chess;
using Ceres.Chess.EncodedPositions;
using Ceres.MCGS.Graphs.GEdgeHeaders;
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
/// all edges of the node, never incrementally. The values and mean weights of the children are those cached on the edges
/// (as in the select phase), because looking them up in the children would take one memory access for each.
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


  /// <summary>
  /// Logarithm of a prior (at least 1E-4) for each possible value of the 16 bit number up to 1.
  /// </summary>
  static readonly float[] logPriors = CalcLogPriors();

  static float[] CalcLogPriors()
  {
    float[] logs = new float[BitConverter.HalfToUInt16Bits(Half.One) + 1];
    for (int i = 0; i < logs.Length; i++)
    {
      logs[i] = (float)Math.Log(Math.Max(1E-4, (double)BitConverter.UInt16BitsToHalf((ushort)i)));
    }
    return logs;
  }


  /// <summary>
  /// Recomputes Q and the mean weight from this node's own evaluation and all visited edges.
  /// strength: see ParamsSearch.ColdPosteriorStrength, uncertaintyScale: see MCGSEngine.ColdPosteriorUncertaintyScale.
  /// The caller must hold the lock of this node.
  /// </summary>
  [SkipLocalsInit]
  internal unsafe void ResetQColdPosterior(ParamsSearch paramsSearch, float strength, float uncertaintyScale,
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

    // For each visited move its value as seen by this node, and the logarithm of its prior.
    int maxMoves = CompressedPolicyVector.NUM_MOVE_SLOTS + Vector<double>.Count;
    double* values = stackalloc double[maxMoves];
    double* logP = stackalloc double[maxMoves];
    int numVisited = 0;

    int numEdges = NumEdgesExpanded;
    ReadOnlySpan<GEdgeHeaderStruct> headers = numEdges == 0 ? default : EdgeHeadersSpan;
    for (int i = 0; i < numEdges; i++)
    {
      ref readonly GEdgeStruct edge = ref EdgeStructAtIndexRef(headers[i].EdgeStoreBlockIndex, i);
      int n = edge.N;
      if (n == 0)
      {
        continue;
      }

      // Exact results have weight 1: terminal edges, and draws by repetition (which count 0).
      double value;
      if (edge.Type == GEdgeStruct.EdgeType.ChildEdge)
      {
        int numRepetition = edge.NDrawByRepetition;
        sumWeightsStored += numRepetition;
        sumWeights += numRepetition;
        value = 0;

        // If all visits were draws by repetition, the child may be an unevaluated placeholder (QChild = NaN, compare GEdgeStruct.Q).
        int numOther = n - numRepetition;
        if (numOther > 0)
        {
          double meanWeight = edge.ChildMeanWeightRaw != 0 ? edge.ChildMeanWeightRaw * (1.0 / MEAN_WEIGHT_SCALE)
                                                           : new GNode(Graph, edge.ChildNodeIndex).MeanWeightPerVisit(a, b);
          sumWeightsStored += numOther * meanWeight;
          double w = numOther * (1 + strength * (meanWeight - 1));
          sumWeights += w;
          sumWeightedV -= w * edge.QChild;
          value = numRepetition == 0 ? -edge.QChild : -edge.QChild * numOther / n;
        }
      }
      else
      {
        sumWeightsStored += n;
        sumWeights += n;
        sumWeightedV -= n * edge.QChild;
        value = -edge.QChild;
      }

      values[numVisited] = value;
      logP[numVisited] = logPriors[Math.Min((int)edge.P.Value, logPriors.Length - 1)];
      numVisited++;
    }

    SetMeanWeightPerVisit(sumWeightsStored / N);

    double q = sumWeightedV / sumWeights;
    double share = strength * paramsSearch.ColdPosteriorShare;
    if (share > 0 && numVisited > 0)
    {
      double factor = Math.Sqrt(N) / paramsSearch.ColdPosteriorTemperature;
      q = (1 - share) * q + share * ColdPosteriorValue(values, logP, numVisited, factor);
    }

    ResetNodeQUsingNewQPure(q, refreshSiblingContribution);
  }


  /// <summary>
  /// The mean of the values under the policy proportional to exp(factor * value + logP).
  /// The arrays are extended to a multiple of the vector length.
  /// </summary>
  private static unsafe double ColdPosteriorValue(double* values, double* logP, int count, double factor)
  {
    if (count == 1)
    {
      return values[0];
    }

    // Fill up with moves of no weight.
    const double LOG_NOTHING = -1E9;
    for (int i = count; i % Vector<double>.Count != 0; i++)
    {
      values[i] = values[0];
      logP[i] = LOG_NOTHING;
    }

    Vector<double> vFactor = new(factor);
    Vector<double> vMax = new(double.MinValue);
    for (int i = 0; i < count; i += Vector<double>.Count)
    {
      Vector<double> exponent = vFactor * Vector.Load(values + i) + Vector.Load(logP + i);
      exponent.Store(logP + i);
      vMax = Vector.Max(vMax, exponent);
    }

    double max = vMax[0];
    for (int i = 1; i < Vector<double>.Count; i++)
    {
      max = Math.Max(max, vMax[i]);
    }

    vMax = new(max);
    Vector<double> sumPolicy = Vector<double>.Zero;
    Vector<double> sumPolicyV = Vector<double>.Zero;
    for (int i = 0; i < count; i += Vector<double>.Count)
    {
      Vector<double> policy = Vector.Exp(Vector.Load(logP + i) - vMax);
      sumPolicy += policy;
      sumPolicyV += policy * Vector.Load(values + i);
    }
    return Vector.Sum(sumPolicyV) / Vector.Sum(sumPolicy);
  }
}
