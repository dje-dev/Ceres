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
using System.Diagnostics;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Text;

using Ceres.Base.DataType;
using Ceres.Base.Math;
using Ceres.MCGS.Graphs.GNodes;
using Ceres.MCGS.Search.Params;

#endregion

namespace Ceres.MCGS.Search.PUCT;

/// <summary>
/// SIMD (AVX) code for selecting one or (typically) more children
/// to be followed next according to PUCT in the tree descent,
/// using a formula to balance exploration vs. exploitation.
/// 
/// Note that AVX512 is not currently automatically used by System.Numerics.Vector even in .NET 10:
/// "We want to make the default 512 bit in the future..."
/// though an environment variable may enable this:
///   set DOTNET_MaxVectorTBitWidth = 512
///
/// The per-child math runs in float rather than double. This doubles the number of children
/// processed per SIMD instruction (8 vs 4 lanes at 256 bits) and avoids the substantially weaker
/// double throughput of ARM64 NEON; measured 1.25x (4 children) to 2.1x (64 children) faster on
/// x64. Float's ~7 significant digits leave the selected child unchanged: score differences
/// against the double implementation are ~1e-7, far below any margin that decides selection
/// (and exact ties, which become slightly more common, resolve to the lowest index exactly as
/// before - see ArrayUtils.IndexOfElementWithMaxValue). Scalar quantities that accumulate over
/// the whole node (parent N and in-flight counts, the CPUCT product) remain double and are
/// narrowed only when entering the vector kernel.
/// </summary>
public unsafe static partial class PUCTScoreCalcVector
{
  public const int MAX_CHILDREN = 64;


  /// <summary>
  /// Static variable available for debugging purposes to
  /// control of SIMD versions of PUCT logic are used
  /// instead of C# fallback.
  /// </summary>
  public static bool ENABLE_SIMD_CALCS = true;


  /// <summary>
  /// Entry point for the score calculation.
  /// 
  /// Given a set of information about the current node 
  /// the number of visits to be made to the subtree, returns:
  ///   - a Span of visit counts indicating the number of visits warranted for each child
  ///   - optionally a Span of the computed child PUCT scores
  /// </summary>
  /// <param name="paramsSelect"></param>
  /// <param name="parentIsRoot"></param>
  /// <param name="parentN"></param>
  /// <param name="parentNInFlight"></param>
  /// <param name="qParent"></param>
  /// <param name="parentSumPVisited"></param>
  /// <param name="childStats"></param>
  /// <param name="qWhenNoChildrenPerChild"></param>
  /// <param name="numChildren"></param>
  /// <param name="numVisitsToCompute"></param>
  /// <param name="outputScores"></param>
  /// <param name="outputChildVisitCounts"></param>
  /// <param name="cpuctMultiplier"></param>
  /// <param name="thresholdPUCTSuboptimalityReject"></param>
  /// <param name="parentNode"></param>
  /// <param name="quncScoreBonus">Optional per-child additive score adjustment (Q-uncertainty
  /// methods M1/M2/M3). Null = exact stock behavior. When non-null, must extend at least
  /// Vector&lt;float&gt;.Count entries past numChildren with zero fill (SIMD block loads).</param>
  /// <param name="quncUMultiplier">Optional per-child multiplier on the U (exploration) term
  /// (Q-uncertainty method M4). Null = exact stock behavior. Same padding contract, fill 1.</param>
  /// <returns></returns>
  internal static int ScoreCalcMulti(ParamsSelect paramsSelect,
                                     bool parentIsRoot, int parentN, double parentNInFlight,
                                     double qParent, double parentSumPVisited,
                                     GatheredChildStats childStats,
                                     float[] qWhenNoChildrenPerChild,
                                     int numChildren, int numVisitsToCompute,
                                     Span<double> outputScores, Span<short> outputChildVisitCounts,
                                     double cpuctMultiplier,
                                     float thresholdPUCTSuboptimalityReject,
                                     GNode parentNode = default,
                                     float[] quncScoreBonus = null,
                                     float[] quncUMultiplier = null)
  {
    Debug.Assert(!double.IsNaN(qParent));

    // Saving output scores only makes sense when a single visit being computed
    Debug.Assert(!(!outputScores.IsEmpty && numVisitsToCompute > 1));
    Debug.Assert(numChildren <= MAX_CHILDREN);

    Debug.Assert(outputScores.IsEmpty || outputScores.Length >= numChildren);
    Debug.Assert(numVisitsToCompute == 0 || outputChildVisitCounts.Length >= numChildren);

    float virtualLossMultiplier;
    if (ParamsSelect.VLossRelative)
    {
      virtualLossMultiplier = (float)qParent + paramsSelect.VirtualLossDefaultRelative;
    }
    else
    {
      virtualLossMultiplier = paramsSelect.VirtualLossDefaultAbsolute;
    }

    double cpuctValue = cpuctMultiplier * paramsSelect.CalcCPUCT(parentIsRoot, parentN);

    // Compute qWhenNoChildren based on FPU mode
    // TODO: to be more precise, parentSumPVisited should possibly be updated as we visit children
    double qWhenNoChildren = paramsSelect.CalcQWhenNoChildren(parentIsRoot, qParent, parentSumPVisited);

    const bool DUMP_Q_WHEN_NO_CHILDREN = false;
    if (DUMP_Q_WHEN_NO_CHILDREN && qWhenNoChildrenPerChild != null)
    {
      Console.WriteLine($"\r\nN= {parentN} Q={qParent}");
      for (int i = 0; i < numChildren; i++)
      {
        double delta = qWhenNoChildrenPerChild[i] - qWhenNoChildren;
        Console.WriteLine($"{100 * childStats.P.Span[i],6:F0}%  {(childStats.W.Span[i] / childStats.N.Span[i]),6:F2}  DELTA= {delta,6:F2}  {qWhenNoChildrenPerChild[i],6:F2}  was: {qWhenNoChildren,6:F2}");
      }
    }

    if (parentIsRoot
      && parentN > paramsSelect.RootCPUCTExtraMultiplierDivisor
      && paramsSelect.RootCPUCTExtraMultiplierExponent != 0)
    {
      cpuctValue *= Math.Pow(parentN / paramsSelect.RootCPUCTExtraMultiplierDivisor,
                              paramsSelect.RootCPUCTExtraMultiplierExponent);
    }

    int numVisitsAccepted = Compute(parentN, qParent, parentNInFlight, childStats, numChildren, numVisitsToCompute, outputScores,
                                    outputChildVisitCounts, virtualLossMultiplier,
                                    parentIsRoot ? paramsSelect.UCTRootNumeratorExponent : paramsSelect.UCTNonRootNumeratorExponent,
                                    cpuctValue, qWhenNoChildren, qWhenNoChildrenPerChild,
                                    parentIsRoot ? paramsSelect.UCTRootDenominatorExponent : paramsSelect.UCTNonRootDenominatorExponent,
                                    thresholdPUCTSuboptimalityReject,
                                    quncScoreBonus, quncUMultiplier);
    return numVisitsAccepted;
  }



  /// <summary>
  /// Worker method that computes the scores, or the number of visits for each child.
  /// </summary>
  private static int Compute(int parentN, double qParent, double parentNInFlight,
                             GatheredChildStats childStats,
                             int numChildren, int numVisitsToCompute,
                             Span<double> outputScores, Span<short> outputChildVisitCounts,
                             float virtualLossMultiplier, float uctParentPower,
                             double cpuctValue,
                             double qWhenNoChildren, float[] qWhenNoChildrenPerChild,
                             double uctDenominatorPower,
                             float thresholdPUCTSuboptimalityReject,
                             float[] quncScoreBonus = null, float[] quncUMultiplier = null)
  {
    double numVisitsByParentToChildren = parentNInFlight + (parentN < 2 ? 1 : parentN - 1);
    ScoreFormula formula = new(cpuctValue, numVisitsByParentToChildren, uctParentPower, (float)uctDenominatorPower,
                               virtualLossMultiplier, (float)qWhenNoChildren);
    ScoredChildren children = new(childStats, numChildren, qWhenNoChildrenPerChild, quncScoreBonus, quncUMultiplier);

    if (numVisitsToCompute > 1)
    {
      // Allow at least 1 and up to 20% of requested visits to exceed the limit (or up to 5% of parent N).
      int maxVisitsAllowedOverSuboptimalityLimit = 1 + Math.Max(numVisitsToCompute / 5, parentN / 20);
      return AllocateVisits(in children, numVisitsToCompute, in formula, outputChildVisitCounts,
                            new SuboptimalityLimit(thresholdPUCTSuboptimalityReject, qParent, maxVisitsAllowedOverSuboptimalityLimit, numVisitsToCompute));
    }

    Span<float> childScores = stackalloc float[MAX_CHILDREN];
    ComputeChildScores(in children, in formula, formula.Exploration(0), childScores);

    // Scores are exposed to callers (diagnostics / root move statistics) as double;
    // widen on the way out rather than holding the whole kernel at double precision.
    if (!outputScores.IsEmpty)
    {
      for (int i = 0; i < numChildren; i++)
      {
        outputScores[i] = childScores[i];
      }
    }

    if (numVisitsToCompute == 1)
    {
      outputChildVisitCounts[ArrayUtils.IndexOfElementWithMaxValue(childScores, numChildren)] += 1;
    }
    return numVisitsToCompute;
  }


  #region Inputs of the score formula

  /// <summary>
  /// The quantities in the score formula which are common to all children of a node.
  /// </summary>
  private readonly struct ScoreFormula
  {
    readonly double cpuct;
    readonly double numVisitsToChildren;
    readonly float numeratorPower;

    /// <summary>Exponent of the number of visits in the denominator of the exploration term.</summary>
    internal readonly float DenominatorPower;

    /// <summary>Q with which each visit in flight is counted.</summary>
    internal readonly float VirtualLoss;

    /// <summary>Q of children without visits (if there is no value for each child).</summary>
    internal readonly float QWhenNoChildren;

    internal ScoreFormula(double cpuct, double numVisitsToChildren, float numeratorPower, float denominatorPower, float virtualLoss, float qWhenNoChildren)
    {
      this.cpuct = cpuct;
      this.numVisitsToChildren = numVisitsToChildren;
      this.numeratorPower = numeratorPower;
      DenominatorPower = denominatorPower;
      VirtualLoss = virtualLoss;
      QWhenNoChildren = qWhenNoChildren;
    }

    /// <summary>
    /// The factor of the exploration term which depends on the parent, after a number of additional visits.
    /// </summary>
    internal float Exploration(int numAdditionalVisits)
      => (float)(cpuct * ParamsSelect.UCTParentMultiplier(numVisitsToChildren + numAdditionalVisits, numeratorPower));
  }


  /// <summary>
  /// The quantities in the score formula which differ between children, for all children of a node or a selection of them.
  /// All arrays extend to a multiple of the vector length (the values beyond Count do not matter).
  /// </summary>
  private ref struct ScoredChildren
  {
    internal const int NUM_FIELDS = 7;

    internal int Count;

    internal readonly Span<float> P;
    internal readonly Span<float> W;
    internal readonly Span<float> N;
    internal readonly Span<float> NInFlight;

    // Optional (empty if not used)
    internal readonly Span<float> QUnvisitedPerChild;
    internal readonly Span<float> ScoreBonuses;  // Q-uncertainty methods M1/M2/M3, attention: added to the score
    internal readonly Span<float> UMultipliers;  // Q-uncertainty method M4: multiplies the exploration term


    /// <summary>
    /// Constructor for all children of a node.
    /// </summary>
    internal ScoredChildren(GatheredChildStats stats, int count, float[] qUnvisitedPerChild, float[] scoreBonuses, float[] uMultipliers)
    {
      Count = count;
      P = stats.P.Span;
      W = stats.W.Span;
      N = stats.N.Span;
      NInFlight = stats.NInFlightAdjusted.Span;
      QUnvisitedPerChild = qUnvisitedPerChild;
      ScoreBonuses = scoreBonuses;
      UMultipliers = uMultipliers;
    }


    /// <summary>
    /// Constructor for an (initially empty) selection of children, using memory for NUM_FIELDS * MAX_CHILDREN values.
    /// </summary>
    internal ScoredChildren(in ScoredChildren source, float* storage)
    {
      Count = 0;
      P = new(storage, MAX_CHILDREN);
      W = new(storage + MAX_CHILDREN, MAX_CHILDREN);
      N = new(storage + 2 * MAX_CHILDREN, MAX_CHILDREN);
      NInFlight = new(storage + 3 * MAX_CHILDREN, MAX_CHILDREN);
      QUnvisitedPerChild = source.QUnvisitedPerChild.IsEmpty ? default : new(storage + 4 * MAX_CHILDREN, MAX_CHILDREN);
      ScoreBonuses = source.ScoreBonuses.IsEmpty ? default : new(storage + 5 * MAX_CHILDREN, MAX_CHILDREN);
      UMultipliers = source.UMultipliers.IsEmpty ? default : new(storage + 6 * MAX_CHILDREN, MAX_CHILDREN);
    }


    /// <summary>
    /// Adds a copy of a child to a selection.
    /// </summary>
    internal void Add(in ScoredChildren source, int index)
    {
      P[Count] = source.P[index];
      W[Count] = source.W[index];
      N[Count] = source.N[index];
      NInFlight[Count] = source.NInFlight[index];
      if (!QUnvisitedPerChild.IsEmpty)
      {
        QUnvisitedPerChild[Count] = source.QUnvisitedPerChild[index];
      }
      if (!ScoreBonuses.IsEmpty)
      {
        ScoreBonuses[Count] = source.ScoreBonuses[index];
      }
      if (!UMultipliers.IsEmpty)
      {
        UMultipliers[Count] = source.UMultipliers[index];
      }
      Count++;
    }

    internal readonly float QUnvisited(int index, in ScoreFormula formula) => QUnvisitedPerChild.IsEmpty ? formula.QWhenNoChildren : QUnvisitedPerChild[index];
    internal readonly float ScoreBonus(int index) => ScoreBonuses.IsEmpty ? 0 : ScoreBonuses[index];
    internal readonly float UMultiplier(int index) => UMultipliers.IsEmpty ? 1 : UMultipliers[index];
  }

  #endregion


  /// <summary>
  /// Computes the PUCT scores of children.
  /// </summary>
  /// <param name="children"></param>
  /// <param name="formula"></param>
  /// <param name="exploration">see ScoreFormula.Exploration</param>
  /// <param name="scores"></param>
  private static void ComputeChildScores(in ScoredChildren children, in ScoreFormula formula, float exploration, Span<float> scores)
  {
    if (ENABLE_SIMD_CALCS && Vector.IsHardwareAccelerated)
    {
      ComputeChildScoresSIMD(in children, in formula, exploration, scores);
    }
    else
    {
      for (int i = 0; i < children.Count; i++)
      {
        scores[i] = ChildScore(in children, i, 0, in formula, exploration);
      }
    }
  }


  private static void ComputeChildScoresSIMD(in ScoredChildren children, in ScoreFormula formula, float exploration, Span<float> scores)
  {
    bool hasAdjustments = !children.ScoreBonuses.IsEmpty || !children.UMultipliers.IsEmpty;
    Vector<float> vQUnvisited = new(formula.QWhenNoChildren);

    // (All arrays are long enough for whole vectors, no tail handling required.)
    for (int i = 0; i < children.Count; i += Vector<float>.Count)
    {
      Vector<float> vW = new(children.W[i..]);
      Vector<float> vN = new(children.N[i..]);
      Vector<float> vP = new(children.P[i..]);
      Vector<float> vNInFlight = new(children.NInFlight[i..]);
      if (!children.QUnvisitedPerChild.IsEmpty)
      {
        vQUnvisited = new(children.QUnvisitedPerChild[i..]);
      }

      Vector<float> vScore;
      if (!hasAdjustments)
      {
        vScore = ComputeScoresSIMD(vW, vN, vP, formula.VirtualLoss, exploration, formula.DenominatorPower, vQUnvisited, vNInFlight);
      }
      else
      {
        Vector<float> vBonus = children.ScoreBonuses.IsEmpty ? Vector<float>.Zero : new Vector<float>(children.ScoreBonuses[i..]);
        Vector<float> vUMultiplier = children.UMultipliers.IsEmpty ? Vector<float>.One : new Vector<float>(children.UMultipliers[i..]);
        vScore = ComputeScoresSIMDQUnc(vW, vN, vP, formula.VirtualLoss, exploration, formula.DenominatorPower,
                                       vQUnvisited, vNInFlight, vUMultiplier, vBonus);
      }

      vScore.CopyTo(scores[i..]);
    }
  }


  /// <summary>
  /// Computes the score of a single child, optionally as if it had additional visits in flight.
  /// This is the definition of the score, the SIMD version calculates the same.
  /// </summary>
  private static float ChildScore(in ScoredChildren children, int index, int numAdditionalVisits, in ScoreFormula formula, float exploration)
  {
    float n = children.N[index];
    float nInFlight = children.NInFlight[index] + numAdditionalVisits;
    float nPlusNInFlight = n + nInFlight;
    float denominator = 1 + formula.DenominatorPower switch
    {
      1.0f => nPlusNInFlight,
      0.5f => MathF.Sqrt(nPlusNInFlight),
      _ => MathF.Pow(nPlusNInFlight, formula.DenominatorPower)
    };

    float q;
    if (n > 0)
    {
      // Each in-flight visit counts as having returned the virtual loss value.
      q = (nInFlight * formula.VirtualLoss - children.W[index]) / nPlusNInFlight;
    }
    else
    {
      // Unvisited: in-flight visits may lower Q below the FPU but never raise it (see ComputeScoresSIMD).
      q = children.QUnvisited(index, in formula);
      q = nInFlight > 0 ? MathF.Min(q, formula.VirtualLoss) : q;
    }

    float u = children.P[index] * exploration / denominator;
    return u * children.UMultiplier(index) + q + children.ScoreBonus(index);
  }



#if FEATURE_UNCERTAINTY_SCALING
      const double AVG_UV = 10;
      const double POW = 0.5; // if not 0.5, need to use ToPowerAVX below
      const double MULTIPLIER = 0.15;

      // Take sqrt(uv) and approximately center in a range approximately [-3, +3]
      Vector256<double> vUAdj = Avx.Sqrt(vUV); // ** NOTE: Must use POW=0.5 above!
      //Vector256<double> vUAdj = ToPowerAVX(vUV,POW);
      vUAdj = Avx.Subtract(vUAdj, Vector256.Create(MathF.Pow(AVG_UV, POW)));

      // Replace elements in vuADJ with 0 if the corresponding element in nPlusNInFlightPlus1 is identically zero
      Vector256<double> mask = Avx.Compare(vNPlusNInFlight, Vector256.Create(0f), FloatComparisonMode.OrderedEqualNonSignaling);
      vUAdj = Avx.AndNot(mask, vUAdj);

      if (false) 
      {
        // Replace uncertainty adjustment with 0 for nodes which are better than parent
        Vector256<double> v = Avx.Divide(vW, vN);
        Vector256<double> mask1 = Avx.Compare(v, Vector256.Create(-qParent), FloatComparisonMode.OrderedLessThanNonSignaling);
        vUAdj = Avx.AndNot(mask1, vUAdj);
      }

      // Scale down adjustment by some factor
      vUAdj = Avx.Multiply(vUAdj, Vector256.Create(MULTIPLIER));

      // Divide adjustment by sqrt(N+NInFlight+1) to reduce influence as more visits are made
      Vector256<double> nPlusNInFlightPlus1 = Avx.Add(vNPlusNInFlight, Vector256.Create(1f));

      // Reduce magnitude of adjustment as more visits are made
      vUAdj = Avx.Divide(vUAdj, nPlusNInFlightPlus1); // divide by number of visits already made

      // Finally, center around 1 instead of 0
      vUAdj = Avx.Add(vUAdj, Vector256.Create(1f));
      denominator = Avx.Divide(denominator, vUAdj);
    }
#endif

  #region Platform-agnostic

  /// <summary>
  /// Platform-agnostic vectorized worker that implements the CPUCT math using System.Numerics.Vector.
  /// The JIT maps this to AVX/AVX2 on x86 and AdvSimd on ARM64. It does not currently auto-use AVX-512 for Vector<T>.
  /// </summary>
  /// <remarks>
  /// Caller guarantees input spans are sized in multiples of Vector<float>.Count, so no tail handling here.
  /// </remarks>
  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  private static Vector<float> ComputeScoresSIMD(Vector<float> vW, Vector<float> vN, Vector<float> vP,
                                                 float virtualLossMultiplier,
                                                 float cpuctSqrtParentN, double uctDenominatorPower,
                                                 Vector<float> vQWhenNoChildren, Vector<float> vNInFlight)
  {
    Vector<float> vNPlusNInFlight = vN + vNInFlight;
    Vector<float> vVirtualLossMultiplier = new Vector<float>(virtualLossMultiplier);

    Vector<float> denominator;
    if (uctDenominatorPower == 1.0)
    {
      denominator = vNPlusNInFlight;
    }
    else if (uctDenominatorPower == 0.5)
    {
      denominator = Vector.SquareRoot(vNPlusNInFlight);
    }
    else
    {
      denominator = ToPowerVector(vNPlusNInFlight, uctDenominatorPower);
    }

    Vector<float> vLossContrib = vNInFlight * vVirtualLossMultiplier;

    Vector<float> vCPUCTSqrtParentN = new(cpuctSqrtParentN);
    Vector<float> vUNumerator = vP * vCPUCTSqrtParentN;
    Vector<float> vDenominator = Vector<float>.One + denominator;
    Vector<float> vU = vUNumerator / vDenominator;

    // Visited children (N > 0): each in-flight visit counts as having returned the virtual loss value.
    Vector<float> vQVisited = (vLossContrib - vW) / vNPlusNInFlight;

    // Unvisited children (N == 0): Q is the FPU, which in-flight visits may lower to the virtual
    // loss value but never raise. Relative virtual loss (parent Q plus a small negative offset)
    // often lies above the FPU of a low-policy child, so substituting it outright would raise the
    // score of a leaf already awaiting evaluation and attract further (purely wasted) visits to it.
    Vector<float> vQUnvisitedInFlight = Vector.Min(vQWhenNoChildren, vVirtualLossMultiplier);
    Vector<int> maskInFlight = Vector.GreaterThan(vNInFlight, Vector<float>.Zero);
    Vector<float> vQUnvisited = Vector.ConditionalSelect(maskInFlight, vQUnvisitedInFlight, vQWhenNoChildren);

    Vector<int> maskVisited = Vector.GreaterThan(vN, Vector<float>.Zero);
    Vector<float> vQ = Vector.ConditionalSelect(maskVisited, vQVisited, vQUnvisited);

    Vector<float> vScore = vU + vQ;
    return vScore;
  }


  /// <summary>
  /// Variant of ComputeScoresSIMD applying the optional Q-uncertainty adjustments
  /// (final score = U * uMultiplier + Q + scoreBonus). Kept as a DUPLICATE of the
  /// stock kernel (rather than folding neutral adjustments into it) so the inactive
  /// path stays byte-identical - the Phase 2 invariance gate is structural.
  /// </summary>
  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  private static Vector<float> ComputeScoresSIMDQUnc(Vector<float> vW, Vector<float> vN, Vector<float> vP,
                                                      float virtualLossMultiplier,
                                                      float cpuctSqrtParentN, double uctDenominatorPower,
                                                      Vector<float> vQWhenNoChildren, Vector<float> vNInFlight,
                                                      Vector<float> vUMultiplier, Vector<float> vScoreBonus)
  {
    Vector<float> vNPlusNInFlight = vN + vNInFlight;
    Vector<float> vVirtualLossMultiplier = new Vector<float>(virtualLossMultiplier);

    Vector<float> denominator;
    if (uctDenominatorPower == 1.0)
    {
      denominator = vNPlusNInFlight;
    }
    else if (uctDenominatorPower == 0.5)
    {
      denominator = Vector.SquareRoot(vNPlusNInFlight);
    }
    else
    {
      denominator = ToPowerVector(vNPlusNInFlight, uctDenominatorPower);
    }

    Vector<float> vLossContrib = vNInFlight * vVirtualLossMultiplier;

    Vector<float> vCPUCTSqrtParentN = new(cpuctSqrtParentN);
    Vector<float> vUNumerator = vP * vCPUCTSqrtParentN;
    Vector<float> vDenominator = Vector<float>.One + denominator;
    Vector<float> vU = vUNumerator / vDenominator;

    // Q for visited and unvisited children: see ComputeScoresSIMD (in-flight visits never
    // raise an unvisited child above its FPU).
    Vector<float> vQVisited = (vLossContrib - vW) / vNPlusNInFlight;

    Vector<float> vQUnvisitedInFlight = Vector.Min(vQWhenNoChildren, vVirtualLossMultiplier);
    Vector<int> maskInFlight = Vector.GreaterThan(vNInFlight, Vector<float>.Zero);
    Vector<float> vQUnvisited = Vector.ConditionalSelect(maskInFlight, vQUnvisitedInFlight, vQWhenNoChildren);

    Vector<int> maskVisited = Vector.GreaterThan(vN, Vector<float>.Zero);
    Vector<float> vQ = Vector.ConditionalSelect(maskVisited, vQVisited, vQUnvisited);

    Vector<float> vScore = vU * vUMultiplier + vQ + vScoreBonus;
    return vScore;
  }


  // Platform-agnostic power for System.Numerics.Vector<float>
  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  static Vector<float> ToPowerVector(Vector<float> values, double power)
  {
    Span<float> buf = stackalloc float[Vector<float>.Count];
    values.CopyTo(buf);
    float powerF = (float)power;
    for (int i = 0; i < buf.Length; i++)
    {
      buf[i] = MathF.Pow(buf[i], powerF);
    }
    return new Vector<float>(buf);
  }

  #endregion

}
