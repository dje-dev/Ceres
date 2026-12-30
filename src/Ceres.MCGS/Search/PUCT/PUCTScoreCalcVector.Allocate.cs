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
using System.Runtime.CompilerServices;

using Ceres.Base.DataType;

#endregion

namespace Ceres.MCGS.Search.PUCT;

/// <summary>
/// Distribution of several visits over the children of a node.
///
/// The visits are distributed as if they were made one after the other, each to the child with the best score at that
/// moment. A visit in flight lowers the score of its child, and slightly raises the exploration term of all children.
///
/// Doing literally this takes one evaluation of all scores per visit. In a large search several hundred visits
/// arrive at every node of the principal variation, one node after the other, which made it
/// the largest part of the serial work of the select phase. Two properties of the scores avoid nearly all of it:
///
///   - Most children cannot receive any of the visits. The best score never falls below the one which the child now best
///     would have after receiving all of the visits, whereas a child without new visits
///     never has more than its present score (with the exploration term of the last visit).
///     Only children for which the latter is not less than the former are candidates. This is exact.
///
///   - Visits made one after the other keep the scores of the children which receive them level. Therefore the result of many visits
///     is described by this common score, and follows from it directly: each candidate receives the number of
///     visits which lowers its score to the common one. The common score is found with a few Newton steps, the visits are
///     placed together (rounded down), and only the remaining few one after the other.
/// </summary>
public unsafe static partial class PUCTScoreCalcVector
{
  /// <summary>
  /// With fewer visits it is not worthwhile to select the candidates first.
  /// </summary>
  const int MIN_VISITS_SELECT_CANDIDATES = 5;

  /// <summary>
  /// Fewer visits than this are placed one after the other (among the candidates, thus fast).
  /// </summary>
  const int MIN_VISITS_PLACE_TOGETHER = 32;

  /// <summary>
  /// How many visits, in addition to those lost by rounding, are left to be placed one after the other.
  /// With this number the result was exactly the same as with all visits placed one after the other at 99.0 to 99.9% of
  /// nodes recorded in searches with small and large graphs (with 4 visits at 83 to 90%).
  /// </summary>
  const int NUM_VISITS_PLACED_LAST = 16;


  /// <summary>
  /// Distributes visits over the children (see above).
  /// </summary>
  /// <param name="children">(visits in flight are updated)</param>
  /// <param name="numVisits">number of visits to be distributed (at least 2)</param>
  /// <param name="formula"></param>
  /// <param name="visitCounts">incremented for each child by the number of visits it receives</param>
  /// <param name="limit">limit for the visits to children which are much worse than the parent</param>
  /// <returns>number of visits distributed (less than numVisits if some were rejected)</returns>
  [SkipLocalsInit]
  private static int AllocateVisits(in ScoredChildren children, int numVisits, in ScoreFormula formula, Span<short> visitCounts,
                                    SuboptimalityLimit limit)
  {
    if (numVisits < MIN_VISITS_SELECT_CANDIDATES)
    {
      return PlaceOneByOne(in children, null, 0, numVisits, in formula, visitCounts, limit);
    }

    // Upper bounds for the scores of children which receive no visits, and a lower bound for the best score.
    Span<float> scores = stackalloc float[MAX_CHILDREN];
    float explorationFirst = formula.Exploration(0);
    float explorationLast = formula.Exploration(numVisits - 1);
    ComputeChildScores(in children, in formula, explorationLast, scores);
    int best = ArrayUtils.IndexOfElementWithMaxValue(scores, children.Count);

    // (With visits in flight the score moves from the present one toward the virtual loss value. In
    //  between it may be higher, but never lower than at both ends.)
    const float ROUNDING_TOLERANCE = 1E-5f;
    float lowerBound = MathF.Min(ChildScore(in children, best, 0, in formula, explorationFirst),
                                 ChildScore(in children, best, numVisits - 1, in formula, explorationFirst)) - ROUNDING_TOLERANCE;

    // Copy the candidates, so that they are contiguous.
    float* storage = stackalloc float[ScoredChildren.NUM_FIELDS * MAX_CHILDREN];
    byte* childIndices = stackalloc byte[MAX_CHILDREN];
    ScoredChildren candidates = new(in children, storage);
    for (int i = 0; i < children.Count; i++)
    {
      if (scores[i] >= lowerBound || i == best)
      {
        childIndices[candidates.Count] = (byte)i;
        candidates.Add(in children, i);
      }
    }

    int numPlaced = 0;
    if (numVisits >= MIN_VISITS_PLACE_TOGETHER && formula.DenominatorPower == 1)
    {
      int* numTogether = stackalloc int[MAX_CHILDREN];
      PlaceTogether(in candidates, numVisits - NUM_VISITS_PLACED_LAST, in formula, numTogether);

      ComputeChildScores(in candidates, in formula, explorationFirst, scores);
      int first = ArrayUtils.IndexOfElementWithMaxValue(scores, candidates.Count);
      if (limit.TryAdd(in candidates, numTogether, numVisits, first))
      {
        for (int i = 0; i < candidates.Count; i++)
        {
          candidates.NInFlight[i] += numTogether[i];
          visitCounts[childIndices[i]] += (short)numTogether[i];
          numPlaced += numTogether[i];
        }
      }
    }

    return PlaceOneByOne(in candidates, childIndices, numPlaced, numVisits, in formula, visitCounts, limit);
  }


  /// <summary>
  /// Places visits one after the other, each at the child with the best score at that moment.
  /// </summary>
  /// <param name="children">(visits in flight are updated)</param>
  /// <param name="childIndices">indices of the children in visitCounts (null if the same)</param>
  /// <param name="numPlaced">number of visits already placed</param>
  /// <param name="numVisits">number of visits to be placed in total</param>
  /// <param name="formula"></param>
  /// <param name="visitCounts"></param>
  /// <param name="limit"></param>
  /// <returns>number of visits placed in total</returns>
  [SkipLocalsInit]
  private static int PlaceOneByOne(in ScoredChildren children, byte* childIndices, int numPlaced, int numVisits,
                                   in ScoreFormula formula, Span<short> visitCounts, SuboptimalityLimit limit)
  {
    Span<float> scores = stackalloc float[MAX_CHILDREN];
    for (; numPlaced < numVisits; numPlaced++)
    {
      ComputeChildScores(in children, in formula, formula.Exploration(numPlaced), scores);
      int chosen = ArrayUtils.IndexOfElementWithMaxValue(scores, children.Count);
      if (!limit.TryAdd(in children, chosen))
      {
        break;
      }

      children.NInFlight[chosen] += 1;
      visitCounts[childIndices == null ? chosen : childIndices[chosen]] += 1;
    }
    return numPlaced;
  }


  /// <summary>
  /// Limits how many of the visits may go to children with a Q much worse than that
  /// of the parent (see ParamsSearch.VisitSuboptimalityRejectThreshold). When it is exceeded all further visits are rejected.
  ///
  /// The child which is best at the beginning may receive visits without limit until another child becomes the best
  /// (unless there are only few visits).
  /// </summary>
  private struct SuboptimalityLimit
  {
    const int MIN_VISITS_FIRST_CHILD_EXEMPT = 17;

    readonly float maxSuboptimality;
    readonly double qParent;
    int numVisitsRemaining;
    int exemptChild; // -1 if not yet known, -2 if none

    /// <param name="maxSuboptimality">by how much Q may be worse (float.MaxValue if there is no limit)</param>
    /// <param name="qParent"></param>
    /// <param name="maxVisits">allowed number of visits to children which are worse</param>
    /// <param name="numVisits">number of visits to be distributed</param>
    internal SuboptimalityLimit(float maxSuboptimality, double qParent, int maxVisits, int numVisits)
    {
      this.maxSuboptimality = maxSuboptimality;
      this.qParent = qParent;
      numVisitsRemaining = maxVisits;
      exemptChild = numVisits >= MIN_VISITS_FIRST_CHILD_EXEMPT ? -1 : -2;
    }

    readonly bool Applies(in ScoredChildren children, int index)
      => children.N[index] > 0 && (double)children.W[index] / children.N[index] + qParent > maxSuboptimality;

    /// <summary>
    /// Counts a visit to a child. Returns false if the visit must be rejected.
    /// </summary>
    internal bool TryAdd(in ScoredChildren children, int index)
    {
      if (maxSuboptimality == float.MaxValue)
      {
        return true;
      }

      if (exemptChild == -1)
      {
        exemptChild = index;
      }
      else if (exemptChild != index)
      {
        exemptChild = -2;
      }
      return exemptChild == index || !Applies(in children, index) || --numVisitsRemaining >= 0;
    }

    /// <summary>
    /// Counts the first of the visits to be distributed, all at once. Returns false (without counting them)
    /// if it depends on their order whether some must be rejected.
    /// </summary>
    /// <param name="children"></param>
    /// <param name="numVisits">number of visits to each child</param>
    /// <param name="numVisitsTotal">number of visits to be distributed, including those which follow</param>
    /// <param name="first">the child which is best at the beginning</param>
    internal bool TryAdd(in ScoredChildren children, int* numVisits, int numVisitsTotal, int first)
    {
      if (maxSuboptimality == float.MaxValue)
      {
        return true;
      }

      int numAdded = 0;
      int numCounted = 0;
      for (int i = 0; i < children.Count; i++)
      {
        numAdded += numVisits[i];
        numCounted += numVisits[i] > 0 && Applies(in children, i) ? numVisits[i] : 0;
      }

      if (numAdded == numVisits[first])
      {
        // No other child has received any visits, therefore the first one remains exempt.
        exemptChild = numAdded > 0 ? first : exemptChild;
        return true;
      }

      // Those visits to the first child would be exempt which were made before another child became the best. It is not known how many,
      // but this makes no difference if the limit cannot be reached even with all of them counted.
      bool isFirstCounted = numVisits[first] > 0 && Applies(in children, first);
      if (numCounted + (isFirstCounted ? numVisitsTotal - numAdded : 0) > numVisitsRemaining)
      {
        return false;
      }
      numVisitsRemaining -= numCounted;
      exemptChild = -2;
      return true;
    }
  }


  /// <summary>
  /// Determines how many of numVisits visits each child receives if their scores are to be level afterwards.
  /// The numbers are rounded down, their sum is therefore somewhat less than numVisits.
  ///
  /// With n visits (including those in flight) the score of a child is A / (1 + n) + L + B / n, where
  ///   A = P * exploration, L = the value of a visit in flight, B = -(W + N * L).
  /// The number of visits at which it has a certain value is the solution of a quadratic equation.
  /// </summary>
  [SkipLocalsInit]
  private static void PlaceTogether(in ScoredChildren children, int numVisits, in ScoreFormula formula, int* numPlaced)
  {
    int count = children.Count;
    double* a = stackalloc double[MAX_CHILDREN];
    double* b = stackalloc double[MAX_CHILDREN];
    double* limit = stackalloc double[MAX_CHILDREN];
    double* visits = stackalloc double[MAX_CHILDREN];
    double* score = stackalloc double[MAX_CHILDREN];
    double* extra = stackalloc double[MAX_CHILDREN];

    // The common score lies between the highest present score, and
    // the highest of the scores which children would have after receiving all visits alone.
    double exploration = formula.Exploration(numVisits);
    double low = double.MinValue;
    double high = double.MinValue;
    for (int i = 0; i < count; i++)
    {
      double n = (double)children.N[i] + children.NInFlight[i];
      double qUnvisited = children.QUnvisited(i, in formula);
      bool isVisited = children.N[i] > 0;
      double bonus = children.ScoreBonus(i);

      visits[i] = n;
      a[i] = (double)children.P[i] * children.UMultiplier(i) * exploration;
      b[i] = isVisited ? -((double)children.W[i] + (double)children.N[i] * formula.VirtualLoss) : 0;
      limit[i] = bonus + (isVisited ? formula.VirtualLoss : Math.Min(qUnvisited, formula.VirtualLoss));
      score[i] = isVisited ? a[i] / (1 + n) + limit[i] + b[i] / n
                           : a[i] / (1 + n) + (n > 0 ? limit[i] : bonus + qUnvisited);

      double nAll = n + numVisits;
      double scoreAll = a[i] / (1 + nAll) + limit[i] + b[i] / nAll;
      low = Math.Max(low, Math.Min(score[i], scoreAll));
      high = Math.Max(high, score[i]);
    }

    const int MAX_STEPS = 12;
    const double TOLERANCE_VISITS = 0.5;
    double level = low;
    for (int step = 0; step < MAX_STEPS; step++)
    {
      double sum = 0;
      double slope = 0;
      for (int i = 0; i < count; i++)
      {
        extra[i] = 0;
        double d = level - limit[i];
        if (score[i] <= level)
        {
          continue;
        }

        if (d <= 0)
        {
          extra[i] = numVisits; // no number of visits would lower the score that far
          sum += numVisits;
          continue;
        }

        double p = a[i] + b[i] - d;
        double discriminant = p * p + 4 * d * b[i];
        double n = discriminant > 0 ? (p + Math.Sqrt(discriminant)) / (2 * d) : 0;
        if (n > visits[i])
        {
          extra[i] = n - visits[i];
          sum += extra[i];
          slope += 1 / (a[i] / ((1 + n) * (1 + n)) + b[i] / (n * n));
        }
      }

      double excess = sum - numVisits;
      if (Math.Abs(excess) <= TOLERANCE_VISITS)
      {
        break;
      }

      (low, high) = excess > 0 ? (level, high) : (low, level);
      double next = level + excess / slope;
      level = next > low && next < high ? next : 0.5 * (low + high);
    }

    double total = 0;
    for (int i = 0; i < count; i++)
    {
      total += extra[i];
    }

    // (If the iteration did not converge, all visits are placed one after the other.)
    bool isValid = total <= numVisits + TOLERANCE_VISITS;
    for (int i = 0; i < count; i++)
    {
      numPlaced[i] = isValid ? (int)extra[i] : 0;
    }
  }
}
