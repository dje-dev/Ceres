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

using Ceres.Base.Math;
using Ceres.Base.Misc;
using Ceres.Chess;
using Ceres.Chess.MoveGen;
using Ceres.MCGS.Graphs.GEdges;
using Ceres.MCGS.Graphs.GNodes;

#endregion

namespace Ceres.MCGS.Search.Coordination;

/// <summary>
/// Partial class containing methods and properties 
/// related to search limits and stopping criteria.
/// </summary>
public partial class MCGSManager : IDisposable
{
  /// <summary>
  /// Returns the maximum batch size allowed when the 
  /// search may be nearing its time limit exhaustion.
  /// </summary>
  public int MaxBatchSizeDueToPossibleNearTimeExhaustion
  {
    get
    {
      if (SearchLimit.Type != SearchLimitType.SecondsPerMove)
      {
        return int.MaxValue;
      }

      float elapsedTime = (float)ElapsedSecondsThisSearch;
      float remainingTime = SearchLimit.Value - elapsedTime;

      // The batches in flight must be finished when time is over, therefore the last ones are smaller.
      // How long before the end depends on the time a batch takes; these values are for large nets.
      float secondsSmall = 0.10f;
      float secondsVerySmall = 0.05f;

      // A fast evaluator finishes full batches in a few milliseconds: use the measured speed (two batches
      // may be in flight).
      const float MIN_SECONDS_FOR_ESTIMATE = 0.1f;
      if (ParamsSearch.Execution.NNBatchSizeFitToEvaluator && elapsedTime > MIN_SECONDS_FOR_ESTIMATE && NumEvalsThisSearch > 0)
      {
        const int NUM_POSITIONS_IN_FLIGHT = 2 * 512;
        float secondsInFlight = NUM_POSITIONS_IN_FLIGHT * elapsedTime / NumEvalsThisSearch;
        secondsSmall = MathF.Min(secondsSmall, secondsInFlight);
        secondsVerySmall = MathF.Min(secondsVerySmall, 0.5f * secondsInFlight);
      }

      return remainingTime < secondsVerySmall ? 96
           : remainingTime < secondsSmall ? 192
           : int.MaxValue;
    }
  }



  //  public float FractionSearchRemaining => 1.0f - (LastSearchLimit.Value / Engine.Graph.RootNode.N); // ** TEMPRARY

  public float FractionSearchCompleted => 1.0f - FractionSearchRemaining;

  public float FractionSearchRemaining
  {
    get
    {
      return SearchLimit.Type switch
      {
        SearchLimitType.SecondsPerMove => MathHelpers.Bounded(RemainingTime / SearchLimit.Value, 0, 1),
        SearchLimitType.NodesPerMove => MathHelpers.Bounded((SearchLimit.Value - NumNodesVisitedThisSearch) / SearchLimit.Value, 0, 1),
        SearchLimitType.NodesPerTree => MathHelpers.Bounded(1.0f - (NumNodesVisitedThisSearch / (SearchLimit.Value - RootNWhenSearchStarted)), 0, 1),
        SearchLimitType.BestValueMove => MathHelpers.Bounded(1.0f - (NumNodesVisitedThisSearch / (SearchLimit.Value - RootNWhenSearchStarted)), 0, 1),
        SearchLimitType.BestActionMove => MathHelpers.Bounded(1.0f - (NumNodesVisitedThisSearch / (SearchLimit.Value - RootNWhenSearchStarted)), 0, 1),
        _ => throw new NotImplementedException()
      };
    }
  }


  /// <summary>
  /// Returns remaining time in seconds if the search limit is time based.
  /// </summary>
  public float RemainingTime
  {
    get
    {
      if (SearchLimit.Type != SearchLimitType.SecondsPerMove)
      {
        return float.MaxValue;
      }

      float elapsedTime = (float)ElapsedSecondsThisSearch;
      float remainingTime = SearchLimit.Value - elapsedTime;
      return remainingTime;
    }
  }


  /// <summary>
  /// Set once the node-store-capacity stop has been logged for this search
  /// (the stop condition is re-evaluated every batch, but is worth only one line).
  /// </summary>
  private bool haveLoggedNodeCapStop;


  /// <summary>
  /// Sets the current search stop status by evaluating all stopping criteria.
  /// </summary>
  public void UpdateSearchStopStatus()
  {
    try
    {
      StopStatus = CalcSearchStopStatus();
    }
    catch (Exception exc)
    {
      Console.WriteLine(exc);
    }
  }


  /// <summary>
  /// The move associated with root edge currently having the largest N value.
  /// </summary>
  public MGMove? TopNMove;
  public int TopNChildN;

  /// <summary>
  /// The N value when the current best node came to be best.
  /// </summary>
  public int NumNodesWhenChoseTopNNode;

  public float FractionNumNodesWhenChoseTopNNode => (float)NumNodesWhenChoseTopNNode / Engine.SearchRootNode.N;


  /// <summary>
  /// Calculates the current search stop status by evaluating all stopping criteria.
  /// </summary>
  /// <returns></returns>
  SearchStopStatus CalcSearchStopStatus()
  {
    if (Engine.SearchRootNode.N < 2)
    {
      return SearchStopStatus.Continue; // Have to search at least two nodes to successfully get a move
    }

    UpdateTopNodeInfo();

    if (LastGameLimitInputs != null && LimitManager.CheckStopSearch(LastGameLimitInputs))
    {
      return SearchStopStatus.LimitsManagerRequestedStop;
    }

    if (ExternalStopRequested)
    {
      return SearchStopStatus.ExternalStopRequested;
    }

    if (RemainingTime <= 0.01)
    {
      return SearchStopStatus.TimeLimitReached;
    }

    if (SearchLimit.Type == SearchLimitType.NodesPerMove
    && (Engine.SearchRootNode.N - RootNWhenSearchStarted) >= SearchLimit.Value)
    {
      return SearchStopStatus.NodeLimitReached;
    }

    if (SearchLimit.MaxTreeVisits != null
     && Engine.SearchRootNode.N >= SearchLimit.MaxTreeVisits
     && NumNodesVisitedThisSearch > 0) // always allow a little search to insure state fully initialized
    {
      return SearchStopStatus.MaxGraphVisitsExceeded;
    }

    // Stop before the node store fills. The ceiling is the smaller of any explicitly requested
    // MaxTreeNodes and the store's own hard reservation: allocating past the latter throws from the
    // incremental memory manager ("Allocation overflow"), so without this clamp a search which is
    // never given a MaxTreeNodes (the usual case - it defaults to null) has no graceful stop at all.
    GNodeStore nodesStore = Engine.SearchRootNode.Graph.Store.NodesStore;
    long maxNodesAllowed = Math.Min(SearchLimit.MaxTreeNodes ?? int.MaxValue, nodesStore.MaxNodes);

    // Leave room for the batches already in flight, and never let the margin swallow a store
    // so small that the search could not proceed at all.
    long stopMargin = Math.Min(Math.Max(2048, 2 * ParamsSearch.Execution.MaxBatchSize), maxNodesAllowed / 8);

    if (nodesStore.NumTotalNodes >= maxNodesAllowed - stopMargin
     && NumNodesVisitedThisSearch > 0) // always allow a little search to insure state fully initialized
    {
      if (!haveLoggedNodeCapStop)
      {
        // Reaching here means the search is being cut short by store capacity rather than by its
        // own limit, which would otherwise be silent (StopStatus is only surfaced in dump-info).
        // Logged once per search so a run can be scanned for how often this backstop engages.
        haveLoggedNodeCapStop = true;
        ConsoleUtils.WriteLineColored(ConsoleColor.Yellow,
          $"Search STOP on node store capacity: {nodesStore.NumTotalNodes:N0} of {nodesStore.MaxNodes:N0} nodes used "
        + $"(ceiling {maxNodesAllowed:N0}, margin {stopMargin:N0}), searchRootN={Engine.SearchRootNode.N:N0}, "
        + $"limit {SearchLimit}");
      }

      return SearchStopStatus.MaxGraphAllocatedNodesExceeded;
    }

    int numNotShutdowChildren = TerminationManager.NumberOfNotShutdownChildren();

    // Exit if only one possible move, and smart pruning is turned on
    if (ParamsSearch.FutilityPruningStopSearchEnabled)
    {
      if (Engine.SearchRootNode.N > 0 && Engine.SearchRootNode.NumPolicyMoves == 1)
      {
        return SearchStopStatus.FutilityPrunedAllMoves;
      }
      else if (numNotShutdowChildren == 1)
      {
        return SearchStopStatus.FutilityPrunedAllMoves;
      }
    }

    return SearchStopStatus.Continue;
  }



  float estimatedNPS;
  internal float EstimatedNPS => estimatedNPS;

  /// <summary>
  /// Updates the estimated nodes per second rate for the current search.
  /// </summary>
  internal void UpdateEstimatedNPS()
  {
    const float MIN_TIME = 0.02f;
    const float MIN_VISITS = 10;

    float elapsedSecs = (float)ElapsedSecondsSinceFirstVisit;
    bool insufficientData = elapsedSecs < MIN_TIME || NumNodesVisitedThisSearch < MIN_VISITS;
    estimatedNPS = insufficientData ? float.NaN : NumNodesVisitedThisSearch / elapsedSecs;
  }



  /// <summary>
  /// Returns the estimated number of visits remaining in the search (if available).
  /// </summary>
  /// <returns></returns>
  public int? EstimatedNumVisitsRemaining()
  {
    if (SearchLimit.Type == SearchLimitType.NodesPerMove)
    {
      int nodesProcessedAlready = Engine.SearchRootNode.N - RootNWhenSearchStarted;
      return (int)MathF.Max(0, SearchLimit.Value - nodesProcessedAlready);
    }
    else if (SearchLimit.Type == SearchLimitType.NodesPerTree)
    {
      return (int)MathF.Max(0, SearchLimit.Value - Engine.SearchRootNode.N);
    }
    else if (SearchLimit.Type == SearchLimitType.BestValueMove)
    {
      return (int)MathF.Max(0, SearchLimit.Value - Engine.SearchRootNode.N);
    }
    else if (SearchLimit.Type == SearchLimitType.BestActionMove)
    {
      return (int)MathF.Max(0, SearchLimit.Value - Engine.SearchRootNode.N);
    }
    else if (SearchLimit.Type == SearchLimitType.SecondsPerMove)
    {
      float estNPS = EstimatedNPS;
      if (float.IsNaN(estNPS))
      {
        return null; // unkown
      }

      float elapsedTime = (float)ElapsedSecondsThisSearch;
      float remainingTime = SearchLimit.Value - elapsedTime;

      return (int)MathF.Max(0, remainingTime * estNPS);
    }
    else
      throw new NotImplementedException();
  }


  /// <summary>
  /// Updates the TopNMove and TopNChildN properties.
  /// </summary>
  public void UpdateTopNodeInfo()
  {
    Debug.Assert(Engine.SearchRootNode.NodeRef.LockRef.IsLocked);

    if (Engine.SearchRootNode.N > 1 && Engine.SearchRootNode.NumEdgesExpanded > 0)
    {
      GEdge edgeBestEdge = Engine.SearchRootNode.EdgeWithMaxValue(static e => e.N);
      if (edgeBestEdge.Type == GEdgeStruct.EdgeType.ChildEdge)
      {
        using (new NodeLockBlock(edgeBestEdge.ChildNode))
        {
          if (TopNMove != default(MGMove) || (edgeBestEdge.MoveMG != TopNMove))
          {
            TopNMove = edgeBestEdge.MoveMGFromPos(in Engine.SearchRootPosMG);
            TopNChildN = edgeBestEdge.N;

            NumNodesWhenChoseTopNNode = Engine.SearchRootNode.N;
          }
        }
      }
      else
      {
        // TODO: how to get MGMove corresponding to a terminal edge
      }
    }
  }

}
