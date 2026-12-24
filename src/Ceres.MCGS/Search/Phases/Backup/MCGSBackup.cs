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

using Ceres.Base.DataTypes;
using Ceres.Base.Misc;
using Ceres.Base.Threading;
using Ceres.MCGS.Graphs.GEdgeHeaders;
using Ceres.MCGS.Graphs.GNodes;
using Ceres.MCGS.Search.Coordination;
using Ceres.MCGS.Search.Params;
using Ceres.MCGS.Search.Paths;
using Ceres.MCGS.Search.Strategies;
using Ceres.MCGS.Utils;

#endregion

namespace Ceres.MCGS.Search.Phases.Backup;

public partial class MCGSBackup
{
  /// <summary>
  /// Parent MCGS engine instance.
  /// </summary>
  public readonly MCGSEngine Engine;

  /// <summary>
  /// State of the current BackupAllParallelReduction call. Held in fields (rather than captured) so that the
  /// loop delegate can be allocated once instead of per batch (see also leafPrepPaths).
  /// </summary>
  private ListBounded<MCGSPath> parallelBackupPaths;
  private MCGSSelectBackupStrategyBase parallelBackupStrategy;
  private int parallelBackupIteratorID;
  private readonly Action<int, int> backupPathsInRangeAction;

  /// <summary>
  /// Number of paths a backup worker claims per interlocked update.
  ///
  /// Claiming in chunks amortizes the atomic over several paths instead of paying it once
  /// per path per worker. Kept small so that the tail of a batch cannot leave one worker
  /// holding a long chunk while every other worker sits idle.
  /// </summary>
  private const int PATH_CLAIM_CHUNK = 8;

  /// <summary>
  /// Cached value of ParamsSearch.TrackLeafValueVolatility
  /// (avoids re-traversing the property chain for every backed up path).
  /// </summary>
  private readonly bool trackLeafValueVolatility;


  const int MAX_BACKUP_THREADS = 20;

  /// <summary>
  /// Constructor.
  /// </summary>
  /// <param name="mcgsCoordinator"></param>
  public MCGSBackup(MCGSEngine mcgsCoordinator)
  {
    Engine = mcgsCoordinator;
    trackLeafValueVolatility = mcgsCoordinator.Manager.ParamsSearch.TrackLeafValueVolatility;
    applyLeafNodeUpdatesAtIndexAction = i => ApplyLeafNodeUpdates(leafPrepPaths[i]);
    backupPathsInRangeAction = BackupPathsInRange;
  }


  /// <summary>
  /// Runs backup of all paths in paths using single-threaded reduction strategy.
  /// </summary>
  /// <param name="paths"></param>
  /// <param name="strategy"></param>
  /// <param name="iterator"></param>
  internal void BackupAllSingleReduction(ListBounded<MCGSPath> paths,
                                         MCGSSelectBackupStrategyBase strategy,
                                         MCGSIterator iterator)
  {
    // TODO: is it possible that the processing in PreparePathsForBackup
    //       could be moved into the loop in this, saving one loop over all paths?
    //       However, this may not be possible, the backup of some paths may depend
    //       on others having had their leaves initialized.
    PreparePathsForBackup(paths);

    int numPaths = paths.Count;
    for (int i = 0; i < numPaths; i++)
    {
      if (MCGSParamsFixed.PrefetchBackupLookahead && Prefetcher.IsPrefetchSupported)
      {
        if (i + SlotsPrefetchDistance < numPaths)
        {
          paths[i + SlotsPrefetchDistance].PrefetchSlotsForBackup();
        }
        if (i + GraphPrefetchDistance < numPaths)
        {
          paths[i + GraphPrefetchDistance].PrefetchGraphForBackup();
        }
      }

      BackupReduced(strategy, paths[i], iterator.IteratorID);
    }
  }


  /// <summary>
  /// Number of paths by which prefetching runs ahead of backup (for each of the two stages).
  /// </summary>
  const int SlotsPrefetchDistance = 4;
  const int GraphPrefetchDistance = 2;


  /// <summary>
  /// Starts prefetching for the paths at the beginning of a chunk
  /// (which no earlier path of the chunk could have prefetched).
  /// </summary>
  private static void PrefetchChunkStart(ListBounded<MCGSPath> paths, int chunkStart, int chunkEnd)
  {
    for (int i = chunkStart; i < Math.Min(chunkEnd, chunkStart + SlotsPrefetchDistance); i++)
    {
      paths[i].PrefetchSlotsForBackup();
    }
    for (int i = chunkStart; i < Math.Min(chunkEnd, chunkStart + GraphPrefetchDistance); i++)
    {
      paths[i].PrefetchGraphForBackup();
    }
  }


  /// <summary>
  /// Runs backup of all paths in paths using multi-threaded reduction strategy.
  ///
  /// Backup order is immaterial: BackupReduced serializes each level under the parent's
  /// NodeLockBlock and the path which drives a visit's counter to zero merges the
  /// accumulated contributions of the others, so any interleaving yields the same result.
  /// </summary>
  /// <param name="paths"></param>
  /// <param name="strategy"></param>
  /// <param name="iterator"></param>
  internal void BackupAllParallelReduction(ListBounded<MCGSPath> paths,
                                           MCGSSelectBackupStrategyBase strategy,
                                           MCGSIterator iterator)
  {
    PreparePathsForBackup(paths);

    parallelBackupPaths = paths;
    parallelBackupStrategy = strategy;
    parallelBackupIteratorID = iterator.IteratorID;

    // Bigger trees have more depth, more memory access latency, need more threads.
    int pathsPerThread = Engine.SearchRootNode.N > 1_000_000 ? 30 : 50;
    ParallelUtils.ForRange(0, paths.Count, pathsPerThread, backupPathsInRangeAction, MAX_BACKUP_THREADS, PATH_CLAIM_CHUNK);

#if DEBUG
    foreach (MCGSPath p in paths)
    {
      foreach (MCGSPathVisitMember visit in p.PathVisitsLeafToRoot)
      {
        if (!visit.PathVisitRef.ParentChildEdge.ParentNode.IsSearchRoot) // accumulation not done at root
        {
          // Dump details before asserting (aids diagnosis of select/backup ledger bugs).
          if (visit.PathVisitRef.NumVisitsAttemptedPendingBackup != 0 || visit.PathVisitRef.NumVisitsAttempted <= 0)
          {
            Console.WriteLine($"[LEDGER] pend={visit.PathVisitRef.NumVisitsAttemptedPendingBackup} "
                            + $"att={visit.PathVisitRef.NumVisitsAttempted} acc={visit.PathVisitRef.NumVisitsAccepted} "
                            + $"pathID={p.PathID} reason={p.TerminationReason} pathLen={p.NumVisitsInPath} "
                            + $"slot={visit.LocalSlotIndex} pathIdx={visit.PathIndex} "
                            + $"edge={visit.PathVisitRef.ParentChildEdge}");
          }
          Debug.Assert(visit.PathVisitRef.NumVisitsAttemptedPendingBackup == 0);
          Debug.Assert(visit.PathVisitRef.NumVisitsAttempted > 0);
        }
      }
    }
#endif
  }

  /// <summary>
  /// Backs up a subset of the paths (invoked by the worker threads of BackupAllParallelReduction).
  /// </summary>
  /// <param name="start"></param>
  /// <param name="end"></param>
  private void BackupPathsInRange(int start, int end)
  {
    ListBounded<MCGSPath> paths = parallelBackupPaths;

    bool prefetch = MCGSParamsFixed.PrefetchBackupLookahead && Prefetcher.IsPrefetchSupported;
    if (prefetch)
    {
      PrefetchChunkStart(paths, start, end);
    }

    for (int pathIndex = start; pathIndex < end; pathIndex++)
    {
      if (prefetch)
      {
        if (pathIndex + SlotsPrefetchDistance < end)
        {
          paths[pathIndex + SlotsPrefetchDistance].PrefetchSlotsForBackup();
        }
        if (pathIndex + GraphPrefetchDistance < end)
        {
          paths[pathIndex + GraphPrefetchDistance].PrefetchGraphForBackup();
        }
      }

      BackupReduced(parallelBackupStrategy, paths[pathIndex], parallelBackupIteratorID);
    }
  }


  /// <summary>
  /// Determines the best/most appropriate backup mode to use
  /// given current search state.
  /// </summary>
  /// <returns></returns>
  public BackupMethodEnum BackupModeToUse()
  {
    switch (Engine.Manager.ParamsSearch.Execution.BackupMode)
    {
      case BackupMethodEnum.ReductionSingleThread:
        return BackupMethodEnum.ReductionSingleThread;

      case BackupMethodEnum.ReductionMultiThread:
        // Determine actual backup mode to use.
        // Possibly downgrade for small trees, where the overhead makes it not worthwhile.
        // TODO: TUNE THIS! should perhaps be higher
        const int THRESHOLD_NO_PARALLEL = 20_000;
        bool parallelOK = Engine.SearchRootNode.N > THRESHOLD_NO_PARALLEL;
        return parallelOK ? BackupMethodEnum.ReductionMultiThread
                          : BackupMethodEnum.ReductionSingleThread;

      default:
        throw new ArgumentOutOfRangeException("Unknown backup mode");

    }
  }

}
