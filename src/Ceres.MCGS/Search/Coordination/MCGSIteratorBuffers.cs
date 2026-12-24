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

using System.Collections.Concurrent;
using Ceres.Base.DataTypes;
using Ceres.Chess.MoveGen;
using Ceres.MCGS.Search.Paths;

#endregion

namespace Ceres.MCGS.Search.Coordination;

/// <summary>
/// The working storage of an MCGSIterator: paths, their visit slots and move list snapshots,
/// and the lists of paths in the current batch. All of it is sized by the maximum batch size
/// and none of it depends upon the graph being searched.
///
/// It is separate from the iterator because an iterator exists only for one search, whereas this
/// storage (several megabytes, thousands of objects) is owned by the game engine and handed on
/// from each search to the next. It may be used by only one iterator at a time.
/// </summary>
public sealed class MCGSIteratorBuffers
{
  /// <summary>
  /// Number of paths available in addition to the maximum batch size.
  /// </summary>
  const int NUM_EXTRA_PATHS = 5;

  /// <summary>
  /// Maximum batch size for which the storage was created.
  /// </summary>
  public readonly int MaxBatchSize;

  /// <summary>
  /// Pool of paths (each created when first needed, see MCGSIterator.AllocatedPath).
  /// </summary>
  internal readonly MCGSPath[] PathPool;

  /// <summary>
  /// Pool of slots for the visits of the paths.
  /// </summary>
  internal readonly ArraySegmentPool<MCGSPathVisit> PathVisitPool = new();

  /// <summary>
  /// Pool of move lists (each created when first needed, see MCGSIterator.AllocatedMoveListSnapshot).
  /// There is one for each path, because at most one snapshot is taken per path.
  /// </summary>
  internal readonly MGMoveList[] MoveListSnapshotPool;

  /// <summary>
  /// Storage for the fields of the same names in MCGSPathsSet.
  /// </summary>
  internal readonly ListBounded<MCGSPath> Paths;
  internal readonly ListBounded<MCGSPath> NNPaths;
  internal readonly ConcurrentQueue<(MCGSPath path, int numSlotsUsed, int numVisits)> PendingDroppedVisits = new();


  /// <summary>
  /// Constructor.
  /// </summary>
  /// <param name="maxBatchSize"></param>
  public MCGSIteratorBuffers(int maxBatchSize)
  {
    MaxBatchSize = maxBatchSize;

    int maxPaths = maxBatchSize + NUM_EXTRA_PATHS;
    PathPool = new MCGSPath[maxPaths];
    MoveListSnapshotPool = new MGMoveList[maxPaths];
    Paths = new ListBounded<MCGSPath>(maxPaths);
    NNPaths = new ListBounded<MCGSPath>(maxBatchSize);
  }


  /// <summary>
  /// Drops every reference to objects belonging to the search which just finished. Otherwise they
  /// (in particular the graph) would remain reachable until happening to be overwritten by later searches.
  /// </summary>
  internal void ReleaseReferences()
  {
    Paths.Clear();
    NNPaths.Clear();
    while (PendingDroppedVisits.TryDequeue(out _))
    {
    }

    foreach (MCGSPath path in PathPool)
    {
      path?.Reinitialize(null);
    }

    PathVisitPool.Reset();
  }
}
