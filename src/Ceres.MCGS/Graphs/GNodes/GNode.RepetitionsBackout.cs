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

using Ceres.MCGS.Graphs.GEdges;
using Ceres.MCGS.Search.Paths;

#endregion

namespace Ceres.MCGS.Graphs.GNodes;

/// <summary>
/// Helper used by best-move selection to detect when a move hands the opponent a repetition draw
/// (DrawByRepetitionExistsAtChildEdgeAmongExpandedChildren). See also RepeatedPositionReconciler.
/// </summary>
public partial struct GNode
{



  /// <summary>
  /// Checks if any expanded child edges from the child node at the given edge
  /// result in a draw by repetition (i.e., the position after making the move
  /// matches a position already seen in the current path or prehistory).
  /// </summary>
  /// <param name="edge">The edge whose child node's children are to be checked.</param>
  /// <param name="nodesGraphToSearchRoot">Path from graph root to search root for prehistory checking.</param>
  /// <param name="pathHashes">Set of position hashes representing the current path to root.</param>
  /// <returns>True if any grandchild position is a repetition of a position in the path or prehistory.</returns>
  public static bool DrawByRepetitionExistsAtChildEdgeAmongExpandedChildren(GNode parentNode,
                                                                            GEdge edgeIgnore,
                                                                            ReadOnlySpan<GraphRootToSearchRootNodeInfo> nodesGraphToSearchRoot,
                                                                            HashSet<PosHash64> pathHashes)
  {
    foreach (GEdge childEdge in parentNode.ChildEdgesExpanded)
    {
      if (childEdge != edgeIgnore
       && childEdge.Type == GEdgeStruct.EdgeType.ChildEdge)
      {
        PosHash64 grandchildHash = childEdge.ChildNode.HashStandalone;
        bool haveSeenRepetition = false;
        bool isDrawByRepetition = (pathHashes != null && pathHashes.Contains(grandchildHash))
                               || MCGSPath.HashFoundInGraphRootPathOrPrehistory(parentNode.Graph, nodesGraphToSearchRoot,
                                                                                grandchildHash, ref haveSeenRepetition);
        if (isDrawByRepetition)
        {
          return true;
        }
      }
    }

    return false;
  }
}
