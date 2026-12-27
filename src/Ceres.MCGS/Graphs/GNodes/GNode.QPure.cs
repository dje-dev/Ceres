#region License notice

/*
  This file is part of the Ceres project at https://github.com/dje-dev/ceres.
  Copyright (C) 2020- by David Elliott and the Ceres Authors.

  Ceres is free software under the terms of the GNU General Public License v3.0.
  You should have received a copy of the GNU General Public License
  along with Ceres. If not, see <http://www.gnu.org/licenses/>.
*/

#endregion

using System;
using System.Diagnostics;

using Ceres.Chess;
using Ceres.MCGS.Graphs.GEdges;
using Ceres.MCGS.Search.Params;
using Ceres.MCGS.Search.Phases;

namespace Ceres.MCGS.Graphs.GNodes;

public partial struct GNode
{
  public void ResetQUsingSumWChildrenAndSelf(double sumWChildrenAndSelf, bool refreshSiblingContribution)
  {
    if (CheckmateKnownToExistAmongChildren)
    {
      Debug.Assert(Q > 0.995);
      return; // Q remains fixed as a win
    }

    // Note we divide by full N at parent which may include some NDrawByRepetition (with 0 contribution to W)
    double newQPure = N == 0 ? 0 : sumWChildrenAndSelf / N; 

    ResetNodeQUsingNewQPure(newQPure, refreshSiblingContribution);
  }


  internal void ResetNodeQFromChildren(bool refreshSiblingContribution)
  {
    ResetNodeQUsingNewQPure(ComputeQPure(), refreshSiblingContribution);
  }


  /// <summary>
  /// Resets this node's Q value using the given pure Q value, 
  /// optionally also recomputing and incorporating the sibling contribution.
  /// </summary>
  /// <param name="newQPure"></param>
  /// <param name="refreshSiblingContribution"></param>
  internal void ResetNodeQUsingNewQPure(double newQPure, bool refreshSiblingContribution)
  {
    Debug.Assert(!double.IsNaN(newQPure));

    if (Terminal.IsTerminal())
    {
      return;
    }
    
    if (CheckmateKnownToExistAmongChildren)
    {
      Debug.Assert(Q > 0.995);
      return; // Q remains fixed as a win
    }

    Debug.Assert(!double.IsNaN(newQPure));
    Debug.Assert(Math.Abs(newQPure) < 1.2);

    double newSiblingQWt;
    double newSiblingQ;

    if (refreshSiblingContribution && NumEdgesExpanded > 0)
    {
      // TODO: possibly move this CalcPseudotranspositionContribution method here
      MCGSSelect.CalcPseudotranspositionContribution(this, 0,
                                                     out double siblingAvgQ,
                                                     out float extraNFromTranspositionAlias);
      newSiblingQWt = (double)extraNFromTranspositionAlias / (N + extraNFromTranspositionAlias);
      newSiblingQ = extraNFromTranspositionAlias == 0
        ? 0
        : siblingAvgQ;

      NodeRef.SiblingsQ = newSiblingQ;
      NodeRef.SiblingsQFrac = newSiblingQWt;

      // Need to read back the saved versions (which were subject to quantization)
      // to be used in the recomputed Q below (to allow exact invertability subsequently).
      newSiblingQWt = NodeRef.SiblingsQFrac;
      newSiblingQ = NodeRef.SiblingsQ;

    }
    else
    {
      newSiblingQWt = NodeRef.SiblingsQFrac;
      newSiblingQ = NodeRef.SiblingsQ;
    }

    // Stored Q is the weighted average of pure Q and sibling Q.
    double newQ = (newSiblingQWt * newSiblingQ) + ((1.0 - newSiblingQWt) * newQPure);

    if (newQ < 0 && DrawKnownToExistAmongChildren)
    {
      newQ = 0;
      NodeRef.SiblingsQFrac = 0;
    }
    else
    {
      Debug.Assert(!double.IsNaN(newQ));
      Debug.Assert(Math.Abs(newQ) < 1.2);
    }


    NodeRef.Q = newQ;
    if (DrawKnownToExistAmongChildren)
    {
      Debug.Assert(NodeRef.Q >= 0);
    }
    else
    {
      Debug.Assert(Math.Abs(newQPure - ComputeQPure()) < 1E-10);
    }
  }


  /// <summary>
  /// Computes the pure Q value (without sibling contribution) for this node.
  /// </summary>
  /// <returns></returns>
  internal double ComputeQPure()
  {
    if (N == 0)
    {
      return 0;
    }

    double priorSiblingQWtFrac = NodeRef.SiblingsQFrac;
    if (priorSiblingQWtFrac == 0)
    {
      return Q;
    };

    double priorSiblingQ = NodeRef.SiblingsQ;

    double qPure = (Q - (priorSiblingQWtFrac * priorSiblingQ)) / (1.0 - priorSiblingQWtFrac);

    Debug.Assert(!double.IsNaN(qPure));
    Debug.Assert(Math.Abs(qPure) < 1.2);

    return qPure;
  }


  /// <summary>
  /// Removes the sibling contribution from this node's Q value.
  /// </summary>
  internal void RemoveSiblingContribution()
  {
    if (NodeRef.SiblingsQFrac != 0)
    {
      NodeRef.Q = ComputeQPure();
      NodeRef.SiblingsQFrac = 0;
    }
  }


}
