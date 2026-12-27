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
using Ceres.MCGS.Graphs.GNodes;
using Ceres.MCGS.Search.Params;
using Ceres.MCGS.Search.RPO;

#endregion

namespace Ceres.MCGS.Search.PUCT;

/// <summary>
/// Policy-imputation helper used by the FPU path (PUCTSelector.ApplyRPOImputedFPU, FPUType.PolicyImputedRPO).
/// </summary>
internal static class RPOImputation
{
  /// <summary>
  /// Computes the base anchor value for per-child Q imputation, dispatched by anchor
  /// type.
  ///
  /// qRaw is the per-child observed Q in PARENT perspective (i.e. -edge.Q for visited
  /// children, NaN for unvisited).  Callers that have qRaw in a different form should
  /// build it once and pass the same span here.
  /// </summary>
  internal static double ComputeImputationAnchor(ParamsSelect.FPUQAnchorType type,
                                                 GNode node,
                                                 ReadOnlySpan<double> qRaw, int numChildren)
  {
    switch (type)
    {
      case ParamsSelect.FPUQAnchorType.ParentV:
        return node.NodeRef.V;

      case ParamsSelect.FPUQAnchorType.ParentQ:
        return node.Q;

      case ParamsSelect.FPUQAnchorType.FirstChildElseParentQ:
        return (numChildren > 0 && !double.IsNaN(qRaw[0])) ? qRaw[0] : node.Q;

      case ParamsSelect.FPUQAnchorType.BestChildElseParentQ:
      case ParamsSelect.FPUQAnchorType.BlendBestChildParentQ:
        {
          double best = double.NegativeInfinity;
          for (int i = 0; i < numChildren; i++)
          {
            double q = qRaw[i];
            if (!double.IsNaN(q) && q > best)
            {
              best = q;
            }
          }
          if (double.IsNegativeInfinity(best))
          {
            return node.Q;
          }
          return type == ParamsSelect.FPUQAnchorType.BestChildElseParentQ
            ? best
            : 0.5 * (best + node.Q);
        }

      default:
        return node.Q;
    }
  }
}
