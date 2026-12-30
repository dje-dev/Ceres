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

using System.Diagnostics;

using Ceres.MCGS.Search.Paths;

#endregion

namespace Ceres.MCGS.Search.Phases;

/// <summary>
/// List of paths of which the descent has yet to be continued from the node they have reached.
/// They are linked by a field of MCGSPath, so nothing needs to be allocated.
/// </summary>
internal struct PendingDescents
{
  /// <summary>
  /// The path to be continued next (null if none).
  /// </summary>
  internal MCGSPath First { readonly get; private set; }

  MCGSPath last;

  /// <summary>
  /// Total number of visits to be made with all the paths.
  /// </summary>
  internal int NumVisits { readonly get; private set; }

  internal readonly bool IsEmpty => First == null;


  /// <summary>
  /// Constructor for a list of already linked paths.
  /// </summary>
  internal PendingDescents(MCGSPath first, int numVisits)
  {
    First = last = first;
    while (last.NextPending != null)
    {
      last = last.NextPending;
    }
    NumVisits = numVisits;
  }


  /// <summary>
  /// Adds a path with which numVisits visits are to be made.
  /// </summary>
  internal void Add(MCGSPath path, int numVisits)
  {
    path.NumVisitsPending = numVisits;
    Add(path);
  }


  /// <summary>
  /// Adds a path at the end.
  /// </summary>
  internal void Add(MCGSPath path)
  {
    Debug.Assert(path.NextPending == null);
    if (First == null)
    {
      First = path;
    }
    else
    {
      last.NextPending = path;
    }
    last = path;
    NumVisits += path.NumVisitsPending;
  }


  /// <summary>
  /// Adds a path at the beginning.
  /// </summary>
  internal void AddFirst(MCGSPath path)
  {
    Debug.Assert(path.NextPending == null);
    path.NextPending = First;
    First = path;
    last ??= path;
    NumVisits += path.NumVisitsPending;
  }


  /// <summary>
  /// Removes and returns the first path.
  /// </summary>
  internal MCGSPath RemoveFirst()
  {
    MCGSPath path = First;
    First = path.NextPending;
    last = First == null ? null : last;
    path.NextPending = null;
    NumVisits -= path.NumVisitsPending;
    return path;
  }
}
