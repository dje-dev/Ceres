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
using Ceres.Base.Misc;

#endregion

namespace Ceres.MCGS.Search.ProbeGraft;

/// <summary>
/// Occasional one-line summary of the trace mode (ParamsProbeGraft.AdvocateTraceLogIntervalSeconds),
/// accumulated over all searches in the process that have the log enabled and written in yellow
/// at most once per interval (at the end of a search).
/// </summary>
public static class ProbeGraftTraceLog
{
  static readonly object lockObj = new();
  static DateTime lastEmit = DateTime.MinValue;

  static long numSearches;
  static long numSearchesTraced;
  static long numTraces;
  static long numTraceVisits;
  static long numEvals;
  static long numProberSeen;
  static long proberDepthSum;
  static long numProberAgrees;
  static long numEndedOnTracedMove;
  static double soloHeldMs;
  static double searchMs;


  /// <summary>
  /// Folds one finished search into the totals and writes the summary line if the interval has elapsed.
  /// </summary>
  /// <param name="intervalSeconds">minimum seconds between lines</param>
  /// <param name="tracesThisSearch">number of lines traced in this search</param>
  /// <param name="traceVisitsThisSearch">forced visits spent on those traces</param>
  /// <param name="evalsThisSearch">network evaluations of this search</param>
  /// <param name="proberHasMove">if the prober reported at least one line</param>
  /// <param name="proberDepth">depth of the prober's last line</param>
  /// <param name="proberAgrees">if the prober's last best move is the search's final top move</param>
  /// <param name="endedOnTracedMove">if the search's final top move is a move that was traced
  /// (i.e. the prober proposed it while the search preferred another move)</param>
  /// <param name="soloHeldMsThisSearch">time the search spent in exclusive (solo) windows</param>
  /// <param name="searchMsThisSearch">elapsed time of this search</param>
  public static void Report(int intervalSeconds, int tracesThisSearch, long traceVisitsThisSearch, long evalsThisSearch,
                            bool proberHasMove, int proberDepth, bool proberAgrees, bool endedOnTracedMove,
                            double soloHeldMsThisSearch, double searchMsThisSearch)
  {
    string line = null;
    lock (lockObj)
    {
      numSearches++;
      numSearchesTraced += tracesThisSearch > 0 ? 1 : 0;
      numTraces += tracesThisSearch;
      numTraceVisits += traceVisitsThisSearch;
      numEvals += Math.Max(0, evalsThisSearch);
      if (proberHasMove)
      {
        numProberSeen++;
        proberDepthSum += proberDepth;
        numProberAgrees += proberAgrees ? 1 : 0;
      }
      numEndedOnTracedMove += endedOnTracedMove ? 1 : 0;
      soloHeldMs += soloHeldMsThisSearch;
      searchMs += Math.Max(0, searchMsThisSearch);

      DateTime now = DateTime.Now;
      if (lastEmit == DateTime.MinValue)
      {
        lastEmit = now;   // the first line appears one interval after the first search
      }
      else if ((now - lastEmit).TotalSeconds >= intervalSeconds)
      {
        lastEmit = now;
        line = SummaryLine(now);
      }
    }

    if (line != null)
    {
      ConsoleUtils.WriteLineColored(ConsoleColor.Yellow, line);
    }
  }


  static string SummaryLine(DateTime now)
  {
    static double Pct(double num, double den) => den > 0 ? 100.0 * num / den : 0;
    double n = Math.Max(1, numSearches);
    return $"[TRACE {now:HH:mm:ss}] searches {numSearches}, traced {Pct(numSearchesTraced, numSearches):F0}%"
         + $" | per search: {numTraces / n:F1} traces, {numTraceVisits / n:F0} forced visits ({Pct(numTraceVisits, numEvals):F2}% of evals),"
         + $" exclusive time {Pct(soloHeldMs, searchMs):F1}%"
         + $" | prober: depth {(numProberSeen > 0 ? (double)proberDepthSum / numProberSeen : 0):F1},"
         + $" same move as Ceres {Pct(numProberAgrees, numProberSeen):F0}%"
         + $" | Ceres ended on a traced move {numEndedOnTracedMove} ({Pct(numEndedOnTracedMove, numSearches):F1}%)";
  }
}
