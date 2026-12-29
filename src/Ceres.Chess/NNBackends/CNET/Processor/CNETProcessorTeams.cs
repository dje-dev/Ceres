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
using System.Numerics;

#endregion

namespace Ceres.Chess.NNBackends.CNET.Processor
{
  /// <summary>
  /// A net together with the threads which calculate it, and their memory. Evaluators with the same net and
  /// number of threads share it (such as the two of a search), because they calculate one after the other.
  /// </summary>
  internal sealed unsafe class CNETProcessorTeams
  {
    /// <summary>
    /// Largest number of threads which calculate a position together.
    /// </summary>
    const int MAX_TEAM_SIZE = 32;

    internal readonly CNETProcessorNet Net;
    internal readonly CNETProcessorThreads Threads;

    /// <summary>
    /// Number of cores which the threads can use.
    /// </summary>
    internal readonly int NumCores;

    /// <summary>
    /// Memory for the results of a position, for each thread.
    /// </summary>
    internal readonly float*[] Results;

    // The teams of 1, 2, 4 ... threads. The intermediate results of a team are in the arrays of its first
    // thread.
    readonly byte*[][] teams;
    readonly byte*[] arrays;

    readonly (CNETProcessorNet, int) key;
    int numUsers;

    static readonly Dictionary<(CNETProcessorNet, int), CNETProcessorTeams> instances = new();


    CNETProcessorTeams(CNETProcessorNet net, int numThreads)
    {
      key = (net, numThreads);
      Net = net;
      Threads = CNETProcessorThreads.Get(numThreads);
      NumCores = Math.Clamp(Environment.ProcessorCount / CNETProcessorThreads.ThreadsPerCore, 1, numThreads);

      Results = new float*[numThreads];
      arrays = new byte*[numThreads];
      teams = new byte*[BitOperations.Log2((uint)Math.Min(MAX_TEAM_SIZE, NumCores)) + 1][];
      try
      {
        for (int i = 0; i < numThreads; i++)
        {
          Results[i] = (float*)CNETProcessorNet.Allocate(net.NumResults * (long)sizeof(float));
          arrays[i] = CNETProcessorNet.Allocate(net.ArrayBytes);
        }

        for (int k = 0; k < teams.Length; k++)
        {
          int size = 1 << k;
          teams[k] = new byte*[(size == 1 ? numThreads : NumCores) / size];
          for (int i = 0; i < teams[k].Length; i++)
          {
            teams[k][i] = CNETProcessorNet.Allocate(net.TeamBytes);
            CNETProcessor.Functions.Team(teams[k][i], arrays[i * size], net.Net, size, (void*)CNETProcessor.YieldFunction);
          }
        }
      }
      catch
      {
        FreeMemory();
        throw;
      }
    }


    /// <summary>
    /// The teams for a net: those which other evaluators already use, or new ones.
    /// To be given back with Release.
    /// </summary>
    internal static CNETProcessorTeams Get(CNETFile file, int numThreads)
    {
      CNETProcessorNet net = CNETProcessorNet.Get(file);
      try
      {
        lock (instances)
        {
          if (!instances.TryGetValue((net, numThreads), out CNETProcessorTeams found))
          {
            instances[(net, numThreads)] = found = new CNETProcessorTeams(net, numThreads);
          }
          found.numUsers++;
          return found;
        }
      }
      catch
      {
        net.Release();
        throw;
      }
    }


    internal void Release()
    {
      lock (instances)
      {
        if (--numUsers == 0)
        {
          instances.Remove(key);
          FreeMemory();
        }
      }
      Net.Release();
    }


    void FreeMemory()
    {
      foreach (byte*[] sameSize in teams)
      {
        foreach (byte* team in sameSize ?? [])
        {
          CNETProcessorNet.Free(team);
        }
      }
      for (int i = 0; i < arrays.Length; i++)
      {
        CNETProcessorNet.Free(Results[i]);
        CNETProcessorNet.Free(arrays[i]);
      }
    }


    /// <summary>
    /// Largest size of a team with which this number of positions can be calculated at the same time, one
    /// core for each thread.
    /// </summary>
    internal int TeamSize(int numPositions)
      => 1 << Math.Min(teams.Length - 1, BitOperations.Log2((uint)Math.Max(1, NumCores / Math.Max(1, numPositions))));


    /// <summary>
    /// Calculates a position. To be called by each thread of the team. The results are complete when it
    /// returns.
    /// Policy and action of moves which no piece of the side to move can make are 0.
    /// </summary>
    internal void Calculate(int teamSize, int team, int idInTeam, byte* position, float* results)
    {
      if (idInTeam == 0)
      {
        // (The others write nothing before all have met at the beginning of the calculation.)
        new Span<float>(results, Net.NumResults).Clear();
      }
      CNETProcessor.Functions.Run(Net.Net, position, null, results, teams[BitOperations.Log2((uint)teamSize)][team], idInTeam);
    }
  }
}
