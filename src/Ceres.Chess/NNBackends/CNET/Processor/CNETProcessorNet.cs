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
using System.Runtime.InteropServices;

#endregion

namespace Ceres.Chess.NNBackends.CNET.Processor
{
  /// <summary>
  /// The weights of a net in the order in which the processor wants them. The evaluators of a process share
  /// them, so that the two evaluators of a search need the memory only once.
  /// </summary>
  internal sealed unsafe class CNETProcessorNet
  {
    /// <summary>
    /// The net, as the functions of CNETProcessor want it.
    /// </summary>
    internal readonly void* Net;

    /// <summary>
    /// Bytes of the memory for a team of threads, and for its arrays.
    /// </summary>
    internal readonly long TeamBytes, ArrayBytes;

    /// <summary>
    /// Number of results per position (FP32, in the order policy, value, uncertainty, second value, action).
    /// </summary>
    internal readonly int NumResults;

    readonly string key;
    int numUsers;

    static readonly Dictionary<string, CNETProcessorNet> nets = new();


    CNETProcessorNet(CNETFile file, string key)
    {
      const int HEADER_BYTES = 64, VERSION = 3;

      if (file.ProcessorConstantsVersion != VERSION)
      {
        throw new Exception($"{file.FileName} has weights for processors of version {file.ProcessorConstantsVersion}, but this version of Ceres needs version {VERSION}. The file has to be made again.");
      }

      this.key = key;
      long bytes = file.ProcessorConstantsBytes;
      byte* constants = Allocate(bytes);
      try
      {
        file.ReadProcessorConstants(new Span<byte>(constants, checked((int)bytes)));
        long* sizes = stackalloc long[4];
        if (bytes < HEADER_BYTES || CNETProcessor.Functions.Need(constants, bytes, sizes) == 0)
        {
          throw new Exception($"{file.FileName} has a net of a kind which this version of Ceres cannot run on a processor.");
        }

        Net = Allocate(sizes[0]);
        TeamBytes = sizes[1];
        ArrayBytes = sizes[2];
        NumResults = checked((int)sizes[3]);
        if (CNETProcessor.Functions.Load(constants, bytes, Net) == 0)
        {
          Free(Net);
          throw new Exception($"{file.FileName}: the constants for processors are not complete.");
        }
      }
      finally
      {
        Free(constants);
      }
    }


    /// <summary>
    /// The net of a file: the one which other evaluators already use, or a new one. To be given back with
    /// Release.
    /// </summary>
    internal static CNETProcessorNet Get(CNETFile file)
    {
      string key = file.Checksum ?? file.FileName;
      lock (nets)
      {
        if (!nets.TryGetValue(key, out CNETProcessorNet net))
        {
          nets[key] = net = new CNETProcessorNet(file, key);
        }
        net.numUsers++;
        return net;
      }
    }


    internal void Release()
    {
      lock (nets)
      {
        if (--numUsers == 0)
        {
          nets.Remove(key);
          Free(Net);
        }
      }
    }


    internal static byte* Allocate(long bytes)
    {
      byte* memory = (byte*)NativeMemory.AlignedAlloc((nuint)((bytes + CNETProcessor.ALIGNMENT - 1) / CNETProcessor.ALIGNMENT * CNETProcessor.ALIGNMENT), CNETProcessor.ALIGNMENT);
      NativeMemory.Clear(memory, (nuint)bytes);
      return memory;
    }

    internal static void Free(void* memory) => NativeMemory.AlignedFree(memory);
  }
}
