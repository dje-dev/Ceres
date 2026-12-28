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
using System.Linq;
using System.Text.Json;

#endregion

namespace Ceres.Chess.NNBackends.CNET
{
  /// <summary>
  /// The part of a .cnet file which says how a net is run on one kind of GPU: buffers, kernels, and their launches in order.
  /// An engine only has to execute it. New nets and faster kernels therefore need a new file, but no change in Ceres.
  ///
  /// Sizes, numbers of blocks and arguments are texts with integer expressions (see CNETExpressions), because they depend
  /// on the device and on the number of positions. Their variables are
  ///   n  positions in the run (an even number)
  ///   N  positions in the largest run
  ///   S  SMs of the device
  ///   L2 bytes of its L2 cache
  ///   c  second value of the chosen Choice
  /// and those which the plan defines.
  /// </summary>
  internal sealed class CNETPlan
  {
    /// <summary>
    /// A kernel: name of its module in the file, function, bytes of dynamic shared memory, threads per block.
    /// </summary>
    internal sealed record Kernel(string Name, string Module, string Function, int SharedBytes, int Threads);

    /// <summary>
    /// An argument of a kernel: a number in single precision, an integer expression, or (if Buffer is not null)
    /// the address of a buffer plus an expression. Buffer names: those of the plan, "W" for the constants, "input",
    /// and the names of the outputs.
    /// </summary>
    internal readonly record struct Argument(float Number, string Buffer, string Expression);

    /// <summary>
    /// A launch of a kernel with a grid of X by Y blocks. It is left out if one of them is 0.
    /// </summary>
    internal sealed record Launch(string Kernel, string X, string Y, Argument[] Arguments);

    /// <summary>
    /// Pieces of the content of the file. One after the other they make up the constants (weights) on the device.
    /// </summary>
    internal readonly (long Offset, long Bytes)[] Constants;

    internal readonly (string Name, string Bytes)[] Buffers;

    /// <summary>
    /// What the engine tries when it is created, to keep the fastest: largest run size, and value of the variable c.
    /// </summary>
    internal readonly (string RunSize, long C)[] Choices;

    /// <summary>
    /// Variables to compute for every run size, in this order.
    /// </summary>
    internal readonly (string Name, string Value)[] Variables;

    internal readonly Kernel[] Kernels;
    internal readonly Launch[] Launches;


    internal CNETPlan(JsonElement plan)
    {
      Constants = plan.GetProperty("constants").EnumerateArray().Select(p => (p[0].GetInt64(), p[1].GetInt64())).ToArray();
      Buffers = plan.GetProperty("buffers").EnumerateObject().Select(b => (b.Name, b.Value.GetString())).ToArray();
      Choices = plan.GetProperty("choices").EnumerateArray().Select(c => (c[0].GetString(), c[1].GetInt64())).ToArray();
      Variables = plan.GetProperty("variables").EnumerateArray().Select(v => (v[0].GetString(), v[1].GetString())).ToArray();
      Kernels = plan.GetProperty("kernels").EnumerateObject()
                    .Select(k => new Kernel(k.Name, k.Value[0].GetString(), k.Value[1].GetString(), k.Value[2].GetInt32(), k.Value[3].GetInt32())).ToArray();
      Launches = plan.GetProperty("launches").EnumerateArray()
                     .Select(l => new Launch(l[0].GetString(), l[1].GetString(), l[2].GetString(), l.EnumerateArray().Skip(3).Select(ParseArgument).ToArray())).ToArray();
    }


    static Argument ParseArgument(JsonElement argument)
    {
      if (argument.ValueKind == JsonValueKind.Number)
      {
        return new Argument((float)argument.GetDouble(), null, null);
      }

      string text = argument.GetString();
      if (!text.StartsWith('&'))
      {
        return new Argument(0, null, text);
      }

      int plus = text.IndexOf('+');
      return plus < 0 ? new Argument(0, text[1..], "0") : new Argument(0, text[1..plus], text[(plus + 1)..]);
    }
  }
}
