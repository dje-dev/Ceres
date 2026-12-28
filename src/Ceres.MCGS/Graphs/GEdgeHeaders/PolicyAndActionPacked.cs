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

#endregion

namespace Ceres.MCGS.Graphs.GEdgeHeaders;

/// <summary>
/// Stores the policy prior of a move together with its action head value in 16 bits,
/// so that action head support needs no additional memory (and no additional memory accesses) in the graph.
///
/// Without action value: the FP16 of the prior, unchanged. Its sign bit is 0, because priors are never negative.
///
/// With action value:
///   bit  15     1
///   bits 14-6   prior: its FP16 rounded to 5 mantissa bits, without sign and top exponent bit (always 0 up to 1.0).
///               The relative error is at most 1.6% (typically 0.6%), far below that of the networks.
///   bits 5-0    action value: 0 = none, otherwise 1 to 63 for the values -1 to 1 in steps of 1/31.
///               The error is at most 0.016, far below that of action heads themselves (about 0.2).
///
/// The code of the action value also fits into the free bits of the flags of GEdgeStruct,
/// where it is kept after the move has been expanded.
/// </summary>
public static class PolicyAndActionPacked
{
  /// <summary>
  /// Number of bits used for the code of an action value.
  /// </summary>
  public const int NUM_BITS_ACTION = 6;

  const int ACTION_MASK = (1 << NUM_BITS_ACTION) - 1;
  const int ACTION_CODE_ZERO = 32;
  const float ACTION_STEPS_PER_UNIT = 31;

  const int PACKED_FLAG = 0x8000;
  const int POLICY_SHIFT = 5;
  const int POLICY_CODE_MAX = 511;

  static readonly float[] actionValues = BuildActionValues();


  static float[] BuildActionValues()
  {
    float[] values = new float[ACTION_MASK + 1];
    values[0] = float.NaN;
    for (int i = 1; i < values.Length; i++)
    {
      values[i] = (i - ACTION_CODE_ZERO) / ACTION_STEPS_PER_UNIT;
    }
    return values;
  }


  /// <summary>
  /// Returns the code of an action value (0 if NaN, i.e. not available).
  /// </summary>
  public static int CodeFromActionValue(float actionV)
    => float.IsNaN(actionV) ? 0
                            : ACTION_CODE_ZERO + (int)MathF.Round(ACTION_STEPS_PER_UNIT * Math.Clamp(actionV, -1f, 1f));


  /// <summary>
  /// Returns the action value belonging to a code (NaN if none).
  /// </summary>
  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  public static float ActionValueFromCode(int code) => actionValues[code & ACTION_MASK];


  /// <summary>
  /// Returns the 16 bits for a prior and the code of an action value.
  /// </summary>
  public static ushort Pack(FP16 p, int actionCode)
  {
    Debug.Assert((float)p >= 0 && (float)p < 1.95f);
    Debug.Assert(actionCode >= 0 && actionCode <= ACTION_MASK);

    if (actionCode == 0)
    {
      return p.Value;
    }

    int policyCode = Math.Min(POLICY_CODE_MAX, (p.Value + (1 << (POLICY_SHIFT - 1))) >> POLICY_SHIFT);
    return (ushort)(PACKED_FLAG | (policyCode << NUM_BITS_ACTION) | actionCode);
  }


  /// <summary>
  /// Returns the prior.
  /// </summary>
  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  public static FP16 UnpackPolicy(ushort packed)
    => (packed & PACKED_FLAG) == 0
     ? FP16.FromRaw(packed)
     : FP16.FromRaw((ushort)(((packed & ~PACKED_FLAG) >> NUM_BITS_ACTION) << POLICY_SHIFT));


  /// <summary>
  /// Returns the prior as float. Same value as UnpackPolicy, but without the general conversion from FP16
  /// (which also has to care for infinity and NaN), since this is called for every move considered during selection.
  /// </summary>
  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  public static float UnpackPolicyAsFloat(ushort packed)
  {
    const uint FP16_MIN_NORMAL = 1 << 10;
    const uint EXPONENT_REBIAS = (127 - 15) << 23;

    // Either way get the bits of the FP16, then align exponent and mantissa with those of a float.
    uint bits = packed < PACKED_FLAG ? packed
                                     : (uint)(packed & ~PACKED_FLAG & ~ACTION_MASK) >> (NUM_BITS_ACTION - POLICY_SHIFT);
    return bits >= FP16_MIN_NORMAL ? BitConverter.UInt32BitsToSingle((bits << 13) + EXPONENT_REBIAS)
                                   : (float)FP16.FromRaw((ushort)bits);
  }


  /// <summary>
  /// Returns the code of the action value (0 if none).
  /// </summary>
  [MethodImpl(MethodImplOptions.AggressiveInlining)]
  public static int UnpackActionCode(ushort packed) => (packed & PACKED_FLAG) == 0 ? 0 : packed & ACTION_MASK;
}
