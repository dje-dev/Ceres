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
using System.Runtime.InteropServices;
using Ceres.Base.DataTypes;
using Ceres.Chess.EncodedPositions.Basic;

#endregion

namespace Ceres.MCGS.Graphs.GEdgeHeaders;

/// <summary>
/// Structure to hold either:
///   - (for unexpanded nodes) the raw per-move policy/action outputs from the neural network.
///   - (for expanded nodes) a pointer to the child edge information (index in the child edge store).
///   
/// The leftmost bit of the first field  is used to indicate if this represents unexpanded or expanded.
/// </summary>
[Serializable]
[StructLayout(LayoutKind.Explicit, Pack = 1)]
public struct GEdgeHeaderStruct : IEquatable<GEdgeHeaderStruct>
{
  #region Fields if unexpanded

  // First two fields overlap with edgeBlockIndex, used only when edge not yet allocated
  // See PolicyAndActionPacked. N.B. must appear at same offset as edgeBlockIndex
  [FieldOffset(0)] private ushort policyAndAction;
  [FieldOffset(2)] private ushort encodedMoveRawValue;

  /// <summary>
  /// The uppermost bit must be cleared when storing a move, since it would make the header appear to be expanded.
  /// In a move it is the castling flag. This is set only if the move was converted from an MGMove
  /// (for random or uniform policies), not if it was decoded from the policy of a network.
  /// </summary>
  private const ushort MoveMask = 0x7FFF;

  #endregion

  #region Fields if expanded

  [FieldOffset(0)] private int edgeBlockIndex; // Stored in negative form if in use (IsExpanded)

  #endregion


  /// <summary>
  /// Reads the policy prior without checking IsExpanded.
  /// </summary>
  internal readonly FP16 RawP => PolicyAndActionPacked.UnpackPolicy(policyAndAction);

     
  // Because the uppermost bit is used to distinguish 
  // between child index (if 1) or probability, we can only use positive values
  public const int MaxChildIndex = int.MaxValue;

  /// <summary>
  /// If the child is expanded (and therefore we are storing the child index)
  /// </summary>
  public readonly bool IsExpanded => edgeBlockIndex < 0;

  public readonly bool IsUnintialized => edgeBlockIndex == 0;


  /// <summary>
  /// Neural network policy value.
  /// </summary>
  public readonly FP16 P
  {
    [DebuggerStepThrough]
    get
    {
      Debug.Assert(!IsExpanded);
      return RawP;
    }
  }

  /// <summary>
  /// Neural network move encoding.
  /// </summary>
  public readonly EncodedMove Move
  {
    [DebuggerStepThrough]
    get
    {
      Debug.Assert(!IsExpanded);
      return new EncodedMove(encodedMoveRawValue);
    }
  }

  /// <summary>
  /// Index of the block within the EdgeStore containing the edge body.
  /// </summary>
  public readonly int EdgeStoreBlockIndex
  {
    [DebuggerStepThrough]
    get
    {
      Debug.Assert(IsExpanded);
      return -edgeBlockIndex;
    }
  }

  /// <summary>
  /// Neural network policy value as float (faster than conversion of P if packed with an action value).
  /// </summary>
  public readonly float PAsFloat
  {
    [DebuggerStepThrough]
    get
    {
      Debug.Assert(!IsExpanded);
      return PolicyAndActionPacked.UnpackPolicyAsFloat(policyAndAction);
    }
  }


  /// <summary>
  /// Action head value (NaN if none), rounded as described at PolicyAndActionPacked.
  /// Only for unexpanded edges, afterwards the value is found in GEdgeStruct.ActionV.
  /// </summary>
  public readonly float ActionV
  {
    [DebuggerStepThrough]
    get
    {
      Debug.Assert(!IsExpanded);
      return PolicyAndActionPacked.ActionValueFromCode(PolicyAndActionPacked.UnpackActionCode(policyAndAction));
    }
  }

  /// <summary>
  /// Action head value uncertainty (not stored, because no network provides it).
  /// </summary>
  public readonly FP16 ActionU => FP16.NaN;



  /// <summary>
  /// Constructor for unexpanded MoveInfo having specified move and probability.
  /// </summary>
  /// <param name="move"></param>
  /// <param name="p"></param>
  /// <param name="actionV"></param>
  /// <param name="actionU"></param>
  public GEdgeHeaderStruct(EncodedMove move, FP16 p, float actionV, FP16 actionU)
  {
    // When using the unexpanded fields, edgeBodyStructIndex is not used.
    // Note: Since this is an explicit layout, C# requires we initialize both sets of fields.
    edgeBlockIndex = 0;

    policyAndAction = PolicyAndActionPacked.Pack(p, PolicyAndActionPacked.CodeFromActionValue(actionV));
    encodedMoveRawValue = (ushort)(move.RawValue & MoveMask);
  }


  /// <summary>
  /// Sets the struct field values for an unexpanded edge header.
  /// </summary>
  /// <param name="move"></param>
  /// <param name="p"></param>
  /// <param name="actionV"></param>
  /// <param name="actionU"></param>
  internal void SetUnexpandedValues(EncodedMove move, FP16 p, float actionV, FP16 actionU)
  {
    Debug.Assert(IsUnintialized);

    policyAndAction = PolicyAndActionPacked.Pack(p, PolicyAndActionPacked.CodeFromActionValue(actionV));
    encodedMoveRawValue = (ushort)(move.RawValue & MoveMask);
  }


  /// <summary>
  /// Overwrites the policy prior of this (unexpanded) edge header in place.
  /// </summary>
  /// <param name="p"></param>
  internal void SetUnexpandedP(FP16 p)
  {
    Debug.Assert(!IsExpanded);
    policyAndAction = PolicyAndActionPacked.Pack(p, PolicyAndActionPacked.UnpackActionCode(policyAndAction));
  }


  /// <summary>
  /// Converts the struct to represent an expanded child with specified edge block.
  /// </summary>
  /// <param name="edgeBlockIndex"></param>
   internal void SetAsExpandedToEdgeBlock(int edgeBlockIndex)
   {
     Debug.Assert(!IsUnintialized);
     Debug.Assert(!IsExpanded);
     this.edgeBlockIndex = -edgeBlockIndex;
   }


  /// <summary>
  /// Forces the edge block index to a new value without assertions.
  /// Used during graph compaction when edge blocks are relocated.
  /// </summary>
  internal void ForceSetEdgeBlockIndex(int edgeBlockIndex) => this.edgeBlockIndex = -edgeBlockIndex;


  /// <summary>
  /// Returns string representation of GEdgeHeaderStruct.
  /// </summary>
  /// <returns></returns>
  public readonly override string ToString()
  {
    string detail;

    if (IsExpanded)
    {
      detail = $"Edge block={EdgeStoreBlockIndex}";
    }
    else
    {
      detail = $"Move={Move.AlgebraicStr},P={P * 100.0f,6:F2}";
      detail += $",AV={(float)ActionV,6:F2}";
    }
    return "<GEdgeHeaderStruct " + detail + ">";
  }


  #region Struct overrides

  public bool Equals(GEdgeHeaderStruct other)
  {
    return edgeBlockIndex == other.edgeBlockIndex; // covers all fields
  }


  public override int GetHashCode() => edgeBlockIndex;

  public override bool Equals(object obj) => obj is GEdgeHeaderStruct other && Equals(other);

  public static bool operator ==(GEdgeHeaderStruct left, GEdgeHeaderStruct right) => left.Equals(right);

  public static bool operator !=(GEdgeHeaderStruct left, GEdgeHeaderStruct right) => !left.Equals(right);

  #endregion
}
