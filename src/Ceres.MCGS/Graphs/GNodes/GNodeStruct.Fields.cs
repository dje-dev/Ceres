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
using Ceres.MCGS.Graphs.GEdgeHeaders;
using Ceres.MCGS.Graphs.GParents;
using Ceres.MCGS.Utils;

#endregion

namespace Ceres.MCGS.Graphs.GNodes;

/// <summary>
/// Raw data fields appearing in MCGS node structure. 
/// 
/// Note that the structure size is exactly 64 bytes 
/// to optimize memory access efficiency (cache line alignment).
/// 
/// ************************************************************
/// N.B. Changes/additions to these fields may require update in
///      initialization logic in GNode or Graph, for example:
///        Graph.CopyChildValues
/// *************************************************************
/// </summary>
[Serializable]
[StructLayout(LayoutKind.Sequential, Pack = 1, Size = 64)]
public unsafe partial struct GNodeStruct
{
  #region Constants (scaling factors)

  /// <summary>
  /// Raw values from engine are scaled up by this amount to fit into byte (as a whole number).
  /// </summary>
  public const float UNCERTAINTY_SCALE = 100f;

  const byte MAX_M = 254; // 255 used to indicate not available

  #endregion


  #region Fields containing accumulated values during search

  /// <summary>
  /// Number of visits to self plus children.
  /// </summary>
  private int n;

  /// <summary>
  /// Number of visits to self plus children (see backing field documentation).
  /// </summary>
  public int N
  {
    readonly get => n;
    set
    {
      Debug.Assert(value >= 0);
      n = value;
    }
  }


  /// <summary>
  /// All-inclusive win score for the node which is weighted average of:
  ///   - QPure (weighted average of children Q with the children N as weight, plus self-contribution from V), and
  ///   - sibling average Q (SiblingQ)
  /// where the weighting between the two is controlled by SiblingsQFrac.
  /// Note that the sibling fields are quantized to reduce structure size, but
  /// the QPure contribution remains in high precision and
  /// can always be recovered exactly from the other fields as needed.
  /// 
  /// Represented in high precision (double) to avoid "round to zero" update errors when W becomes large.
  /// </summary>
  private double q;

  /// <summary>
  /// All-inclusive win score for the node (see backing field documentation).
  /// </summary>
  public double Q
  {
    readonly get => q;
    set
    {
      Debug.Assert(!double.IsNaN(value) && !double.IsInfinity(value));
      q = value;
    }
  }

  /// <summary>
  /// Average of draw scores across self and all child visits.
  /// 
  /// NOTE: 
  ///   Children's D values are maintained via running average, refreshed on every on-path visit.
  ///   Heavily visited children are backed up nearly every batch — near-exact D.
  ///   Rarely visited children may have stale D but contribute proportionally tiny amounts to root D.
  ///   This is the same structural staleness that Q has for non-backed-up sibling edges (Q's delta-W
  ///   only refreshes the one edge being backed up; other edges retain stale edge.QChild values).
  ///   The error attenuates toward the root: high-N children are fresh, low-N children are negligible.
  /// </summary>
  public double D;


  /// <summary>
  /// Number of children which have been expanded 
  /// (a corresponding node created in the tree).
  /// </summary>
  public byte NumEdgesExpanded;

  /// <summary>
  /// Set of packed miscellaneous fields.
  /// </summary>
  internal GNodeMiscFieldsStruct miscFields;

  #endregion


  #region Fields directly from neural network output or search initialization

  /// <summary>
  /// Win probability.
  /// </summary>
  public FP16 WinP;

  /// <summary>
  /// Loss probability.
  /// </summary>
  public FP16 LossP;

  /// <summary>
  /// Uncertainty associated with value score.
  /// </summary>
  public FP16 UncertaintyValue;

  /// <summary>
  /// Uncertainty associated with policy.
  /// </summary>
  public FP16 UncertaintyPolicy;

  /// <summary>
  /// Raw MLH (moves left) value (before any transformation).
  /// </summary>
  internal byte MRaw; // N.B. Get/set this thru MPosition

  /// <summary>
  /// Number of policy moves (children)
  /// Possibly this set of moves is incomplete due to either:
  ///   - implementation decision to "throw away" lowest probability moves to save storage, or
  ///   - error in policy evaluation which resulted in certain legal moves not being recognized
  /// </summary>
  public byte NumPolicyMoves;

  /// <summary>
  /// Hash value for the position (standalone, i.e. not inclusive of any history or Move50/repetition state).
  /// </summary>
  public PosHash64 HashStandalone;


  #endregion


  #region Fields with data structure pointers/indices

  /// <summary>
  /// Index of block in a move info store where GEdgeHeaderStruct sequence starts.
  /// (or zero if not yet initialized).
  /// </summary>
  internal EdgeHeaderBlockIndexOrNodeIndex edgeHeaderBlockIndexOrDeferredNode;



  /// <summary>
  /// Header pointer for parent information, representing either
  /// a direct pointer to the parent (if only a single one), 
  /// otherwise a pointer to the first block of entries with a linked list of parents.
  /// </summary>
  internal GParentsHeader ParentsHeader;

  #endregion

  #region Unused space for fields

  /// <summary>
  /// Percentage of Q to be contributed by the siblings Q.
  /// Encoded [0,1] into byte.
  /// </summary>
  byte siblingsQFrac;

  /// <summary>
  /// Average siblings Q.
  /// Encoded [-1.1,1.1] into ushort.
  /// 
  /// 32 bits is thought (hoped) to be sufficient precision because
  ///   - we can always back out exactly the same value that was applied to Q
  ///     because we store the (quantized) value that was used to compute it, 
  ///   - with large N, the pure Q part is computed and stored in high precision
  ///     so the impact of small (even single visit) updates can still be
  ///     capture and flow up the graph
  /// </summary>
  ushort siblingsQ;

  /// <summary>
  /// Fraction of Q to be contributed by the siblings Q.
  /// </summary>
  internal double SiblingsQFrac
  {
    readonly get => siblingsQFrac * (1.0 / 255.0);
    set => siblingsQFrac = (byte)Math.Round(value * 255.0);
  }

  /// <summary>
  /// Average siblings Q.
  /// </summary>
  internal double SiblingsQ
  {
    readonly get => (siblingsQ / 29752.0) - 1.1;
    set => siblingsQ = (ushort)Math.Round((Math.Clamp(value, -1.1, 1.1) + 1.1) * 29752.0);
  }



  //    public NodeIndex NodeHashSibling;

  /// <summary>
  /// Compact (2 byte) exponentially-weighted (~50-visit) estimate of the volatility of leaf values
  /// backed up through this node, measured as RMS deviation about the node's Q. Maintained during
  /// backup only when ParamsSearch.TrackLeafValueVolatility is enabled (otherwise stays zero).
  /// </summary>
  public RunningStdDevShort LeafValueVolatility;
  //public readonly short Unused1;
  //public readonly short Unused2;
  //public int NDrawByRepetition;

  /// <summary>
  /// Quantized fraction of this node's visits which terminated at a history-sensitive
  /// (repetition or 50-move rule) terminal draw edge anywhere beneath it.
  /// Maintained during backup as a running average mirroring D's plumbing, but stored
  /// in a single byte using STOCHASTIC ROUNDING: the stored grid value is an unbiased
  /// estimator of the true fraction (a deterministic round-to-nearest would freeze
  /// permanently once N exceeds ~255, since per-visit updates fall below half a grid
  /// step). Noise is ~ sqrt(movement/255): about +-0.01 while the true value is moving,
  /// far less once settled.
  /// Used to discount pseudotransposition blending donors whose value derives
  /// significantly from draws valid only for their own histories.
  /// </summary>
  private byte repDrawFractionByte;

  /// <summary>
  /// Compact (1 byte) exponentially-weighted (~32-visit) estimate of the TREND of leaf
  /// values backed up through this node - the signed mean innovation (incoming leaf value
  /// minus the node's Q at fold time). Positive: recent evidence keeps arriving above the
  /// node's estimate (Q likely to rise); negative: the reverse. First-moment companion to
  /// LeafValueVolatility, maintained under the same ParamsSearch.TrackLeafValueVolatility
  /// gate (otherwise stays zero).
  /// </summary>
  public RunningTrendByte QTrend;

  /// <summary>
  /// Node N (log-coded, see ProbeStamps.EncodeN0; 0 = never) at the time this node was last
  /// submitted to the external probe engine. Persists across root moves under graph reuse so
  /// that a reused graph is not re-probed every move; a node is re-probed only once N has grown
  /// by ParamsProbeGraft.ReprobeNGrowthFactor over this value.
  /// </summary>
  public byte ProbedN;

  /// <summary>
  /// Fraction of this node's visits which terminated at a history-sensitive
  /// (repetition/50-move) terminal draw edge beneath it (see backing field).
  /// </summary>
  public readonly double RepDrawFraction => repDrawFractionByte * (1.0 / 255.0);

  /// <summary>
  /// Applies a running-average update to RepDrawFraction with stochastic rounding.
  /// </summary>
  /// <param name="startN">Node N before this backup.</param>
  /// <param name="deltaN">Visits being applied.</param>
  /// <param name="deltaR">Sum over the visits of the per-visit indicator/fraction (in [0, deltaN]).</param>
  /// <param name="randUniform">A uniform random value in [0,1) used for the rounding decision.</param>
  internal void UpdateRepDrawFractionStochastic(int startN, int deltaN, double deltaR, double randUniform)
  {
    if (deltaN <= 0)
    {
      return;
    }

    double newFraction = (RepDrawFraction * startN + deltaR) / (startN + deltaN);
    double scaled = Math.Clamp(newFraction, 0, 1) * 255.0;
    int floor = (int)scaled;
    repDrawFractionByte = (byte)Math.Min(255, floor + ((scaled - floor) > randUniform ? 1 : 0));
  }

  /// <summary>
  /// Lock for multithreaded synchronization.
  /// </summary>
  private SpinLockByte LockField;

  /// <summary>
  /// A by-ref wrapper for the LockField (to prevent silent copies).
  /// </summary>
  public ref SpinLockByte LockRef => ref LockField;

  /// <summary>
  /// Probe "stamp" (experimental, see Search/ProbeGraft/ProbeStamps.cs): an external
  /// probe engine's evaluation of this node's position, quantized to 1/127 in Ceres Q units
  /// (node mover's perspective). Meaningful only when ProbeStampN != 0.
  /// </summary>
  public sbyte ProbeStampQ;

  /// <summary>
  /// Log-encoded node N at the time the probe stamp was taken: code = 1 + round(8 log2 n0)
  /// (n0 = 2^((code-1)/8), resolution ~9%). 0 = no stamp. The stamp's weight in a parent's view of
  /// this node fades as N grows beyond n0 (ProbeStamps.ProjectChildQ).
  /// </summary>
  public byte ProbeStampN;

  /// <summary>
  /// Mean weight per visit of all evaluations at or below this node, scaled by 8192 (0 = not set).
  /// Used only if ParamsSearch.EnableColdPosteriorBackup, see GNode.ColdPosterior.cs.
  /// </summary>
  internal ushort MeanWeightRaw;

  #endregion
}
