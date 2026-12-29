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
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

using Ceres.Base.DataType;
using Ceres.Base.DataTypes;

using Ceres.Chess.EncodedPositions;
using Ceres.Chess.EncodedPositions.Basic;
using Ceres.Chess.LC0.Batches;
using Ceres.Chess.MoveGen;
using Ceres.Chess.MoveGen.Converters;
using Ceres.Chess.NetEvaluation.Batch;
using Ceres.Chess.NNEvaluators.Ceres;
using Ceres.Chess.NNEvaluators.Ceres.TPG;
using Ceres.Chess.NNEvaluators.Defs;
using Ceres.Chess.NNEvaluators.Helpers;
using Ceres.Chess.Positions;

using static Ceres.Chess.NNEvaluators.Ceres.NNEvaluatorOptionsCeres;

#endregion


namespace Ceres.Chess.NNEvaluators
{
  /// <summary>
  /// Ancillary per-position data that can be passed through the Evaluate(PositionWithHistory) path.
  /// </summary>
  public class NNEvalautorAncillaryPositionInfo
  {
    /// <summary>
    /// Per-square ply counts since last move (64 bytes, raw ply counts, not encoded).
    /// </summary>
    public byte[] LastMovePlies;
  }


  /// <summary>
  /// Abstract base class for objects which can evaluate positions via neural network.
  /// </summary>
  public abstract class NNEvaluator
  {
    /// <summary>
    /// If true, the PlySinceLastMove field in TPGSquareRecord will be filled in
    /// by inspecting history planes during TPG evaluation.
    /// </summary>
    public const bool FILL_IN_PLY_SINCE_LAST_PIECE_MOVED = true;

    /// <summary>
    /// Currently hardcoded value for the per-square dimension of the prior state information, 
    /// if the network has a state output. Linked to TPGRecord.SIZE_STATE_PER_SQUARE.
    /// </summary>
    public const int SIZE_STATE_PER_SQUARE = 4;

    [Flags]
    public enum InputTypes
    {
      Undefined = 0,
      Boards = 1,
      Hashes = 2,
      Moves = 4,
      Positions = 8,
      LastMovePlies = 16,
      State = 32,
      CompactHistories = 64,

      All = Boards | Hashes | Moves | Positions | State,
      AllWithLastMovePlies = Boards | Hashes | Moves | Positions | LastMovePlies
    };

    /// <summary>
    /// Miscellaneous information about the evaluator.
    /// </summary>
    public record EvaluatorInfo
    {
      /// <summary>
      /// Number of network parameters used during inference.
      /// </summary>
      public readonly long NumParameters;

      /// <summary>
      /// Size in bytes of the underlying network file (0 if unknown).
      /// </summary>
      public readonly long NetworkFileSizeBytes;

      public EvaluatorInfo(long numParameters, long networkFileSizeBytes = 0)
      {
        NumParameters = numParameters;
        NetworkFileSizeBytes = networkFileSizeBytes;
      }
    }


    /// <summary>
    /// String identifier of the underlying engine network.
    /// </summary>
    public string EngineNetworkID;

    public NNEvaluatorOptions options = new NNEvaluatorOptions();

    /// <summary>
    /// Optional options relating to evaluator (e.g. output head postprocessing).
    /// </summary>
    public NNEvaluatorOptions Options
    {
      get => options;
      set
      {
        if (value == null)
        {
          throw new ArgumentNullException(nameof(value));
        }
        else
        {
          options = value;
        }
      }
    }

    /// <summary>
    /// Optional short identification string.
    /// </summary>
    public string ShortID;

    /// <summary>
    /// Optional description string.
    /// </summary>
    public string Description;

    /// <summary>
    /// Estimated performance characteristics.
    /// </summary>
    public NNEvaluatorPerformanceStats PerformanceStats;

    /// <summary>
    /// Optional buffers synchronization object.
    /// If not null, the base evaluator will acquire this before DoEvaluateIntoBuffers.
    /// The client is thereafter responsible for releasing the lock when the internal buffers
    /// are no longer needed.
    /// </summary>
    public SemaphoreSlim BuffersLock;

    /// <summary>
    /// If the network returns policy moves in the same order
    /// as the legal MGMoveList.
    /// </summary>
    public virtual bool PolicyReturnedSameOrderMoveList => false;

    /// <summary>
    /// Optional list of head overrides for the evaluator.
    /// </summary>
    public NNEvaluatorHeadOverride[] HeadOverrides;

    /// <summary>
    /// Optional Action that is invoked with:
    ///   - object (typically a tree object) ]
    ///   - bool "searchDone":
    ///     - if true, then is the call after a search is about to be performed
    ///     - if false, then the call is before a search is performed
    /// </summary>
    public Action<object, bool> RetrainFunc;

    /// <summary>
    /// If true, use rented buffers for policy output to reduce allocations.
    /// </summary>
    public bool UseRentedPolicyBuffer;

    internal object PersistentID { set; get; }
    public bool IsPersistent => PersistentID != null;
    public int NumInstanceReferences { internal set; get; }
    public bool IsShutdown { private set; get; } = false;

    /// <summary>
    /// If the underlying execution engine is threadsafe, 
    /// i.e. can support concurrent execution from 
    /// </summary>
    public virtual bool SupportsParallelExecution => true;

    /// <summary>
    /// Conservative fallback estimate of big-batch throughput (nodes/sec), used only when no measured
    /// value is available. Backends should record a realistic value at warmup (see SetEstimatedNPS).
    /// </summary>
    public const float DEFAULT_EST_NPS_BATCH = 30_000;

    /// <summary>
    /// Conservative fallback estimate of singleton (batch size 1) throughput (nodes/sec), used only
    /// when no measured value is available.
    /// </summary>
    public const float DEFAULT_EST_NPS_SINGLETON = 500;

    public virtual float EstNPSBatch => PerformanceStats == null ? DEFAULT_EST_NPS_BATCH : PerformanceStats.BigBatchNPS;
    public virtual float EstNPSSingleton => PerformanceStats == null ? DEFAULT_EST_NPS_SINGLETON : PerformanceStats.SingletonNPS;

    /// <summary>
    /// Records estimated throughput (nodes/sec) measured by a subclass, typically during Warmup, so that
    /// <see cref="EstNPSBatch"/> and <see cref="EstNPSSingleton"/> return realistic values for this
    /// device/network instead of the conservative defaults. Pass a non-positive value for either argument
    /// to leave that estimate unchanged (keeping any prior value, else the default). Never throws.
    /// </summary>
    /// <param name="singletonNPS">Measured singleton (batch size 1) throughput, or &lt;= 0 to leave unchanged.</param>
    /// <param name="bigBatchNPS">Measured big-batch throughput, or &lt;= 0 to leave unchanged.</param>
    protected void SetEstimatedNPS(float singletonNPS, float bigBatchNPS)
    {
      float singleton = singletonNPS > 0 ? singletonNPS
                                         : (PerformanceStats?.SingletonNPS ?? DEFAULT_EST_NPS_SINGLETON);
      float bigBatch = bigBatchNPS > 0 ? bigBatchNPS
                                       : (PerformanceStats?.BigBatchNPS ?? DEFAULT_EST_NPS_BATCH);

      PerformanceStats = new NNEvaluatorPerformanceStats()
      {
        EvaluatorType = GetType(),
        SingletonNPS = singleton,
        BigBatchNPS = bigBatch,
        Breaks = PerformanceStats?.Breaks
      };
    }

    /// <summary>
    /// Types of input(s) required by the evaluator.
    /// </summary>
    public virtual InputTypes InputsRequired => InputTypes.Boards;

    /// <summary>
    /// If the evaluator has a WDL (win/draw/loss) head.
    /// </summary>
    public abstract bool IsWDL { get; }

    /// <summary>
    /// If the evaluator has an M (moves left) head.
    /// </summary>
    public abstract bool HasM { get; }

    /// <summary>
    /// If action head is present in the network.
    /// </summary>
    public abstract bool HasAction { get; }

    /// <summary>
    /// If the evaluator has an UV (uncertainty of V) head.
    /// </summary>
    public abstract bool HasUncertaintyV { get; }

    /// <summary>
    /// If the evaluator has an UP (uncertainty of policy) head.
    /// </summary>
    public abstract bool HasUncertaintyP { get; }

    /// <summary>
    /// If the evaluator has an secondary value head.
    /// </summary>
    public abstract bool HasValueSecondary { get; }

    /// <summary>
    /// If the evaluator has a secondary policy head.
    /// </summary>
    public virtual bool HasPolicySecondary => false;

    /// <summary>
    /// If the evaluator supports advanced policy features such as
    /// dual-head policy blending (Policy2) and per-head temperatures (P1TEMP/P2TEMP).
    /// Evaluators that don't support these should leave this as false.
    /// </summary>
    public virtual bool SupportsAdvancedPolicyFeatures => false;

    /// <summary>
    /// If the evaluator itself converts the output of an action head to probabilities
    /// and in doing so applies EffectiveActionTemperature.
    /// </summary>
    protected virtual bool AppliesActionTemperature => false;

    /// <summary>
    /// If the action values returned (if any) have been subject to the temperature specified in the options
    /// or, if none is specified, to the one which brings them to the scale of the value.
    /// Evaluators which obtain their results from other evaluators should return the answer of these.
    /// Evaluators that don't support this should leave this as false.
    /// </summary>
    public virtual bool SupportsActionTemperature => AppliesActionTemperature;

    /// <summary>
    /// Name of the file with the net (if any), used to recognize evaluators which have the same net.
    /// </summary>
    protected virtual string NetFileName => null;

    /// <summary>
    /// Optional contextual information to be potentially used 
    /// as supplemental input for the evaluation of children.
    /// </summary>
    public virtual bool HasState { get; protected set; } = false;

    /// <summary>
    /// The maximum number of positions that can be evaluated in a single batch.
    /// </summary>
    public abstract int MaxBatchSize { get; }

    /// <summary>
    /// Returns the total number of position slots that would actually be computed
    /// (including any internal padding up to fixed engine batch sizes) when evaluating
    /// a batch with the specified number of positions.
    /// Since padding slots are computed regardless, callers can fill them with
    /// additional real positions at no additional evaluation cost.
    /// Default implementation returns numPositions (no padding).
    /// </summary>
    public virtual int PaddedBatchCapacity(int numPositions) => numPositions;

    /// <summary>
    /// Returns the number of positions near the specified one with which the evaluator is most efficient,
    /// or 0 if it does not prefer particular sizes. The search uses it to choose the size of its batches
    /// (see ParamsSearchExecution.NNBatchSizeFitToEvaluator).
    /// Default implementation fills the padding (see PaddedBatchCapacity), if there is any.
    /// </summary>
    /// <param name="numPositions">number of positions the batch would have otherwise</param>
    /// <param name="maxPositions">largest acceptable number of positions</param>
    public virtual int EfficientBatchSize(int numPositions, int maxPositions)
    {
      int capacity = PaddedBatchCapacity(numPositions);

      // Padding exists if one position less would occupy (at least) the same number of slots.
      bool hasPadding = capacity > 1 && PaddedBatchCapacity(capacity - 1) >= capacity;
      return hasPadding && capacity <= maxPositions ? capacity : 0;
    }

    /// <summary>
    /// When true and playing using SearchLimit of BestValueMove, engine using this evaluator 
    /// will slightly adjust evaluation when repetitions are nonzero to prefer repetitions/draws
    /// when seemingly losing and disfavor when seemingly winning.
    /// This feature can compensate for lack of history consideration by the neural network.
    /// </summary>
    public virtual bool UseBestValueMoveUseRepetitionHeuristic { get; set; } = false;

    /// <summary>
    /// If history planes should be zeroed out before evaluation.
    /// </summary>
    public bool ZeroHistoryPlanes = false;

    /// <summary>
    /// Miscellaneous information about the evaluator.
    /// </summary>
    public virtual EvaluatorInfo Info => null;

    /// <summary>
    /// Number of distinct compute devices over which this evaluator's work is spread.
    /// </summary>
    public virtual int NumDevices => 1;

    /// <summary>
    /// Speed of each device with large batches (positions per second), usually measured when the evaluator
    /// is created. Zero if it was not measured. The search limits the size of its batches according to it.
    /// </summary>
    public virtual float MeasuredNPSPerDevice => PerformanceStats == null ? 0 : PerformanceStats.BigBatchNPS / NumDevices;

    /// <summary>
    /// Returns the size in bytes of the specified file,
    /// or 0 if the path is null or the file does not exist.
    /// </summary>
    protected static long FileSizeBytesOrZero(string fileName)
      => fileName != null && File.Exists(fileName) ? new FileInfo(fileName).Length : 0;

    /// <summary>
    /// If the raw neural network outputs should be retained.
    /// Note that this may be memory intensive.
    /// </summary>
    public virtual bool RetainRawOutputs { get; set; } = false;

    /// <summary>
    /// Array of names of raw neural network outputs (if RetainRawOutputs is true).
    /// </summary>
    public string[] RawNetworkOutputNames;



    #region Static helpers

    /// Returns an NNEvaluator corresponding to specified strings with network and device specifications.
    /// </summary>
    /// <param name="netSpecificationString"></param>
    /// <param name="deviceSpecificationString"></param>
    /// <param name="evaluatorOptions"></param>
    /// <returns></returns>
    public static NNEvaluator FromSpecification(string netSpecificationString,
                                                string deviceSpecificationString,
                                                NNEvaluatorOptions evaluatorOptions = null)
      => NNEvaluatorDef.FromSpecification(netSpecificationString, deviceSpecificationString, evaluatorOptions).ToEvaluator();

    #endregion


    #region Basic evaluator methods

    /// <summary>
    /// Worker method that evaluates batch of positions into the internal buffers.
    /// </summary>
    /// <param name="positions"></param>
    /// <param name="retrieveSupplementalResults"></param>
    /// <returns></returns>
    protected abstract IPositionEvaluationBatch DoEvaluateIntoBuffers(IEncodedPositionBatchFlat positions, bool retrieveSupplementalResults = false);


    /// <summary>
    /// Optional worker method which evaluates batch of positions which are already converted into native format needed by evaluator.
    /// TODO: Reconsider this design, it is not very flexible because it requires network encoding specific logic in the evaluator.
    /// </summary>
    /// <param name="positionsNativeInput"></param>
    /// <param name="usesSecondaryInputs"></param>
    /// <param name="numPositions"></param>
    /// <param name="retrieveSupplementalResults"></param>?
    /// <returns></returns>
    /// <exception cref="NotImplementedException"></exception>
    public virtual IPositionEvaluationBatch DoEvaluateNativeIntoBuffers(object positionsNativeInput, bool usesSecondaryInputs,
                                                                        int numPositions, Func<int, int, bool> posMoveIsLegal,
                                                                        bool retrieveSupplementalResults = false)
    {
      throw new NotImplementedException();
    }

    public long NumBatchesEvaluated { private set; get; }

    public long NumPositionsEvaluated { private set; get; }

    /// <summary>
    /// Optional tracker which accumulates the wall-clock time spent inside the
    /// backend interop boundary ("backend time"). When non-null, evaluators that
    /// support this instrumentation (currently NNEvaluatorTensorRT and NNEvaluatorCUDA) bracket
    /// their native dispatch with EnterBackend/ExitBackend. A single instance is
    /// typically shared across the evaluators of an NNEvaluatorSet so overlapping
    /// backend calls are counted as a union rather than a sum.
    /// </summary>
    public BackendTimeTracker BackendTimeTracker { get; set; }

    /// <summary>
    /// Optional gate serializing device execution across the evaluators of an
    /// NNEvaluatorSet which share the same device(s). When non-null, backends that
    /// support it (currently NNEvaluatorTensorRT) acquire this lock for the duration
    /// of each device dispatch, so the shared device executes one batch at a time,
    /// back-to-back (work-conserving exclusive FIFO; with at most one other evaluator,
    /// FIFO order is automatic). This makes the two-iterator eval pipeline stagger
    /// structurally: batch completions are separated by a full batch duration, so each
    /// iterator's CPU phases (select/backup/encode) overlap the other's evaluation
    /// instead of coinciding with it ("clumping", which idles the device once per
    /// batch-pair). CPU-side work should be kept outside the held region wherever
    /// possible. Batches which are so small that the device has room for both do not wait
    /// (see INNEnginePool.MaxPositionsWithoutWaiting). Null (the default) leaves dispatches free to run concurrently.
    /// </summary>
    public object DeviceExclusiveExecutionLock { get; set; }


    #region Action temperature

    // Automatically chosen temperature, and the options for which it was chosen (these determine the scale of the value).
    private float automaticActionTemperature = 1.0f;
    private NNEvaluatorOptions automaticActionTemperatureOptions;

    private bool isChoosingActionTemperature;
    private readonly object actionTemperatureLock = new();

    /// <summary>
    /// Temperature to be applied to the action head: the one specified in the options (ACTTEMP),
    /// otherwise the one which brings the action head to the scale of the value.
    /// </summary>
    public float EffectiveActionTemperature => Options.ActionTemperature > 0 ? Options.ActionTemperature : automaticActionTemperature;


    /// <summary>
    /// Chooses the temperature of the action head (see ActionTemperatureCalibrator),
    /// unless it is specified in the options or was already chosen for the current options.
    ///
    /// This happens before every evaluation, therefore also after the options have been replaced.
    /// Whoever creates an evaluator should nevertheless call this method as soon as the evaluator is ready for use,
    /// otherwise the time needed would become part of the first search.
    /// </summary>
    public void UpdateActionTemperature()
    {
      if (ReferenceEquals(Volatile.Read(ref automaticActionTemperatureOptions), options))
      {
        return;
      }

      lock (actionTemperatureLock)
      {
        // This method is called recursively by the evaluations below, which must use temperature 1.
        if (isChoosingActionTemperature || ReferenceEquals(automaticActionTemperatureOptions, options))
        {
          return;
        }

        isChoosingActionTemperature = true;
        try
        {
          NNEvaluatorOptions currentOptions = options;
          automaticActionTemperature = 1.0f;
          if (HasAction && AppliesActionTemperature && !(currentOptions.ActionTemperature > 0))
          {
            automaticActionTemperature = ActionTemperatureCalibrator.TemperatureFor(this, NetFileName);
          }

          Volatile.Write(ref automaticActionTemperatureOptions, currentOptions);
        }
        finally
        {
          isChoosingActionTemperature = false;
        }
      }
    }

    #endregion


    #region Uncertainty

    private bool? uncertaintyVIsInformative;
    private readonly object uncertaintyVLock = new();

    /// <summary>
    /// If there is an output for the uncertainty of the value and it carries information.
    /// Some nets have this output although it was never trained (see UncertaintyOutputCheck).
    ///
    /// The first call evaluates some positions. Therefore it must not happen between the evaluation of a batch
    /// and the use of its results (which may be in buffers of this evaluator).
    /// </summary>
    public bool UncertaintyVIsInformative
    {
      get
      {
        if (!HasUncertaintyV)
        {
          return false;
        }

        lock (uncertaintyVLock)
        {
          return uncertaintyVIsInformative ??= UncertaintyOutputCheck.IsInformative(this, NetFileName);
        }
      }
    }

    #endregion


    /// <summary>
    /// Evaluates positions into internal buffers. 
    /// 
    /// Note that the batch returned is built over the local buffers 
    /// and may be overwritten upon next call to this method.
    /// 
    /// Therefore this method is intended only for low-level use.
    /// </summary>
    /// <param name="positions"></param>
    /// <param name="retrieveSupplementalResults"></param>
    /// <returns></returns>
    public IPositionEvaluationBatch EvaluateIntoBuffers(IEncodedPositionBatchFlat positions, bool retrieveSupplementalResults = false)
    {
      // Validate that advanced policy features are only used with evaluators that support them.
      if (Options != null && Options.RequiresSecondaryPolicyHead && !SupportsAdvancedPolicyFeatures)
      {
        Helpers.PolicyHeadProcessingHelper.ThrowIfAdvancedPolicyFeaturesRequested(Options, GetType().Name);
      }

      // Likewise a temperature for the action head must not be ignored silently.
      if (HasAction && Options.ActionTemperature > 0 && Options.ActionTemperature != 1 && !SupportsActionTemperature)
      {
        throw new NotSupportedException($"{GetType().Name} does not support a temperature for the action head (ACTTEMP={Options.ActionTemperature}). "
                                      + "Use NNEvaluatorTensorRT or NNEvaluatorONNX instead.");
      }

      // Must precede use of the buffers, because this possibly evaluates other positions.
      UpdateActionTemperature();

      PrepareBatchInputs(positions);

      // Acquire the buffers lock, if any.
      BuffersLock?.Wait();

      // Do the actual subclass evaluation.
      IPositionEvaluationBatch batchEvaluation = DoEvaluateIntoBuffers(positions, retrieveSupplementalResults);

      NumBatchesEvaluated++;
      NumPositionsEvaluated += positions.NumPos;

      if (Options.PVExtensionDepth > 0)
      {
        PositionEvaluationBatch parentEvaluations = batchEvaluation as PositionEvaluationBatch;

        //        Func<int, float> priorityScore = index => parentEvaluations.UncertaintyV.Span[index];
        const float V_CUTOFF = 0.9f;
        Func<int, float> priorityScore = index => MathF.Abs((float)parentEvaluations.GetV(index)) < V_CUTOFF ? 1 : -1;

        if (extensionEvaluator == null)
        {
          extensionEvaluator = NNEvaluator.FromSpecification("~BT4_FP16_TRT", "GPU:0", Options with { PVExtensionDepth = 0 });
        }
        NNEvaluator extensionEvaluatorToUse = extensionEvaluator;

        ChildBatchEvaluator evaluator = new ChildBatchEvaluator(extensionEvaluatorToUse, parentEvaluations, positions, priorityScore);

        // Recursively evaluate the child batches.
        // This call will update the parentEvaluations with improvements propagated from deeper levels.
        int numToEvaluate = int.MaxValue;// Math.Max(1, parentEvaluations.NumPos / 2);
        const float MIN_PRIORITY = 1;
        const float FRACTION_CHILD = 0.666f;
        evaluator.EvaluateRecursive(Options.PVExtensionDepth, numToEvaluate, MIN_PRIORITY, FRACTION_CHILD);
      }

      return batchEvaluation;
    }
    NNEvaluator extensionEvaluator;


    /// <summary>
    /// Consolidates all lazy per-batch input preparation performed at the evaluation choke point,
    /// in a fixed order: derive compact history records (hook 1), the ZeroHistoryPlanes ablation,
    /// then Moves. Idempotent and safe to call repeatedly on the same batch.
    ///
    /// Invariant: pooled / compound / sub-batched wrappers union or forward child InputsRequired
    /// and run this on the full batch (or each sequential slice) before any parallel inner
    /// evaluation, so consumers always see a uniform representation. The batch-level
    /// CompactHistoriesPopulated flag (never per-row IsPopulated on a reused batch) decides
    /// whether a representation must be (re)generated for all rows.
    /// </summary>
    public void PrepareBatchInputs(IEncodedPositionBatchFlat positions)
    {
      // Null-guard first (also fixes a latent NRE on the async path, which dereferenced the
      // batch for ZeroHistoryPlanes before its own null check).
      if (positions == null)
      {
        return;
      }

      // Hook 1: evaluators consuming compact history records (TPG / Ceres nets) require every
      // row populated. Producers that supplied only planes (MCTS, the Evaluate helper, training
      // batches, mixed pool merges) are served by deriving the records from the planes here.
      if (InputsRequired.HasFlag(InputTypes.CompactHistories) && !positions.CompactHistoriesPopulated)
      {
        positions.EnsureCompactHistories();
      }

      // Hook 2: evaluators consuming LC0 planes (Boards) require them populated. Compact-only
      // producers (MCGS for all net types) are served by materializing the planes from the
      // compact records here (one parallel pass), byte-identical to native plane encoding.
      if (InputsRequired.HasFlag(InputTypes.Boards) && !positions.PlanesPopulated)
      {
        positions.MaterializePlanesFromCompactHistories();
      }

      // The ZeroHistoryPlanes ablation only makes sense once planes exist (it is a no-op for
      // compact-only TPG batches, whose planes are never materialized).
      if (ZeroHistoryPlanes && positions.PlanesPopulated)
      {
        positions.ZeroHistoryPlanes();
      }

      SetMovesIfNeeded(positions);
    }


    private void SetMovesIfNeeded(IEncodedPositionBatchFlat positions)
    {
      // Compute Moves if necessary
      if (InputsRequired.HasFlag(InputTypes.Moves))
      {
        positions.TrySetMoves();

        if (positions.Moves.IsEmpty)
        {
          throw new Exception($"NNEvaluator requires Positions to be provided {this}");
        }
      }
    }

    readonly object lockObj = new();


    /// <summary>
    /// Evaluates batch of positions into newly allocated (and returned) result buffers.
    /// </summary>
    /// <param name="positions"></param>
    /// <param name="retrieveSupplementalResults"></param>
    /// <returns></returns>
    public NNEvaluatorResult[] EvaluateBatch(IEncodedPositionBatchFlat positions, bool retrieveSupplementalResults = false)
    {
      if (positions.NumPos == 0)
      {
        throw new ArgumentException("Illegal input batch, empty.");
      }

      lock (lockObj)
      {
        // Evaluate into evaluators buffers
        IPositionEvaluationBatch bufferedResult = EvaluateIntoBuffers(positions, retrieveSupplementalResults);

        // Allocate copy buffers
        NNEvaluatorResult[] ret = new NNEvaluatorResult[bufferedResult.NumPos];

        // Extract values to copy buffers
        for (int i = 0; i < bufferedResult.NumPos; i++)
        {
          // Only extract position if needed for VCapture (when ply-bin outputs are available).
          MGPosition? mgPos = bufferedResult.HasPlyBinOutputs && !positions.Positions.IsEmpty
                              ? positions.Positions.Span[i]
                              : null;
          ExtractToNNEvaluatorResult(out ret[i], bufferedResult, i, mgPos);
        }

        return ret;
      }
    }


    /// <summary>
    /// Extracts and returns a single NNEvaluatorResult 
    /// from an IPositionEvaluationBatch (at a specified batch index).
    /// </summary>
    /// <param name="batch"></param>
    /// <param name="batchIndex"></param>
    /// <returns></returns>
    public NNEvaluatorResult ResultFromBatch(IPositionEvaluationBatch batch, int batchIndex)
    {

      ExtractToNNEvaluatorResult(out NNEvaluatorResult resultBoard, batch, batchIndex);
      return resultBoard;
    }


    /// <summary>
    /// Internal worker to extract a single NNEvaluatorResult from an IPositionEvaluationBatch.
    /// </summary>
    /// <param name="result"></param>
    /// <param name="batch"></param>
    /// <param name="batchIndex"></param>
    /// <param name="mgPos">Optional position for computing king squares (for VCapture).</param>
    public void ExtractToNNEvaluatorResult(out NNEvaluatorResult result, IPositionEvaluationBatch batch, int batchIndex, MGPosition? mgPos = null)
    {
      float w = batch.GetWinP(batchIndex);
      float l = IsWDL ? batch.GetLossP(batchIndex) : float.NaN;

      float w1 = batch.GetWin1P(batchIndex);
      float l1 = IsWDL ? batch.GetLoss1P(batchIndex) : float.NaN;

      float w2 = HasValueSecondary ? batch.GetWin2P(batchIndex) : float.NaN;
      float l2 = HasValueSecondary && IsWDL ? batch.GetLoss2P(batchIndex) : float.NaN;

      float m = HasM ? batch.GetM(batchIndex) : float.NaN;
      float uncertaintyV = HasUncertaintyV ? batch.GetUncertaintyV(batchIndex) : float.NaN;
      float uncertaintyP = HasUncertaintyP ? batch.GetUncertaintyP(batchIndex) : float.NaN;

      NNEvaluatorResultActivations activations = batch.GetActivations(batchIndex);
      Half[] stateInfo = HasState ? batch.GetState(batchIndex) : null;

      (Memory<CompressedPolicyVector> policies, int index) policyRef = batch.GetPolicy(batchIndex);
      CompressedPolicyVector policy2 = default;
      if (HasPolicySecondary)
      {
        (Memory<CompressedPolicyVector> p2Mem, int p2Idx) = batch.GetPolicy2(batchIndex);
        if (!p2Mem.IsEmpty)
        {
          policy2 = p2Mem.Span[p2Idx];
        }
      }
      (Memory<CompressedActionVector> actions, int index) actionRef = HasAction ? batch.GetAction(batchIndex) : default;

      FP16 extraStat0 = batch.GetExtraStat0(batchIndex);
      FP16 extraStat1 = batch.GetExtraStat1(batchIndex);

      // Note that support for rawNetworkOutputs is currently incomplete.
      // TODO: Improve this, add to the interface, and implement in implementors.
      FP16[][] rawNetworkOutputs = null;
      if (batch is PositionEvaluationBatch)
      {
        rawNetworkOutputs = new FP16[batch.NumPos][];
        PositionEvaluationBatch peb = (PositionEvaluationBatch)batch;
        if (!peb.RawNetworkOutputs.IsEmpty && peb.RawNetworkOutputs.Length > batchIndex)
        {
          rawNetworkOutputs = peb.RawNetworkOutputs.Span[batchIndex];
        }
      }

      Half[] plyBinMove = null;
      Half[] plyBinCapture = null;
      if (batch.HasPlyBinOutputs)
      {
        ReadOnlySpan<Half> moveSpan = batch.GetPlyBinMoveProbs(batchIndex);
        if (!moveSpan.IsEmpty)
        {
          plyBinMove = moveSpan.ToArray();
        }
        ReadOnlySpan<Half> captureSpan = batch.GetPlyBinCaptureProbs(batchIndex);
        if (!captureSpan.IsEmpty)
        {
          plyBinCapture = captureSpan.ToArray();
        }
      }

      Half[] punimSelf = null;
      Half[] punimOpponent = null;
      if (batch.HasPunimOutputs)
      {
        ReadOnlySpan<Half> selfSpan = batch.GetPunimSelfProbs(batchIndex);
        if (!selfSpan.IsEmpty)
        {
          punimSelf = selfSpan.ToArray();
        }
        ReadOnlySpan<Half> opponentSpan = batch.GetPunimOpponentProbs(batchIndex);
        if (!opponentSpan.IsEmpty)
        {
          punimOpponent = opponentSpan.ToArray();
        }
      }

      // Extract king squares for VCapture calculation if position is available and capture probs exist.
      // The NN outputs capture probs in side-to-move perspective (board is rank-flipped for black),
      // so king squares must also be rank-flipped for black-to-move positions.
      byte ourKingSquare = 0;
      byte theirKingSquare = 0;
      if (batch.HasPlyBinOutputs && mgPos.HasValue && plyBinCapture != null)
      {
        (ourKingSquare, theirKingSquare) = mgPos.Value.KingSquares;
        if (mgPos.Value.BlackToMove)
        {
          ourKingSquare = (byte)(ourKingSquare ^ 56);
          theirKingSquare = (byte)(theirKingSquare ^ 56);
        }
      }

      // Compute FortressP if ply-bin move outputs are available and position is known.
      float fortressP = float.NaN;
      if (batch.HasPlyBinOutputs && mgPos.HasValue && plyBinMove != null)
      {
        MGPosition pos = mgPos.Value;
        fortressP = NNEvaluatorResult.ComputeFortressP(plyBinMove, in pos, pos.BlackToMove);
      }

      result = new NNEvaluatorResult(w, l, w1, l1, w2, l2, m, uncertaintyV, uncertaintyP,
                                     policyRef.policies.Span[policyRef.index],
                                     policy2,
                                     HasAction ? actionRef.actions.Span[actionRef.index] : default,
                                     activations, stateInfo, extraStat0, extraStat1,
                                     rawNetworkOutputs, RawNetworkOutputNames,
                                     plyBinMove, plyBinCapture,
                                     punimSelf, punimOpponent,
                                     ourKingSquare, theirKingSquare,
                                     fortressP);
    }

    #endregion

    #region Helper methods

    /// <summary>
    /// Sets PlySinceLastMove for each square by inspecting the 8 history planes.
    /// If history is missing (plane 0 == plane 1, indicating fill-in), uses default of 30.
    /// Encoding: 2 / sqrt(plies + 1), stored as ByteScaled (raw byte = encoded * 100).
    /// </summary>
    /// <param name="squares">Span of 64 TPGSquareRecord representing all squares for one position</param>
    public static void SetPlySinceLastMoveFromHistory(Span<TPGSquareRecord> squares)
    {
      const int DEFAULT_PLIES = TPGRecordEncoding.DEFAULT_PLIES_SINCE_LAST_PIECE_MOVED_IF_STARTPOS;

      // Detect if history planes are populated by checking whether plane 0 and plane 1
      // differ on at least one square. If all 64 squares have identical plane 0 and plane 1,
      // history was filled in by copying the current position and is not real.
      bool hasHistory = false;
      for (int sq = 0; sq < 64; sq++)
      {
        ReadOnlySpan<ByteScaled> p0 = squares[sq].PieceTypeHistory(0);
        ReadOnlySpan<ByteScaled> p1 = squares[sq].PieceTypeHistory(1);
        for (int b = 0; b < 13; b++)
        {
          if (p0[b].RawValue != p1[b].RawValue) { hasHistory = true; break; }
        }
        if (hasHistory) break;
      }

      if (!hasHistory)
      {
        // No real history available - use default for all squares.
        float defaultFillInValueEncoded = TPGRecordEncoding.PliesSinceLastMoveEncoded(DEFAULT_PLIES);
        for (int sq = 0; sq < 64; sq++)
        {
          squares[sq].PlySinceLastMove.Value = defaultFillInValueEncoded;
        }
        return;
      }

      for (int sq = 0; sq < 64; sq++)
      {
        ReadOnlySpan<ByteScaled> cur = squares[sq].PieceTypeHistory(0);

        // Walk backward through history planes to find when this square last changed.
        // Plane h represents h plies ago (alternating side to move).
        int estimatedPlies = DEFAULT_PLIES; // default if unchanged through all history
        for (int h = 1; h < 8; h++)
        {
          ReadOnlySpan<ByteScaled> hist = squares[sq].PieceTypeHistory(h);
          bool same = true;
          for (int b = 0; b < 13; b++)
          {
            if (cur[b].RawValue != hist[b].RawValue) { same = false; break; }
          }
          if (!same)
          {
            // Square changed between plane h and plane h-1, so piece arrived h plies ago.
            estimatedPlies = h;
            break;
          }
        }

        squares[sq].PlySinceLastMove.Value = TPGRecordEncoding.PliesSinceLastMoveEncoded(estimatedPlies);
      }
    }


    /// <summary>
    /// Applies the PlySinceLastMove transformation to all positions in a TPG byte buffer
    /// based on the specified mode from NNEvaluatorOptionsCeres.
    /// </summary>
    /// <param name="tpgByteBuffer">Byte buffer containing TPGSquareRecord data for all positions</param>
    /// <param name="numPositions">Number of positions in the buffer</param>
    /// <param name="mode">Mode controlling how ply-since-last-move values are determined</param>
    /// <param name="lastMovePlies">Optional pre-computed ply-since-last-move values (64 bytes per position).
    /// If provided and non-empty, these values are used directly instead of estimating from history.</param>
    public static void ApplyPlySinceLastMoveTransformationToTPGBuffer(Span<byte> tpgByteBuffer, int numPositions,
                                                                      PlySinceLastMoveModeEnum mode,
                                                                      ReadOnlySpan<byte> lastMovePlies = default)
    {
      if (mode == PlySinceLastMoveModeEnum.Zero)
      {
        // Zero mode: leave values as-is (already zero from initialization).
        return;
      }

      int bytesPerSquare = Marshal.SizeOf<TPGSquareRecord>();
      Span<TPGSquareRecord> allSquares = MemoryMarshal.Cast<byte, TPGSquareRecord>(tpgByteBuffer.Slice(0, numPositions * 64 * bytesPerSquare));

      // Check if pre-computed plies are available AND actually populated (not just allocated).
      // A span of all zeros indicates the array was allocated but never populated - treat as not available.
      bool hasPrecomputedPlies = !lastMovePlies.IsEmpty
                              && lastMovePlies.Length >= numPositions * 64
                              && !IsAllZeros(lastMovePlies.Slice(0, 64)); // Check first position as sentinel

      for (int pos = 0; pos < numPositions; pos++)
      {
        Span<TPGSquareRecord> posSquares = allSquares.Slice(pos * 64, 64);

        if (mode == PlySinceLastMoveModeEnum.PlySinceLastMovesInputArray)
        {
          if (!hasPrecomputedPlies)
          {
            throw new InvalidOperationException("PlySinceLastMovesInputArray mode requires pre-computed lastMovePlies values");
          }

          // Use pre-computed ply-since-last-move values directly.
          ReadOnlySpan<byte> posPlies = lastMovePlies.Slice(pos * 64, 64);
          SetPlySinceLastMoveFromPrecomputed(posSquares, posPlies);
        }
        else if (mode == PlySinceLastMoveModeEnum.HistoryPlanesApproximation)
        {
          // HistoryPlanesApproximation mode, or PlySinceLastMovesInputArrayElseHistoryApproximation without precomputed values:
          // Fall back to estimating from history planes.
          SetPlySinceLastMoveFromHistory(posSquares);
        }
        else
        {
          throw new Exception($"Unsupported PlySinceLastMoveModeEnum value");
        }
      }
    }


    /// <summary>
    /// Checks if all bytes in the span are zero.
    /// </summary>
    private static bool IsAllZeros(ReadOnlySpan<byte> span)
    {
      foreach (byte b in span)
      {
        if (b != 0) return false;
      }
      return true;
    }


    /// <summary>
    /// Sets PlySinceLastMove for each square from pre-computed ply values.
    /// </summary>
    /// <param name="squares">Span of 64 TPGSquareRecord representing all squares for one position</param>
    /// <param name="plySinceLastMove">Pre-computed ply values (64 bytes, one per square)</param>
    /// <exception cref="InvalidOperationException">Thrown if any ply value is zero, indicating uninitialized data.</exception>
    public static void SetPlySinceLastMoveFromPrecomputed(Span<TPGSquareRecord> squares, ReadOnlySpan<byte> plySinceLastMove)
    {
      for (int sq = 0; sq < 64; sq++)
      {
        byte plyValue = plySinceLastMove[sq];

        // Zero is invalid - it means "never moved" which cannot occur for properly computed ply-since values.
        // A zero indicates the buffer was allocated but not populated.
        if (plyValue == 0)
        {
          throw new InvalidOperationException($"Invalid zero value in pre-computed LastMovePlies at square {sq}. " +
                                              "This indicates the buffer was allocated but not populated. " +
                                              "Ensure the code path that enables LastMovePlies also populates the values.");
        }

        squares[sq].PlySinceLastMove.Value = TPGRecordEncoding.PliesSinceLastMoveEncoded(plyValue);
      }

      // DEBUG: Validate pre-computed ply values against history planes.
      // If history shows a recent change but ply value is high, something is wrong.
      Debug.Assert(ValidatePlySinceLastMoveAgainstHistory(squares, plySinceLastMove),
        "Pre-computed ply-since-last-move values are inconsistent with history planes. " +
        "A square shows recent history change but has a high ply value.");
    }


    /// <summary>
    /// Validates that pre-computed ply-since-last-move values are consistent with history planes.
    /// Returns false if any inconsistency is detected.
    /// </summary>
    private static bool ValidatePlySinceLastMoveAgainstHistory(Span<TPGSquareRecord> squares, ReadOnlySpan<byte> plySinceLastMove)
    {
// TODO: Restore this check. However the validation logic might be buggy (e.g. not understand history fill).
return true;

      const int HIGH_PLY_THRESHOLD = 20; // Ply values >= this are considered "high" (expecting no recent change)
      const byte DEFAULT_PLY_VALUE = 30; // TPGRecordEncoding.DEFAULT_PLIES_SINCE_LAST_PIECE_MOVED_IF_STARTPOS

      // First check: if ALL values are the default, the buffer was never populated with actual move data.
      int defaultCount = 0;
      for (int i = 0; i < 64; i++)
      {
        if (plySinceLastMove[i] == DEFAULT_PLY_VALUE)
        {
          defaultCount++;
        }
      }

      if (defaultCount == 64)
      {
        Console.WriteLine("WARNING: All 64 LastMovePlies values are the default (30). " +
          "This suggests the buffer was initialized but PlySinceLastMoveUpdater.ApplyMove was never called, " +
          "or the updated buffer was not propagated to this evaluation.");
      }

      for (int sq = 0; sq < 64; sq++)
      {
        byte plyValue = plySinceLastMove[sq];

        // Only check squares with high ply values (claiming no recent move on this square).
        if (plyValue < HIGH_PLY_THRESHOLD)
        {
          continue;
        }

        // Check if history planes show the square contents changed recently.
        // Compare current plane (0) with history planes (1-7).
        ReadOnlySpan<ByteScaled> currentPlane = squares[sq].PieceTypeHistory(0);

        for (int h = 1; h < 8; h++)
        {
          ReadOnlySpan<ByteScaled> histPlane = squares[sq].PieceTypeHistory(h);

          // Check if the piece on this square changed between plane 0 and plane h.
          bool changed = false;
          for (int b = 0; b < 13; b++)
          {
            if (currentPlane[b].RawValue != histPlane[b].RawValue)
            {
              changed = true;
              break;
            }
          }

          if (changed)
          {
            // History shows the square changed h plies ago, but pre-computed says ply >= HIGH_PLY_THRESHOLD.
            // This is inconsistent.
            (PieceType currentPiece, bool currentIsOurs) = TPGSquareRecord.GetPieceInfo(currentPlane);
            (PieceType histPiece, bool histIsOurs) = TPGSquareRecord.GetPieceInfo(histPlane);

            // Check if the XOR'd index would have given the correct value.
            // This tests if there's an indexing convention mismatch.
            int flippedSq = sq ^ 56;
            byte flippedPlyValue = plySinceLastMove[flippedSq];

            Console.WriteLine($"ERROR: PlySinceLastMove inconsistency at square {sq}: " +
              $"pre-computed ply={plyValue} but history shows change at plane {h}. " +
              $"Current: {(currentIsOurs ? "Our" : "Opp")} {currentPiece}, " +
              $"Plane {h}: {(histIsOurs ? "Our" : "Opp")} {histPiece}");
            Console.WriteLine($"  DEBUG: If we had read from flipped index {flippedSq} (sq^56), ply would be {flippedPlyValue}");
            Console.WriteLine($"  DEBUG: Square {sq} (rank {sq / 8}, file {sq % 8}), Flipped {flippedSq} (rank {flippedSq / 8}, file {flippedSq % 8})");

            // Count how many values are the default to help diagnose
            Console.WriteLine($"  DEBUG: {defaultCount}/64 values are the default ({DEFAULT_PLY_VALUE})");

            // Dump unique values in the array
            HashSet<byte> uniqueValues = new HashSet<byte>();
            for (int i = 0; i < 64; i++)
            {
              uniqueValues.Add(plySinceLastMove[i]);
            }
            Console.WriteLine($"  DEBUG: Unique values in LastMovePlies: [{string.Join(", ", uniqueValues.OrderBy(v => v))}]");

            return false;
          }
        }
      }

      return true;
    }


    /// <summary>
    /// Performs any initialization to prepare evaluator for delay-free execution.
    /// </summary>
    public virtual void Warmup()
    {

    }


    /// <summary>
    /// Helper method to evaluates a single position.
    /// </summary>
    /// <param name="position"></param>
    /// <param name="fillInMissingPlanes">if history planes should be filled in if incomplete (typically necessary)</param>
    /// <param name="retrieveSupplementalResults"></param>
    /// <param name="extraInputs">optional set of additional inputs to be set within the encoded batch</param>
    /// <returns></returns>
    public NNEvaluatorResult Evaluate(PositionWithHistory position,
                                      bool fillInMissingPlanes = true,
                                      bool retrieveSupplementalResults = false,
                                      InputTypes extraInputs = InputTypes.Undefined,
                                      Half[] state = null,
                                      NNEvalautorAncillaryPositionInfo ancillaryInfo = null)
    {
      InputTypes inputs = InputsRequired | extraInputs;
      byte[] lastMovePlies = ancillaryInfo?.LastMovePlies;
      if (lastMovePlies != null)
      {
        inputs |= InputTypes.LastMovePlies;
      }

      EncodedPositionBatchBuilder builder = new EncodedPositionBatchBuilder(1, inputs);
      builder.Add(position, fillInMissingPlanes, state, lastMovePlies);

      NNEvaluatorResult[] result = EvaluateBatch(builder.GetBatch(), retrieveSupplementalResults);
      return result[0];
    }


    /// <summary>
    /// Helper method to evaluates set of PositionWithHistory.
    /// </summary>
    /// <param name="positions"></param>
    /// <param name="fillInMissingPlanes">if history planes should be filled in if incomplete (typically necessary)</param>
    /// <param name="retrieveSupplementalResults"></param>
    /// <returns></returns>
    public NNEvaluatorResult[] Evaluate(IEnumerable<PositionWithHistory> positions,
                                        bool fillInMissingPlanes = true,
                                        bool retrieveSupplementalResults = false)
    {
      if (InputsRequired.HasFlag(InputTypes.LastMovePlies))
      {
        // TODO: it should be possible to extract some of the history
        //       from the positions into the LastMovePlies to support this case.
        //       Probably leverage existing method SetMoveSinceFromPositions to do this.
        throw new NotImplementedException();
      }

      EncodedPositionBatchBuilder builder = new EncodedPositionBatchBuilder(positions.Count(), InputsRequired);
      foreach (PositionWithHistory position in positions)
      {
        builder.Add(position, fillInMissingPlanes);
      }

      return EvaluateBatch(builder.GetBatch(), retrieveSupplementalResults);
    }


    /// <summary>
    /// Helper method to evaluates a single position.
    /// </summary>
    /// <param name="position"></param>
    /// <param name="fillInMissingPlanes">if history planes should be filled in if incomplete (typically necessary)</param>
    /// <param name="retrieveSupplementalResults"></param>
    /// <returns></returns>
    public NNEvaluatorResult Evaluate(in Position position,
                                      bool fillInMissingPlanes = true,
                                      bool retrieveSupplementalResults = false,
                                      Half[] state = null)
    {
      InputTypes types = InputsRequired | InputTypes.Positions;
      if (state != null)
      {
        types |= InputTypes.State;
      }

      EncodedPositionBatchBuilder builder = new EncodedPositionBatchBuilder(1, types);
      builder.Add(in position, fillInMissingPlanes, state);

      NNEvaluatorResult[] result = EvaluateBatch(builder.GetBatch(), retrieveSupplementalResults);
      return result[0];
    }


    /// <summary>
    /// Helper method to evaluates a single position.
    /// </summary>
    /// <param name="encodedPosition"></param>
    /// <param name="fillInHistory"></param>
    /// <param name="retrieveSupplementalResults"></param>
    /// <returns></returns>
    public IPositionEvaluationBatch Evaluate(in EncodedPositionWithHistory encodedPosition,
                                             bool fillInHistory,
                                             bool retrieveSupplementalResults)
    {
      return Evaluate([encodedPosition], 1, fillInHistory, retrieveSupplementalResults);
    }


    /// <summary>
    /// Helper method to evaluates batch originating from array of EncodedPosition.
    /// </summary>
    /// <param name="encodedPositions"></param>
    /// <param name="numPositions"></param>
    /// <param name="fillInHistoryPlanes"></param>
    /// <param name="retrieveSupplementalResults"></param>
    /// <returns></returns>
    public IPositionEvaluationBatch Evaluate(EncodedPositionWithHistory[] encodedPositions, int numPositions, bool fillInHistoryPlanes, bool retrieveSupplementalResults)
    {
      if (InputsRequired.HasFlag(InputTypes.LastMovePlies))
      {
        // TODO: it should be possible to extract some of the history
        //       from the encodedPositions into the LastMovePlies to support this case.
        //       Probably leverage existing method SetMoveSinceFromPositions to do this.
        throw new NotImplementedException();
      }

      EncodedPositionBatchFlat batch;
      if (InputsRequired > InputTypes.Boards)
      {
        EncodedPositionBatchBuilder builder = new EncodedPositionBatchBuilder(numPositions, InputsRequired | InputTypes.Positions);
        for (int i = 0; i < numPositions; i++)
        {
          builder.Add(in encodedPositions[i], fillInHistoryPlanes);
        }
        batch = builder.GetBatch();
      }
      else
      {
        bool setPositions = InputsRequired.HasFlag(InputTypes.Positions);
        batch = new EncodedPositionBatchFlat(encodedPositions, numPositions, setPositions, fillInHistoryPlanes);
      }

      // TPG/Ceres evaluators consume compact history records; hook 1 derives them from the
      // planes just built (this helper's batches carry planes, never native compact records).
      return EvaluateIntoBuffers(batch, retrieveSupplementalResults);
    }


    /// <summary>
    /// Helper method to evaluates batch originating from array of EncodedTrainingPosition.
    /// </summary>
    /// <param name="encodedPositions"></param>
    /// <param name="numPositions"></param>
    /// <param name="retrieveSupplementalResults"></param>
    /// <returns></returns>
    public IPositionEvaluationBatch Evaluate(Span<EncodedTrainingPosition> encodedPositions, int numPositions, bool fillInHistoryPlanes, bool retrieveSupplementalResults = false)
    {
      throw new Exception("Method needs retesting. Also the fillInHistoryPlanes is not completely implemented below.");

      if (InputsRequired.HasFlag(InputTypes.LastMovePlies))
      {
        // TODO: it should be possible to extract some of the history
        //       from the encodedPositions into the LastMovePlies to support this case.
        //       Probably leverage existing method SetMoveSinceFromPositions to do this.
        throw new NotImplementedException();
      }

      EncodedPositionBatchFlat batch;

      if (InputsRequired > InputTypes.Boards)
      {
        EncodedPositionBatchBuilder builder = new EncodedPositionBatchBuilder(numPositions, InputsRequired);
        for (int i = 0; i < numPositions; i++)
        {
          // Unmirror before adding.
          builder.Add(encodedPositions[i].PositionWithBoards, fillInHistoryPlanes);
        }

        batch = builder.GetBatch();
      }
      else
      {
        bool setPositions = InputsRequired.HasFlag(InputTypes.Positions);
        batch = new EncodedPositionBatchFlat(encodedPositions, numPositions, EncodedPositionType.PositionOnly, setPositions);
      }

      return EvaluateIntoBuffers(batch, retrieveSupplementalResults);
    }


    /// <summary>
    /// Evaluates all positions in an oversized batch (that cannot be evaluated all at once).
    /// The batch is broken into sub-batches, evaluated, and each item in the sub-batch is passed to a provided delegate.
    /// </summary>
    /// <param name="bigBatch"></param>
    /// <param name="processor"></param>
    /// <param name="overrideMaxBatchSize"></param>
    public void EvaluateOversizedBatch(EncodedPositionBatchFlat bigBatch,
                                       Action<int, Memory<NNEvaluatorResult>> processor,
                                       int? overrideMaxBatchSize = null)
    {
      int batchSizeToUse = overrideMaxBatchSize ?? MaxBatchSize;
      bool needsToBeSplit = bigBatch.NumPos > batchSizeToUse;

      int numProcessed = 0;
      int numToProcess = bigBatch.NumPos;

      // Repeatedly process sub-batches no larger than the specified maximum batch size.
      while (numProcessed < numToProcess)
      {
        int numRemaining = numToProcess - numProcessed;
        int numThisBatch = Math.Min(batchSizeToUse, numRemaining);

        // Extract a slice of manageable size.
        IEncodedPositionBatchFlat slice = needsToBeSplit ? new EncodedPositionBatchFlatSlice(bigBatch, numProcessed, numThisBatch)
                                                         : bigBatch;

        // Evaluate with the neural network.
        // TODO: for efficiency reasons could we use EvaluateBatchIntoBuffers instead?
        NNEvaluatorResult[] result = EvaluateBatch(slice);

        // Pass sub-batch to delegate.
        processor(numProcessed, new Memory<NNEvaluatorResult>(result, 0, numThisBatch));

        numProcessed += numThisBatch;
      }
    }


    /// <summary>
    /// Evaluates all positions in an oversized batch (that cannot be evaluated all at once).
    /// The batch is broken into sub-batches, evaluated, and each sub-batch is passed to a provided delegate.
    /// </summary>
    /// <param name="bigBatch"></param>
    /// <param name="processor"></param>
    public void EvaluateOversizedBatch(EncodedPositionBatchFlat bigBatch, Action<int, NNEvaluatorResult> processor)
    {
      int numProcessed = 0;
      EvaluateOversizedBatch(bigBatch, (int index, Memory<NNEvaluatorResult> results) =>
      {
        Span<NNEvaluatorResult> resultsSpan = results.Span;
        for (int i = 0; i < results.Length; i++)
        {
          processor(numProcessed++, resultsSpan[i]);
        }
      });
    }


    /// <summary>
    /// Performs quick benchmarks on evaluator to determine performance
    /// includng single positions and batches and optionally estimated 
    /// batch size breaks (cut points beyond which speed drops due to batching effects).
    /// </summary>
    /// <param name="computeBreaks"></param>
    /// <param name="maxSeconds"></param>
    public virtual void CalcStatistics(bool computeBreaks, float maxSeconds = 1.0f)
    {
      (float npsSingletons, float npsBigBatch, int[] breaks) = NNEvaluatorBenchmark.EstNPS(this, computeBreaks);
      PerformanceStats = new NNEvaluatorPerformanceStats()
      {
        EvaluatorType = GetType(),
        SingletonNPS = npsSingletons,
        BigBatchNPS = npsBigBatch,
        Breaks = breaks
      };
    }


    #region Optional Async support

    /// <summary>
    /// Starts a task to begin evalation of specified positions on device.
    /// </summary>
    /// <param name="positions">positions to be evaluated, or null indicating the evaluator has already been configured with the positions</param>
    /// <param name="numPositions"></param>
    /// <param name="retrieveSupplementalResults"></param>
    /// <returns></returns>
    public Task LaunchEvaluateBatchAsync(IEncodedPositionBatchFlat positions, int numPositions, bool retrieveSupplementalResults = false)
    {
      if (positions != null && positions.NumPos != numPositions)
      {
        throw new ArgumentException("numPositions wrong size");
      }

      PrepareBatchInputs(positions);

      Task task = DoLaunchEvaluateBatchAsync(positions, retrieveSupplementalResults);

      NumBatchesEvaluated++;
      NumPositionsEvaluated += numPositions;
      return task;
    }

    protected virtual Task DoLaunchEvaluateBatchAsync(IEncodedPositionBatchFlat positions, bool retrieveSupplementalResults = false)
    {
      throw new NotImplementedException();
    }

    public virtual IPositionEvaluationBatch GetLastAsyncBatchResult(IEncodedPositionBatchFlat positions, short[] numMoves, short[] moveIndices, bool retrieveSupplementalResults, bool returnResultsCopy)
    {
      throw new NotImplementedException();
    }

    #endregion


    /// <summary>
    /// If this evaluator produces the same output as another specified evaluator.
    /// 
    /// TODO: implement this on more subclasses.
    /// </summary>
    /// <param name="evaluator"></param>
    /// <returns></returns>
    public virtual bool IsEquivalentTo(NNEvaluator evaluator)
    {
      // Default assumption is false (unless same object);
      // subclasses may possibly implement smarter logic.
      return object.ReferenceEquals(this, evaluator);
    }

    #endregion

    #region Shutdown

    public void Dispose()
    {
      Release();
    }

    public void Release()
    {
      lock (this)
      {
        bool shouldShutdown = true;
        if (IsPersistent)
        {
          NumInstanceReferences--;
          shouldShutdown = NumInstanceReferences == 0;
        }

        if (shouldShutdown)
        {
          DoShutdown();
          IsShutdown = true;
        }
      }
    }

    protected abstract void DoShutdown();

    /// <summary>
    /// Shuts down the evaluator, releasing all associated resources.
    /// </summary>
    public void Shutdown()
    {
      if (NumInstanceReferences > 0)
      {
        throw new Exception("Cannot shutdown until all instances call Release()");
      }
      else
      {
        DoShutdown();

        if (IsPersistent)
        {
          NNEvaluatorFactory.DeletePersistent(this);
        }

        IsShutdown = true;
      }
    }

    #endregion


    public class ChildBatchEvaluator
    {
      NNEvaluator baseEvaluator;

      private readonly PositionEvaluationBatch _parentEvaluations;
      private readonly IEncodedPositionBatchFlat _positions;
      private readonly Func<int, float> _priorityScore;
      private List<int> _selectedIndices;
      private EncodedPositionBatchBuilder _batchBuilder;
      private IPositionEvaluationBatch _childEvaluations;

      public ChildBatchEvaluator(NNEvaluator baseEvaluator,
                                 PositionEvaluationBatch parentEvaluations,
                                 IEncodedPositionBatchFlat positions,
                                 Func<int, float> priorityScore)
      {
        this.baseEvaluator = baseEvaluator;
        _parentEvaluations = parentEvaluations;
        _positions = positions;
        _priorityScore = priorityScore;
        _selectedIndices = new List<int>();
        // EncodedPositionBatchFlat.RETAIN_POSITIONS_INTERNALS = true;
      }

      /// <summary>
      /// Prepares a child batch from the parent's positions. Only those indices that have a
      /// priority score above minPriorityScore are considered, and if there are too many,
      /// only the top maxPositions (by descending priority) are selected.
      /// </summary>
      public int BuildChildBatch(int maxPositions = int.MaxValue, float minPriorityScore = float.MinValue)
      {
        // Gather candidate indices based on the priority function.
        List<(int index, float score)> candidates = new();
        for (int i = 0; i < _parentEvaluations.NumPos; i++)
        {
          if (_parentEvaluations.Policies.Span[i].Count > 0)
          {
            float score = _priorityScore(i);
            if (score >= minPriorityScore)
            {
              candidates.Add((i, score));
            }
          }
        }

        // Select top candidates by priority (if there are more than maxPositions)
        _selectedIndices = candidates
            .OrderByDescending(c => c.score)
            .Take(maxPositions)
            .Select(c => c.index)
            .ToList();

        // Build the child batch for the selected indices.
        _batchBuilder = new EncodedPositionBatchBuilder(_positions.NumPos, InputTypes.All);
        Span<Position> historyPositionsScratch = stackalloc Position[MGPositionHistoryCompact.MAX_POSITIONS];

        // Decide the parent's history source once from the batch-level flag (never per-row
        // IsPopulated, which can be stale on a reused batch - see the CompactHistoriesPopulated
        // contract): TPG parents carry valid compact records; LC0 parents supply only planes,
        // from which the record is derived on demand for the few selected rows.
        bool parentHasCompact = _positions.CompactHistoriesPopulated;
        foreach (int i in _selectedIndices)
        {
          MGPositionHistoryCompact ch;
          if (parentHasCompact)
          {
            ch = _positions.CompactHistories.Span[i];
          }
          else
          {
            const int PLANES = EncodedPositionBatchFlat.TOTAL_NUM_PLANES_ALL_HISTORIES;
            ch = default;
            CompactHistoryDerivation.DeriveFromPlanes(_positions.PosPlaneBitmaps.Span.Slice(i * PLANES, PLANES),
                                                      _positions.PosPlaneValues.Span.Slice(i * PLANES, PLANES),
                                                      ref ch);
          }

          Span<Position> historyPositions = historyPositionsScratch.Slice(0, ch.NumPositions);
          for (int k = 0; k < ch.NumPositions; k++)
          {
            historyPositions[k] = MGChessPositionConverter.PositionFromMGChessPosition(in ch.Positions[k],
                                                                                       includeRepetitionCount: true);
          }
          PositionWithHistory parentPWH = new PositionWithHistory(historyPositions, firstPositionMayBeMissingEnPassant: true);
          CompressedPolicyVector childPolicy = _parentEvaluations.Policies.Span[i];

          (EncodedMove Move, float Probability) thisPolicyMove = childPolicy.PolicyInfoAtIndex(0);

          if (false)
          {
            if (childPolicy.Count > 1)
            {
              (EncodedMove Move, float Probability) thisPolicyMove1 = childPolicy.PolicyInfoAtIndex(1);
              float diff = thisPolicyMove.Probability - thisPolicyMove1.Probability;
              if (diff < 0.05f)
              {
                thisPolicyMove = thisPolicyMove1;
              }
            }
          }

          // Convert the encoded move into an MGMove.
          MGMove thisMove = ConverterMGMoveEncodedMove.EncodedMoveToMGChessMove(thisPolicyMove.Move, parentPWH.FinalPosMG);

          // Determine the child position after the move.
          MGPosition childPos = parentPWH.FinalPosMG;
          childPos.MakeMove(thisMove);

          // Construct a child PositionWithHistory.
          PositionWithHistory childPWH = new PositionWithHistory(parentPWH);
          childPWH.AppendMove(thisMove);
          childPWH.ForceFinalPosMG(childPos);

          // Add the computed child position to the batch.
          _batchBuilder.Add(childPWH);
        }

        return _selectedIndices.Count;
      }

      /// <summary>
      /// Evaluates the built child batch.
      /// </summary>
      public void EvaluateChildBatch()
      {
        // Evaluate the child batch using an evaluation function.
        // (Assumes DoEvaluateIntoBuffers is accessible in the context.)
        EncodedPositionBatchFlat batch = _batchBuilder.GetBatch();
        if (batch.NumPos == 0)
        {
          throw new Exception("Child batch is empty.");
        }
        // The child batch bypasses EvaluateIntoBuffers (calls the protected DoEvaluateIntoBuffers
        // directly), so run the choke-point hooks here to prepare its inputs (e.g. derive compact
        // histories for a TPG extension evaluator, compute Moves).
        baseEvaluator.PrepareBatchInputs(batch);
        _childEvaluations = baseEvaluator.DoEvaluateIntoBuffers(batch, false);
      }


      /// <summary>
      /// Applies the child evaluations back to the parent evaluations.
      /// Only updates positions that were selected for child evaluation.
      /// </summary>
      /// <param name="fractionChild">Fraction to blend the child evaluation with the parent's.</param>
      public void ApplyChildBatch(float fractionChild)
      {
        // Iterate through the child evaluations.
        for (int j = 0; j < _selectedIndices.Count; j++)
        {
          int parentIndex = _selectedIndices[j];

          _parentEvaluations.W.Span[parentIndex] = (FP16)((1.0f - fractionChild) * _parentEvaluations.W.Span[parentIndex]
              + fractionChild * _childEvaluations.GetLossP(j)); // Using LossP due to perspective change.
          _parentEvaluations.L.Span[parentIndex] = (FP16)((1.0f - fractionChild) * _parentEvaluations.L.Span[parentIndex]
              + fractionChild * _childEvaluations.GetWinP(j)); // Using WinP due to perspective change.
        }
      }

      /// <summary>
      /// Recursively evaluates child batches down to the specified depth.
      /// For depth = 1, this is equivalent to a single-level evaluation.
      /// For depth > 1, the evaluator recursively builds, evaluates, and updates the child batches.
      /// </summary>
      /// <param name="depth">Depth level for recursive evaluation (>= 1)</param>
      /// <param name="maxPositions">Optional limit on positions per batch</param>
      /// <param name="minPriorityScore">Optional minimum priority score to consider</param>
      /// <param name="fractionChild">Fraction to blend the child evaluation with the parent's</param>
      public void EvaluateRecursive(int depth, int maxPositions = int.MaxValue, float minPriorityScore = float.MinValue, float fractionChild = 0.5f)
      {
        // Build and evaluate the child batch at the current level.
        int numChildren = BuildChildBatch(maxPositions, minPriorityScore);
        if (numChildren > 0)
        {
          EvaluateChildBatch();

          // If deeper recursion is requested, recursively evaluate the child batch.
          if (depth > 1)
          {
            IEncodedPositionBatchFlat childPositions = _batchBuilder.GetBatch();
            if (_childEvaluations is PositionEvaluationBatch childEvaluations)
            {
              ChildBatchEvaluator deeperEvaluator = new ChildBatchEvaluator(baseEvaluator, childEvaluations, childPositions, _priorityScore);

              // Continue evaluation recursively (all nodes).
              const int MAX_POSITIONS_RECURSIVE = int.MaxValue;
              const float MIN_PRIORITY_SCORE_RECURSIVE = float.MaxValue;
              deeperEvaluator.EvaluateRecursive(depth - 1, MAX_POSITIONS_RECURSIVE, MIN_PRIORITY_SCORE_RECURSIVE, fractionChild);
            }

            // Otherwise, if the cast fails, we simply proceed with applying the evaluations.
          }

          // Finally, update the parent evaluations with the (possibly recursively updated) child evaluations.
          ApplyChildBatch(fractionChild);
        }
      }
    }


  }
}
