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
using System.Numerics.Tensors;
using System.Threading.Tasks;
using System.Runtime.CompilerServices;

using Ceres.Base.OperatingSystem;
using Ceres.Base.DataTypes;
using Ceres.Base.Threading;
using Ceres.Base.Benchmarking;
using Ceres.Chess.EncodedPositions;
using Ceres.Chess.NetEvaluation.Batch;
using Chess.Ceres.NNEvaluators;
using Ceres.Chess.NNEvaluators.Internals;
using Ceres.Chess.LC0.Batches;
using Ceres.Chess.LC0.NNFiles;
using Ceres.Chess.MoveGen;
using Ceres.Chess.EncodedPositions.Basic;
using Ceres.Chess.MoveGen.Converters;
using Ceres.Chess.NNBackends.CUDA;

#endregion

namespace Ceres.Chess.NNEvaluators.CUDA
{
  /// <summary>
  /// NNEvaluator subclass which uses direct C# to CUDA to process LC0 networks
  /// (implementation based heavily on LC0 CUDA backends).
  /// </summary>
  public class NNEvaluatorCUDA : NNEvaluator
  {
    // TODO: Try to make this work. Currently 
    /// <summary>
    /// If the weights memory on GPU should be shared between two evaluators
    /// (created using the referenceEvaluator argument in the constructor)
    /// thereby reducing GPU memory consumption on the order of 25%.
    /// </summary>
    const bool TRY_SHARE_EVALUATORS = true;


    /// <summary>
    /// Index of GPU on which evaluation runs.
    /// </summary>
    public readonly int GPUID;


    /// <summary>
    /// Optional reference evaluator from which weights can be reused.
    /// </summary>
    public readonly NNEvaluatorCUDA ReferenceEvaluator;


    /// <summary>
    /// If Win/Draw/Loss head is present in the network.
    /// </summary>
    public override bool IsWDL => isWDL;


    /// <summary>
    /// If Moves-left head is present in the network.
    /// </summary>
    public override bool HasM => hasM;

    /// <summary>
    /// If Uncertainty of V  head is present in the network.
    /// </summary>
    public override bool HasUncertaintyV => false;

    /// <summary>
    /// If Uncertainty of policy head is present in the network.
    /// </summary>
    public override bool HasUncertaintyP => false;

    /// <summary>
    /// If action head is present in the network.
    /// </summary>
    public override bool HasAction => false;

    /// <summary>
    /// If the evaluator has an secondary value head.
    /// </summary>
    public override bool HasValueSecondary => false;

    /// <summary>
    /// If the network returns policy moves in the same order
    /// as the legal MGMoveList.
    /// </summary>
    public override bool PolicyReturnedSameOrderMoveList => true;


    readonly bool isWDL;
    readonly bool hasM;
    readonly int maxBatchSize;

    /// <summary>
    /// Types of input(s) required by the evaluator.
    /// </summary>
#if DEBUG
    public override InputTypes InputsRequired => InputTypes.Boards | InputTypes.Moves | InputTypes.Positions;
#else
    public override InputTypes InputsRequired => InputTypes.Boards | InputTypes.Moves;
#endif   

    CompressedPolicyVector[] policies;
    FP16[] l;
    FP16[] w;
    FP16[] m;

    /// <summary>
    /// Underlying neural network evaluator used.
    /// </summary>
    public readonly NNBackendLC0_CUDA Evaluator;

    static int numInstancesEverCreated = 0;

    int instanceNumber;

    #region Constructors 

    public NNEvaluatorCUDA(NNWeightsFileLC0 net, int gpuID,
                               int maxBatchSize = NNBackendLC0_CUDA.DEFAULT_MAX_BATCH_SIZE,
                               bool saveActivations = false,
                               NNEvaluatorPrecision precision = NNEvaluatorPrecision.FP16,
                               bool dumpTimings = false,
                               bool enableCUDAGraphs = true,
                               int graphBatchSizeDivisor = 1,
                               NNEvaluatorCUDA referenceEvaluator = null)
    {
      if (precision != NNEvaluatorPrecision.FP16)
      {
        throw new ArgumentException(nameof(precision), "Implementation restriction: only FP16 supported");
      }

      this.maxBatchSize = maxBatchSize;
      ReferenceEvaluator = referenceEvaluator;

      instanceNumber = numInstancesEverCreated++;

      if (!SoftwareManager.IsCUDAInstalled)
      {
        throw new Exception("GPU hardware with CUDA installation is required but not found.");
      }

      GPUID = gpuID;

      // Record net characteristics      
      isWDL = net.IsWDL;
      hasM = net.HasMovesLeft;

      // Allocate space for outputs
      policies = new CompressedPolicyVector[maxBatchSize];
      w = new FP16[maxBatchSize];
      l = isWDL ? new FP16[maxBatchSize] : null;
      m = hasM ? new FP16[maxBatchSize] : null;

      Evaluator = new NNBackendLC0_CUDA(gpuID, net, saveActivations, maxBatchSize,
                                        dumpTimings, enableCUDAGraphs, graphBatchSizeDivisor,
                                        TRY_SHARE_EVALUATORS ? ReferenceEvaluator?.Evaluator : null);

      // Warm up and measure realistic throughput so EstNPSBatch / EstNPSSingleton reflect this
      // device + network rather than the conservative defaults.
      Warmup();
    }


    /// <summary>
    /// Performs warmup and records a realistic throughput estimate (singleton and big-batch NPS) by
    /// running the standard performance benchmark. Best-effort: any failure leaves the default NPS
    /// estimates in place and must not prevent the evaluator from being used.
    /// </summary>
    public override void Warmup()
    {
      try
      {
        CalcStatistics(computeBreaks: false);
      }
      catch (Exception exc)
      {
        Console.WriteLine($"Warning: NNEvaluatorCUDA warmup/NPS estimation failed, using default estimates. {exc.Message}");
      }
    }


    /// <summary>
    /// Constructor when only one GPU is requested.
    /// </summary>
    /// <param name="networkID"></param>
    /// <param name="gpuID"></param>
    /// <param name="maxBatchSize"></param>
    /// <param name="saveActivations"></param>
    /// <param name="precision"></param>
    /// <param name="dumpTimings"></param>
    /// <param name="enableCUDAGraphs"></param>
    /// <param name="graphBatchSizeDivisor"></param>
    /// <param name="referenceEvaluator"></param>
    public NNEvaluatorCUDA(string networkID,
                               int gpuID = 0,
                               int maxBatchSize = NNBackendLC0_CUDA.DEFAULT_MAX_BATCH_SIZE,
                               bool saveActivations = false,
                               NNEvaluatorPrecision precision = NNEvaluatorPrecision.FP16,
                               bool dumpTimings = false,
                               bool enableCUDAGraphs = true,
                               int graphBatchSizeDivisor = 1,
                               NNEvaluatorCUDA referenceEvaluator = null)
      : this(NNWeightsFileLC0.LookupOrDownload(networkID), gpuID, maxBatchSize, saveActivations, precision, dumpTimings,
                                               enableCUDAGraphs, graphBatchSizeDivisor, referenceEvaluator)
    {
    }

    /// <summary>
    /// The maximum number of positions that can be evaluated in a single batch.
    /// </summary>
    public override int MaxBatchSize => maxBatchSize;

    /// <summary>
    /// Lazily computed backing value for Info, and the object guarding its initialization.
    /// </summary>
    EvaluatorInfo infoCached;
    readonly object infoCachedLockObj = new();

    /// <summary>
    /// Miscellaneous information about the evaluator (network file size used to gate batch sizing).
    ///
    /// </summary>
    public override EvaluatorInfo Info
    {
      get
      {
        string netFileName = Evaluator?.Net?.FileName;
        if (netFileName == null)
        {
          // Network file not resolvable (possibly not yet constructed); report unknown size
          // without caching, so a later call can still pick up the real value.
          return new EvaluatorInfo(0);
        }

        lock (infoCachedLockObj)
        {
          return infoCached ??= new EvaluatorInfo(0, FileSizeBytesOrZero(netFileName));
        }
      }
    }


    #endregion

    /// <summary>
    /// If this evaluator produces the same output as another specified evaluator.
    /// </summary>
    /// <param name="evaluator"></param>
    /// <returns></returns>
    public override bool IsEquivalentTo(NNEvaluator evaluator) => EngineNetworkID == evaluator.EngineNetworkID;


    public void StartEvaluateIntoBuffers(IEncodedPositionBatchFlat positions, int numPositions, bool retrieveSupplementalResults = false)
    {
      if (retrieveSupplementalResults && !Evaluator.SaveActivations)
      {
        throw new Exception("retrieveSupplementalResults requires that the evaluator was created with the saveActivations parameter true.");
      }

      // Prepare inputs for NN evaluation (unless not provided, indincating this is already complete)
      if (positions != null)
      {
        if (numPositions != positions.NumPos)
        {
          throw new ArgumentException(nameof(numPositions));
        }

        PrepareInputPositions(positions);
      }

      // Actually do the NN evaluation. Bracket the (blocking) GPU forward pass as "backend time"
      // for utilization measurement; EvaluateNN runs the kernels and synchronizes the stream, so
      // this interval is the device-busy time. The managed input encoding (PrepareInputPositions)
      // above is intentionally outside the timed region.
      BackendTimeTracker tracker = BackendTimeTracker;
      tracker?.EnterBackend();
      try
      {
        Evaluator.EvaluateNN(numPositions);
      }
      finally
      {
        tracker?.ExitBackend();
      }

      NNEvaluatorStats.UpdateStatsForBatch(GPUID, numPositions);
    }

    protected override IPositionEvaluationBatch DoEvaluateIntoBuffers(IEncodedPositionBatchFlat positions, bool retrieveSupplementalResults = false)
    {
      StartEvaluateIntoBuffers(positions, positions.NumPos, retrieveSupplementalResults);
      const bool COPY_RESULTS = false;
      return GetPostprocessedBatch(positions, null, null, retrieveSupplementalResults, COPY_RESULTS);
    }


    IPositionEvaluationBatch GetPostprocessedBatch(IEncodedPositionBatchFlat positions, short[] numMoves, short[] moveIndices, bool retrieveSupplementalResults, bool copyResults)
    {
      Evaluator.ExtractActivations(positions.NumPos);

      if (ParallelUtils.CalcMaxParallelism(positions.NumPos, NUM_POSITIONS_PER_THREAD_OUTPUT) == 1)
      {
        PrepareOutputPositions(positions, numMoves, moveIndices, 0, positions.NumPos);
      }
      else
      {
        PrepareOutputPositionsParallel(positions, numMoves, moveIndices);
      }

      NNEvaluatorResultActivations[] activations = null;
      if (retrieveSupplementalResults)
      {
        throw new NotImplementedException();
#if NOT
        float[,] rawActivations = Evaluator.inputOutput.OutputValueHeadFC2;
        activations = new NNEvaluatorResultActivations[positions.NumPos];
        for (int i = 0; i < activations.Length; i++)
        {
          activations[i] = new NNEvaluatorResultActivations(i, null, rawActivations);
        }
#endif
      }

      return new PositionEvaluationBatch(IsWDL, HasM, HasUncertaintyV, HasUncertaintyP,
                                         HasAction, HasValueSecondary, HasState,
                                         positions.NumPos, policies, null, w, l, default, default, m, default,
                                         default, default, activations, new TimingStats(), default, default, copyResults);
    }


    // Separate method so that the closure is not allocated in the usual (serial) case.
    void PrepareOutputPositionsParallel(IEncodedPositionBatchFlat positions, short[] numMoves, short[] moveIndices)
      => ParallelUtils.ForRange(0, positions.NumPos, NUM_POSITIONS_PER_THREAD_OUTPUT,
                                (rangeStart, rangeEnd) => PrepareOutputPositions(positions, numMoves, moveIndices, rangeStart, rangeEnd));


    #region Optional Async support

    protected override Task DoLaunchEvaluateBatchAsync(IEncodedPositionBatchFlat positions, bool retrieveSupplementalResults = false)
    {
      Evaluator.InputsCopyToDeviceFinished.Reset();
      return Task.Run(() =>
      {
        try
        {
          int numPos = positions == null ? numPreparedPositions : positions.NumPos;
          StartEvaluateIntoBuffers(positions, numPos, retrieveSupplementalResults);
        }
        catch (Exception ex)
        {
          Console.WriteLine("Exception in DoLaunchEvaluateBatchAsync " + ex);
          Console.WriteLine(ex.StackTrace);
        }
      });
    }

    public override IPositionEvaluationBatch GetLastAsyncBatchResult(IEncodedPositionBatchFlat positions,
                                                                     short[] numMoves,
                                                                     short[] moveIndices,
                                                                     bool retrieveSupplementalResults,
                                                                     bool makeCopyOfResults)
    {
      return GetPostprocessedBatch(positions, numMoves, moveIndices, retrieveSupplementalResults, makeCopyOfResults);
    }

    #endregion


    // Use multiple threads only for very large batches. Between batches the threads of the pool go to sleep
    // while the device is busy, and waking them typically takes on the order of 200 microseconds,
    // compared to well below 1 microsecond per position for the actual work (on a single thread).
    const int NUM_POSITIONS_PER_THREAD_INPUT = 2048;
    const int NUM_POSITIONS_PER_THREAD_OUTPUT = 768;

    static bool haveWarnedMoveOverflow = false;

    int numPreparedPositions;
    public void PrepareInputPositions(IEncodedPositionBatchFlat batch)
    {
      if (batch.NumPos > MaxBatchSize)
      {
        throw new ArgumentOutOfRangeException(nameof(batch), $"batch.NumPos is too large, max {MaxBatchSize} versus actual {batch.NumPos}");
      }

      numPreparedPositions = batch.NumPos;

      int numPlanes = NNBackendInputOutput.NUM_INPUT_PLANES;
      Span<ulong> masksSource = batch.PosPlaneBitmaps.Span.Slice(0, batch.NumPos * numPlanes);
      Span<ulong> masksDest = Evaluator.inputOutput.InputBoardMasks.AsSpan().Slice(0, batch.NumPos * numPlanes);
      masksSource.CopyTo(masksDest);

      if (ParallelUtils.CalcMaxParallelism(batch.NumPos, NUM_POSITIONS_PER_THREAD_INPUT) == 1)
      {
        PrepareInputPositionsRange(batch, 0, batch.NumPos);
      }
      else
      {
        PrepareInputPositionsParallel(batch);
      }
    }


    // Separate method so that the closure is not allocated in the usual (serial) case.
    void PrepareInputPositionsParallel(IEncodedPositionBatchFlat batch)
      => ParallelUtils.ForRange(0, batch.NumPos, NUM_POSITIONS_PER_THREAD_INPUT,
                                (rangeStart, rangeEnd) => PrepareInputPositionsRange(batch, rangeStart, rangeEnd));


    /// <summary>
    /// Prepares inputs (except for the plane masks) for a range of positions.
    /// </summary>
    void PrepareInputPositionsRange(IEncodedPositionBatchFlat batch, int rangeStart, int rangeEnd)
    {
      Span<MGMoveList> movesSpan = batch.Moves.Span;
      Span<byte> valuesSource = batch.PosPlaneValues.Span;
      Span<float> valuesDest = Evaluator.inputOutput.InputBoardValues.AsSpan();

      // Widen the plane values (byte) into the float input buffer for this whole range at once.
      int valuesStart = rangeStart * NNBackendInputOutput.NUM_INPUT_PLANES;
      int valuesCount = (rangeEnd - rangeStart) * NNBackendInputOutput.NUM_INPUT_PLANES;
      TensorPrimitives.ConvertChecked<byte, float>(valuesSource.Slice(valuesStart, valuesCount),
                                                   valuesDest.Slice(valuesStart, valuesCount));

      for (int i = rangeStart; i < rangeEnd; i++)
      {
        // Determine legal move list
        MGMoveList movesLegal = movesSpan[i];
#if NOT
        MGMoveList movesLegal;
        if (movesSpan.Length <= i)
        {
          movesLegal = new MGMoveList();
          MGMoveGen.GenerateMoves(in batch.Positions[i], movesLegal);
        }
        else
        {
          movesLegal = movesSpan[i];
        }
#endif

        // Note that rarely there might be more legal moves than we can fit in our buffer;
        // in this case we just silently ignore some
        // TODO: consider if this could cause missing good moves, if we could prioritize somehow
        if (movesLegal.NumMovesUsed > NNBackendInputOutput.MAX_MOVES && !haveWarnedMoveOverflow)
        {
          Console.WriteLine($"Warning: moves overflow, {movesLegal.NumMovesUsed} legal moves in position exceeds Ceres max of {NNBackendInputOutput.MAX_MOVES}, truncating.");
          haveWarnedMoveOverflow = true;
        }

        int numMoves = Math.Min(NNBackendInputOutput.MAX_MOVES, movesLegal.NumMovesUsed);

        Span<short> moveIndicesSpan = Evaluator.inputOutput.InputMoveIndices.AsSpan();

        Evaluator.inputOutput.InputNumMovesUsed[i] = (short)numMoves;
        int baseOffsetMoves = NNBackendInputOutput.MAX_MOVES * i;

        // Handle the white/black conditions separately for performance reasons.
        bool isBlack = movesLegal.MovesArray[0].BlackToMove;
        if (isBlack)
        {
          for (int m = 0; m < numMoves; m++)
          {
            EncodedMove moveVal = ConverterMGMoveEncodedMove.MGChessMoveToEncodedMoveBlack(movesLegal.MovesArray[m]);
            moveIndicesSpan[baseOffsetMoves + m] = (short)moveVal.IndexNeuralNet;
          }
        }
        else
        {
          for (int m = 0; m < numMoves; m++)
          {
            EncodedMove moveVal = ConverterMGMoveEncodedMove.MGChessMoveToEncodedMoveWhite(movesLegal.MovesArray[m]);
            moveIndicesSpan[baseOffsetMoves + m] = (short)moveVal.IndexNeuralNet;
          }
        }
      }
    }


    [SkipLocalsInit]
    private void PrepareOutputPositions(IEncodedPositionBatchFlat positions, short[] numMovesArray, short[] moveIndices, int startPos, int endPos)
    {
      // TODO: Improve performance of softmax.
      //       Or use AVX (https://github.com/reyoung/avx_mathfun)

      NNBackendInputOutput io = Evaluator.inputOutput;

      Span<float> policiesMasked = io.OutputPolicyHeadMasked.AsSpan();
      Span<short> moveIndicesSpan = moveIndices != null ? moveIndices.AsSpan() : io.InputMoveIndices.AsSpan();
      Span<short> numMovesSpan = numMovesArray != null ? numMovesArray.AsSpan() : io.InputNumMovesUsed.AsSpan();

      Span<FP16> mlhSpan = Evaluator.mlhOutputBuffer.AsSpan();
      Span<FP16> wdlOutputBuffer = Evaluator.wdlOutputBuffer.AsSpan();

      // Allocated outside the loop, because memory from stackalloc is released only at end of the method.
      Span<PolicyVectorCompressedInitializerFromProbs.ProbEntry> probsBuffer
          = stackalloc PolicyVectorCompressedInitializerFromProbs.ProbEntry[NNBackendInputOutput.MAX_MOVES];

      for (int i = startPos; i < endPos; i++)
      {
        if (IsWDL)
        {
          int valueOffset = i * (IsWDL ? 3 : 1);

          // ...........................................................................
          float win = wdlOutputBuffer[valueOffset + 0];
          float draw = wdlOutputBuffer[valueOffset + 1];
          float loss = wdlOutputBuffer[valueOffset + 2];

          float max = MathF.Max(MathF.Max(win, draw), loss);

          win = MathF.Exp(win - max);
          draw = MathF.Exp(draw - max);
          loss = MathF.Exp(loss - max);

          float sum = win + draw + loss;
          if (float.IsNaN(sum))
          {
            throw new Exception($"Neural network backend returned NaN value head from evaluator {this}");
          }

          win /= sum;
          loss /= sum;

          w[i] = (FP16)win;
          l[i] = (FP16)loss;
        }
        else
        {
          w[i] = wdlOutputBuffer[i];
        }

        if (HasM)
        {
          m[i] = mlhSpan[i];
        }

        int numMoves = numMovesSpan[i];

        if (numMoves > 0)
        {
          int numMovesToSave = Math.Min(CompressedPolicyVector.NUM_MOVE_SLOTS, numMoves);

          int moveBaseOffset = NNBackendInputOutput.MAX_MOVES * i;

          // We need to sort here to make sure the highest P are in the first NUM_MOVE_SLOTS
          Span<PolicyVectorCompressedInitializerFromProbs.ProbEntry> probs = probsBuffer.Slice(0, numMoves);
          unsafe
          {
            for (int j = 0; j < numMoves; j++)
            {
              short moveCode = moveIndicesSpan[moveBaseOffset + j];
              float p = policiesMasked[moveBaseOffset + j];
              if (float.IsNaN(p))
              {
                throw new Exception($"Neural network backend return NaN in policy head from evaluator {this}");
              }

              probs[j] = new PolicyVectorCompressedInitializerFromProbs.ProbEntry(moveCode, p);
            }
          }

          SideType side = positions.Positions.IsEmpty ? SideType.White : positions.Positions.Span[i].SideToMove;
          PolicyVectorCompressedInitializerFromProbs.InitializeFromLogitProbsArray(ref policies[i], side, numMoves, numMovesToSave, probs);
        }
      }
    }

    protected override void DoShutdown()
    {
      Evaluator.Dispose();
    }


    public override string ToString()
    {
      return $"<NNEvaluatorCUDA {Evaluator}>";
    }

  }

}
