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
using System.Globalization;
using System.Numerics;
using System.Threading;

using Ceres.Base.Benchmarking;
using Ceres.Base.DataTypes;
using Ceres.Base.Threading;
using Ceres.Chess.EncodedPositions;
using Ceres.Chess.EncodedPositions.Basic;
using Ceres.Chess.LC0.Batches;
using Ceres.Chess.MoveGen;
using Ceres.Chess.MoveGen.Converters;
using Ceres.Chess.NetEvaluation.Batch;

#endregion

namespace Ceres.Chess.NNEvaluators;

/// <summary>
/// Evaluator which needs neither a neural network nor a GPU, for diagnostics and benchmarks
/// (such as measuring the CPU side of the search, or growing large graphs quickly).
///
/// Unlike NNEvaluatorRandom the outputs are coherent: the value is a smooth function of the position
/// (material plus piece-square terms) and the policy favors moves which improve it, so that the graphs
/// built have a shape (visit distribution, depth, transposition density) resembling those from real nets.
/// Outputs are a deterministic function of the position.
///
/// A device can be simulated by specifying a throughput and fixed latency per batch: batches from all
/// instances then queue for the one simulated device and results are withheld until it would have finished.
///
/// Requested by the network specification "SYNTHETIC:", optionally followed by options (see Settings),
/// for example "SYNTHETIC:|SHARP=3;NPS=100000". The device specification must be valid but has no effect.
/// </summary>
public class NNEvaluatorSynthetic : NNEvaluator
{
  /// <summary>
  /// Parameters of the evaluator.
  ///
  /// The defaults yield trees which resemble those of a real network (256x10). At 1.2 million visits the average depth
  /// is 17 for both, at 5 million it is 19 instead of 22. The average batch in a search of that size has 380 positions
  /// instead of 670, the difference being visits which collide. Making the policy sharper or the values more
  /// distinct increases the depth but also the collisions, so that batches become much smaller (and search slower).
  /// </summary>
  /// <param name="PolicySharpness">multiplier on policy logits (higher values yield more concentrated policies)</param>
  /// <param name="ValueScale">conversion from score in pawns to value, before squashing to the range -1 to 1
  /// (higher values make the better moves stand out more, yielding deeper graphs)</param>
  /// <param name="ValueNoise">magnitude of the unpredictable (position specific) part of the value, in pawns</param>
  /// <param name="PositionsPerSecond">throughput of the simulated device, or 0 for unlimited</param>
  /// <param name="BatchOverheadMicroseconds">fixed time per batch of the simulated device</param>
  public record Settings(float PolicySharpness = 6, float ValueScale = 0.03f, float ValueNoise = 1.5f,
                         double PositionsPerSecond = 0, double BatchOverheadMicroseconds = 200)
  {
    /// <summary>
    /// Returns settings specified by the options SHARP, SCALE, NOISE, NPS and OVERHEAD (all optional)
    /// of a network specification.
    /// </summary>
    public static Settings FromOptions(Dictionary<string, string> options)
    {
      double Option(string name, double defaultValue)
        => options != null && options.TryGetValue(name, out string value) ? double.Parse(value, CultureInfo.InvariantCulture)
                                                                          : defaultValue;

      Settings defaults = new();
      return new Settings((float)Option("SHARP", defaults.PolicySharpness),
                          (float)Option("SCALE", defaults.ValueScale),
                          (float)Option("NOISE", defaults.ValueNoise),
                          Option("NPS", defaults.PositionsPerSecond),
                          Option("OVERHEAD", defaults.BatchOverheadMicroseconds));
    }
  }


  const int NumPositionsPerThread = 32;
  const int MaxMoves = 128;

  static readonly float[] pieceValues = [0f, 1f, 3.2f, 0f, 5f, 3.1f, 9.5f, 0f];
  static readonly float[] pieceSquareTerms = BuildPieceSquareTerms();

  static readonly Lock deviceLock = new();
  static long deviceFreeTimestamp;

  readonly Settings settings;

  protected readonly CompressedPolicyVector[] policies = new CompressedPolicyVector[MaxPositions];
  protected readonly FP16[] winP = new FP16[MaxPositions];
  protected readonly FP16[] lossP = new FP16[MaxPositions];
  protected readonly FP16[] uncertaintyV = new FP16[MaxPositions];
  protected readonly FP16[] uncertaintyP = new FP16[MaxPositions];

  const int MaxPositions = 4096;

  public override InputTypes InputsRequired => InputTypes.Positions | InputTypes.Moves;
  public override bool IsWDL => true;
  public override bool HasM => false;
  public override bool HasUncertaintyV => true;
  public override bool HasUncertaintyP => true;
  public override bool HasAction => false;
  public override bool HasValueSecondary => false;
  public override int MaxBatchSize => MaxPositions;


  /// <summary>
  /// Constructor.
  /// </summary>
  /// <param name="settings">parameters, or null for the default ones</param>
  public NNEvaluatorSynthetic(Settings settings = null) => this.settings = settings ?? new Settings();


  static float[] BuildPieceSquareTerms()
  {
    // Indexed by [piece (0..7) * 64 + square from own side's point of view]:
    // a mild preference for central and advanced squares plus fixed pseudorandom variation.
    float[] terms = new float[8 * 64];
    ulong state = 0x9E3779B97F4A7C15UL;
    for (int piece = 1; piece < 8; piece++)
    {
      for (int square = 0; square < 64; square++)
      {
        int file = square % 8;
        int rank = square / 8;
        float centrality = 3.5f - Math.Max(Math.Abs(file - 3.5f), Math.Abs(rank - 3.5f));
        state = Mix(state + (ulong)(piece * 64 + square));
        float random = (float)(state >> 40) / (1 << 24) - 0.5f;
        float weight = piece == 7 ? -0.15f : 0.09f;
        terms[piece * 64 + square] = weight * centrality + (piece == 7 ? 0 : 0.02f * rank) + 0.35f * random;
      }
    }
    return terms;
  }


  static ulong Mix(ulong x)
  {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9UL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBUL;
    return x ^ (x >> 31);
  }


  /// <summary>
  /// Returns a pseudorandom value in [-1, 1) having a peaked (triangular) distribution.
  /// </summary>
  protected static float Noise(ulong hash)
  {
    ulong mixed = Mix(hash);
    return ((mixed & 0xFFFFFF) + ((mixed >> 32) & 0xFFFFFF)) * (1.0f / (1 << 24)) - 1.0f;
  }


  static float SideScore(in MGPosition pos, ulong sideMask, int squareFlip)
  {
    float score = 0;
    for (int piece = 1; piece < 8; piece++)
    {
      if (piece == 3)
      {
        continue; // en passant marker
      }

      ulong bits = ((piece & 1) != 0 ? pos.A : ~pos.A) & ((piece & 2) != 0 ? pos.B : ~pos.B)
                 & ((piece & 4) != 0 ? pos.C : ~pos.C) & sideMask;
      while (bits != 0)
      {
        int square = BitOperations.TrailingZeroCount(bits);
        score += pieceValues[piece] + pieceSquareTerms[piece * 64 + (square ^ squareFlip)];
        bits &= bits - 1;
      }
    }
    return score;
  }


  static int PieceAt(in MGPosition pos, int square)
    => (int)(((pos.A >> square) & 1) | (((pos.B >> square) & 1) << 1) | (((pos.C >> square) & 1) << 2));


  /// <summary>
  /// Sets the value output for a position (v in the range -1 to 1, from the perspective of the side to move).
  /// </summary>
  protected void SetValue(int index, float v, float drawP)
  {
    winP[index] = (FP16)(0.5f * (1 - drawP + v));
    lossP[index] = (FP16)(0.5f * (1 - drawP - v));
  }


  /// <summary>
  /// Computes all outputs for one position of the batch (called concurrently for different positions).
  /// </summary>
  protected virtual void EvaluatePosition(IEncodedPositionBatchFlat batch, int index)
  {
    ref readonly MGPosition pos = ref batch.Positions.Span[index];
    ulong hash = MGPositionHashing.Hash64(in pos).Hash; // (hashes supplied with a batch depend on how it was built)
    bool blackToMove = pos.BlackToMove;

    float whiteScore = SideScore(in pos, ~pos.D, 0);
    float blackScore = SideScore(in pos, pos.D, 56);
    float score = blackToMove ? blackScore - whiteScore : whiteScore - blackScore;
    float v = MathF.Tanh(settings.ValueScale * (score + settings.ValueNoise * Noise(hash)));
    float drawP = 0.55f * (1 - MathF.Abs(v));
    SetValue(index, v, drawP);
    uncertaintyV[index] = (FP16)0.1f;
    uncertaintyP[index] = (FP16)0.1f;

    MGMoveList moves = batch.Moves.Span[index];
    int numMoves = Math.Min(moves.NumMovesUsed, MaxMoves);
    Span<float> logits = stackalloc float[MaxMoves];
    Span<int> indices = stackalloc int[MaxMoves];
    int squareFlip = blackToMove ? 56 : 0;
    float maxLogit = float.MinValue;
    for (int i = 0; i < numMoves; i++)
    {
      MGMove move = moves.MovesArray[i];
      int from = move.FromSquareIndex;
      int to = move.ToSquareIndex;
      int piece = PieceAt(in pos, from);
      float captured = pieceValues[PieceAt(in pos, to)];
      float gain = pieceSquareTerms[piece * 64 + (to ^ squareFlip)] - pieceSquareTerms[piece * 64 + (from ^ squareFlip)];

      // Captures are attractive mainly when made by a less valuable piece.
      float captureTerm = captured == 0 ? 0 : 0.8f + 0.35f * (captured - 0.8f * pieceValues[piece]);
      ulong moveKey = (ulong)((piece << 12) | ((from ^ squareFlip) << 6) | (to ^ squareFlip));
      float persistent = Noise(moveKey * 0xD6E8FEB86659FD93UL);
      logits[i] = settings.PolicySharpness * (4.0f * gain + captureTerm + 1.6f * persistent + 1.4f * Noise(hash ^ (moveKey << 40)));
      maxLogit = MathF.Max(maxLogit, logits[i]);
      indices[i] = ConverterMGMoveEncodedMove.MGChessMoveToEncodedMove(move).IndexNeuralNet;
    }

    float sum = 0;
    for (int i = 0; i < numMoves; i++)
    {
      logits[i] = MathF.Exp(logits[i] - maxLogit);
      sum += logits[i];
    }
    for (int i = 0; i < numMoves; i++)
    {
      logits[i] /= sum;
    }

    Span<float> probabilities = logits.Slice(0, numMoves);
    probabilities.Sort(indices.Slice(0, numMoves), static (a, b) => b.CompareTo(a));
    policies[index] = default;
    CompressedPolicyVector.Initialize(ref policies[index], blackToMove ? SideType.Black : SideType.White,
                                      indices.Slice(0, numMoves), probabilities, alreadySorted: true);
  }


  protected override IPositionEvaluationBatch DoEvaluateIntoBuffers(IEncodedPositionBatchFlat positions, bool retrieveSupplementalResults = false)
  {
    int numPositions = positions.NumPos;
    long finishTimestamp = 0;
    if (settings.PositionsPerSecond > 0)
    {
      // Queue for the (single, first come first served) simulated device.
      double seconds = settings.BatchOverheadMicroseconds * 1e-6 + numPositions / settings.PositionsPerSecond;
      lock (deviceLock)
      {
        finishTimestamp = Math.Max(Stopwatch.GetTimestamp(), deviceFreeTimestamp) + (long)(seconds * Stopwatch.Frequency);
        deviceFreeTimestamp = finishTimestamp;
      }
    }

    ParallelUtils.For(0, numPositions, NumPositionsPerThread, i => EvaluatePosition(positions, i));

    if (finishTimestamp != 0)
    {
      WaitUntil(finishTimestamp);
    }

    return new PositionEvaluationBatch(IsWDL, HasM, HasUncertaintyV, HasUncertaintyP, HasAction, HasValueSecondary, HasState,
                                       numPositions, policies.AsMemory(0, numPositions), default,
                                       winP.AsMemory(0, numPositions), lossP.AsMemory(0, numPositions), default, default, default,
                                       uncertaintyV.AsMemory(0, numPositions), uncertaintyP.AsMemory(0, numPositions),
                                       default, default, new TimingStats());
  }


  static void WaitUntil(long timestamp)
  {
    while (true)
    {
      double remainingMilliseconds = (timestamp - Stopwatch.GetTimestamp()) * 1000.0 / Stopwatch.Frequency;
      if (remainingMilliseconds <= 0)
      {
        return;
      }
      else if (remainingMilliseconds > 1.3)
      {
        Thread.Sleep((int)(remainingMilliseconds - 0.3));
      }
      else
      {
        Thread.SpinWait(50);
      }
    }
  }


  public override bool IsEquivalentTo(NNEvaluator evaluator)
    => evaluator.GetType() == GetType() && ((NNEvaluatorSynthetic)evaluator).settings == settings;

  protected override void DoShutdown()
  {
  }
}
