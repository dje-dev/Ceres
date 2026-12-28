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
using System.IO;
using System.Linq;
using System.Text.Json;
using Ceres.Base.Misc.ONNX;
using Ceres.Chess.EncodedPositions;
using Ceres.Chess.EncodedPositions.Basic;
using Ceres.Chess.LC0.Batches;
using Ceres.Chess.MoveGen;
using Ceres.Chess.MoveGen.Converters;
using Ceres.Chess.NetEvaluation.Batch;
using Ceres.Chess.NNBackends.CNET;
using Ceres.Chess.Positions;

#endregion

namespace Ceres.Chess.NNEvaluators;

/// <summary>
/// Finds the temperature which brings the action head of a net to the scale of the value used by the search.
///
/// The value may be a blend of two value heads, each with a temperature of its own (see NNEvaluatorOptionsCeres),
/// whereas the action head is a direct output of the net. How the two scales relate depends on the net and on how its
/// action head was trained: with default options the best temperature was about 1.0 for C3-768-30, 0.9 for a 256x10 net
/// and 0.6 for C1-512-35. It cannot be derived from the options alone, therefore it is measured:
/// positions from games are evaluated, as well as the positions after their most likely moves,
/// and the temperature is chosen for which the action head best predicts the value after the move.
/// </summary>
public static class ActionTemperatureCalibrator
{
  /// <summary>
  /// Number of moves per position (the most likely ones) for which the position after the move is evaluated.
  /// </summary>
  const int MaxMovesPerPosition = 8;

  const int MaxBatchSize = 512;

  /// <summary>
  /// Range of possible temperatures.
  /// </summary>
  const double MinTemperature = 0.3;
  const double MaxTemperature = 3.0;

  readonly record struct Sample(double Weight, double W, double D, double L, double Value);

  /// <summary>
  /// Temperatures already determined in this process. Tournaments create many evaluators for the same net.
  /// The options are part of the key because they determine the scale of the value.
  /// </summary>
  static readonly Dictionary<(Type, string, DateTime, NNEvaluatorOptions), float> temperatures = new();


  /// <summary>
  /// Returns the best temperature for the action head of an evaluator (which currently must apply temperature 1).
  /// </summary>
  /// <param name="evaluator"></param>
  /// <param name="netFileName">file with the net, or null if not known</param>
  /// <returns></returns>
  public static float TemperatureFor(NNEvaluator evaluator, string netFileName)
  {
    lock (temperatures)
    {
      bool isKnownFile = File.Exists(netFileName);
      (Type, string, DateTime, NNEvaluatorOptions) key = (evaluator.GetType(), netFileName, isKnownFile ? File.GetLastWriteTimeUtc(netFileName) : default, evaluator.Options);
      if (!isKnownFile || !temperatures.TryGetValue(key, out float temperature))
      {
        if (isKnownFile && IsCalibratedByConverter(netFileName, evaluator.Options))
        {
          return temperatures[key] = 1.0f;
        }

        List<Sample> samples = CollectSamples(evaluator);
        temperature = samples.Count == 0 ? 1.0f : (float)Math.Round(BestTemperature(samples), 2);
        Console.WriteLine($"Action head temperature {temperature:F2} for {Path.GetFileName(netFileName)} (automatic, option ACTTEMP overrides)");
        if (isKnownFile)
        {
          temperatures[key] = temperature;
        }
      }

      return temperature;
    }
  }


  /// <summary>
  /// If the converter of the net has already calibrated the action head for the value settings used here.
  /// If so it has changed the weights, and the file has a note with these settings:
  /// an ONNX file in its metadata, a .cnet file in its header.
  /// </summary>
  static bool IsCalibratedByConverter(string netFileName, NNEvaluatorOptions options)
  {
    try
    {
      string certificate = netFileName.EndsWith(CNETFile.EXTENSION, StringComparison.OrdinalIgnoreCase)
                         ? new CNETFile(netFileName).ActionCalibration
                         : ONNXHelpers.ReadMetadataValue(netFileName, "action_calibration");
      if (certificate == null)
      {
        return false;
      }

      using JsonDocument document = JsonDocument.Parse(certificate);
      float Certified(string name) => document.RootElement.GetProperty(name).GetSingle();
      (float V1, float Fraction2, float V2) settings = (Certified("v1temp"), Certified("v2frac"), Certified("v2temp"));

      // The converter knows no temperatures which depend on the uncertainty.
      if (settings == (options.ValueHead1Temperature, options.FractionValueHead2, options.ValueHead2Temperature)
       && options.Value1UncertaintyTemperatureScalingFactor == 0
       && options.Value2UncertaintyTemperatureScalingFactor == 0)
      {
        Console.WriteLine($"Action head calibrated by the converter, {Certified("positions"):N0} positions");
        return true;
      }

      Console.WriteLine($"Action head was calibrated by the converter for other value settings (V1TEMP={settings.V1}, "
                      + $"V2FRAC={settings.Fraction2}, V2TEMP={settings.V2}, no scaling by uncertainty), therefore again:");
    }
    catch (Exception e)
    {
      // No reason not to use the net.
      Console.WriteLine($"Cannot read from {Path.GetFileName(netFileName)} if its action head is calibrated: {e.Message}");
    }

    return false;
  }


  /// <summary>
  /// Evaluates the calibration positions and the positions after their most likely moves.
  /// </summary>
  static List<Sample> CollectSamples(NNEvaluator evaluator)
  {
    PositionWithHistory[] positions = CalibrationFENs.Select(fen => PositionWithHistory.FromPosition(Position.FromFEN(fen + " 0 1"))).ToArray();

    byte[] plies = PliesSinceLastMoveUnknown();

    List<PositionWithHistory> positionsAfterMove = new();
    List<byte[]> pliesAfterMove = new();
    List<Sample> samples = new();
    MGMoveList replies = new();
    Evaluate(evaluator, positions, positionIndex => plies, (positionIndex, results, resultIndex) =>
    {
      (Memory<CompressedPolicyVector> policies, int policyIndex) = results.GetPolicy(resultIndex);
      (Memory<CompressedActionVector> actions, int actionIndex) = results.GetAction(resultIndex);

      // Moves are sorted by policy, the most likely ones first, and the action values have the same order.
      int moveIndex = 0;
      foreach ((EncodedMove move, float probability) in policies.Span[policyIndex].ProbabilitySummary().Take(MaxMovesPerPosition))
      {
        MGMove moveMG = ConverterMGMoveEncodedMove.EncodedMoveToMGChessMove(move, positions[positionIndex].FinalPosMG);
        PositionWithHistory positionAfterMove = new(positions[positionIndex]);
        positionAfterMove.AppendMove(moveMG);

        // The net is never asked about positions in which the game is over.
        MGMoveGen.GenerateMoves(positionAfterMove.FinalPosMG, replies);
        CompressedActionVector actionValues = actions.Span[actionIndex];
        double w = (double)actionValues[moveIndex].W;
        double l = (double)actionValues[moveIndex].L;
        if (replies.NumMovesUsed > 0 && !double.IsNaN(w + l))
        {
          positionsAfterMove.Add(positionAfterMove);
          pliesAfterMove.Add(new byte[64]);
          PlySinceLastMoveArray.ApplyMove(plies, pliesAfterMove[^1], moveMG);
          samples.Add(new Sample(probability, w, 1 - w - l, l, 0));
        }

        moveIndex++;
      }
    });

    // Both the action head and the value after the move are from the perspective of the player to move after the move.
    Evaluate(evaluator, positionsAfterMove, positionIndex => pliesAfterMove[positionIndex], (positionIndex, results, resultIndex)
      => samples[positionIndex] = samples[positionIndex] with { Value = (float)results.GetWinP(resultIndex) - (float)results.GetLossP(resultIndex) });

    return samples;
  }


  /// <summary>
  /// Some nets use the time since the last move on each square.
  /// Returns the value which the search assumes for every square if it is not known.
  /// </summary>
  internal static byte[] PliesSinceLastMoveUnknown()
  {
    const byte PLIES_UNKNOWN = 30;
    byte[] plies = new byte[64];
    Array.Fill(plies, PLIES_UNKNOWN);
    return plies;
  }


  /// <summary>
  /// Evaluates positions and calls an action with the index of each position, the batch with its result and the index therein.
  /// The buffers of the evaluator are used, because this happens within calls to EvaluateIntoBuffers.
  /// </summary>
  internal static void Evaluate(NNEvaluator evaluator, IReadOnlyList<PositionWithHistory> positions, Func<int, byte[]> pliesSinceLastMove,
                       Action<int, IPositionEvaluationBatch, int> processResult)
  {
    // Evaluators use zeros if the state of the prior position is not available.
    // The time since the last move is always provided, because evaluators which need it do not all request it.
    NNEvaluator.InputTypes inputs = (evaluator.InputsRequired & ~NNEvaluator.InputTypes.State) | NNEvaluator.InputTypes.LastMovePlies;

    int batchSize = Math.Min(MaxBatchSize, evaluator.MaxBatchSize);
    for (int start = 0; start < positions.Count; start += batchSize)
    {
      int count = Math.Min(batchSize, positions.Count - start);
      EncodedPositionBatchBuilder builder = new(count, inputs);
      for (int i = 0; i < count; i++)
      {
        builder.Add(positions[start + i], lastMovePlies: pliesSinceLastMove(start + i));
      }

      IPositionEvaluationBatch results = evaluator.EvaluateIntoBuffers(builder.GetBatch());
      try
      {
        for (int i = 0; i < count; i++)
        {
          processResult(start + i, results, i);
        }
      }
      finally
      {
        evaluator.BuffersLock?.Release();
      }
    }
  }


  /// <summary>
  /// Minimizes the error over the temperature (golden section search on a logarithmic scale).
  /// </summary>
  static double BestTemperature(List<Sample> samples)
  {
    const double GoldenRatio = 0.6180339887498949;
    double low = Math.Log(MinTemperature);
    double high = Math.Log(MaxTemperature);
    while (high - low > 0.002)
    {
      double lower = high - GoldenRatio * (high - low);
      double upper = low + GoldenRatio * (high - low);
      if (RootMeanSquareError(samples, Math.Exp(lower)) < RootMeanSquareError(samples, Math.Exp(upper)))
      {
        high = upper;
      }
      else
      {
        low = lower;
      }
    }

    return Math.Exp((low + high) / 2);
  }


  /// <summary>
  /// Error of the action head (win minus loss) at a given temperature, moves weighted by their policy.
  /// </summary>
  static double RootMeanSquareError(List<Sample> samples, double temperature)
  {
    double sumErrors = 0;
    double sumWeights = 0;
    foreach (Sample sample in samples)
    {
      double error = ValueAtTemperature(sample, temperature) - sample.Value;
      sumErrors += sample.Weight * error * error;
      sumWeights += sample.Weight;
    }

    return Math.Sqrt(sumErrors / Math.Max(sumWeights, 1E-9));
  }


  static double ValueAtTemperature(in Sample sample, double temperature)
  {
    // Avoid zero, which results from rounding to FP16.
    const double MinProbability = 1E-4;
    double w = Math.Pow(Math.Max(sample.W, MinProbability), 1 / temperature);
    double d = Math.Pow(Math.Max(sample.D, MinProbability), 1 / temperature);
    double l = Math.Pow(Math.Max(sample.L, MinProbability), 1 / temperature);
    return (w - l) / (w + d + l);
  }


  /// <summary>
  /// Positions sampled at random from self-play games (all phases of the game).
  /// For the nets mentioned above these yield the same temperatures as a sample of 2,500 positions (within 0.01).
  /// </summary>
  static readonly string[] CalibrationFENs =
  [
    "r2qr1k1/p1p2ppp/2p5/2b2b2/2N3n1/3PPN2/PPP3PP/R1B1QRK1 b - -",
    "r2n1r2/pp4kp/6p1/2b1NbN1/6P1/2P5/P5BP/R3R2K b - -",
    "8/4kP2/4P3/1p5p/1p5P/1B5K/P7/6r1 b - -",
    "r3n3/4kpp1/2qp3p/3p3R/1QpBp3/1P5P/r4PP1/4R1K1 w - -",
    "1br4r/1p2nk2/pqn1pp2/3p3p/P2P3P/2NQ1B2/1PP2PR1/1K1RB3 w - -",
    "4r3/2Q4P/kp6/p1P2p2/6p1/P2q2P1/8/K1R5 b - -",
    "8/5pkp/b3pQp1/p7/P6P/2p1q3/6P1/5R1K b - -",
    "r1bqkb1r/3n1ppp/p3pn2/2ppN3/PpPP1B2/4P3/1P1N1PPP/R2QKB1R w KQkq -",
    "5rk1/pp1bb1pp/2n1pr2/q2p4/3P4/P1N2NP1/1P2BP1P/2RQ1RK1 b - -",
    "8/5pk1/r5p1/6P1/rb2B2P/p2P3K/R7/1R6 b - -",
    "8/r4p2/1pn3p1/2pN3p/P1PpPP1P/3P2k1/4K3/1R6 w - -",
    "7k/2p3n1/4p2p/p1P1Q3/4N3/1P4PP/4q3/6K1 b - -",
    "2r1k2r/p2n1p1p/4p1p1/3pq2P/3N4/1P4R1/P2Q1PP1/4R1K1 b k -",
    "3R4/8/8/7k/2p1n1p1/2P1K3/5p2/8 w - -",
    "2k4r/8/p1p3r1/3p3p/3P1ppP/2NKP1P1/PP3P2/5R2 w - -",
    "2r1kb1r/pp4pp/5p2/4P3/5n2/1PP5/PB3PPP/RN2R1K1 b k -",
    "r3k2r/ppp2ppp/2n1bn2/2q5/1PB5/P1Bp3P/2PN1PP1/R2Q1RK1 b kq -",
    "1rbq1rk1/pp5p/3pp1p1/1N2bn2/2P5/B5P1/PP3PBP/R2Q1RK1 w - -",
    "3qk2r/Q1p2p2/1r3np1/1p1pbpBp/P7/2P1P3/1P1N1PPP/R3K2R b KQk -",
    "2r2q2/1Q3p2/4p2k/3pPp2/5P1p/R5PK/7P/8 w - -",
    "r2q1rk1/pp5p/2nPb3/4pp2/3p4/3N2P1/PPP2P1P/R2QKB1R w KQ -",
    "r4r1k/2R2pp1/pb1p4/1b1PP1Np/p4PqP/2R5/1P1Q2P1/1B5K w - -",
    "6k1/1pp1q1p1/7p/p1P5/b1P4P/3Q1R2/PB3KP1/4r3 w - -",
    "8/8/2n5/2r1kN2/4P3/7K/4P3/1R6 w - -",
    "3r1k2/p1p2p2/1p5p/n3P2P/P1b1PPBK/1r1nB3/6R1/1N2R3 w - -",
    "5kr1/1p4q1/pPp2br1/P1Pp1n1b/1K1PpPp1/4P1N1/5BRP/4Q1R1 b - -",
    "1kr3r1/pp2bNp1/2qpP1Q1/2p5/3p4/7P/PP3PP1/3RR1K1 b - -",
    "r1Q1k2r/p3npp1/2p1p1n1/6Np/5B2/8/PPP2PPP/3R1RK1 b kq -",
    "2kr2r1/ppp1pp1p/3bb1p1/2n5/8/2B5/PPP2PPP/R2NRBK1 w - -",
    "r7/1p1nqk1p/2b1pnp1/p2p4/3Q2PP/2P2R2/PPB2P2/4R1K1 w - -",
    "2r2rk1/pb2qp1p/1p1p2pQ/2np4/3N3P/6PB/PP2PP2/2RR2K1 b - -",
    "r2qkb1r/2p2ppp/1pP2n2/pP1p1b2/1n1Pp1P1/4P2P/P2B1P2/RN1QKBNR b KQkq -",
    "5b1k/4n2p/3p4/4p3/6B1/8/KPP2B2/8 b - -",
    "8/7R/1p4p1/4n3/1P2k3/4r1PP/7K/6N1 b - -",
    "8/8/5pk1/6p1/6P1/p3K2P/Pr1R1P2/8 b - -",
    "3Q4/3P2kp/2B3p1/1pr2p2/8/P1n1q3/6PP/5R1K b - -",
    "3rk2r/pp1nb1pp/6q1/4p1B1/2p1N3/7Q/PP3PPP/3RR1K1 b k -",
    "r1bqr1k1/3nbpp1/2p1p2p/pp1n4/N2P4/P4NPP/1PQ1PPB1/R1BR2K1 w - -",
    "3rb1k1/1p4p1/p3rq1p/P7/2p1B3/2Pn3P/4QPP1/R1B2R1K w - -",
    "r2n4/6p1/4rpkp/2R1p3/3pN1P1/2P4P/5PK1/4R3 b - -",
    "8/1KB3pk/7p/2r5/1R6/p7/7P/8 w - -",
    "5nk1/1p4p1/2p1n2p/2P1q3/1PQ1P2B/7P/5NP1/6K1 b - -",
    "rnbqk2r/p1bp1ppp/2p1p3/2pnP3/1P1P4/P1N2N2/5PPP/R1BQKB1R w KQkq -",
    "5r2/6k1/5p1p/5P1P/p4K2/P1B5/1P2b3/7R w - -",
    "5r2/pkp5/1pq5/2b1B3/4P2Q/P2r4/2R2PP1/1R4K1 b - -",
    "r1b4r/4kp1p/2p3pP/p1p1p3/2P3n1/6PN/1P1NPP2/R2K3R b - -",
    "2kr2r1/pp2bp2/4p3/8/3P2pp/6PP/PP2NP2/2KR3R b - -",
    "8/5pRQ/8/1k2q3/2p1b3/8/6P1/7K w - -",
    "8/5p2/8/p1kpnN2/1p6/2P5/P1K3P1/8 b - -",
    "r1b1r1k1/p4ppp/1p4n1/2pP3B/8/P2PB1P1/1qPK3P/R2QR3 b - -",
    "r3b2k/ppB3pp/5p2/2pP4/2P1rR2/R6P/1P4P1/6K1 b - -",
    "3rrbk1/1pq4p/2pp2p1/p4p2/P1PBn3/3R1BP1/P1Q1PPKP/3R4 b - -",
    "r1bq1rk1/pp4bp/3pp1p1/2B2n2/2P5/2N3P1/PP3PBP/R2Q1RK1 w - -",
    "r3k2r/1R1bn1b1/p2Q1n1p/P3pqp1/2B5/2N5/1PP2PP1/2B2RK1 b kq -",
    "rnbqk2r/pp3p1p/2p2n2/4p3/2N1P1p1/2N1P3/PPP3PP/R2QKB1R w KQkq -",
    "3rrbk1/1p1n1p2/1qp1pnpp/p1P5/3P1BPP/P1N5/1P2QPB1/2RR2K1 b - -",
    "2kr1r2/1pp2pp1/1pn1b1n1/4p2p/Pq2P2P/1N1PBPP1/1P2BR1K/R2Q4 w - -",
    "r1bqr1k1/3n4/2p1p1N1/ppP2ppP/3Pp3/4Q3/PP2B1P1/2KR3R b - -",
    "8/2k5/2n3p1/ppBB1b2/5P2/2P1K3/8/8 b - -",
    "2r2kn1/p3bp2/2p2q2/3p4/6QP/1P1B3P/P3NP2/2R2K2 b - -",
    "7k/2p2rp1/1pn1Nr1n/3qpP2/7Q/2p1B2P/P1P2R1K/5R2 w - -",
    "4r3/1pk3pp/2br1p2/3n4/3B1b2/P1P1N3/1P2BPPP/3RK2R w K -",
    "r4rk1/3bbqp1/4p2p/np1pP3/7N/P5P1/3B1PP1/RB1Q1RK1 b - -",
    "r3kb1r/ppp1qppp/2np1n2/4p3/P1B1P1b1/2N2N1P/1PPP1PP1/R1BQ1RK1 b kq -",
    "r4rk1/pp3ppp/2n2n2/5b2/1bB5/2N1PN2/PP1B1PPP/R2K3R w - -",
    "r1bqr1k1/pp3ppp/2pb1n2/2PPp3/8/P1N1BN1P/1PP2PP1/R2QK2R b KQ -",
    "5rk1/r2bbppp/1q2n3/p4Q2/4N3/2N2P2/PPB3PP/2KRR3 b - -",
    "r2q2k1/1b3rp1/4p2p/2p1Pn2/5P2/2P4R/PP1N2P1/R2QKB2 w Q -",
    "3b4/6kp/Q7/2q4p/1p1NR3/8/Pr4r1/4R2K w - -",
    "r4r2/ppq1nppk/4p2p/P2pP3/1PpPb2B/2P1P3/6PP/RN1Q1RK1 w - -",
    "2r2rk1/1pp1Rp1p/p5pP/1b6/8/2B2P2/PPP3P1/4R1K1 b - -",
    "4r1k1/pp1q1pbp/6p1/2P4r/2PpN2P/3Q1P2/PP3PK1/R4R2 b - -",
    "r2q3r/4nkpp/p4p2/3pn3/p2N1Bb1/2P4P/P4PP1/RQ2R1K1 w - -",
    "r7/1Rbk2pp/2n1p3/2pp4/3P4/8/2K3PP/R7 w - -",
    "5R2/8/3P4/2K1k3/1pB4p/2r5/P1r3P1/8 w - -",
    "7k/pp3pr1/7p/4p3/4B1r1/8/PPP1NP1p/5R1K w - -",
    "8/5p2/2n4N/p1k5/3p4/3K4/P5P1/8 b - -",
    "8/8/8/3b1P2/3k4/7r/3KR3/8 w - -",
    "2k5/5r2/2p1p3/3p1n2/1RPP4/3KBp2/PP3Nrb/7R w - -",
    "8/8/8/2k5/1pb5/2P1R3/2PKp3/8 w - -",
    "1r5k/pq3rbp/2bpQnp1/3n4/1PpB1PP1/P1N4P/B1P1N3/1K1RR3 b - b3",
    "8/8/5k2/p2n3P/1P2p1K1/8/1P4N1/8 b - -",
    "r3kb1r/ppp1qp2/3pbn1p/4p1p1/3PP3/5N2/PPP1QPPP/RNB1K2R b KQkq -",
    "rn2kb1r/6p1/2p1p1N1/1p1qP1Bp/pn1P4/6Q1/PP3PPP/1R3RK1 b kq -",
    "8/4k1N1/R7/1n2r3/K7/8/8/8 w - -",
    "1n1r3r/1kpn1pp1/1p2p2p/p2q4/2PPN3/5NP1/PP2QP1P/2KRR3 b - -",
    "r1br2k1/1p3ppp/8/p7/1nP2PP1/P1B5/1P3K1P/1R3B1R b - -",
    "2r1kb1r/p4ppp/1pp1pn1q/8/2PP1P2/6N1/PP2Q1PP/R3BRK1 b k -",
    "3n1r1k/1pp1r1qp/1p1p1pp1/3P4/4PP2/1P2R2P/P2Q2P1/3B1RK1 w - -",
    "r4rk1/2pn4/4pnpp/3p4/3BPP2/q1PB4/PQP3PP/2KR3R b - -",
    "5k2/3R4/8/6p1/5pP1/1P3P2/1P2rr2/R4K2 w - -",
    "3r2k1/4rp2/1Q4p1/3qn2p/P7/1P3P2/4N1PP/2R2R1K b - -",
    "8/2p2k2/3b1Pp1/3R1p1p/p1P2P1K/1nB5/1P6/8 b - -",
    "2kr2r1/p2qbppp/P1n1pn2/1p1p1P2/2p1P3/N2PB1QP/BPP3P1/R4RK1 b - -",
    "r5rk/p1B3p1/1n3p1p/1q1P3P/2p5/5Q2/P3RPP1/3R2K1 b - -",
    "4k2b/1nq5/1p2p2p/1P2p1pN/4N3/Q3P2P/6P1/6K1 w - -",
    "r1bq1rk1/2p3b1/1p1p2p1/p1nP1P2/2P2p2/2N3PP/PPBQ1PK1/R5NR b - -",
    "r2qk1nr/pppb1ppp/3p1bn1/8/2PNPP2/2N5/PP2B1PP/R1BQK2R b KQkq -",
    "3r3r/1pb1p1k1/p3qnp1/5p2/P1NBp3/2P3P1/1P2QPK1/3R3R w - -",
    "7R/5p2/8/4kp2/3p3P/2r5/5PK1/8 w - -",
    "8/3n1ppp/2p1k3/4p3/1rP1P3/5P2/2K1B1PP/R7 b - -",
    "r1bqr1k1/pp3pp1/3b1n2/2pP3Q/2P1p3/2N3N1/PP1P1PPP/R1B2RK1 w - -",
    "8/1Q1n1kpq/3P1p2/1p6/1Pp5/P7/8/K4R2 b - -",
    "r2q1rk1/pp1nbppb/2p1pn1p/8/3PP3/P1N1BP2/BP2N1PP/2RQ1RK1 b - -",
    "1rQ5/1PR2pk1/6p1/1q6/p6p/P7/2P5/2K5 b - -",
    "rn1qk1nr/pb2pp2/1ppp2pp/3P4/P3P3/1Rb1BN2/2PN1PPP/3QKB1R b Kkq -",
    "1r1q3k/r2n2pp/4bp2/2pNp3/PnPpPP2/6P1/3BQ1BP/RR4K1 b - -",
    "r1bqrnk1/pp3ppp/5n2/2pp4/3P4/2PBPP2/P3N1PP/1RB1QRK1 b - -",
    "r2q1rk1/1b1n1p1p/2pN2p1/pp1nPp2/P1pP4/2P5/2Q1B1PP/R1B2RK1 b - -",
    "r5k1/1b1p1rqp/p1n1p1p1/2Pp4/1P6/P2BRNP1/5PP1/3Q1RK1 w - -",
    "2k2b2/ppp5/8/3P1q2/4p3/1P2P3/P2PQPrp/2KR3R w - -",
    "6R1/1r3p2/5R2/p3P2k/1b6/6P1/b6p/7K w - -",
    "8/8/2k3p1/1p2Pp1p/1K2nP1P/2P3P1/5B2/8 w - -",
    "r3kb1r/2p1qnpp/ppbppn2/5pNP/P1NP1B2/2PBP3/1PQ2PP1/R3K2R w KQkq -",
    "8/6k1/p7/Pp5R/7P/8/r5P1/5K2 w - -",
    "2R5/RP6/4k3/1r1pb3/4pp2/8/6KP/8 b - -",
    "r7/6kp/1R3b2/5p2/N2p4/2p5/PPP2PPP/5K2 w - -",
    "1k3n2/p6p/2q5/2p2Q2/4R2P/2P5/P1P2KP1/3r4 b - -",
    "r1b2r2/p4p1k/2Pp3p/p3p1PN/4P3/q4N2/2PQ1K1P/6R1 b - -",
    "6k1/p4pp1/6r1/bPpP3p/2Br4/1P2RP2/P3R2P/7K w - -",
    "8/8/8/1p6/8/P2pr3/1K1k4/7R w - -",
    "8/1R1N1p1p/2rk3P/p5p1/b7/2P5/1P3KP1/8 w - -",
    "r3kb1r/1pp1qp1p/p2pnnp1/1N6/P1BpPP2/7P/1PP3P1/R1BQ1RK1 w kq -",
    "4r3/2Pk2p1/3n1pP1/2K5/1P6/3R4/5N1p/8 w - -",
    "2k1r1r1/pp1b4/2pq2p1/3pR1Qp/3P2P1/6KP/PP3P2/4R1N1 b - -",
    "8/4Rp2/p2P1k2/P2r2pn/7p/5P1P/4K1PB/8 w - -",
    "4r1k1/p1pq1ppp/3brn2/3p4/8/2PP1P2/PPN3PP/R1BQ1RK1 b - -",
    "r4rk1/ppp1q1pp/1b2p3/4n3/1P3N2/P1B1P3/5PPP/R2Q1RK1 b - -",
    "6k1/3q2p1/p1b1n3/1p2PNr1/5Rp1/8/1PQ1B1PP/7K w - -",
    "r5k1/1p1b3p/pp1N2p1/3PR3/P1Pn1q2/7P/5rP1/1R1Q1BK1 w - -",
    "r1bq1rk1/1p4bp/2p3p1/p2pPn2/3P2P1/P2B3P/1P1BN3/R2Q1RK1 b - -",
    "rnr5/1kp1nppq/1p2p2p/p2pP2N/3P3P/2P4R/PP2QPP1/2R1N1K1 b - -",
    "r1b1k2r/p1p1npp1/1p2pq1p/3p4/2PPn2P/P1PBPN2/2Q2PP1/1RB3KR b kq -",
    "3r1r1k/pp5p/4q3/4np2/3pB3/6P1/PPP1QP1P/R3R1K1 b - -",
    "3r4/p3pk1p/pn3pp1/1b6/4P3/2N1NP1P/P1P3P1/1R5K b - -",
    "2kr4/p7/3bp3/Q1p2p2/2P5/1R5P/PP3P2/3RKBrq w - -",
    "3r2k1/2p3p1/p1P2p2/P6p/1P3R1P/8/5PP1/4rK2 w - -",
    "rn2kb1r/4ppp1/p1p1q2p/1p6/2PPB2B/8/P1P2PPP/1R1QK2R w Kkq -",
    "r1bq1rk1/pp2bp2/6p1/2pp1n1p/3n1P2/2NP1N1P/PPPB1QP1/R2B1RK1 b - -",
    "6R1/5k2/pb1pN3/4p2p/Pn2P1pP/8/6K1/8 w - -",
    "r2qr2k/2p3np/6p1/1RN1p3/7P/2PQ4/5PP1/4R1K1 w - -",
    "8/1b6/1P4k1/3rNp2/5P1p/1R6/6PK/8 b - -",
    "7b/7P/8/2p4P/3kn3/8/2Kp4/3R4 w - -",
    "2kr3r/pppqnppp/3bbn2/8/3P4/2PB3P/PP1NNPP1/R1BQK2R w KQ -",
    "3R4/p1R5/r6k/r5p1/P5P1/5PK1/8/8 b - -",
    "5r2/6k1/3pB1p1/1N2b3/1P1RP2p/1KPQq3/8/r2R4 b - -",
    "6r1/pk5p/5p2/5p2/1p6/3P1P2/P1K1R2P/8 b - -",
    "2rq1rk1/p2bb1pp/1p1p4/3Pp2P/nPP1n3/PQ2B1N1/4BP2/2KR3R w - -",
    "r1b2rk1/ppp1qppp/1b2pnn1/4N3/1PBP4/P1N1P3/2QB1PPP/3R1RK1 b - -",
    "rn1qk2r/2p1npp1/1p2p2p/p2pP3/3P3P/2PQ1NN1/PP3PP1/R3K2R w KQkq -",
    "2kr3r/1pp1np2/p6p/4pP2/1P4P1/P2qB3/1K3Q1P/2RbR3 w - -",
    "3rr1k1/1b2qp1p/1pp1pnp1/p3N3/3P3P/2PBQ3/PP3PP1/R2R2K1 w - -",
    "2kr3r/pppqb3/2n5/4p1pp/3pP3/P5PP/1PP2PK1/R1BQ1RN1 w - -",
    "1r6/8/4R1p1/1P6/1k4PP/p4P2/5K2/8 w - -",
    "r2qk2r/1pp2ppp/p1bbpn2/4p3/P1B5/3P1N2/1PP2PPP/R1BQR1K1 b kq -",
    "3rr1k1/pppq1pp1/2n1pb1p/8/1PPP2Q1/P3BN2/6PP/3R1RK1 b - -",
    "r4rk1/b1pb1pp1/p2p4/3Pq1Np/p3PP1B/1B2R1P1/1P1Q4/4R2K b - -",
    "rn2k2r/ppp2ppp/1q2pn2/3bN3/3P4/b3P3/PPQB1PPP/R3KB1R w KQkq -",
    "2b1rk1r/1pp2ppp/p4n2/2bN4/3N4/6P1/PPP2PBP/2KR3R b - -",
    "2b5/p5r1/3kP3/2pB4/2P2p1P/1P1Nb2K/P7/4R3 b - -",
  ];
}
