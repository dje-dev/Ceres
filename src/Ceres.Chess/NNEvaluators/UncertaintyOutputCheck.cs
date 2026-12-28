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

using Ceres.Chess.Positions;

#endregion

namespace Ceres.Chess.NNEvaluators;

/// <summary>
/// Finds out if the output of a net for the uncertainty of the value carries information.
///
/// Some nets have this output although it was never trained (loss weight 0), or it was damaged by later training
/// of other parts of the net. Its values are then arbitrary. A search which weights evaluations by their
/// uncertainty would add noise, and exact results (weight 1) would count too little or too much.
///
/// The check: a useful output is larger in positions which nets usually misjudge than in positions which they
/// judge correctly. Both groups consist of 64 positions from games. They were chosen by the error of six nets
/// against Stockfish 19, in pairs with the same number of pieces, so that an output which only depends on the
/// phase of the game does not pass. Probability that a hard position gets the larger uncertainty:
///   0.80 to 0.84  512x15 and 256x10 nets of December 2026, original C1-640-34
///   0.39 to 0.42  C3-768-30-pre8, C1-640-34-LEPNED (FP16 and INT8 versions alike)
/// </summary>
public static class UncertaintyOutputCheck
{
  /// <summary>
  /// Minimum probability that a hard position gets a larger uncertainty than an easy one (0.5 is chance).
  /// </summary>
  const double MIN_SEPARATION = 0.65;

  /// <summary>
  /// Results already determined in this process. Tournaments create many evaluators for the same net.
  /// </summary>
  static readonly Dictionary<(Type, string, DateTime), bool> knownResults = new();


  /// <summary>
  /// Returns if the uncertainty output of an evaluator (which must have one) carries information.
  /// </summary>
  /// <param name="evaluator"></param>
  /// <param name="netFileName">file with the net, or null if not known</param>
  /// <returns></returns>
  public static bool IsInformative(NNEvaluator evaluator, string netFileName)
  {
    lock (knownResults)
    {
      bool isKnownFile = File.Exists(netFileName);
      (Type, string, DateTime) key = (evaluator.GetType(), netFileName, isKnownFile ? File.GetLastWriteTimeUtc(netFileName) : default);
      if (!isKnownFile || !knownResults.TryGetValue(key, out bool isInformative))
      {
        double separation = Separation(evaluator);
        isInformative = separation >= MIN_SEPARATION;
        if (!isInformative)
        {
          Console.WriteLine($"Uncertainty output of {(isKnownFile ? Path.GetFileName(netFileName) : "the net")} is ignored, "
                          + $"it does not tell hard from easy positions ({separation:F2}, at least {MIN_SEPARATION:F2} needed)");
        }

        if (isKnownFile)
        {
          knownResults[key] = isInformative;
        }
      }

      return isInformative;
    }
  }


  /// <summary>
  /// Returns the probability that a hard position gets a larger uncertainty than an easy one.
  /// </summary>
  public static double Separation(NNEvaluator evaluator)
  {
    PositionWithHistory[] positions = HardFENs.Concat(EasyFENs)
                                              .Select(fen => PositionWithHistory.FromPosition(Position.FromFEN(fen + " 0 1"))).ToArray();
    byte[] plies = ActionTemperatureCalibrator.PliesSinceLastMoveUnknown();
    float[] uncertainties = new float[positions.Length];
    ActionTemperatureCalibrator.Evaluate(evaluator, positions, _ => plies, (positionIndex, results, resultIndex)
      => uncertainties[positionIndex] = results.GetUncertaintyV(resultIndex));

    double numLarger = 0;
    foreach (float hard in uncertainties.Take(HardFENs.Length))
    {
      foreach (float easy in uncertainties.Skip(HardFENs.Length))
      {
        numLarger += hard > easy ? 1 : hard == easy ? 0.5 : 0;
      }
    }

    return numLarger / (HardFENs.Length * EasyFENs.Length);
  }


  #region Positions

  /// <summary>
  /// Positions which nets of different sizes misjudge without search.
  /// </summary>
  static readonly string[] HardFENs =
  [
    "r4rk1/1Q2bq2/p5pp/1p6/2n5/6B1/2B2PPP/3R1RK1 b - -",
    "5R2/2r2ppk/3N1n2/4p2p/n3P2P/5PP1/2p3K1/2B5 b - -",
    "2Q5/4kppp/2B1p3/p7/1b3K2/1P1r3P/1P3PP1/5b2 w - -",
    "1Q6/2pk4/2r1r2p/P3p3/6P1/2pP1PK1/2P5/8 b - -",
    "8/p3k3/3p4/1p1Pp1p1/6P1/5K2/PPP5/8 w - -",
    "3r4/2k2pNp/2p1bp2/4p3/p3P2P/b1P2P2/P1P3R1/KR6 b - -",
    "3r1k2/2R2b1p/1p3Np1/4n1P1/B7/P2p4/1P3P2/6K1 b - -",
    "5rnk/1n1bqpbp/rp1p2p1/2pPp3/P1P1P3/2NB1PP1/1R1B2NP/2Q3RK b - -",
    "2b2rk1/1p1p1p2/1r4p1/pB1Qp1q1/4P3/2P5/P1P2PPR/1K1R4 b - -",
    "8/r4p1p/1R1P1k2/2p2p2/8/2P2P1P/5KP1/8 b - -",
    "r4kr1/ppp5/6p1/3R1P2/2P5/P3b3/1PK5/1B5R b - -",
    "r1b1kbnr/3p1ppp/2n1pq2/2pP4/1pP1P3/p4N2/PPQ1BPPP/RNB1K2R b KQkq -",
    "1r2r2k/5Qpp/P2pP3/2p5/1p2P3/2q5/7P/R3R2K w - -",
    "2b2k2/5p2/1q3r2/p4P2/1p2P3/2P3QP/6BK/3R4 b - -",
    "r3r3/1Qpknqpp/2p5/PP1p1pB1/3b4/2N3R1/5P1P/4R1K1 b - -",
    "8/6p1/2k2pPp/4rP1P/3Rp1K1/P4r2/8/3R4 b - -",
    "2r2k2/5pp1/1p3q1p/p1RPpP1P/3nB1P1/P3QP2/1P6/1K4R1 b - -",
    "1qk4r/1p5r/1Rpp1p1b/Q4N2/P3PPp1/6P1/8/5RK1 b - -",
    "6r1/7p/1pp1k3/p2p1R2/P1P1n3/7r/1PR2NP1/2K5 w - -",
    "5n2/2p2pk1/P1P3p1/2R3P1/3K4/8/R7/2r5 b - -",
    "1kr4r/pp2b3/q1n3p1/2p1ppn1/1P1pP1Bp/2PP2PP/PB2NPK1/1Q1R1R2 w - f6",
    "2r4r/2Pk2p1/2qb1n2/3R4/7p/PQ3p2/2P2PPP/3R2K1 w - -",
    "r4k2/1p1qn1pn/p2p4/2pPpN2/P1P2r1P/1PN2P2/1K1Q4/R2B2R1 b - -",
    "8/pp1r1k2/8/5b2/1PPB2n1/P1KP2Qp/6p1/8 b - b3",
    "8/1p2p3/2p1kn2/7r/P4P1p/1P3K1R/8/4N3 w - -",
    "1r5k/7p/3R2p1/2p1P1P1/2Pn4/1P1B4/7P/7K b - -",
    "8/R1pbk3/5p2/1p3P1p/1Pr1B1P1/4K2P/4P3/8 b - -",
    "r2q1r2/1p1bb1pk/4p2p/2npPp2/p2N1B1P/2P1Q1P1/PP2BPR1/2R2K2 b - -",
    "1r2k3/pb1p1p1p/1r6/4P1p1/p2N3P/1P4P1/P1PK4/R6R w - -",
    "4kb1r/pb1q1pp1/3p1n2/1Prnp1Bp/7P/1QNB1PN1/PP4P1/R3K2R w KQk -",
    "r2q1r1k/pb4pp/1p2Qb2/n1P2p2/4P3/P2p1N2/1P3PPP/R1B1RBK1 w - -",
    "r4bk1/5p2/6p1/1p2P1Pp/1P1PNQ2/rqP4P/p4R2/R5K1 w - h6",
    "6rk/5q2/3p3b/2pNp1Pp/4P3/2P2PPQ/1R4K1/8 b - -",
    "8/7R/p3Pk2/r6p/7P/6P1/3K4/8 w - -",
    "2rn1r2/1p1qn1bk/2pNb2p/p2p1p2/P1PPpB1N/5PP1/1P1QR1BP/R5K1 b - -",
    "1r5k/p1r2qp1/1b1p1n1p/1B1P1P2/1P2PB1R/3Q4/6K1/7R b - -",
    "2k4r/1pp3p1/8/p3p1Qn/2p1P2p/2P2P2/PP3qPP/3R2NK w - -",
    "8/1p2rpk1/p1p5/P1P2r1p/3Pn1pP/3qP1P1/R4P2/R3QNK1 b - -",
    "r3q1k1/pp2bppp/4n1r1/2P1PN2/1P2PB2/P3Q2P/3R4/R4K2 b - -",
    "3k4/p7/1p1q3p/3N2p1/Q7/5Pn1/Pr4P1/3R2K1 w - -",
    "r4r1k/2pp3p/3qp3/2nP1p2/4b3/PQN3R1/1P3P1P/2KR1B2 w - -",
    "8/R1p2p2/3kp1pp/8/3P2PP/4K3/7r/3B4 w - -",
    "4k2r/p1R1ppb1/1p5n/4P1pP/b7/1P2P1B1/P2rB2P/5RK1 w k -",
    "1k5r/bpp2bp1/p7/5BP1/1P2P2p/2p2R1P/P5K1/3R4 b - -",
    "8/4k2p/4N3/r7/4RKP1/8/4p3/8 b - -",
    "2kr3r/1pp5/2n3q1/p1P1bp2/4p1Pp/P3P3/1PQ1BPP1/1RB2RK1 w - -",
    "5rk1/2p1nr2/1p1p1pqp/p2P2p1/P2BP3/1P1QRRPP/2P5/4K3 b - -",
    "1R1q1rk1/3b2np/2pp2p1/P2Pp3/n1R1P3/4Q1P1/4BN1P/6K1 b - -",
    "2r1r2k/p5p1/1pnq1p1p/3N4/QPP1P3/P1R4P/6P1/3R3K b - -",
    "8/P5R1/8/2KB4/6p1/8/2n2k2/r7 b - -",
    "r1bq3k/pp1n3p/2p1p2P/2P2np1/2BP2Q1/1R6/P4PP1/4K2R w K -",
    "2kr3r/pppn1ppp/8/4P3/1n2b3/4NNP1/PP2PPBP/R4RK1 b - -",
    "2b1k3/3r1p2/p1p1p1pb/q2pB3/3QP1p1/P4P2/1PP3B1/1K1R4 w - -",
    "4q2k/4p1r1/1p1p1pp1/1PnP1B1P/4PP2/8/Qp5K/6R1 w - -",
    "8/8/2N1k3/5n1p/6p1/1r2p1P1/R3K1BP/8 b - -",
    "1rrnb1k1/4q1bp/1pp2np1/p2pNp2/P2P1N1P/1P2PPP1/1BQ1B1K1/2R1R3 b - -",
    "3r2k1/ppp4p/8/4rpP1/3n3P/1P1P4/1PP2R1K/3N1R2 b - -",
    "2r2rk1/pp3pp1/5n1p/q3p1P1/4P2P/2P2Q1R/P1P5/1K1R2B1 b - -",
    "8/8/2p5/1p4p1/1P1pKp1p/2b2P1P/2R3P1/6k1 w - -",
    "1r6/6P1/8/p1pN2k1/P2p1N2/8/3K4/8 b - -",
    "2rnk2r/pp1qbp2/2pp4/5P1p/3N1Q2/1b2N2P/P4PP1/1R2R1K1 b k -",
    "3k4/8/1p1n3R/3P3p/2b5/P1K5/6P1/8 b - -",
    "4k3/R3p2p/1KP2p2/7p/5P1r/8/8/8 b - -",
    "7r/2p1q1k1/1p6/P6R/1P2Pr2/2P5/4Q1K1/R7 w - -",
  ];

  /// <summary>
  /// Positions which they judge correctly, each with as many pieces as the hard position at the same index.
  /// </summary>
  static readonly string[] EasyFENs =
  [
    "r4bk1/2q2p1p/2p3p1/1p1p4/1P1B4/2P2P1P/5KP1/2Q1R3 b - -",
    "r3r1k1/2pN1p1n/4q1p1/P1PR4/6P1/5Q2/7P/5R1K w - -",
    "8/5pk1/4pbpp/1Q6/P2q3P/1P4P1/2RN1PK1/3r4 w - -",
    "3r2k1/5pb1/4n3/6qB/2Q1p2R/1R6/1P3PK1/8 w - -",
    "2k5/4b3/1P4p1/P2pp3/1n4KP/8/3B4/2N5 w - -",
    "8/5pk1/5np1/1pqpr2r/p5QP/P1P1P3/BP5R/K3R3 w - -",
    "5rk1/1R5p/p1pq4/8/2P1Q1p1/3r2P1/P4P2/5RK1 b - -",
    "rnbqkb1r/3p1ppp/4p1n1/1N6/ppP1P3/6B1/PP2BPPP/RN1QK2R b KQkq -",
    "r4rk1/2p1Rp1p/1b1p4/p2b3p/4B3/2P5/PP1B1PPP/R5K1 b - -",
    "4k3/R7/6p1/p6p/4P2P/n2K1P2/P6P/r7 w - -",
    "1k1r4/pp3q2/2p5/4p2p/2P4P/7B/P4P1N/4Q2K w - -",
    "rnb1k2r/1pq1bppp/p1pppn2/8/2PPP3/2N1BN2/PPQ2PPP/R3KB1R w KQkq -",
    "8/2R1pk1p/p4p1p/8/4b2P/P1P1N3/1rP2PPK/8 b - -",
    "4n3/q5kp/4p1p1/2r1P3/1QP2R2/P5P1/5P1K/8 b - -",
    "3r1k2/pp1qp3/5pp1/2P2b2/2P4r/2QnBP2/PP2R1B1/3R2K1 w - -",
    "4R3/p4pk1/1p4pp/2p5/8/2P3NP/r5PK/8 w - -",
    "1k5r/1b1q1p2/p1p1p3/Pp1pP3/1P1P4/2P2QBr/4R2P/R5K1 b - -",
    "2k1r3/p1pn4/r5p1/2P2p1p/5P1P/P1R1N1P1/5PK1/2R5 w - f6",
    "3r1k2/p1r2q1n/1b1p2RR/1B1P1P2/1P2P3/3Q4/6K1/8 w - -",
    "8/3R4/4kp2/pp6/7P/2P5/q3PP2/3R1K2 b - h3",
    "rnb1nrk1/p1ppqppp/4p3/1p4P1/2PPP3/2N2N2/PP3P1P/R2QKB1R w KQ b6",
    "4n1k1/2r2pp1/1n6/4pN1p/q3P2P/2p2PP1/2Q3K1/2B1R3 w - -",
    "r4k2/1p2bpr1/p3p2p/1b1pq1pP/1P4Q1/P1P1B3/5PP1/1BR1R1K1 w - -",
    "8/Q5k1/3q1np1/3P1nNp/1P2p2P/6P1/4B2K/8 b - -",
    "8/1k6/1p2r3/p6p/P2R3P/KPP1N3/4b3/8 w - -",
    "6k1/5p2/2p2B1p/1p1q2nB/p7/2P3P1/4Q2K/8 b - -",
    "1r6/4p1k1/3p1pp1/2pP4/b1P1P3/6RP/3R3K/8 w - -",
    "r1bq1rk1/1p2bppp/p2p2n1/2pP4/4PP1P/2N3P1/PPQBB3/R3K2R b KQ h3",
    "2k1r3/ppp4p/2nr2p1/8/3PpR2/PPB4q/1KPQ4/4R3 w - -",
    "r3rbk1/1p1b1ppp/n1pp2q1/p2N4/2P1P3/PP2B2P/3Q1PP1/R3RBK1 w - -",
    "rn1q1rk1/ppp2ppp/5n2/4p3/2PPP3/P1P2b1P/6P1/R1BQKB1R w KQ -",
    "3q1rk1/5ppp/p3p3/P1p1P1P1/Rn3N2/2r5/5Q1P/2B1R1K1 w - -",
    "5rk1/5pp1/1n1r3p/2p5/2P5/2R1PB2/P5PP/5RK1 w - -",
    "8/n1R5/8/2p5/2P2kP1/8/r2NK3/8 w - -",
    "2krrb2/1bqp1npp/p1n1pp2/1p6/1P2P2P/PBN2NP1/1BPRQP2/1K5R w - -",
    "8/p2qrpk1/3Q1bp1/3r4/2Np1P2/3P2Pp/2P4P/4RRK1 w - -",
    "2r3k1/pp1b1pp1/7p/2pn4/3pR2q/1PPQ2N1/PB3PP1/6K1 b - -",
    "r3k2r/6pp/p1pb1p2/2p1pq2/2P1R3/1P1P4/P2BQ1PP/5R1K b kq -",
    "r2r2k1/p1p1np2/Qp1qpp1p/8/3P4/P4N1P/2P2PP1/3RR1K1 b - -",
    "8/3q1p1k/4r1pb/4p3/1P3n2/5R1P/5Q2/2B2RK1 b - -",
    "1r3nk1/r1q4p/6p1/p1pPppN1/2P5/RP2Q2P/5PP1/4R1K1 b - -",
    "8/5pk1/1p6/3Bn1p1/2PR4/6P1/2q2PK1/3R4 w - -",
    "2k2r2/pp4r1/3b1q2/2p1n2p/2PpQN2/PP1P3P/3B4/R5RK w - -",
    "5bk1/3R1p1n/1p1p2p1/1PpPp1P1/4P3/5P2/4B1RK/2r5 b - -",
    "8/1P6/3b4/3n4/P1k5/4r3/6K1/5Q2 b - -",
    "r4rk1/pbp3pp/1p1qnn2/3p4/7Q/P1NB1N2/1PP3PP/2KR3R w - -",
    "r1b1k2r/2p2p1p/2pb1p2/p3p3/4P2N/2N5/PPP2PPP/2KR3R w - -",
    "r6r/6q1/1p2kp2/1Pp1p2R/p1PpP1pP/P2P2P1/3QB1K1/8 w - -",
    "4r1k1/2p1r3/1p1p1pq1/p2PB1p1/P3P1P1/1PQ5/1KP1R3/4R3 b - -",
    "6k1/8/4p1p1/4P3/7p/4R1b1/6K1/8 w - -",
    "r1b1r1k1/pp3ppp/2p2n2/8/2BPp3/2N1P3/1P3PPP/R3K2R b KQ -",
    "4rr1k/3qbnpb/1p3p1p/2p2PPQ/P2P3P/2P3N1/5RB1/2B2RK1 b - -",
    "4k2r/1br2p2/1p3p2/1P1pp2p/Pb5P/5PNB/1P4P1/R2R1K2 b k -",
    "8/2p2k1p/pq3p2/1p6/1P4P1/2PbQP2/r3PKBP/7R w - -",
    "8/1p6/1P4p1/2B1p1Np/7P/6k1/2r3P1/5K2 w - -",
    "r1bq1rk1/ppp1bppp/3p1n2/4n3/2PNP3/2N5/PP3PPP/R1BQRBK1 b - -",
    "r5k1/pp3r2/4n3/2p5/2P3b1/P2PBp1p/1P4P1/R2Q2K1 w - -",
    "rr1n2k1/p4pbp/P2N2p1/4p3/1P2b3/5N2/5PPP/R1B2BK1 w - -",
    "2bknR2/4R3/1p6/p2P3p/8/P1P5/1P4P1/2K5 b - -",
    "8/1b6/5kp1/2P1p2p/P7/1P6/3K4/3B4 b - -",
    "1r2b2k/1pp2q1p/1n4p1/4pp2/p2b1N1P/P4BP1/1PQ2P2/4RNK1 w - -",
    "8/7R/8/2pk4/r2p1Bp1/8/5P1P/4K3 w - c6",
    "5R2/n7/6N1/4kp2/6p1/r5P1/5P2/4K3 b - -",
    "8/1pq5/4k3/4p2p/P2p2P1/1P1P4/2PQ2P1/6K1 b - -",
  ];

  #endregion
}
