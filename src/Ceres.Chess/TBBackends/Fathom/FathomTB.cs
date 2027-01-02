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
using Ceres.Chess.MoveGen;
using Ceres.Chess.NNEvaluators.LC0DLL;

#endregion

#if NOT

TO DO: possibly deal with positions which would be won/lost except DTZ is too big for position.
See the file syzygy.h (struct SyzygyTb) of the open source Arasan chess engine
for an example of a simple interface used by a chess engine to the underlying Fathom code.

However it seems like (in search.cpp) the probe_wdl is only called for move 50 counter equal to 0,
so maybe this engine is not doing this optimally?

#endif

namespace Ceres.Chess.TBBackends.Fathom
{
  /// <summary>
  /// WDL probe result (from perspective of player to move).
  /// </summary>
  public enum FathomWDLResult
  {
    Loss,
    BlessedLoss,
    Draw,
    CursedWin,
    Win,
    Failure = -1
  };

  public static class FathomTB
  {
    /// <summary>
    /// The tablebase can be probed for any position where #pieces <= MaxPieces.    
    /// </summary>
    public static int MaxPieces => probe != null ? probe.TB_LARGEST : 0;

    static FathomProbe probe = null;


    /// <summary>
    /// Initialize the tablebase.
    /// </summary>
    /// <param name="paths">one or more paths to tablebase files (separated by ';' on Windows or ':' on Linux)</param>
    /// <returns>if initialization was successful</returns>
    public static bool Initialize(string paths)
    {
      // Currently only little-endian supported.
      // (a few small support functions were not
      // transliterated from the C to support big-endian).
      Debug.Assert(BitConverter.IsLittleEndian);

      if (probe != null)
      {
        throw new Exception("FathomTB already initialized, call Release before attempting reinitialization.");
      }

      probe = new FathomProbe();
      probe.tb_init(paths);

      return true;
    }

    /// <summary>
    /// Frees any resources allocated by Initialize.
    /// </summary>
    public static void Release()
    {
      probe?.tb_free();
      probe = null;
    }


    /// <summary>
    /// Probes the Win/Draw/Loss (WDL) table.
    /// </summary>
    /// <param name="fen">FEN of the position</param>
    /// <returns>the result of the lookup, or Error if not found</returns>
    public static FathomWDLResult ProbeWDL(in Position pos)
    {
      //      if (_rule50 != 0)        return TB_RESULT_FAILED;

      if (!PreparePos(in pos, out FathomPos fathomPos))
      {
        return FathomWDLResult.Failure;
      }

      int v;
      int success = 0;
      try
      {
        v = probe.probe_wdl(in fathomPos, out success);
      }
      catch (Exception exc)
      {
        Console.WriteLine($"Exception in Fathom probe_wdl {pos.FEN} of {exc}");
        return FathomWDLResult.Failure;
      }

      if (success == 0)
      {
        return FathomWDLResult.Failure;
      }
      else
      {
        return (FathomWDLResult)(v + 2);
      }
    }


    /*
     * RETURN:
     * - A TB_RESULT value comprising:
     *   1) The WDL value (TB_GET_WDL)
     *   2) The suggested move (TB_GET_FROM, TB_GET_TO, TB_GET_PROMOTES, TB_GET_EP)
     *   3) The DTZ value (TB_GET_DTZ)
     *   The suggested move is guaranteed to preserved the WDL value.
     *
     *   Otherwise:
     *   1) TB_RESULT_STALEMATE is returned if the position is in stalemate.
     *   2) TB_RESULT_CHECKMATE is returned if the position is in checkmate.
     *   3) TB_RESULT_FAILED is returned if the probe failed.
     */

    static bool PreparePos(in Position pos, out FathomPos fathomPos)
    {
      fathomPos = FathomPos.FromPosition(in pos);

#if DEBUG
      FathomPos fp2 = default;
      Debug.Assert(FathomFENParsing.parse_FEN(ref fp2, pos.FEN));

      // Fathom will clear an en passant rights which are not applicable.
      // Therefore the equality comparison has to take account of this.
      if (fp2.EnPassant == 0)
      {
        Debug.Assert((fp2 with { EnPassant = 0 }).Equals(fathomPos with { EnPassant = 0 }));
      }
      else
      {
        Debug.Assert(fp2.Equals(fathomPos));
      }
#endif

      if (fathomPos.Castling != 0)
      {
        return false;
      }
      return true;
    }



    public static int ProbeDTZOnly(in Position pos, out int success)
    {
      if (!PreparePos(in pos, out FathomPos fathomPos))
      {
        success = 0; // failure 
        return -1;
      };

      int ret = probe.probe_dtz(in fathomPos, out success);
      if (ret == 0)
      {
        return -1;
      }
      else
      {
        return ret;
      }
    }

    /// <summary>
    /// A possible winning move from a DTZ probe (and associated DTZ).
    /// </summary>
    public readonly record struct DTZMove
    {
      public readonly FathomWDLResult WDL;
      public readonly MGMove Move;
      public readonly int DistanceToZero;

      public DTZMove(MGMove move, int distanceToZero, FathomWDLResult wdl)
      {
        Debug.Assert(wdl <=FathomWDLResult.Win);

        Move = move;
        DistanceToZero = distanceToZero;
        WDL = wdl;
      }


      static readonly int[] WDL_KEY_VALUES = new int[] { 1_000_000, 100_000, 100_000, 100_000, 0 }; // L, BL, D, CW, W

      /// <summary>
      /// Returns sort key such that low DTZ is preferred, and
      /// within same DTZ prefer high promotions the most, followed captures.
      /// </summary>
      public int SortKey => WDL == FathomWDLResult.Win ?
                                                          (DistanceToZero * 1000
                                                        - Move.PromotionValue * 10
                                                        - (Move.Capture ? 1 : 0)) 
                                                      : WDL_KEY_VALUES[(int)WDL];
    }


    /// <summary>
    /// Probes the Distance to Zero table (DTZ),
    /// intended for probing at root.
    /// 
    /// The documentation of the original Fathom describes this as not thread safe.
    /// This implementation is: DTZ and WDL probes use the same code (FathomProbe.probe_table), which only reads
    /// once a table is initialized. The initialization of each table is protected by a lock of its own.
    /// 
    /// </summary>
    /// <param name="fen"></param>
    /// <param name="minDTZ">the DTZ of the move having minimum DTZ value</param>
    /// <param name="results">if not null then the set of possible moves is populated</param>
    /// <returns>the suggested move (guaranteed to preserve the WDL value </returns>
    public static FathomProbeMove ProbeDTZ(in Position pos, out int minDTZ, out List<DTZMove> results, bool succeedIfIncompleteDTZInfo = false)
    {
      minDTZ = -1;

      if (!PreparePos(in pos, out FathomPos fathomPos))
      {
        results = null;
        return new FathomProbeMove() { Result = FathomWDLResult.Failure };
      }

      // Currently feature disabled, to enable allocate this array
      Span<uint> resultsArray = stackalloc uint[FathomMoveGen.TB_MAX_MOVES];

      uint res = probe.tb_probe_root(fathomPos.White, fathomPos.Black, fathomPos.Kings,
                                     fathomPos.Queens, fathomPos.Rooks, fathomPos.Bishops, fathomPos.Knights, fathomPos.Pawns,
                                     fathomPos.Rule50, fathomPos.Castling, fathomPos.EnPassant, fathomPos.Turn, resultsArray,
                                     succeedIfIncompleteDTZInfo);      

      if (res == uint.MaxValue)
      {
        results = null;
        return new FathomProbeMove() { Result = FathomWDLResult.Failure };
      }

      FathomWDLResult wdlResult = (FathomWDLResult)FathomProbe.TB_GET_WDL((int)res);

      minDTZ = int.MaxValue;
      results = new List<DTZMove>(resultsArray.Length);
      bool exactlyOneMove = resultsArray[0] != uint.MaxValue && resultsArray[1] == uint.MaxValue;
      for (int i=0; i<resultsArray.Length;i++)
      {
        uint result = resultsArray[i];
        if (result == uint.MaxValue)
        {
          break;
        }

        uint dtz = FathomProbe.TB_GET_DTZ((int)result);
        if (dtz < minDTZ)
        {
          minDTZ = (int)dtz;
        }

        FathomWDLResult wdlMove = (FathomWDLResult)FathomProbe.TB_GET_WDL((int)result);
        if (succeedIfIncompleteDTZInfo && dtz == ISyzygyEvaluatorEngine.DTZ_IF_DTZ_INDETERMINATE_WDL_UNKNOWN)
        {
          if (wdlResult == FathomWDLResult.Loss)
          {
            // Every move must be a loss since the position is a loss.
            wdlMove = FathomWDLResult.Loss;
            dtz = ISyzygyEvaluatorEngine.DTZ_IF_DTZ_INDETERMINATE_WDL_KNOWN;
          }
          else if (wdlResult == FathomWDLResult.Win && exactlyOneMove)
          {
            // The position is a win and there is only one move, so this must be the winning move.
            wdlMove = FathomWDLResult.Win;
            dtz = ISyzygyEvaluatorEngine.DTZ_IF_DTZ_INDETERMINATE_WDL_KNOWN;
          }
          else
          {
            // Unknown, set as draw.
            wdlMove = FathomWDLResult.Draw;
          }
        }

        results.Add(new DTZMove(ToMGMove(result, in pos, false), (int)dtz, wdlMove));
      }


      MGMove move = ToMGMove(res, in pos, succeedIfIncompleteDTZInfo);
      return new FathomProbeMove()
      {
        Result = wdlResult,
        Move = move
      };
    }


    /// <summary>
    /// Converts a move from Fathom representation to MGMove.
    /// </summary>
    /// <param name="fathomResult"></param>
    /// <param name="position"></param>
    /// <returns></returns>
    private static MGMove ToMGMove(uint fathomResult, in Position position, bool nullMoveAllowed)
    {
      if (fathomResult == FathomProbe.TB_RESULT_STALEMATE
       || fathomResult == FathomProbe.TB_RESULT_CHECKMATE)
      {
        return default;
      }

      static Square ToSquare(int s) => Square.FromFileAndRank(FathomMoveGen.file(s), FathomMoveGen.rank(s));

      MGMove.MGChessMoveFlags flags = MGMove.MGChessMoveFlags.None;

      Square fromSquare = ToSquare((int)FathomProbe.TB_GET_FROM((int)fathomResult));
      Square toSquare = ToSquare((int)FathomProbe.TB_GET_TO((int)fathomResult));

      Piece piece = position.PieceOnSquare(fromSquare);
      Piece takenPiece = position.PieceOnSquare(toSquare);

      if (takenPiece.Type != PieceType.None)
      {
        flags |= MGMove.MGChessMoveFlags.Capture;
      }
      if (FathomProbe.TB_GET_EP((int)fathomResult) != 0)
      {
        flags |= MGMove.MGChessMoveFlags.EnPassantCapture;
      }

      // Set promotes flag
      flags |= FLAGS_MAP[FathomProbe.TB_GET_PROMOTES((int)fathomResult)];


      MGPositionConstants.MCChessPositionPieceEnum pieceEnum;
      int[] offsets = new int[] { 0, 1, 5, 2, 4, 6, 7 }; // Map from PieceType to MCChessPositionPieceEnum
      if (piece.Side == SideType.White)
      {
        pieceEnum = (MGPositionConstants.MCChessPositionPieceEnum)offsets[(int)piece.Type];
      }
      else
      {
        pieceEnum = (MGPositionConstants.MCChessPositionPieceEnum)(8 + offsets[(int)piece.Type]);
      }

      MGMove move;
      if (nullMoveAllowed && fromSquare.SquareIndexStartH1 == toSquare.SquareIndexStartH1)
      {
        move = default;
      }
      else
      {
        move = new MGMove((byte)fromSquare.SquareIndexStartH1, (byte)toSquare.SquareIndexStartH1, pieceEnum, flags);
      }

      return move;
    }

    static readonly MGMove.MGChessMoveFlags[] FLAGS_MAP =
      [
        MGMove.MGChessMoveFlags.None,
        MGMove.MGChessMoveFlags.PromoteQueen,
        MGMove.MGChessMoveFlags.PromoteRook,
        MGMove.MGChessMoveFlags.PromoteBishop,
        MGMove.MGChessMoveFlags.PromoteKnight
      ];



#if NOT

struct TbRootMove
    {
      TbMove move;
      TbMove pv[TB_MAX_PLY];
      uint pvSize;
      int32_t tbScore, tbRank;
    };

    struct TbRootMoves
    {
      uint size;
      struct TbRootMove moves[TB_MAX_MOVES];
};

    /*
     * Use the DTZ tables to rank and score all root moves.
     * INPUT: as for tb_probe_root
     * OUTPUT: TbRootMoves structure is filled in. This contains
     * an array of TbRootMove structures.
     * Each structure instance contains a rank, a score, and a
     * predicted principal variation.
     * RETURN VALUE:
     *   non-zero if ok, 0 means not all probes were successful
     *
     */
    public static int tb_probe_root_dtz(
        ulong _white,
        ulong _black,
        ulong _kings,
        ulong _queens,
        ulong _rooks,
        ulong _bishops,
        ulong _knights,
        ulong _pawns,
        uint _rule50,
        uint _castling,
        uint _ep,
        bool _turn,
        bool hasRepeated,
        bool useRule50,
    struct TbRootMoves *_results);

/*
// Use the WDL tables to rank and score all root moves.
// This is a fallback for the case that some or all DTZ tables are missing.
 * INPUT: as for tb_probe_root
 * OUTPUT: TbRootMoves structure is filled in. This contains
 * an array of TbRootMove structures.
 * Each structure instance contains a rank, a score, and a
 * predicted principal variation.
 * RETURN VALUE:
 *   non-zero if ok, 0 means not all probes were successful
 *
 */
public static int tb_probe_root_wdl(ulong _white,
    ulong _black,
    ulong _kings,
    ulong _queens,
    ulong _rooks,
    ulong _bishops,
    ulong _knights,
    ulong _pawns,
    uint _rule50,
    uint _castling,
    uint _ep,
    bool _turn,
    bool useRule50,
    TbRootMoves results)
    {
      return -1;
    }
#endif

  }

}