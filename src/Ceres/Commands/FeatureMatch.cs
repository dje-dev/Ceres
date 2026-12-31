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
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;

using Ceres.Base.DataTypes;
using Ceres.Base.Misc;
using Ceres.Chess;
using Ceres.Chess.GameEngines;
using Ceres.Chess.NNEvaluators;
using Ceres.Chess.NNEvaluators.Defs;
using Ceres.Chess.NNEvaluators.Specifications;
using Ceres.Chess.UserSettings;
using Ceres.Features.GameEngines;
using Ceres.Features.Tournaments;
using Ceres.MCGS.GameEngines;
using Ceres.MCGS.Search.Params;
using Chess.Ceres.PlayEvaluation;

#endregion

namespace Ceres.Commands
{
  /// <summary>
  /// Command MATCH: two nets play each other in this process, with the search engine MCGS and the tournament manager,
  /// or one net plays Stockfish or Lc0. For example:
  ///   Ceres MATCH network=NET1 network-opponent=NET2 limit=400nm game-pairs=500 threads=64 openings=book.epd
  ///   Ceres MATCH network=NET1 opponent=stockfish limit=1sm sf-threads=8 openings=book.epd
  ///   Ceres MATCH network=NET1 opponent=lc0 network-opponent=LC0:703810 limit=15+0.25sg openings=book.epd
  ///   Ceres MATCH network=NET1 network-opponent=NET2 limit=1sm slots=GPU:0,1,2 openings=book.epd
  ///
  /// With one game at a time (the default) every player has evaluators of its own, as in a tournament. The same holds with device slots,
  /// where several games run at the same time, each on the GPU of its slot. With threads all games share the evaluators of a net,
  /// which is the only efficient way to play many games with few nodes per move.
  /// </summary>
  public static class FeatureMatch
  {
    /// <summary>
    /// Hash size per thread of Stockfish if none is specified (as the defaults of the reference engine in Ceres.json: 2048 MB for 8 threads).
    /// </summary>
    const int STOCKFISH_HASH_MB_PER_THREAD = 256;

    /// <summary>
    /// Smallest number of complete pairs from which the Elo difference and its error are calculated from pairs.
    /// </summary>
    const int MIN_PAIRS_FOR_ELO = 20;

    const string ID_1 = "Ceres1";

    enum OpponentType { Ceres, Stockfish, Lc0 }

    static readonly string[] VALID_KEYS =
    [
      "NETWORK", "NETWORK-OPPONENT", "OPPONENT", "DEVICE", "DEVICE-OPPONENT", "LIMIT", "LIMIT-OPPONENT", "GAME-PAIRS", "OPENINGS",
      "SLOTS", "THREADS", "STREAMS", "BATCH", "MINUTES", "LOG", "SHOW-MOVES", "PRUNING", "SEARCH", "SEARCH-OPPONENT", "SF-THREADS", "SF-HASH"
    ];

    internal const string HELP =
    @"  MATCH - Two nets play each other (search engine MCGS), or a net plays Stockfish or Lc0. Every opening is played twice with colors reversed.

    Examples              :  Ceres MATCH network=NET1 network-opponent=NET2 limit=400nm game-pairs=500 threads=64 openings=book.epd
                             Ceres MATCH network=NET1 opponent=stockfish limit=1sm sf-threads=8 openings=book.epd
                             Ceres MATCH network=NET1 opponent=lc0 network-opponent=LC0:703810 limit=15+0.25sg openings=book.epd
                             Ceres MATCH network=NET1 network-opponent=NET2 limit=1sm ""slots=GPU:0,1,2"" openings=book.epd
                             (Quote arguments with commas, parentheses, | or ; because shells such as PowerShell treat them specially.)

    network               :  net of the first player, Ceres1 (default: from the settings file)
    network-opponent      :  net of the second player, Ceres2. With opponent=lc0 a net in the format of Lc0 (default: same as network)
    opponent              :  stockfish or lc0 instead of a second Ceres. Both use the same tablebases as Ceres.
                             stockfish: the program is StockfishPath in Ceres.json, or else from the search path or the usual folders.
                             lc0: the program is LC0ExeName in the folder DirLC0Binaries of Ceres.json. Except for tablebases, cache,
                             threads and backend it plays with its own defaults (CPUCT etc.). Every game starts an Lc0 of its own
    device                :  device of the first player, for example GPU:0#CNET (default: from the settings file)
    device-opponent       :  device of the second player (default: same as device), for example to compare two inference engines with the same net.
                             For Lc0 only the numbers of the GPUs count
    limit, limit-opponent :  400nm = nodes per move, 0.5sm = seconds per move, 60sg or 60+1sg = seconds per game (and increment),
                             1nm = policy only, bv = value only (best move by the value of the positions after it).
                             Against Stockfish limit-opponent is needed unless limit is a time
    sf-threads            :  threads of Stockfish (default 1)
    sf-hash               :  hash of Stockfish in MB (default 256 per thread, at most a quarter of the memory for all games together)
    game-pairs            :  number of pairs (default 100)
    openings              :  PGN or EPD file (default: one pair from the start position)
    slots                 :  one game at a time on each of these GPUs, every game with evaluators of its own: GPU:0,1,2 = three games.
                             GPU:0*2 = two games on GPU 0, GPU:(0,1) = one game on both GPUs (same syntax as in TOURN).
                             The engines (such as #CNET) come from device and device-opponent. For long games, instead of threads
    threads               :  games at the same time (default 1). With more than one all games share the evaluators of a net,
                             on all GPUs of device. For many games with few nodes
    streams               :  only with threads above 1: number of shared evaluators per net and GPU (default 3)
    batch                 :  only with threads above 1: positions which start a batch of a shared evaluator (default 128)
    minutes               :  stop after this time
    show-moves            :  true: show every move if one game is played at a time (default false)
    log                   :  file to which the output of the tournament is written, too (default: only the screen)
    pruning               :  smart pruning, which ends a search early when its best move is settled. Default: on (as in UCI),
                             but off for a player whose limit is in nodes per move
    search, search-opponent :  fields of ParamsSearch or ParamsSearchExecution of a player, for example ""search=EnableTablebases:false"".
                             A player loads its net twice for overlapping batches. With ""search=DualEvaluators:false"" it does so only once
";


    public static void Execute(string keyValueArgs)
    {
      KeyValueSetParsed keys = new(keyValueArgs, VALID_KEYS);
      string Get(string key, string defaultValue) => keys.GetValueOrDefault(key, defaultValue, false);
      int Number(string key, int defaultValue) => int.Parse(Get(key, defaultValue.ToString()));

      string net1 = Get("Network", CeresUserSettingsManager.Settings.DefaultNetworkSpecString);
      string net2 = Get("Network-opponent", null);
      OpponentType opponentType = ParseOpponent(Get("Opponent", null));
      bool againstStockfish = opponentType == OpponentType.Stockfish;
      bool againstLc0 = opponentType == OpponentType.Lc0;
      if (againstLc0)
      {
        net2 ??= net1;
      }
      else if (againstStockfish == (net2 != null))
      {
        DispatchCommands.ShowErrorExit("MATCH requires network-opponent=<net>, opponent=lc0 or opponent=stockfish (Ceres help MATCH lists all options)");
      }

      if (againstStockfish && Get("Device-opponent", null) != null)
      {
        DispatchCommands.ShowErrorExit("MATCH accepts no device-opponent against Stockfish");
      }
      if ((againstStockfish || againstLc0) && Get("Search-opponent", null) != null)
      {
        DispatchCommands.ShowErrorExit("MATCH accepts search-opponent only for a second Ceres, not against Stockfish or Lc0");
      }

      string device1 = Get("Device", CeresUserSettingsManager.Settings.DefaultDeviceSpecString);
      string device2 = Get("Device-opponent", device1);
      if (string.IsNullOrEmpty(net1) || string.IsNullOrEmpty(device1))
      {
        DispatchCommands.ShowErrorExit("MATCH requires network and device, or DefaultNetworkSpecString and DefaultDeviceSpecString in Ceres.json");
      }

      string limitString1 = Get("Limit", "400nm");
      string limitString2 = Get("Limit-opponent", limitString1);
      SearchLimit limit1 = SearchLimitSpecificationString.Parse(limitString1);
      if (againstStockfish && !limit1.IsTimeLimit && Get("Limit-opponent", null) == null)
      {
        DispatchCommands.ShowErrorExit("MATCH against Stockfish requires limit-opponent unless limit is a time, because its nodes are not comparable "
                                     + "with those of a net (it searches roughly a million per second and thread)");
      }
      SearchLimit limit2 = SearchLimitSpecificationString.Parse(limitString2);

      // Device slots determine the number of games at the same time, and every game has evaluators of its own.
      string slots = Get("Slots", null);
      if (slots != null && Get("Threads", null) != null)
      {
        DispatchCommands.ShowErrorExit("MATCH accepts either slots or threads (slots=GPU:0,1,2 plays three games at the same time, "
                                     + "slots=GPU:0*2 two games on GPU 0)");
      }
      int numGames = slots == null ? Number("Threads", 1) : new NNDeviceSlots(slots).TotalStreams;
      int numSharedEvaluators = slots == null && numGames > 1 ? Number("Streams", 3) : 0;

      NNEvaluatorPooled.DefaultDispatchMode = NNEvaluatorPooled.DispatchModeType.DeviceDriven;
      NNEvaluatorPooled.DefaultFullBatchSize = Number("Batch", 128);

      bool? pruning = Get("Pruning", null) is string pruningString ? bool.Parse(pruningString) : null;
      EnginePlayerDef playerA = MakePlayer(ID_1, net1, device1, limit1, numSharedEvaluators, pruning, Get("Search", null), out ParamsSearch paramsSearchA);
      string id2 = againstStockfish ? "SF" : againstLc0 ? "LC0" : "Ceres2";
      int[] deviceIDs = [0]; // used only by engines without shared evaluators, if several games run at the same time without slots
      EnginePlayerDef playerB;
      if (againstStockfish)
      {
        int numStockfishThreads = Number("SF-threads", GameEngineStockfish.DEFAULT_NUM_THREADS);
        int hashSizeMB = Number("SF-hash", DefaultStockfishHashMB(numStockfishThreads, numGames));
        playerB = MakeStockfish(id2, limit2, numStockfishThreads, hashSizeMB, paramsSearchA.EnableTablebases, out net2);
      }
      else if (againstLc0)
      {
        playerB = MakeLc0(id2, net2, device2, limit2, pruning, paramsSearchA.EnableTablebases);
        deviceIDs = playerB.EngineDef.GetEvaluatorDef().DeviceIndices;
      }
      else
      {
        playerB = MakePlayer(id2, net2, device2, limit2, numSharedEvaluators, pruning, Get("Search-opponent", null), out _);
      }

      // Same output as TOURN: one line for every game and the tables at the end, on request also to a file.
      string logFileName = Get("Log", null);
      TextWriter logger = logFileName == null ? Console.Out
                                              : new TextWriterMulti(Console.Out, new StreamWriter(logFileName) { AutoFlush = true });

      TournamentDef def = new("MATCH", playerA, playerB)
      {
        NumGamePairs = Number("Game-pairs", 100),
        OpeningsFileName = Get("Openings", null),
        OpeningRandomization = OpeningRandomizationEnum.ShuffleDeterministic,
        ShowGameMoves = bool.Parse(Get("Show-moves", "false")),
        DeviceSlots = slots,
        Logger = logger
      };

      Stopwatch stopwatch = Stopwatch.StartNew();
      double maxMinutes = double.Parse(Get("Minutes", "0"), CultureInfo.InvariantCulture);
      def.PerGameCallback = _ => maxMinutes > 0 && stopwatch.Elapsed.TotalMinutes >= maxMinutes;

      TournamentManager manager = slots != null ? new TournamentManager(def) : new TournamentManager(def, numGames, deviceIDs);
      TournamentResultStats result = manager.RunTournament();
      (string on1, string on2) = device1 == device2 ? ("", "") : ($" on {device1}", $" on {device2}");
      Report($"MATCH {ID_1} = {net1}{on1} ({limitString1}) against {id2} = {net2}{on2} ({limitString2}):", id2, result, stopwatch);

      foreach ((string id, string opponent) in new[] { (ID_1, id2), (id2, ID_1) })
      {
        PlayerStat player = result.GetPlayer(id, opponent);
        double seconds = Math.Max(1e-3, player.PlayerTotalTime);
        Console.WriteLine(Text($"{id}: {player.PlayerTotalNodes / seconds:N0} nodes and {player.PlayerTotalEvaluations / seconds:N0} evaluations ")
                        + "per second of its thinking time" + (numGames > 1 ? $" (each of the {numGames} games)" : ""));
      }

      System.Environment.Exit(0);
    }


    static EnginePlayerDef MakePlayer(string id, string net, string device, SearchLimit limit, int numSharedEvaluators, bool? pruning,
                                      string settings, out ParamsSearch paramsSearch)
    {
      paramsSearch = new();
      if (numSharedEvaluators > 0)
      {
        // GPU:0#TensorRTNative becomes GPU:0,0,0#TensorRTNative:POOLED=MATCH_A
        string[] parts = device.Split('#');
        string index = parts[0][(parts[0].IndexOf(':') + 1)..];
        string engine = parts.Length > 1 ? "#" + parts[1] : "";
        device = $"GPU:{string.Join(',', Enumerable.Repeat(index, numSharedEvaluators))}{engine}:POOLED=MATCH_{id}";
        paramsSearch.Execution.DualEvaluators = false;
      }

      if (!IsPruningEnabled(pruning, limit))
      {
        paramsSearch.FutilityPruningStopSearchEnabled = false;
        paramsSearch.MoveFutilityPruningAggressiveness = 0;
      }

      foreach (string setting in settings?.Split(',') ?? [])
      {
        string[] parts = setting.Split(':', 2);
        FieldInfo field = FindField(typeof(ParamsSearch), parts[0]) ?? FindField(typeof(ParamsSearchExecution), parts[0]);
        if (field == null || parts.Length < 2)
        {
          throw new Exception($"{setting}: expected the name of a field of ParamsSearch or ParamsSearchExecution and its value, "
                            + "for example EnableTablebases:false");
        }
        object owner = field.DeclaringType == typeof(ParamsSearchExecution) ? paramsSearch.Execution : paramsSearch;
        field.SetValue(owner, field.FieldType.IsEnum ? Enum.Parse(field.FieldType, parts[1], true)
                                                     : Convert.ChangeType(parts[1], field.FieldType, CultureInfo.InvariantCulture));
      }

      static FieldInfo FindField(Type type, string name)
        => type.GetFields().SingleOrDefault(f => f.Name.Equals(name, StringComparison.OrdinalIgnoreCase));

      bool pruningEnabled = paramsSearch.FutilityPruningStopSearchEnabled && paramsSearch.MoveFutilityPruningAggressiveness > 0;
      Console.WriteLine($"{id}: {net} on {device}, smart pruning {(pruningEnabled ? "on" : "off")}");

      NNEvaluatorDef evaluatorDef = NNEvaluatorDef.FromSpecification(net, device);
      return new EnginePlayerDef(new GameEngineDefCeresMCGS(id, evaluatorDef, paramsSearch, new ParamsSelect(), true, limit), limit);
    }


    static OpponentType ParseOpponent(string opponent)
    {
      switch (opponent?.ToUpper())
      {
        case null:
          return OpponentType.Ceres;
        case "STOCKFISH" or "SF":
          return OpponentType.Stockfish;
        case "LC0":
          return OpponentType.Lc0;
        default:
          DispatchCommands.ShowErrorExit($"opponent={opponent}: only stockfish and lc0 are possible (for a second Ceres use network-opponent)");
          return default;
      }
    }


    /// <summary>
    /// Lc0 as configured in Ceres.json (DirLC0Binaries, LC0ExeName) and in GameEngineDefLC0, otherwise with its own defaults.
    /// </summary>
    static EnginePlayerDef MakeLc0(string id, string net, string device, SearchLimit limit, bool? pruning, bool ceresUsesTablebases)
    {
      // Lc0 has backends of its own, therefore only the numbers of the GPUs are used.
      string gpus = device.Split('#')[0];
      NNEvaluatorDef evaluatorDef = NNEvaluatorDef.FromSpecification(net, gpus);
      if (evaluatorDef.Nets.Length != 1 || evaluatorDef.Nets[0].Net.Type != NNEvaluatorType.LC0)
      {
        DispatchCommands.ShowErrorExit($"opponent=lc0 requires a net in the format of Lc0, for example network-opponent=LC0:703810 (not {net})");
      }

      string exePath = null;
      try
      {
        exePath = CeresUserSettingsManager.GetLC0ExecutableFileName();
      }
      catch (Exception exc)
      {
        DispatchCommands.ShowErrorExit($"{exc.Message} (Ceres.json needs DirLC0Binaries, the folder of Lc0, and LC0ExeName if the program is not named lc0)");
      }

      bool pruningEnabled = IsPruningEnabled(pruning, limit);
      Console.WriteLine($"{id}: {net} on {gpus}, smart pruning {(pruningEnabled ? "on" : "off")}, {exePath}");
      if (!ceresUsesTablebases && CeresUserSettingsManager.Settings.TablebaseDirectory != null)
      {
        ConsoleUtils.WriteLineColored(ConsoleColor.Yellow, "NOTE: Lc0 uses the tablebases of Ceres.json although Ceres does not.");
      }
      return new EnginePlayerDef(new GameEngineDefLC0(id, evaluatorDef, !pruningEnabled), limit);
    }


    /// <summary>
    /// With a limit in nodes per move the nodes saved by smart pruning would be lost instead of being used for later moves.
    /// </summary>
    static bool IsPruningEnabled(bool? pruning, SearchLimit limit) => pruning ?? limit.Type != SearchLimitType.NodesPerMove;


    /// <summary>
    /// Stockfish from the place which GameEngineStockfish finds (StockfishPath in Ceres.json first),
    /// with the tablebases of Ceres exactly if the other player uses them.
    /// </summary>
    static EnginePlayerDef MakeStockfish(string id, SearchLimit limit, int numThreads, int hashSizeMB, bool useTablebases, out string description)
    {
      string exePath = GameEngineStockfish.ResolveEXEPath();
      string tablebases = useTablebases ? CeresUserSettingsManager.Settings.TablebaseDirectory : null;
      GameEngineDefUCI engineDef = new(id, new GameEngineUCISpec(id, exePath, numThreads, hashSizeMB, tablebases));

      description = $"{exePath} threads={numThreads} hash={hashSizeMB}mb";
      Console.WriteLine($"Opponent: {description} tablebases={tablebases ?? "none"}");
      return new EnginePlayerDef(engineDef, limit);
    }


    static int DefaultStockfishHashMB(int numStockfishThreads, int numGames)
    {
      long memoryMB = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / (1024 * 1024);
      return (int)Math.Max(16, Math.Min(STOCKFISH_HASH_MB_PER_THREAD * (long)numStockfishThreads, memoryMB / 4 / numGames));
    }


    static void Report(string title, string id2, TournamentResultStats stats, Stopwatch stopwatch)
    {
      PentanomialResult pairs = stats.PentanomialFor(ID_1, id2);
      PlayerStat player = stats.GetPlayer(ID_1, id2);
      int numGames = player.PlayerWins + player.Draws + player.PlayerLosses;

      // Pairs give the better estimate, but only if there are enough of them (a few pairs with the same result would show an error of 0).
      string elo = ", no Elo estimate possible yet";
      if (pairs.NumPairs >= MIN_PAIRS_FOR_ELO && double.IsFinite(pairs.Elo) && double.IsFinite(pairs.EloErrorMargin))
      {
        elo = Text($", Elo of {ID_1} {pairs.Elo:+0.0;-0.0;0.0} +-{pairs.EloErrorMargin:F1} (one sigma, from {pairs.NumPairs} complete pairs)");
      }
      else if (numGames > 1)
      {
        (float min, float avg, float max) = EloCalculator.EloConfidenceInterval(player.PlayerWins, player.Draws, player.PlayerLosses);
        if (float.IsFinite(min) && float.IsFinite(max) && max > min)
        {
          elo = Text($", Elo of {ID_1} {avg:+0;-0;0} +-{(max - min) / 2:F0} (one sigma, from single games)");
        }
      }

      Console.WriteLine($"{title} {numGames} games, {ID_1} won {player.PlayerWins}, drew {player.Draws}, lost {player.PlayerLosses}{elo}, "
                      + Text($"{stopwatch.Elapsed.TotalMinutes:F1} minutes"));
    }


    static string Text(FormattableString text) => text.ToString(CultureInfo.InvariantCulture);
  }
}
