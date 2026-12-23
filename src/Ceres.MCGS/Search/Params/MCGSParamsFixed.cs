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

using System.Diagnostics;
using System.Runtime.CompilerServices;
using Ceres.Base.Environment;
using Ceres.Base.Misc;
using Ceres.Base.OperatingSystem;
using Ceres.Chess.UserSettings;
using Ceres.MCGS.Graphs.GraphStores;
using Ceres.MCGS.Utils;

#endregion

namespace Ceres.MCGS.Search.Params;

/// <summary>
/// Constant definitions of fixed parameters used to control 
/// various aspects of the MCGS engine.
/// </summary>
public static class MCGSParamsFixed
{
  /// <summary>
  /// If graph rewriting operations should be logged to console.
  /// </summary>
  public const bool GRAPH_REWRITE_DUMP_REUSE_DIAGNOSTICS = false;

  public const bool DUMP_EARLY_SMOOTHING_BOOST = false;

  /// <summary>
  /// If true, the game limit manager (ManagerGameLimitCeresMCGS) emits one
  /// comprehensive line per move to the console showing every input and
  /// intermediate factor that produced the time/nodes allocation, the return
  /// path taken, and the final allocated value (with the binding clamp, if any).
  /// Intended as a debugging/analysis convenience; has no effect on play.
  /// </summary>
  public const bool DUMP_LIMIT_CALC = false;

  public const bool LOG_LIVE_STATS = false;

  /// <summary>
  /// If true, transposition hash tables use ConcurrentDictionary (legacy behavior).
  /// If false, uses ExtendibleConcurrentHashMap which avoids stop-the-world resize pauses.
  /// </summary>
  public const bool USE_LEGACY_CONCURRENT_DICTIONARY = false;

  /// <summary>
  /// If the standalone transposition table uses ConcurrentDictionaryFlat, which locates an entry with a
  /// single (prefetchable) cache miss, rather than ConcurrentDictionaryExtendible which needs a chain
  /// of about four dependent ones. Can be switched off for A/B timing by setting the environment
  /// variable CERES_FLAT_TT=0 (static readonly, thus a constant to the optimizing JIT).
  /// </summary>
  public static readonly bool UseFlatTranspositionTable = System.Environment.GetEnvironmentVariable("CERES_FLAT_TT") != "0";

  /// <summary>
  /// If the transposition table line for an unexpanded child is prefetched as soon as the hash of the
  /// child position is known, so that the miss overlaps with generation of the moves of the child.
  /// Applicable only with UseFlatTranspositionTable and if prefetch is supported (CERES_PREFETCH_TT=0 disables).
  /// </summary>
  public static readonly bool PrefetchTranspositionTable = System.Environment.GetEnvironmentVariable("CERES_PREFETCH_TT") != "0";

  /// <summary>
  /// If the backup phase prefetches the path slots, edges and nodes of paths a few positions ahead of
  /// the one being backed up. All of these addresses are known in advance, whereas without lookahead
  /// each level of each path takes its misses one after another (CERES_PREFETCH_BACKUP=0 disables).
  /// </summary>
  public static readonly bool PrefetchBackupLookahead = System.Environment.GetEnvironmentVariable("CERES_PREFETCH_BACKUP") != "0";

  /// <summary>
  /// If the select phase processes pending descents in breadth first (rather than depth first) order.
  ///
  /// Descending a line which is not in cache is a chain of dependent misses at each level (node, edge
  /// headers, edges) which nothing can be overlapped with if the line is followed all the way down before
  /// starting the next. With the pending descents in a queue the data for those
  /// a few positions from the front can be prefetched while others are processed.
  ///
  /// The order in which paths are extended changes, but only in ways
  /// which also arise if the select phase uses multiple threads (CERES_INTERLEAVED_SELECT=1 enables).
  /// </summary>
  public static readonly bool InterleavedSelect = System.Environment.GetEnvironmentVariable("CERES_INTERLEAVED_SELECT") == "1";

  /// <summary>
  /// Number of positions from the front of the queue at which edges are prefetched (with InterleavedSelect).
  /// </summary>
  public static readonly int InterleavedSelectPrefetchDistance
    = int.Parse(System.Environment.GetEnvironmentVariable("CERES_INTERLEAVED_DISTANCE") ?? "3");

  /// <summary>
  /// If the coordination of multiple paths passing through one path visit during backup uses a lock within
  /// the visit itself (and none at all for the majority of visits, used by a single path), rather than the
  /// lock of the associated graph node. The latter requires an additional cache line in exclusive state,
  /// which near the root is highly contended (CERES_BACKUP_SLOT_MERGE=0 disables, for A/B timing).
  /// </summary>
  public static readonly bool BackupMergeUsesVisitLock = System.Environment.GetEnvironmentVariable("CERES_BACKUP_SLOT_MERGE") != "0";

  /// <summary>
  /// If in-flight counters of edges are updated using ordinary rather than interlocked operations where the
  /// lock of the parent node (which protects them) is held. (CERES_PLAIN_INFLIGHT=0 disables, for A/B timing).
  /// </summary>
  public static readonly bool PlainInFlightUpdates = System.Environment.GetEnvironmentVariable("CERES_PLAIN_INFLIGHT") != "0";

  /// <summary>
  /// If the backup phase prefetches each edge immediately before locking its parent node.
  /// Not effective since issued too late to be of use, and superseded by PrefetchBackupLookahead
  /// (CERES_PREFETCH_BACKUP_IMMEDIATE=1 enables, for A/B timing).
  /// </summary>
  public static readonly bool PrefetchBackupImmediate = System.Environment.GetEnvironmentVariable("CERES_PREFETCH_BACKUP_IMMEDIATE") == "1";

  #region Transposition dictionary initial sizing

  // The per-graph transposition dictionaries are "right-sized" up front from the search budget
  // (see MCGSSearch.EstimateInitialDictionaryCapacity) or, on the reuse/rewrite path, from the exact
  // reachable-set size (see GraphExtractor). This avoids a cascade of incremental growths as a long
  // search climbs from a small default to tens of millions of entries: directory doublings plus
  // per-bucket pre-allocation with the extendible map, or stop-the-world rehashes with the legacy
  // ConcurrentDictionary. The estimate only sets the STARTING capacity; the map still grows if needed.

  /// <summary>
  /// Floor for the initial transposition dictionary capacity hint (entries). Keeps tiny searches
  /// (e.g. a single-node probe) from over-allocating while still avoiding a pathologically small start.
  /// </summary>
  public const int DICTIONARY_SIZE_HINT_MIN = 16_384;

  /// <summary>
  /// Ceiling for the initial transposition dictionary capacity hint (entries). Bounds the up-front
  /// allocation (the extendible map pre-allocates one bucket object per (capacity / bucket-capacity)
  /// directory slot), so even a very large search budget cannot reserve an unreasonable amount of
  /// memory before any search work is done.
  /// </summary>
  public const int DICTIONARY_SIZE_HINT_MAX = 300_000_000;

  /// <summary>
  /// Multiplier applied to the estimated per-move search-node count to anticipate the accumulation of
  /// distinct positions across the multiple moves that share a single (reused) graph.
  /// </summary>
  public const double DICTIONARY_SIZE_HINT_REUSE_ACCUM_FACTOR = 30.0;

  /// <summary>
  /// Ceiling for the initial capacity of the transposition table of a new search if UseFlatTranspositionTable.
  ///
  /// This is deliberately small. Entries are scattered at random over the whole table, thus nearly all
  /// of its memory becomes resident as soon as a small fraction of its entries are in use, and an oversized
  /// table would waste gigabytes. On the other hand growth is inexpensive, since it happens
  /// one small segment at a time without ever pausing the search.
  /// </summary>
  public const int FlatTableInitialCapacityMax = 250_000;

  #endregion

  /// <summary>
  /// Ceiling for the "small tier" of graph store reservation. 
  /// A node-based search limit whose whole-game store estimate is at or below
  /// this value gets a store reserved at just that estimate (~33 GB of virtual address
  /// space at this ceiling, typically far less), so that many concurrent engines stay cheap. 
  /// All other searches reserve the full tier: reservation is reserve-only/commit-on-demand, so its only
  /// real cost is virtual address space (~1 KB/node of a ~128 TB budget). Should a small-tier store
  /// later prove too small, it is PROMOTED (copied into a full-tier store) rather than abandoned. 
  /// Time-based limits never take the small tier, so a promotion copy can never burn clock time.
  /// </summary>
  public const long SMALL_TIER_MAX_STORE_NODES = 32_000_000;

  public const bool DEBUG_MODE = false;
  public const bool LOGGING_ENABLED = false; // performance degradation high when in Debug mode
  public const bool LOG_ECHO_INLINE = false;

  public const bool VALIDATE_GRAPH_EACH_BATCH = false;

  /// <summary>
  /// If true, TPS (Tempered Posterior Search) major operations emit console
  /// traces: activation banner and backup V recomputation (with vanilla
  /// visit-weighted-Q comparison when the deviation is large).
  /// </summary>
  public const bool DEBUG_TPS = false;

  public const int LOGGING_EXCLUDE_ITERATOR_NUM = -1;

  public const int MIN_N_START_OVERLAP = 1500;


  /// <summary>
  /// Minimum magnitude of change in edge Q to allow propagation of backup
  /// to a parent node not on the visit path.
  /// This limits incurring the performance cost to only situations where there is a
  /// large potential benefit from immediate propagation.
  /// </summary>
  public const double PROPAGATE_OFF_VISIT_PARENTS_MIN_Q_DELTA = 0.005;


  /// <summary>
  /// If the values gathered during the select phase (W and N across all children)
  /// are used to compute and apply an updated Q value to the parent node.
  /// This propagates Q updates to other children (off the current visit path)
  /// that may have happened since the parent node was last visited.
  /// Tests confirm this reset very beneficial. 
  /// </summary>
  public const bool RESET_Q_DURING_SELECT_PHASE_FROM_ALL_CHILDREN = true;

  public const bool REFRESH_SIBLING_DURING_SELECT_PHASE = true;
  public const bool REFRESH_SIBLING_DURING_BACKUP_PHASE = false;

  public const bool UPDATE_MAXQ_SUBOPTIMALITY = false;

  /// <summary>
  /// If siblings should choose max(N) for Q.
  /// Tests at 45s+0.75s suggest Elo at least 10 worse when enabled.
  /// </summary>
  public const bool USE_PSEUDOTRANSPOSITION_MAX_N_NODE_ONLY = false;

  public const float SIBLING_POWER_SHRINK_SIBLING_N = 1;

  /// <summary>
  ///  The fraction of weight used for sibling values when in 
  ///  PositionAndHistory mode.
  ///  Suite tests suggested values less than 0.65 are better, for example 0.4 or 0.5.
  /// </summary>
  public const float SIBLING_WT_MAX_FRACTION = 0.50f;

  public const float MOVE_ORDERING_MIN_RATIO_POLICY = 0.15f;

  /// <summary>
  ///  Someday we might also store ActionV at edges (but would grow size of edges).
  /// </summary>
  public const bool GEDGE_HAS_ACTIONV = false;

  /// If the DrawKnownToExistAmongChildren field is updated
  /// and used to adjust backed-up values so that 
  /// any "worse than draw" results are converted to draw results
  /// at the corresponding nodes to reflect more realistic 
  /// minimax optimal evaluation.
  /// </summary>
  public const bool ENABLE_DRAW_KNOWN_TO_EXIST = true; // possibly small benefit? (+3 Elo at 3k nodes)

  public const bool FIX_DRP_NEEDS_3_BEFORE_ROOT = true;

  /// <summary>
  /// If the redescent multiplier should be adjusted higher
  /// for linked transposition nodes with low absolute N.
  /// Two long tests (45s+0.75, 90+1.5 with T3D) suggested circa +10 to +15 Elo benefit.
  /// However a longer test (180+3 with T3D) was only +2 Elo.
  /// </summary>
  public const bool REDESCENT_MUTIPLIER_ADJUST = true;


  /// <summary>
  /// When stochastic redescent mode is enabled (ParamsSearch.RedescentStochasticProbability > 0),
  /// descent through a transposition node is forced (never short-circuited to the cached subtree
  /// value) while the parent node has fewer than this many visits. This warmup guarantees that
  /// freshly created / barely-explored nodes receive some genuine deepening before the
  /// transposition-stop short-circuit (IsTranspositionSufficientN) is permitted to apply.
  /// </summary>
  public const int REDESCENT_STOCHASTIC_FORCE_BELOW_PARENT_N = 5;


  // In tests, perhaps especially as N gets larger (e.g. 10000+), numbers less than 0.7 are better (e.g. 0.6 or 0.5)
  public const float RPO_VISIT_COUNT_SHRINK_POWER = 0.6f;//  e.g. 0.5, smaller powers lead to less severe pull toward prior policy
  public const bool RPO_USE_WEIGHTING = false;  // N.B. not yet fully implemented, e.g. in the RPO optimization algorithm

  public const bool VERBOSE_OUTPUT = false;

  public const bool LARGE_HARDWARE_CONFIG = true;

  public const bool TRACK_NODE_EDGE_UNCERTAINTY = false; // methodology is problematic due to aggregated backups

  /// <summary>
  /// If true, after every search completes the engine automatically emits the full search
  /// information dump (identical to issuing the UCI "dump-info" command) followed by a
  /// revaluation analysis (identical to "revalue-root N" with N = root N / 20), without being
  /// explicitly requested. Intended as a debugging/analysis convenience.
  /// </summary>
  public const bool ALWAYS_DUMP_SEARCH_INFO = false;

  /// <summary>
  /// Minimum probability threshold for top policy move to be considered for PV auto-extension.
  /// Only moves with policy probability above this threshold will trigger auto-extension.
  /// </summary>
  public const float AUTOEXTEND_MIN_TOP_MOVE_P = 0.5f;

  /// <summary>
  /// If additional integrity assertions (for both Debug and Release builds)
  /// should be enabled (resulting in thrown Exception if failure).
  /// Disabling this for final builds improves performance slightly.
  /// </summary>
#if DEBUG
  public const bool ENABLE_EXTENDED_RELEASE_ASSERTIONS = true;
#else
  public const bool ENABLE_EXTENDED_RELEASE_ASSERTIONS = false;
#endif

  public static void AssertNotNaN(double value)
  {
    bool isOK = !double.IsNaN(value) && !double.IsInfinity(value);
    Assert(isOK, "ValidateNotNaN failed");
  }


  public static void Assert(bool validated, string description)
  {
    if (ENABLE_EXTENDED_RELEASE_ASSERTIONS && !validated)
    {
      WriteCrashDumpFile(description);
      return;
    }
    else
    {
      Debug.Assert(validated, description);
    }
  }


  private static void WriteCrashDumpFile(string description)
  {
    string CRASH_DUMP_FN = $"{description}.dmp";
    CrashDump.WriteDump(@CRASH_DUMP_FN, Microsoft.Diagnostics.NETCore.Client.DumpType.Normal);

    // Dump stack trace to console first
    ConsoleUtils.WriteLineColored(System.ConsoleColor.Red, $"Validation failed {description}");
    ConsoleUtils.WriteLineColored(System.ConsoleColor.Yellow, "Stack trace:");
    ConsoleUtils.WriteLineColored(System.ConsoleColor.Yellow, System.Environment.StackTrace);
    
    ConsoleUtils.WriteLineColored(System.ConsoleColor.Red, $"Dumping crash dump to "
      + $"{System.Environment.CurrentDirectory} {CRASH_DUMP_FN}...");

    Debugger.Break();
    throw new System.Exception("Internal error: " + description);
  }

  /// <summary>
  /// If operating system large pages (2MB each under Windows) 
  /// should be used for the arrays of raw nodes ahd child infos.
  /// 
  /// This potentially reduces memory access time, but requires
  /// elevated priveleges and sufficient contiguous memory available 
  /// (which cannot be paged)
  /// 
  /// NOTE: On a dual socket machine performance was clearly inferior with large pages.
  ///       On a single socket machine performance was considerably improved, although
  ///       a limitation (on Windows only) is that larges pages is incompatible 
  ///       with incremental allocation under Windows.
  ///       
  /// NOTE: On Linux sometimes large page allocations may fail and seemingly cannot 
  ///       be detected in the mreserve or mprotect call, causing access violations.
  /// </summary>
  public static bool TryEnableLargePages => CeresUserSettingsManager.Settings.UseLargePages && SoftwareManager.IsLinux;

  /// <summary>
  /// In incremental storage mode memory is reserved at initialization
  /// but only actually committed incrementally as the search tree grows.
  /// </summary>
  public const bool STORAGE_USE_INCREMENTAL_ALLOC = GraphStoreConfig.STORAGE_USE_INCREMENTAL_ALLOC;

  public const int PARALLEL_SELECT_NUM_INITIAL_WORKERS = 4;
  public const int PARALLEL_SELECT_NUM_WORKERS_GROWTH_INCREMENT = 2;


  // **************************************
  //  NOTE: 
  // These shadowed in GraphStoreConfig
  // **************************************
  /// <summary>
  /// The use of int data type to encode N value within nodes limits 
  /// the number of possible visits within a tree.
  /// Furthermore, some data structures need to fit in an int
  /// (such as child edge block indices). 
  /// Although number of nodes may be much less than number of visits,
  /// exact guarantees are not available.
  /// Thus we use a value of about 1 billion currently.
  /// </summary>
  public const int MAX_VISITS = (int.MaxValue / 2) - 1_000_000;

  /// <summary>
  /// Type of prefetching to be used (if any) at certain points in search
  /// where it can be predicted which next data item will be needed.
  /// 
  /// Significant performance benefit is typically seem for larger searches (circa 10% speedup).
  /// </summary>
  public const Prefetcher.CacheLevel PrefetchCacheLevel = Prefetcher.CacheLevel.Level1;

  /// <summary>
  /// If the select phase prefetches the GNodeStruct of every expanded child about to
  /// receive visits as soon as the visit counts are known (before the parent Q reset and
  /// child processing). Otherwise the first touch of each child struct (in
  /// ProcessExpandedChild) is a dependent cache miss, serialized across children.
  /// Subject to PrefetchCacheLevel != None.
  /// </summary>
  public const bool PREFETCH_SELECT_CHILD_NODES = true;

  /// <summary>
  /// If the select phase prefetches a child's edge header block when deferring the
  /// recursive descent into it, so the block is (at least partly) in cache when the descent
  /// begins after the parent lock is released. Subject to PrefetchCacheLevel != None.
  /// </summary>
  public const bool PREFETCH_SELECT_CHILD_HEADERS = true;

  /// <summary>
  /// If the select phase prefetches the node's first expanded edge block at the start of the
  /// per-node frame (immediately after the deferred policy copy check), overlapping that miss
  /// with the setup work which precedes the gather of child statistics.
  /// Subject to PrefetchCacheLevel != None.
  /// </summary>
  public const bool PREFETCH_SELECT_FIRST_EDGE_BLOCK = true;

  /// <summary>
  /// If the gather of child statistics prefetches all (up to a bounded number of) expanded
  /// edge blocks up front, before the gather loop, so their misses overlap, rather than only
  /// one block ahead of the loop position. Subject to PrefetchCacheLevel != None.
  /// </summary>
  public const bool PREFETCH_GATHER_ALL_EDGE_BLOCKS = true;
}
