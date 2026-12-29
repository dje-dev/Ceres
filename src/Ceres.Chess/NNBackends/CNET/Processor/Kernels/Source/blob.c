// The nets on processors as a block of machine code without anything around it, so that Ceres can have it as a resource and call it from C#, like the kernels for graphics cards. The caller provides the memory and the threads, and makes the block executable.
// The code needs nothing from the operating system or a library, changes nothing in itself, and can stand at any address that is a multiple of 4,096. Large arrays on the stack are touched page by page (-fstack-clash-protection), as Windows wants it.
// make_block.sh makes the block. It begins with a table of 32-bit numbers: mark, version of this interface, kind of processor (0: Arm, 1: AVX2, 2: AVX-VNNI, 3: AVX-512), bytes of the block, then the offsets of the functions below; on x64 all of them a second time for the calling convention of Windows
#include "net.c"
// Copies and zeros: the compiler calls these by itself. noipa: it must not look inside, or it concludes from the types that numbers of other types are not touched, and reads them too early
#undef memcpy
#undef memset
#undef memcmp
#define OWN __attribute__((used, noipa, optimize("no-tree-loop-distribute-patterns")))
typedef uint64_t __attribute__((may_alias, aligned(1))) word;
OWN void *memcpy(void *d, const void *s, size_t n) { char *a = d; const char *b = s; for (; n >= 8; n -= 8, a += 8, b += 8) *(word *)a = *(const word *)b; while (n--) *a++ = *b++; return d; }
OWN void *memset(void *d, int v, size_t n) { char *a = d; while (n--) *a++ = v; return d; }
OWN int memcmp(const void *x, const void *y, size_t n) { const uint8_t *a = x, *b = y; for (; n--; a++, b++) if (*a != *b) return *a - *b; return 0; }
#ifdef __ARM_NEON
#define KIND 0
#elif defined(__AVX512VNNI__)
#define KIND 3
#elif defined(__AVXVNNI__)
#define KIND 2
#else
#define KIND 1
#endif
// need: whether the net can be run, and out[0]: bytes for the net made from these constants (its first 64 bytes are enough here), [1]: bytes for a team of threads, [2]: for its arrays, which teams of different sizes can share, [3]: results of a position. All memory at multiples of 128 bytes
// load: the net, in the order of this processor; returns whether everything fitted. The constants are not needed afterwards. team: for 1, 2, 4 ... 32 threads which calculate positions together; yield: a function without arguments that lets other threads go first, or 0
// run: called by each thread of the team, id 0 ... threads - 1. moves: how many and which, or 0. results: only the numbers of these moves are written (policy 1858, value 3, uncertainty 1, second value 3, action 1858 x 3)
// steps: one thread; adds the time of every step (layer.h: NAMES, then input block and heads) in billions of ticks. halves: n numbers in half precision
#define FUNCTIONS(NAME, HOW, WINDOWS) \
  HOW int64_t NAME(need)(const char *constants, int64_t bytes, int64_t *out) { Size z; if (!read_size(constants, bytes, &z)) return 0; out[0] = memory_for(bytes, &z); out[1] = sizeof(Team); out[2] = bytes_of_arrays(&z); out[3] = RESULTS; return 1; } \
  HOW int64_t NAME(load)(const char *constants, int64_t bytes, void *memory) { return load(constants, bytes, memory) == memory; } \
  HOW void NAME(team)(void *team, void *arrays, const void *net, int threads, void *yield) { prepare_team(team, arrays, &((const Net *)net)->size, threads, yield, WINDOWS); } \
  HOW void NAME(run)(const void *net, const uint8_t *position, const int16_t *moves, float *results, void *team, int id) { run(net, position, moves, results, team, id, 0); } \
  HOW void NAME(steps)(const void *net, const uint8_t *position, const int16_t *moves, float *results, void *team, double *time) { run(net, position, moves, results, team, 0, time); } \
  HOW void NAME(halves)(const float *x, int64_t n, uint16_t *out) { to_halves(x, n, out); }
#define HERE(x) here_##x
#define WINDOWS_(x) windows_##x
#define OFFSETS(x) #x "_need - blob_begin, " #x "_load - blob_begin, " #x "_team - blob_begin, " #x "_run - blob_begin, " #x "_steps - blob_begin, " #x "_halves - blob_begin"
FUNCTIONS(HERE, __attribute__((used)), 0)
#ifdef __x86_64__
FUNCTIONS(WINDOWS_, __attribute__((used, ms_abi)), 1)
#define MORE ", " OFFSETS(windows)
#else
#define MORE ", 0, 0, 0, 0, 0, 0"
#endif
#define TEXT_(x) #x
#define TEXT(x) TEXT_(x)
asm(".section .head, \"ax\"\n.global blob_begin\nblob_begin: .long 0x42555043, 2, " TEXT(KIND) ", blob_end - blob_begin, " OFFSETS(here) MORE "\n.balign 64\n.text\n");
