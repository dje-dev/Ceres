// What all parts of the program use: sizes of a net, reading of its constants, and how threads share a position. The same code runs every net; its sizes are in the constants
#pragma once
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#ifdef BLOB      // a block of machine code without a library (blob.c)
void *memcpy(void *, const void *, size_t); void *memset(void *, int, size_t); int memcmp(const void *, const void *, size_t);
#define memcpy __builtin_memcpy      // so that small copies are single instructions
#define memset __builtin_memset
#define memcmp __builtin_memcmp
#else
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#endif
#define INLINE static inline __attribute__((always_inline))
enum { S = 64, FEATURES = 137, MOVES = 1858, D = 32, LAT = 64, KS = LAT + S, HIDDEN = 128, MOST_HEADS = 32 };      // squares, bytes of a square, moves, width of a head, Smolgen's latent numbers, inputs of its last product, width of the action head
// layers; W: width; H = W / 32: heads; F: width of the feed-forward layers; P: numbers which each square gets from the pieces on the board; square: numbers of each square for Smolgen (0: relative positions and opacity);
// numbers: of each square for the action head and the large heads; small: kind of the heads; embed: inputs of the first product; M: square + H, filled up to a multiple of 8
typedef struct { int layers, W, H, F, P, square, numbers, small, embed, M; } Size;
#ifdef BLOB      // in billions of ticks of the clock that every processor has
#ifdef __x86_64__
static double seconds() { return 1e-9 * __builtin_ia32_rdtsc(); }
#else
static double seconds() { uint64_t t; asm volatile("mrs %0, cntvct_el0" : "=r"(t)); return 1e-9 * t; }
#endif
#else
static double seconds() { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static void *space(size_t bytes) { void *p = aligned_alloc(128, (bytes + 255) / 128 * 128); if (!p) { fprintf(stderr, "no memory\n"); exit(1); } return p; }
#endif
INLINE float root(float x) { return __builtin_sqrtf(x); }      // (one instruction; the options must allow the compiler to ignore errno)
typedef struct { const char *at; char *memory; int good; } Reader;        // while loading: next array of the constants, next free memory, whether everything can be used
static const void *take(Reader *p, size_t bytes) { const char *r = p->at; p->at += (bytes + 63) / 64 * 64; return r; }        // arrays one after the other, each filled up to a multiple of 64 bytes
static int up(int n, int m) { return (n + m - 1) / m * m; }
static void *room(char **memory, size_t bytes) { char *r = *memory; *memory += (bytes + 127) / 128 * 128; return r; }

// Threads which share a position meet here. They wait actively, because it takes less than a microsecond. After a while without success they let others go first (yield: a function of the operating system), because one of them may have lost its core
typedef struct { int threads, windows; void *yield; _Atomic int arrived __attribute__((aligned(128))), turn __attribute__((aligned(128))); } __attribute__((aligned(128))) Barrier;
static void rest(void) {
#ifdef __ARM_NEON
  asm volatile("isb");
#else
  __builtin_ia32_pause();
#endif
}
// (asm behind a call: otherwise the compiler makes a jump of it, or one call for both systems, without the 32 bytes of stack that functions of Windows may use)
static __attribute__((noinline)) void give_way(const Barrier *b) {
#ifdef __x86_64__
  if (b->yield && b->windows) { ((__attribute__((ms_abi)) void (*)(void))b->yield)(); asm volatile("# Windows"); return; }
#endif
  if (b->yield) { ((void (*)(void))b->yield)(); asm volatile("# Linux"); } else rest(); }
// A thread gives its core to others only now and then (about every 50 us): a program of low priority keeps it for milliseconds then, and all other threads of the team wait for this one
#ifdef __ARM_NEON
enum { PAUSES = 5000 };
#else
enum { PAUSES = 2000 };
#endif
static void meet(Barrier *b) {
  if (b->threads == 1) return; int t = atomic_load_explicit(&b->turn, memory_order_relaxed);
  if (atomic_fetch_add(&b->arrived, 1) == b->threads - 1) { atomic_store(&b->arrived, 0); atomic_store_explicit(&b->turn, t + 1, memory_order_release); } else for (int k = 1; atomic_load_explicit(&b->turn, memory_order_acquire) == t; k++) if (k % PAUSES) rest(); else give_way(b); }
// The share of a thread. Steps by rows (norms, codes): rows r0 to r1 - 1. Products: the threads form groups; a group has rows R0 to R1 - 1, and each of its threads some of the columns. So a thread needs only these columns of the weights and keeps them in
// its own cache. (With all columns for fewer rows it would read the whole net for each position: 16 threads were hardly faster than 8.) A thread should always have the same id, on the same core
enum { GROUPS = 8, MOST_THREADS = 32 };
typedef struct { int id, threads, column, columns, r0, r1, R0, R1; Barrier *all, *group; } Share;
static int columns_of(int threads, int H) { int c = 1; while (2 * c <= threads && 2 * c <= H) c *= 2; return c; }      // a thread has at least 32 of the W columns: one cache line in half precision
static void barriers(Barrier *all, Barrier *group, int threads, int H, void *yield, int windows) { for (int g = -1; g < GROUPS; g++) { Barrier *b = g < 0 ? all : group + g; memset(b, 0, sizeof(Barrier)); b->threads = g < 0 ? threads : columns_of(threads, H); b->yield = yield; b->windows = windows; } }
static Share share(Barrier *all, Barrier *group, int id) { int T = all->threads, C = group->threads, rows = S / T, g = id / C; return (Share){id, T, id % C, C, id * rows, (id + 1) * rows, g * C * rows, (g + 1) * C * rows, all, group + g}; }
INLINE int part(int n, int c, int C) { return n / 32 * c / C * 32; }
#define PART(n) part(n, m->column, m->columns), part(n, m->column + 1, m->columns)
