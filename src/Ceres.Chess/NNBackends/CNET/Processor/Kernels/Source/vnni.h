// The int8 products for x64 processors with VNNI: VPDPBUSD multiplies groups of four bytes, without sign by with sign, and adds the results to sums of 32 bits. AVX-512 VNNI: 64 bytes, AVX-VNNI: 32 bytes
//   codes of an input      rows, [row] [input]: bytes + 128, because one factor has no sign; 128 x the sum of the weights is taken away with the bias
//   weights                panels of COLUMNS columns: [panel] [4 inputs] [column] [4 weights]
#pragma once
#if defined(__AVX512VNNI__)
typedef uint8_t code; typedef __m512i ivec; enum { GROUP = 4, ROWS = 8, COLUMNS = 32, OFFSET = 128 }; static const char *VERSION = "AVX-512 VNNI";
INLINE vec to_vec(ivec a) { return _mm512_cvtepi32_ps(a); }
INLINE void store_codes(code *o, vec x) { _mm_storeu_si128((__m128i *)o, _mm_xor_si128(_mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(x)), _mm_set1_epi8(-128))); }
#elif defined(__AVXVNNI__)
typedef uint8_t code; typedef __m256i ivec; enum { GROUP = 4, ROWS = 6, COLUMNS = 16, OFFSET = 128 }; static const char *VERSION = "AVX-VNNI";      // 12 sums, because the instruction starts twice per cycle and takes 5
INLINE vec to_vec(ivec a) { return _mm256_cvtepi32_ps(a); }
INLINE void store_codes(code *o, vec x) { __m256i i = _mm256_cvtps_epi32(x); __m128i s = _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1)); _mm_storel_epi64((__m128i *)o, _mm_xor_si128(_mm_packs_epi16(s, s), _mm_set1_epi8(-128))); }
#endif
INLINE void put(code *o, vec x, const Quant *q, int i) { store_codes(o, v_fma(v_load(q->b + i), x, v_load(q->a + i))); }
enum { STEP = COLUMNS / 2 };      // columns of one register
// ---- the innermost loop, completely in assembler: gcc 12 copied all sums twice in every step
//   registers 0 ... 2 rows - 1: the sums, two for each row; WA, WB: the weights of GROUP inputs for the two halves of the columns; T: GROUP inputs of a row in all places
#if defined(__AVX512VNNI__)
#define WEIGHTS "vmovdqu64 (%[w]), %%zmm16\n vmovdqu64 64(%[w]), %%zmm17\n add $128, %[w]\n"
#define ADD_UP(at, a, b) "vpbroadcastd " at ", %%zmm18\n vpdpbusd %%zmm16, %%zmm18, %%zmm" #a "\n vpdpbusd %%zmm17, %%zmm18, %%zmm" #b "\n"
#define NOTHING(i) "vpxor %%xmm" #i ", %%xmm" #i ", %%xmm" #i "\n"
#define PUT(i) "vmovdqa64 %%zmm" #i ", 64*" #i "(%[s])\n"
#define USED "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "xmm16", "xmm17", "xmm18"
#else
#define WEIGHTS "vmovdqu (%[w]), %%ymm12\n vmovdqu 32(%[w]), %%ymm13\n add $64, %[w]\n"
#define ADD_UP(at, a, b) "vpbroadcastd " at ", %%ymm14\n %{vex%} vpdpbusd %%ymm12, %%ymm14, %%ymm" #a "\n %{vex%} vpdpbusd %%ymm13, %%ymm14, %%ymm" #b "\n"
#define NOTHING(i) "vpxor %%xmm" #i ", %%xmm" #i ", %%xmm" #i "\n"
#define PUT(i) "vmovdqa %%ymm" #i ", 32*" #i "(%[s])\n"
#define USED "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15"
#endif
#define FOUR_REGISTERS(X, a, b, c, d) X(a) X(b) X(c) X(d)
#define X4(X) FOUR_REGISTERS(X, 0, 1, 2, 3)
#define X8(X) X4(X) FOUR_REGISTERS(X, 4, 5, 6, 7)
#define X12(X) X8(X) FOUR_REGISTERS(X, 8, 9, 10, 11)
#define X16(X) X12(X) FOUR_REGISTERS(X, 12, 13, 14, 15)
#define TWO_ROWS ADD_UP("(%[x])", 0, 1) ADD_UP("(%[x],%[d])", 2, 3)
#define FOUR_ROWS TWO_ROWS ADD_UP("(%[x],%[d],2)", 4, 5) ADD_UP("(%[y])", 6, 7)
#define SIX_ROWS FOUR_ROWS ADD_UP("(%[y],%[d])", 8, 9) ADD_UP("(%[y],%[d],2)", 10, 11)
#define EIGHT_ROWS SIX_ROWS ADD_UP("(%[y],%[t])", 12, 13) ADD_UP("(%[y],%[d],4)", 14, 15)
// sums of ROWS rows of K codes (d bytes apart) times a panel of weights, into s
#define LOOP(name, REGISTERS, ROWS_OF) static __attribute__((noinline)) void name(const code *x, int K, const int8_t *w, ivec *s) { \
  const code *y = x + 3 * K; int64_t d = K * (int64_t)sizeof(code), t = 3 * d, n = K / GROUP; \
  asm volatile(REGISTERS(NOTHING) ".balign 32\n 1:\n" WEIGHTS ROWS_OF "add $4, %[x]\n add $4, %[y]\n dec %[n]\n jnz 1b\n" REGISTERS(PUT) : [x] "+r"(x), [y] "+r"(y), [w] "+r"(w), [n] "+r"(n) : [d] "r"(d), [t] "r"(t), [s] "r"(s) : USED, "memory", "cc"); }
typedef struct { const int8_t *w; const float *scale, *bias; } Product;      // sum * scale + bias
#define EXTRA_FOR_WEIGHTS(bytes) 0      // they need as much memory as in the file
static void pack(const int8_t *w, int K, int N, int8_t *o) { for (int p = 0; p < N; p += COLUMNS) for (int k = 0; k < K; k += GROUP) for (int c = 0; c < COLUMNS; c++) for (int i = 0; i < GROUP; i++) *o++ = w[(size_t)(k + i) * N + p + c]; }
static void pack_codes(const int8_t *c, int R, int K, code *o) { for (int i = 0; i < R * K; i++) o[i] = c[i] + OFFSET; }
static Product make_product(const int8_t *w, const int8_t *low, int K, int N, const float *scale, const float *bias, double f, char **memory, int *good) {      // (low and good: only for AVX2)
  int8_t *o = room(memory, (size_t)K * N); float *s = room(memory, 4 * N), *b = room(memory, 4 * N); pack(w, K, N, o); for (int i = 0; i < N; i++) { long t = 0; for (int k = 0; k < K; k++) t += w[(size_t)k * N + i]; s[i] = scale[i] * f; b[i] = bias[i] * f - (double)OFFSET * t * s[i]; } return (Product){o, s, b}; }

// ---- ROWS rows x COLUMNS columns at once, fewer at the end
LOOP(sums2, X4, TWO_ROWS) LOOP(sums4, X8, FOUR_ROWS)
#if !defined(__AVX512VNNI__)
LOOP(sums6, X12, SIX_ROWS)
#else
LOOP(sums8, X16, EIGHT_ROWS)
#endif
INLINE void block(const code *x, int g, int K, int N, int p, const Product *P, int then, float *y, const Quant *q, code *c, const float *old, float f, const int R) {
  ivec s[R][2]; x += g * K; const int8_t *w = P->w + (size_t)p * K; if (R == 4) sums4(x, K, w, s[0]); else if (R == 2) sums2(x, K, w, s[0]);
#ifdef __AVX512VNNI__
  else sums8(x, K, w, s[0]);
#else
  else sums6(x, K, w, s[0]);
#endif
  for (int r = 0; r < R; r++) for (int j = 0; j < 2; j++) { int i = p + j * STEP, at = (g + r) * N + i; vec v = v_fma(v_load(P->bias + i), to_vec(s[r][j]), v_load(P->scale + i));
      if (then == CODES) put(c + at, mish(v), q, i); else { if (then == ADD) v = v_fma(v, v_load(old + at), v_set(f)); v_store(y + at, v); } } }
INLINE void product(const code *x, int r0, int r1, int K, int N, int from, int to, const Product *P, int then, float *y, const Quant *q, code *c, const float *old, float f, void *z) {      // rows r0 to r1 - 1, columns from ... to - 1
  if (then >= PAIRS) y = z; for (int p = from; p < to; p += COLUMNS) { int g = r0; for (; g + ROWS <= r1; g += ROWS) block(x, g, K, N, p, P, then, y, q, c, old, f, ROWS); for (; g + 4 <= r1; g += 4) block(x, g, K, N, p, P, then, y, q, c, old, f, 4); if (g < r1) block(x, g, K, N, p, P, then, y, q, c, old, f, 2); } }
