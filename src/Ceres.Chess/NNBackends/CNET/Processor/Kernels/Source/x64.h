// The layers on x64 processors, everything except the int8 products in single precision. Three versions, chosen by the options of the compiler:
//   AVX2                -march=haswell               avx2.h: products of bytes with sums of 16 bits, made exact. Runs everywhere since 2013 (Intel) and 2015 (AMD)
//   AVX-VNNI            -march=alderlake             vnni.h: groups of four bytes, 32 per instruction (VPDPBUSD): Intel Core from the 12th generation on, Zen 5
//   AVX-512 with VNNI   -mavx512f -mavx512bw ...     the same with 64: Zen 4 and 5, Intel Ice Lake to Rocket Lake and servers
#pragma once
#include "dense.h"
typedef float real, pair;
typedef struct { const real *a, *b; } Quant;                                  // code = round(x a + b)
// ---- from the file to the forms here
static void to_real(const float *x, int n, real *y) { memcpy(y, x, n * sizeof(float)); }
static void to_float(const real *x, int n, float *y) { memcpy(y, x, n * sizeof(float)); }
static uint16_t half_of(float x) { return _cvtss_sh(x, 0); }

// ---- Mish as 16 parabolas around the multiples of 0.75 from -6.75 to 4.5, beyond that a straight line: c0 + u (c1 + u c2), as in arm.h (made by scripts/cpu_mish.py, error 0.0006)
static const float MISH[3][16] __attribute__((aligned(64))) = {{-0.00450134277f, -0.0148544312f, -0.0274810791f, -0.0497131348f, -0.0871582031f, -0.145629883f, -0.224731445f, -0.298095703f, -0.276367188f, 0.000173211098f, 0.609863281f, 1.40332031f, 2.20898438f, 2.98632812f, 3.74609375f, 4.5f}, {0.f, -0.0124893188f, -0.0223693848f, -0.0386657715f, -0.0631103516f, -0.0931396484f, -0.110595703f, -0.0585327148f, 0.168334961f, 0.598632812f, 0.975585938f, 1.08496094f, 1.0546875f, 1.02148438f, 1.00683594f, 1.f}, {0.f, -0.00496292114f, -0.00845336914f, -0.0134735107f, -0.018951416f, -0.0194549561f, 0.00181102753f, 0.0796508789f, 0.229858398f, 0.3125f, 0.162719727f, 0.00294876099f, -0.0279541016f, -0.0153045654f, -0.00555038452f, 0.f}};
#ifdef __AVX512F__
#define CHOOSE(t) _mm512_permutexvar_ps(_mm512_castps_si512(m), _mm512_load_ps(t))
#else
#define CHOOSE(t) _mm256_blendv_ps(_mm256_permutevar8x32_ps(_mm256_load_ps(t), _mm256_castps_si256(m)), _mm256_permutevar8x32_ps(_mm256_load_ps(t + 8), _mm256_castps_si256(m)), _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(m), 28)))
#endif
INLINE vec mish(vec z) { const vec big = v_set(12582912.f + 9); vec x = v_max(z, v_set(-7.f)), m = v_fma(big, v_min(x, v_set(4.5f)), v_set(1.3333333f)), u = v_fms(x, v_sub(m, v_set(12582912.f)), v_set(.75f)); u = v_add(u, v_set(6.75f)); return v_fma(CHOOSE(MISH[0]), u, v_fma(CHOOSE(MISH[1]), u, CHOOSE(MISH[2]))); }

// ---- the int8 products
enum { STORE, CODES, ADD, PAIRS, TURNED, SINGLE };      // what happens with the results of a product: stored in y; Mish and codes for the next product, in c; stored in y after adding f * old; the last three (q and k, v, scores): stored in z, on Arm in different orders
#if defined(__AVX512VNNI__) || defined(__AVXVNNI__)
#include "vnni.h"
#else
#include "avx2.h"
#endif

INLINE void codes_of(const float *x, int R, int K, const Quant *q, code *c) { for (int r = 0; r < R; r++) for (int i = 0; i < K; i += V) put(c + r * K + i, v_load(x + r * K + i), q, i); }

#define R4(X) X(0) X(1) X(2) X(3)
// 8 x 8 numbers with rows and columns exchanged; from, to: numbers from one row to the next
INLINE void turned(const float *x, int from, float *y, int to) {
  __m256 a[8], b[8]; for (int i = 0; i < 4; i++) { a[i] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x + i * from)), _mm_loadu_ps(x + (i + 4) * from), 1); a[i + 4] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(x + i * from + 4)), _mm_loadu_ps(x + (i + 4) * from + 4), 1); }
  for (int i = 0; i < 8; i += 4) { const __m256 t0 = _mm256_unpacklo_ps(a[i], a[i + 1]), t1 = _mm256_unpackhi_ps(a[i], a[i + 1]), t2 = _mm256_unpacklo_ps(a[i + 2], a[i + 3]), t3 = _mm256_unpackhi_ps(a[i + 2], a[i + 3]); b[i] = _mm256_shuffle_ps(t0, t2, 0x44); b[i + 1] = _mm256_shuffle_ps(t0, t2, 0xee); b[i + 2] = _mm256_shuffle_ps(t1, t3, 0x44); b[i + 3] = _mm256_shuffle_ps(t1, t3, 0xee); }
  for (int i = 0; i < 8; i++) _mm256_storeu_ps(y + i * to, b[i]); }

// ---- attention of head h, rows r0 to r1 - 1: softmax(q k + score) v, straight into the codes for the next product. The factor 1 / root is in the constants of q
static void attention(const float *q, const float *k, const float *v, const float *score, const Quant *Q, code *out, int W, int h, int r0, int r1) {
  q += h * D; k += h * D; v += h * D; out += h * D; const Quant own = {Q->a + h * D, Q->b + h * D};
  float kt[D][S] __attribute__((aligned(64))), a[S][S] __attribute__((aligned(64))); for (int r = 0; r < S; r += 8) for (int d = 0; d < D; d += 8) turned(k + r * W + d, W, kt[d] + r, S);
  float vs[S][D] __attribute__((aligned(64))); for (int r = 0; r < S; r++) for (int d = 0; d < D; d += V) v_store(vs[r] + d, v_load(v + r * W + d));      // (a copy: the rows of v are so far apart that they would push each other out of the first cache)
  for (int r = r0; r < r1; r += 4) for (int c = 0; c < S; c += 2 * V) {
      #define X(i) vec s##i = v_load(score + (r + i) * S + c), t##i = v_load(score + (r + i) * S + c + V);
      R4(X)
      #undef X
      for (int d = 0; d < D; d++) { vec k0 = v_load(kt[d] + c), k1 = v_load(kt[d] + c + V);
        #define X(i) { vec e = v_set(q[(r + i) * W + d]); s##i = v_fma(s##i, k0, e); t##i = v_fma(t##i, k1, e); }
        R4(X)
        #undef X
      }
      #define X(i) v_store(a[r + i] + c, s##i); v_store(a[r + i] + c + V, t##i);
      R4(X)
      #undef X
    }
  for (int r = r0; r < r1; r++) { vec t = v_load(a[r]), z = v_set(0); for (int c = V; c < S; c += V) t = v_max(t, v_load(a[r] + c)); t = v_set(v_top(t)); for (int c = 0; c < S; c += V) { vec e = v_exp(v_sub(v_load(a[r] + c), t)); z = v_add(z, e); v_store(a[r] + c, e); } vec f = v_set(1.f / v_sum(z)); for (int c = 0; c < S; c += V) v_store(a[r] + c, v_mul(v_load(a[r] + c), f)); }
  for (int r = r0; r < r1; r += 4) for (int d = 0; d < D; d += 2 * V) {
      #define X(i) vec o##i = v_set(0), p##i = o##i;
      R4(X)
      #undef X
      for (int c = 0; c < S; c++) { const vec v0 = v_load(vs[c] + d), v1 = v_load(vs[c] + d + V);
        #define X(i) { vec e = v_set(a[r + i][c]); o##i = v_fma(o##i, v0, e); p##i = v_fma(p##i, v1, e); }
        R4(X)
        #undef X
      }
      #define X(i) put(out + (r + i) * W + d, o##i, &own, d); put(out + (r + i) * W + d + V, p##i, &own, d + V);
      R4(X)
      #undef X
    } }

// norm of rows of W numbers with a gain, stored if keep is given, and codes; with Mish before the codes if asked
INLINE void norm_codes(int W, const float *in, int stride, const float *gain, float eps, float *keep, int with_mish, const Quant *q, code *c, int r0, int r1) {
  for (int r = r0; r < r1; r++) { const float *x = in + r * stride; vec s = v_set(0), s2 = s; for (int i = 0; i < W; i += 2 * V) { vec a = v_load(x + i), b = v_load(x + i + V); s = v_fma(s, a, a); s2 = v_fma(s2, b, b); } vec f = v_set(1.f / root(v_sum(v_add(s, s2)) / W + eps));
    for (int i = 0; i < W; i += V) { vec v = v_mul(v_mul(v_load(x + i), f), v_load(gain + i)); if (keep) v_store(keep + r * W + i, v); put(c + r * W + i, with_mish ? mish(v) : v, q, i); } } }
static void mish_all(float *x, int n) { for (int i = 0; i < n; i += V) v_store(x + i, mish(v_load(x + i))); }

// ---- relative positions: score[query] [key] = q . P[difference of the ranks] [difference of the files], and the opacity of the squares between them. The table: [head] [15 ranks] [D] [16 files]
static void pack_table(int H, const float *P, float *o) {      // P: [head] [D] [15] [15]
  for (int h = 0; h < H; h++) for (int r = 0; r < 15; r++) for (int d = 0; d < D; d++) for (int c = 0; c < 16; c++) *o++ = c < 15 ? P[((h * D + d) * 15 + r) * 15 + c] : 0; }
static void relative(int W, const float *q, const float *table, float *score, int h, int r0, int r1) {
  q += h * D; table += h * 15 * 16 * D; for (int i = r0; i < r1; i++) { const float *x = q + i * W, *y = table + ((7 - i / 8) * D * 16 + 7 - i % 8); __m256 a[8]; for (int m = 0; m < 8; m++) a[m] = _mm256_setzero_ps();
    for (int d = 0; d < D; d++) { __m256 e = _mm256_broadcast_ss(x + d); for (int m = 0; m < 8; m++) a[m] = _mm256_fmadd_ps(e, _mm256_loadu_ps(y + (m * D + d) * 16), a[m]); }
    for (int m = 0; m < 8; m++) _mm256_storeu_ps(score + i * S + m * 8, a[m]); } }
// ---- small products from the numbers of each square: rows x [K] times w [K] [N, filled up to whole vectors]. The weights are rounded to half precision as on Arm, but stand here in single precision: they are few, and converting them each time takes longer
typedef float small; enum { SMALL_STEP = V }; INLINE small small_of(uint16_t half) { return _cvtsh_ss(half); }
#ifdef __AVX512F__
INLINE void v_store_some(float *p, vec a, int n) { _mm512_mask_storeu_ps(p, n < V ? (1 << n) - 1 : 0xffff, a); }      // the first n numbers
#else
INLINE void v_store_some(float *p, vec a, int n) { v_store(p, a); }      // (N is a multiple of 8)
#endif
INLINE void some_rows(const float *x, int K, int N, const small *w, const float *b, float *y, int n, const int R, const int C) {      // R rows, C vectors from column n on
  const int M = up(N, V); vec a[R][C]; for (int i = 0; i < R; i++) for (int j = 0; j < C; j++) a[i][j] = v_load(b + n + V * j);
  for (int k = 0; k < K; k++) { const small *v = w + (size_t)k * M + n; for (int i = 0; i < R; i++) { const vec e = v_set(x[i * K + k]); for (int j = 0; j < C; j++) a[i][j] = v_fma(a[i][j], v_load(v + V * j), e); } }
  for (int i = 0; i < R; i++) for (int j = 0; j < C; j++) v_store_some(y + i * N + n + V * j, a[i][j], N - n - V * j); }
static void rows_product(const float *x, int r0, int r1, int K, int N, const small *w, const float *b, float *y) {      // rows r0 to r1 - 1, 4 at a time
  int r = r0; for (; r + 4 <= r1; r += 4) { const float *a = x + r * K; float *o = y + r * N; int n = 0; for (; n + 2 * V < N; n += 3 * V) some_rows(a, K, N, w, b, o, n, 4, 3); if (n + V < N) some_rows(a, K, N, w, b, o, n, 4, 2); else if (n < N) some_rows(a, K, N, w, b, o, n, 4, 1); }
  for (; r < r1; r++) for (int n = 0; n < N; n += V) some_rows(x + r * K, K, N, w, b, y + r * N, n, 1, 1); }
#define each_square rows_product      // the same for numbers in single precision
static void to_halves(const float *x, int n, uint16_t *o) { int i = 0; for (; i + 8 <= n; i += 8) _mm_storeu_si128((__m128i *)(o + i), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), 0)); for (; i < n; i++) o[i] = half_of(x[i]); }
#include "layer.h"
