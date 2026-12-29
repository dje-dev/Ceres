// Fully connected layers and functions in single precision, for the parts of the net that are calculated once per position: written for vectors of any length (V numbers)
#pragma once
#ifdef __ARM_NEON
#include <arm_neon.h>
typedef float32x4_t vec; enum { V = 4 };
INLINE vec v_load(const float *p) { return vld1q_f32(p); } INLINE void v_store(float *p, vec a) { vst1q_f32(p, a); } INLINE vec v_set(float a) { return vdupq_n_f32(a); } INLINE vec v_add(vec a, vec b) { return vaddq_f32(a, b); } INLINE vec v_sub(vec a, vec b) { return vsubq_f32(a, b); } INLINE vec v_mul(vec a, vec b) { return vmulq_f32(a, b); } INLINE vec v_div(vec a, vec b) { return vdivq_f32(a, b); }
INLINE vec v_min(vec a, vec b) { return vminnmq_f32(a, b); } INLINE vec v_max(vec a, vec b) { return vmaxnmq_f32(a, b); } INLINE vec v_fma(vec a, vec b, vec c) { return vfmaq_f32(a, b, c); } INLINE vec v_fms(vec a, vec b, vec c) { return vfmsq_f32(a, b, c); } INLINE float v_sum(vec a) { return vaddvq_f32(a); }      // a + b c, a - b c
INLINE vec v_scale(vec p, vec m) { return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vreinterpretq_s32_f32(m), 23))); }      // p * 2^n, n in the low bits of m
INLINE vec v_exponent(vec x, vec *m) { int32x4_t i = vsubq_s32(vreinterpretq_s32_f32(x), vdupq_n_s32(0x3f3504f3)); *m = vreinterpretq_f32_s32(vaddq_s32(vandq_s32(i, vdupq_n_s32(0x7fffff)), vdupq_n_s32(0x3f3504f3))); return vcvtq_f32_s32(vshrq_n_s32(i, 23)); }      // x = m * 2^result, m around 1
INLINE vec v_load16(const uint16_t *p) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))); }
#elif defined(__AVX512F__)
#include <immintrin.h>
typedef __m512 vec; enum { V = 16 };
INLINE vec v_load16(const uint16_t *p) { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)p)); }
INLINE vec v_load(const float *p) { return _mm512_loadu_ps(p); } INLINE void v_store(float *p, vec a) { _mm512_storeu_ps(p, a); } INLINE vec v_set(float a) { return _mm512_set1_ps(a); } INLINE vec v_add(vec a, vec b) { return _mm512_add_ps(a, b); } INLINE vec v_sub(vec a, vec b) { return _mm512_sub_ps(a, b); } INLINE vec v_mul(vec a, vec b) { return _mm512_mul_ps(a, b); } INLINE vec v_div(vec a, vec b) { return _mm512_div_ps(a, b); }
INLINE vec v_min(vec a, vec b) { return _mm512_min_ps(a, b); } INLINE vec v_max(vec a, vec b) { return _mm512_max_ps(a, b); } INLINE vec v_fma(vec a, vec b, vec c) { return _mm512_fmadd_ps(b, c, a); } INLINE vec v_fms(vec a, vec b, vec c) { return _mm512_fnmadd_ps(b, c, a); } INLINE float v_sum(vec a) { return _mm512_reduce_add_ps(a); }
INLINE vec v_scale(vec p, vec m) { return _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(p), _mm512_slli_epi32(_mm512_castps_si512(m), 23))); }
INLINE vec v_exponent(vec x, vec *m) { __m512i k = _mm512_set1_epi32(0x3f3504f3), i = _mm512_sub_epi32(_mm512_castps_si512(x), k); *m = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_and_si512(i, _mm512_set1_epi32(0x7fffff)), k)); return _mm512_cvtepi32_ps(_mm512_srai_epi32(i, 23)); }
#else
#include <immintrin.h>
typedef __m256 vec; enum { V = 8 };
INLINE vec v_load16(const uint16_t *p) { return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p)); }
INLINE vec v_load(const float *p) { return _mm256_loadu_ps(p); } INLINE void v_store(float *p, vec a) { _mm256_storeu_ps(p, a); } INLINE vec v_set(float a) { return _mm256_set1_ps(a); } INLINE vec v_add(vec a, vec b) { return _mm256_add_ps(a, b); } INLINE vec v_sub(vec a, vec b) { return _mm256_sub_ps(a, b); } INLINE vec v_mul(vec a, vec b) { return _mm256_mul_ps(a, b); } INLINE vec v_div(vec a, vec b) { return _mm256_div_ps(a, b); }
INLINE vec v_min(vec a, vec b) { return _mm256_min_ps(a, b); } INLINE vec v_max(vec a, vec b) { return _mm256_max_ps(a, b); } INLINE vec v_fma(vec a, vec b, vec c) { return _mm256_fmadd_ps(b, c, a); } INLINE vec v_fms(vec a, vec b, vec c) { return _mm256_fnmadd_ps(b, c, a); } INLINE float v_sum(vec a) { __m128 b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1)); b = _mm_add_ps(b, _mm_movehl_ps(b, b)); return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1))); }
INLINE vec v_scale(vec p, vec m) { return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), _mm256_slli_epi32(_mm256_castps_si256(m), 23))); }
INLINE vec v_exponent(vec x, vec *m) { __m256i k = _mm256_set1_epi32(0x3f3504f3), i = _mm256_sub_epi32(_mm256_castps_si256(x), k); *m = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_and_si256(i, _mm256_set1_epi32(0x7fffff)), k)); return _mm256_cvtepi32_ps(_mm256_srai_epi32(i, 23)); }
#endif
#ifdef __AVX512F__
INLINE float v_top(vec x) { return _mm512_reduce_max_ps(x); }      // the largest number
#elif defined(__AVX2__)
INLINE float v_top(vec x) { __m128 t = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1)); t = _mm_max_ps(t, _mm_movehl_ps(t, t)); return _mm_cvtss_f32(_mm_max_ss(t, _mm_shuffle_ps(t, t, 1))); }
#endif
INLINE vec v_exp(vec x) {        // e^x, x limited to +-80. n = round(x log2 e) by adding 1.5 x 2^23
  x = v_min(v_max(x, v_set(-80.f)), v_set(80.f)); vec big = v_set(12582912.f), m = v_fma(big, x, v_set(1.44269504f)), f = v_sub(m, big), r = v_fms(v_fms(x, f, v_set(.693145752f)), f, v_set(1.42860677e-6f)), p = v_fma(v_set(1.f / 24), r, v_set(1.f / 120));
  p = v_fma(v_set(1.f / 6), r, p); p = v_fma(v_set(.5f), r, p); p = v_fma(v_set(1.f), r, p); p = v_fma(v_set(1.f), r, p); return v_scale(p, m); }
INLINE vec v_log(vec x) { vec m, e = v_exponent(x, &m), t = v_sub(m, v_set(1.f)), z = v_div(t, v_add(t, v_set(2.f))), q = v_mul(z, z), p = v_fma(v_set(.4f), q, v_set(2.f / 7)); p = v_fma(v_set(2.f / 3), q, p); p = v_fma(v_set(2.f), q, p); return v_fma(v_mul(z, p), e, v_set(.693147181f)); }
INLINE vec v_mish(vec x) { vec e = v_exp(v_min(x, v_set(5.f))), n = v_mul(e, v_add(e, v_set(2.f))); return v_mul(x, v_div(n, v_add(n, v_set(2.f)))); }
INLINE vec v_swish(vec x) { return v_div(x, v_add(v_set(1.f), v_exp(v_sub(v_set(0), x)))); }
INLINE vec v_softplus(vec x) { vec o = v_set(0); return v_add(v_max(x, o), v_log(v_add(v_set(1.f), v_exp(v_min(x, v_sub(o, x)))))); }
#define MAP(y, n, expression) for (int i_ = 0; i_ < (n); i_ += V) { vec x = v_load((y) + i_); v_store((y) + i_, expression); }
// y = x w + b; w [inputs] [outputs] in half precision, the number of outputs is a multiple of 64. The sums are in single precision
#define FOUR(M, j) M(0, j) M(1, j) M(2, j) M(3, j)
#ifdef __ARM_NEON
#define BLOCK64(M) FOUR(M, 0) FOUR(M, 4) FOUR(M, 8) FOUR(M, 12)
#define FACTOR(x) float16x8_t v = vdupq_n_f16(x)
#define ADD_ROW(i, j) { float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(u + 4 * ((i + j) & ~1))); a##i##_##j = (i + j) & 1 ? vfmlalq_high_f16(a##i##_##j, h, v) : vfmlalq_low_f16(a##i##_##j, h, v); }
#else
#ifdef __AVX512F__
#define BLOCK64(M) FOUR(M, 0)
#else
#define BLOCK64(M) FOUR(M, 0) FOUR(M, 4)
#endif
#define FACTOR(x) vec v = v_set(x)
#define ADD_ROW(i, j) a##i##_##j = v_fma(a##i##_##j, v_load16(u + V * (i + j)), v);
#endif
#define BEGIN(i, j) vec a##i##_##j = v_load(b + n + V * (i + j));
#define END(i, j) v_store(y + n + V * (i + j), a##i##_##j);
static void dense_part(const float *x, int K, int N, const uint16_t *w, const float *b, float *y, int from, int to) {
  for (int n = from; n < to; n += 64) { BLOCK64(BEGIN) for (int k = 0; k < K; k++) { const uint16_t *u = w + (size_t)k * N + n; FACTOR(x[k]); BLOCK64(ADD_ROW) } BLOCK64(END) } }
static void dense(const float *x, int K, int N, const uint16_t *w, const float *b, float *y) { dense_part(x, K, N, w, b, y, 0, N); }
static float dot(const float *x, const uint16_t *w, int n) {        // n: a multiple of 64
  vec s[4] = {v_set(0), v_set(0), v_set(0), v_set(0)};
  for (int i = 0; i < n; i += 4 * V) for (int j = 0; j < 4; j++) s[j] = v_fma(s[j], v_load(x + i + j * V), v_load16(w + i + j * V));
  return v_sum(v_add(v_add(s[0], s[1]), v_add(s[2], s[3]))); }
static void norm(float *y, int n, const float *gain, float eps) { vec s = v_set(0); for (int i = 0; i < n; i += V) { vec v = v_load(y + i); s = v_fma(s, v, v); } vec r = v_set(1.f / root(v_sum(s) / n + eps)); for (int i = 0; i < n; i += V) v_store(y + i, v_mul(v_mul(v_load(y + i), v_load(gain + i)), r)); }
// y = sum of value[i] * row[i] + b, rows of 64 x P numbers in half precision (the few pieces on the board, instead of a product with 832 inputs)
static void sparse(const uint16_t **row, const float *value, int used, const float *b, float *y, int from, int to) {
  for (int n = from; n < to; n += 64) { BLOCK64(BEGIN) for (int r = 0; r < used; r++) { const uint16_t *u = row[r] + n; FACTOR(value[r]); BLOCK64(ADD_ROW) } BLOCK64(END) } }
