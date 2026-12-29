// The layers on Arm processors with matrix instructions for int8 and BF16 (i8mm, bf16) and half precision: Grace, GB10, Graviton 3 and later.
//   codes of an input      pairs of rows: [row pair] [8 inputs] [2 rows] [8 codes], as SMMLA wants them
//   weights                panels of 8 columns: [panel] [8 inputs] [4 pairs of columns] [2 columns] [8 weights]
//   q, k and the attention pairs of rows in BF16: [row pair] [4 numbers] [2 rows] [4], as BFMMLA wants them; v the same with rows and columns exchanged
//   everything else        half precision, rows of the 64 squares
// What decides the speed on Grace (measured, per cycle): 4 matrix instructions (2.8 with BF16), 4 additions or multiply-adds, but only 2 multiply-adds "by element", 1 conversion from int32 or to FP16, and 0.5 roundings, conversions to integer or
// reciprocal estimates of 8 half precision numbers. So this code rounds by adding a large number, starts the integer sums with the bits of a large FP32 number instead of converting them, and gets Mish from a table
#pragma once
#include "dense.h"
typedef float16_t real; typedef float16_t half; typedef bfloat16_t brain, pair; typedef int8_t code; static const char *VERSION = "Arm, i8mm and bf16";
// trick: the sums start with the bits of 1.5 x 2^23 and are FP32 numbers without a conversion. Allowed if no sum can reach 2^22 (checked for each product at loading); in wide nets some can, but there a conversion counts for less than 1%
typedef struct { const int8_t *w; const float *scale, *bias; int trick; } Product;      // (sum + 1.5 x 2^23) * scale + bias: with the trick the bias takes the large number away again
typedef struct { const half *a, *b; } Quant;                                  // code = round(x a + b)
#define EACH(X) X(0) X(1) X(2) X(3)
#define HALVES(x) vdupq_n_f16(x)
// ---- from the file to the forms above
static void to_real(const float *x, int n, half *y) { for (int i = 0; i < n; i++) y[i] = x[i]; }
static void to_float(const half *x, int n, float *y) { for (int i = 0; i < n; i++) y[i] = x[i]; }
static void pack(const int8_t *w, int K, int N, int8_t *o) { for (int p = 0; p < N; p += 8) for (int k = 0; k < K; k += 8) for (int c = 0; c < 8; c++) for (int i = 0; i < 8; i++) *o++ = w[(size_t)(k + i) * N + p + c]; }
static void pack_codes(const int8_t *c, int R, int K, int8_t *o) { for (int r = 0; r < R; r += 2) for (int k = 0; k < K; k += 8) for (int j = 0; j < 2; j++, o += 8) memcpy(o, c + (r + j) * K + k, 8); }
static uint16_t half_of(float x) { half h = x; uint16_t u; memcpy(&u, &h, 2); return u; }
#define EXTRA_FOR_WEIGHTS(bytes) 0      // they need as much memory as in the file
static int constants(const int8_t *w, int K, const float *scale, const float *bias, double f, int N, float *s, float *b) {      // returns whether the trick is allowed
  int most = 0; for (int i = 0; i < N; i++) { int t = 0; for (int k = 0; k < K; k++) t += w[(size_t)k * N + i] < 0 ? -w[(size_t)k * N + i] : w[(size_t)k * N + i]; most = t > most ? t : most; } const int trick = most < 1 << 15; for (int i = 0; i < N; i++) { s[i] = scale[i] * f; b[i] = bias[i] * f - (trick ? 12582912. * s[i] : 0); } return trick; }
static Product make_product(const int8_t *w, const int8_t *low, int K, int N, const float *scale, const float *bias, double f, char **memory, int *good) {      // (low and good: only for AVX2)
  int8_t *o = room(memory, (size_t)K * N); float *s = room(memory, 4 * N), *b = room(memory, 4 * N); pack(w, K, N, o); const int trick = constants(w, K, scale, bias, f, N, s, b); return (Product){o, s, b, trick}; }

// ---- functions of 8 numbers in half precision, or of 4 in single precision
INLINE float32x4_t low(float16x8_t x) { return vcvt_f32_f16(vget_low_f16(x)); } INLINE float32x4_t high(float16x8_t x) { return vcvt_high_f32_f16(x); } INLINE float16x8_t both(float32x4_t a, float32x4_t b) { return vcvt_high_f16_f32(vcvt_f16_f32(a), b); }
// Mish as 16 parabolas around the multiples of 0.75 from -6.75 to 4.5, beyond that a straight line: c0 + u (c1 + u c2). Made by scripts/cpu_mish.py: error 0.0006 (rms), a code is about 0.025. The way over the exponential function has 27 steps that wait
// for each other, and the processor cannot keep enough of such chains in flight: 13.6 cycles for 8 numbers, this one 5.7
static const uint16_t MISH0[16] = {0x9c9c, 0xa39b, 0xa709, 0xaa5d, 0xad94, 0xb0a9, 0xb331, 0xb4c5, 0xb46c, 0x09ad, 0x38e1, 0x3d9d, 0x406b, 0x41f9, 0x437e, 0x4480};
static const uint16_t MISH1[16] = {0x0000, 0xa265, 0xa5ba, 0xa8f3, 0xac0a, 0xadf6, 0xaf14, 0xab7e, 0x3163, 0x38ca, 0x3bce, 0x3c57, 0x3c38, 0x3c16, 0x3c07, 0x3c00};
static const uint16_t MISH2[16] = {0x0000, 0x9d15, 0xa054, 0xa2e6, 0xa4da, 0xa4fb, 0x176b, 0x2d19, 0x335b, 0x3500, 0x3135, 0x1a0a, 0xa728, 0xa3d6, 0x9daf, 0x0000};
typedef struct { uint8x16x2_t a, b, c; } Parabolas; INLINE Parabolas parabolas(void) { return (Parabolas){vld1q_u8_x2((const uint8_t *)MISH0), vld1q_u8_x2((const uint8_t *)MISH1), vld1q_u8_x2((const uint8_t *)MISH2)}; }
INLINE float16x8_t mish(float16x8_t z, Parabolas p) {
  float16x8_t x = vmaxnmq_f16(z, HALVES(-7.f)), m = vfmaq_f16(HALVES(1545.f), vminnmq_f16(x, HALVES(4.5f)), HALVES(1.3333333f)), u = vfmsq_f16(x, vsubq_f16(m, HALVES(1545.f)), HALVES(.75f));        // the bits of m are 0x6600 + number of the parabola
  uint8x16_t i = vreinterpretq_u8_u16(vmlaq_u16(vdupq_n_u16((uint16_t)(0x0100 - 0x6600 * 0x0202)), vreinterpretq_u16_f16(m), vdupq_n_u16(0x0202)));
  return vfmaq_f16(vreinterpretq_f16_u8(vqtbl2q_u8(p.a, i)), u, vfmaq_f16(vreinterpretq_f16_u8(vqtbl2q_u8(p.b, i)), u, vreinterpretq_f16_u8(vqtbl2q_u8(p.c, i)))); }
INLINE float16x8_t near(float16x8_t x, const half *a, const half *b) { return vaddq_f16(vminnmq_f16(vmaxnmq_f16(vfmaq_f16(vld1q_f16(b), x, vld1q_f16(a)), HALVES(-128.f)), HALVES(127.f)), HALVES(1536.f)); }      // the code is the low byte
INLINE int8x16_t codes(float16x8_t u, float16x8_t v, const half *a, const half *b) { return vuzp1q_s8(vreinterpretq_s8_f16(near(u, a, b)), vreinterpretq_s8_f16(near(v, a, b))); }
INLINE float inverse_rms(const half *x, int n, float eps) {      // 1 / sqrt(mean square + eps), sums in single precision
  float32x4_t s[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)}; for (int i = 0; i < n; i += 16) { float16x8_t u = vld1q_f16(x + i), v = vld1q_f16(x + i + 8); s[0] = vfmlalq_low_f16(s[0], u, u); s[1] = vfmlalq_high_f16(s[1], u, u); s[2] = vfmlalq_low_f16(s[2], v, v); s[3] = vfmlalq_high_f16(s[3], v, v); }
  return 1.f / root(vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3]))) / n + eps); }
INLINE float32x4_t exp4(float32x4_t x, int precise) {        // e^x for |x| <= 80
  const float32x4_t big = vdupq_n_f32(12582912.f); float32x4_t m = vfmaq_f32(big, x, vdupq_n_f32(1.44269504f)), f = vsubq_f32(m, big), r = vfmsq_f32(x, f, vdupq_n_f32(.693147181f)), p;
  if (precise) { p = vfmaq_f32(vdupq_n_f32(1.f / 24), r, vdupq_n_f32(1.f / 120)); p = vfmaq_f32(vdupq_n_f32(1.f / 6), r, p); p = vfmaq_f32(vdupq_n_f32(.5f), r, p); } else p = vfmaq_f32(vdupq_n_f32(.50353f), r, vdupq_n_f32(.166759f));
  p = vfmaq_f32(vdupq_n_f32(1.f), r, p); p = vfmaq_f32(vdupq_n_f32(1.f), r, p); return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vreinterpretq_s32_f32(m), 23))); }

// ---- the int8 product: 8 rows x 8 columns at once, 16 sums of 2 x 2
#define FROM(i) vld1q_s8(i)
INLINE void sums(const int8_t *x, int K, const int8_t *w, int32x4_t c[4][4], int trick) {
  const int32x4_t big = vdupq_n_s32(trick ? 0x4B400000 : 0); int32x4_t c00 = big, c01 = big, c02 = big, c03 = big, c10 = big, c11 = big, c12 = big, c13 = big, c20 = big, c21 = big, c22 = big, c23 = big, c30 = big, c31 = big, c32 = big, c33 = big;
  for (int k = 0; k < K; k += 8, x += 16, w += 64) { int8x16_t x0 = FROM(x), x1 = FROM(x + 2 * K), x2 = FROM(x + 4 * K), x3 = FROM(x + 6 * K), w0 = FROM(w), w1 = FROM(w + 16), w2 = FROM(w + 32), w3 = FROM(w + 48);
    c00 = vmmlaq_s32(c00, x0, w0); c01 = vmmlaq_s32(c01, x0, w1); c02 = vmmlaq_s32(c02, x0, w2); c03 = vmmlaq_s32(c03, x0, w3); c10 = vmmlaq_s32(c10, x1, w0); c11 = vmmlaq_s32(c11, x1, w1); c12 = vmmlaq_s32(c12, x1, w2); c13 = vmmlaq_s32(c13, x1, w3);
    c20 = vmmlaq_s32(c20, x2, w0); c21 = vmmlaq_s32(c21, x2, w1); c22 = vmmlaq_s32(c22, x2, w2); c23 = vmmlaq_s32(c23, x2, w3); c30 = vmmlaq_s32(c30, x3, w0); c31 = vmmlaq_s32(c31, x3, w1); c32 = vmmlaq_s32(c32, x3, w2); c33 = vmmlaq_s32(c33, x3, w3); }
  c[0][0] = c00; c[0][1] = c01; c[0][2] = c02; c[0][3] = c03; c[1][0] = c10; c[1][1] = c11; c[1][2] = c12; c[1][3] = c13; c[2][0] = c20; c[2][1] = c21; c[2][2] = c22; c[2][3] = c23; c[3][0] = c30; c[3][1] = c31; c[3][2] = c32; c[3][3] = c33; }
INLINE float32x4_t scaled(int64x2_t i, const float *s, const float *b, int trick) { return vfmaq_f32(vld1q_f32(b), trick ? vreinterpretq_f32_s64(i) : vcvtq_f32_s32(vreinterpretq_s32_s64(i)), vld1q_f32(s)); }
INLINE bfloat16x8_t brains(float32x4_t a, float32x4_t b) { return vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(a), b); }
enum { STORE, CODES, ADD, PAIRS, TURNED, SINGLE };      // what happens with the results: stored in y; Mish and codes for the next product, in c; stored in y after adding f * old; in z as pairs of rows; in z with rows and columns exchanged; as FP32 in z
// two pairs of rows (r to r + 3) of 8 columns from p on
INLINE void results(int32x4_t s[2][4], int r0, int p, int N, const Product *P, int then, half *y, const Quant *q, int8_t *c, const half *old, float f, void *z, Parabolas m, int trick) {
  const float *sc = P->scale + p, *b = P->bias + p; float32x4_t t[4][2];
  for (int i = 0; i < 2; i++) { int64x2_t a0 = vreinterpretq_s64_s32(s[i][0]), a1 = vreinterpretq_s64_s32(s[i][1]), a2 = vreinterpretq_s64_s32(s[i][2]), a3 = vreinterpretq_s64_s32(s[i][3]); int r = r0 + 2 * i;
    float32x4_t u0 = scaled(vtrn1q_s64(a0, a1), sc, b, trick), u1 = scaled(vtrn1q_s64(a2, a3), sc + 4, b + 4, trick), v0 = scaled(vtrn2q_s64(a0, a1), sc, b, trick), v1 = scaled(vtrn2q_s64(a2, a3), sc + 4, b + 4, trick);
    if (then == PAIRS) { brain *o = (brain *)z + r * N + 2 * p; vst1q_bf16(o, brains(u0, v0)); vst1q_bf16(o + 8, brains(u1, v1)); continue; }
    if (then == TURNED) { t[2 * i][0] = u0; t[2 * i][1] = u1; t[2 * i + 1][0] = v0; t[2 * i + 1][1] = v1; continue; }
    if (then == SINGLE) { float *o = (float *)z + r * N + p; vst1q_f32(o, u0); vst1q_f32(o + 4, u1); vst1q_f32(o + N, v0); vst1q_f32(o + N + 4, v1); continue; }
    float16x8_t u = both(u0, u1), v = both(v0, v1); if (then == CODES) { vst1q_s8(c + r * N + 2 * p, codes(mish(u, m), mish(v, m), q->a + p, q->b + p)); continue; }
    if (then == ADD) { u = vfmaq_f16(u, vld1q_f16(old + r * N + p), HALVES(f)); v = vfmaq_f16(v, vld1q_f16(old + (r + 1) * N + p), HALVES(f)); }
    vst1q_f16(y + r * N + p, u); vst1q_f16(y + (r + 1) * N + p, v); }
  if (then == TURNED) for (int j = 0; j < 2; j++) {        // rows r0 to r0 + 3, columns p + 4 j to p + 4 j + 3
      float32x4_t l0 = vtrn1q_f32(t[0][j], t[1][j]), l1 = vtrn2q_f32(t[0][j], t[1][j]), m0 = vtrn1q_f32(t[2][j], t[3][j]), m1 = vtrn2q_f32(t[2][j], t[3][j]); brain *o = (brain *)z + (p + 4 * j) * S + r0 * 2;
      #define UP(k, a, b) vreinterpretq_f32_f64(vtrn##k##q_f64(vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b)))
      vst1q_bf16(o, brains(UP(1, l0, m0), UP(1, l1, m1))); vst1q_bf16(o + 2 * S, brains(UP(2, l0, m0), UP(2, l1, m1))); } }
INLINE void product_of(const int8_t *x, int r0, int r1, int K, int N, int from, int to, const Product *P, int then, half *y, const Quant *q, int8_t *c, const half *old, float f, void *z, int trick) {
  const Parabolas m = parabolas(); int32x4_t s[4][4];
  for (int p = from; p < to; p += 8) for (int g = r0; g < r1; g += 8) { sums(x + g * K, K, P->w + (size_t)p * K, s, trick); results(s, g, p, N, P, then, y, q, c, old, f, z, m, trick); results(s + 2, g + 4, p, N, P, then, y, q, c, old, f, z, m, trick); } }
// rows r0 to r1 - 1 (a multiple of 8), columns from ... to - 1. All pointers belong to row 0 and column 0
INLINE void product(const int8_t *x, int r0, int r1, int K, int N, int from, int to, const Product *P, int then, half *y, const Quant *q, int8_t *c, const half *old, float f, void *z) {
  if (P->trick) product_of(x, r0, r1, K, N, from, to, P, then, y, q, c, old, f, z, 1); else product_of(x, r0, r1, K, N, from, to, P, then, y, q, c, old, f, z, 0); }

INLINE void codes_of(const half *x, int R, int K, const Quant *q, int8_t *c) { for (int r = 0; r < R; r += 2) for (int i = 0; i < K; i += 8) vst1q_s8(c + r * K + 2 * i, codes(vld1q_f16(x + r * K + i), vld1q_f16(x + (r + 1) * K + i), q->a + i, q->b + i)); }

// ---- attention of head h: softmax(q k + score) v, straight into the codes for the next product. The factor 1 / root is in the constants of q
INLINE void brain_sums(const brain *x, size_t xs, const brain *y, size_t ys, int n, float32x4_t c[4][4]) {      // 4 pairs of rows of x with 4 of y, n groups of 4 numbers
  #define A(i) float32x4_t c##i##0 = vdupq_n_f32(0), c##i##1 = c##i##0, c##i##2 = c##i##0, c##i##3 = c##i##0;
  EACH(A)
  #undef A
  for (int k = 0; k < n; k++, x += 8, y += 8) { bfloat16x8_t y0 = vld1q_bf16(y), y1 = vld1q_bf16(y + ys), y2 = vld1q_bf16(y + 2 * ys), y3 = vld1q_bf16(y + 3 * ys);
    #define A(i) { bfloat16x8_t e = vld1q_bf16(x + i * xs); c##i##0 = vbfmmlaq_f32(c##i##0, e, y0); c##i##1 = vbfmmlaq_f32(c##i##1, e, y1); c##i##2 = vbfmmlaq_f32(c##i##2, e, y2); c##i##3 = vbfmmlaq_f32(c##i##3, e, y3); }
    EACH(A)
    #undef A
  }
  #define A(i) c[i][0] = c##i##0; c[i][1] = c##i##1; c[i][2] = c##i##2; c[i][3] = c##i##3;
  EACH(A)
  #undef A
}
static void attention(const brain *q, const brain *k, const brain *v, const float *score, const Quant *Q, int8_t *c, int W, int h, int r0, int r1) {      // q, k: [row pair] [4 numbers]; v: [pair of numbers] [4 rows]
  float m[S][S] __attribute__((aligned(64))); brain a[S / 2][S / 4][8] __attribute__((aligned(64))); const size_t rows = 2 * W; q += h * 2 * D; k += h * 2 * D; v += h * D * S;
  for (int r = r0; r < r1; r += 8) for (int o = 0; o < S; o += 8) { float32x4_t s[4][4]; brain_sums(q + (r / 2) * rows, rows, k + (o / 2) * rows, rows, D / 4, s);
      for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j += 2) { float64x2_t e = vreinterpretq_f64_f32(s[i][j]), f = vreinterpretq_f64_f32(s[i][j + 1]); int y = r + 2 * i, x = o + 2 * j; vst1q_f32(m[y] + x, vaddq_f32(vreinterpretq_f32_f64(vtrn1q_f64(e, f)), vld1q_f32(score + y * S + x))); vst1q_f32(m[y + 1] + x, vaddq_f32(vreinterpretq_f32_f64(vtrn2q_f64(e, f)), vld1q_f32(score + (y + 1) * S + x))); } }
  for (int r = r0; r < r1; r += 2) { float32x4_t f[2];
    for (int i = 0; i < 2; i++) { float *x = m[r + i]; float32x4_t t = vld1q_f32(x), z[4] = {vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0)}; for (int o = 4; o < S; o += 4) t = vmaxnmq_f32(t, vld1q_f32(x + o)); t = vdupq_n_f32(vmaxnmvq_f32(t));
      for (int o = 0; o < S; o += 16) for (int j = 0; j < 4; j++) { float32x4_t e = exp4(vmaxnmq_f32(vsubq_f32(vld1q_f32(x + o + 4 * j), t), vdupq_n_f32(-80.f)), 0); vst1q_f32(x + o + 4 * j, e); z[j] = vaddq_f32(z[j], e); }
      f[i] = vdupq_n_f32(1.f / vaddvq_f32(vaddq_f32(vaddq_f32(z[0], z[1]), vaddq_f32(z[2], z[3])))); }
    for (int o = 0; o < S; o += 4) vst1q_bf16(a[r / 2][o / 4], brains(vmulq_f32(vld1q_f32(m[r] + o), f[0]), vmulq_f32(vld1q_f32(m[r + 1] + o), f[1]))); }
  for (int r = r0; r < r1; r += 8) for (int d = 0; d < D; d += 8) { float32x4_t s[4][4]; brain_sums(a[r / 2][0], S / 4 * 8, v + d * S, 2 * S, S / 4, s);
      for (int i = 0; i < 4; i++) { float64x2_t e[4]; for (int j = 0; j < 4; j++) e[j] = vreinterpretq_f64_f32(s[i][j]); int o = h * D + d; float16x8_t u = both(vreinterpretq_f32_f64(vtrn1q_f64(e[0], e[1])), vreinterpretq_f32_f64(vtrn1q_f64(e[2], e[3]))), w = both(vreinterpretq_f32_f64(vtrn2q_f64(e[0], e[1])), vreinterpretq_f32_f64(vtrn2q_f64(e[2], e[3])));
        vst1q_s8(c + (r + 2 * i) * W + 2 * o, codes(u, w, Q->a + o, Q->b + o)); } } }

// norm of rows of W numbers with a gain, stored if keep is given, and codes in pairs of rows; with Mish before the codes if asked
INLINE void norm_codes(int W, const half *in, int stride, const half *gain, float eps, half *keep, int with_mish, const Quant *q, int8_t *c, int r0, int r1) {
  const Parabolas m = parabolas(); for (int r = r0; r < r1; r += 2) { const half *x = in + r * stride, *y = x + stride; float16x8_t f = HALVES(inverse_rms(x, W, eps)), g = HALVES(inverse_rms(y, W, eps));
    for (int i = 0; i < W; i += 8) { float16x8_t n = vld1q_f16(gain + i), u = vmulq_f16(vmulq_f16(vld1q_f16(x + i), f), n), v = vmulq_f16(vmulq_f16(vld1q_f16(y + i), g), n); if (keep) { vst1q_f16(keep + r * W + i, u); vst1q_f16(keep + (r + 1) * W + i, v); } if (with_mish) { u = mish(u, m); v = mish(v, m); } vst1q_s8(c + r * W + 2 * i, codes(u, v, q->a + i, q->b + i)); } } }
static void mish_all(half *x, int n) { const Parabolas m = parabolas(); for (int i = 0; i < n; i += 8) vst1q_f16(x + i, mish(vld1q_f16(x + i), m)); }

// ---- relative positions: score[query] [key] = q . P[difference of the ranks] [difference of the files], and the opacity of the squares between them
// The table in BF16: [head] [15 ranks] [8 pairs of files] [D / 4 groups] [2 files] [4 numbers]. The keys of a rank are 8 neighbouring files of it; for two queries next to each other they lie within the same 5 pairs
static void pack_table(int H, const float *P, brain *o) {      // P: [head] [D] [15] [15]
  for (int h = 0; h < H; h++) for (int r = 0; r < 15; r++) for (int c = 0; c < 16; c += 2) for (int d = 0; d < D; d += 4) for (int j = 0; j < 2; j++) for (int e = 0; e < 4; e++) *o++ = vcvth_bf16_f32(c + j < 15 ? P[((h * D + d + e) * 15 + r) * 15 + c + j] : 0); }
static void relative(int W, const brain *q, const brain *table, float *score, int h, int r0, int r1) {
  q += h * 2 * D; table += h * 15 * 16 * D; for (int i = r0; i < r1; i += 2) { const brain *x = q + i * W; const int rank = i / 8, file = i % 8;
    for (int m = 0; m < 8; m += 2) { const brain *y = table + (size_t)((m - rank + 7) * 16 + 6 - file) * D, *z = y + 16 * D; float32x4_t a[5], b[5]; for (int j = 0; j < 5; j++) a[j] = b[j] = vdupq_n_f32(0);
      for (int d = 0; d < D / 4; d++) { bfloat16x8_t e = vld1q_bf16(x + 8 * d); for (int j = 0; j < 5; j++) { a[j] = vbfmmlaq_f32(a[j], e, vld1q_bf16(y + j * 2 * D + 8 * d)); b[j] = vbfmmlaq_f32(b[j], e, vld1q_bf16(z + j * 2 * D + 8 * d)); } }
      for (int k = 0; k < 2; k++) { float32x4_t *c = k ? b : a, u0 = UP(1, c[0], c[1]), u1 = UP(1, c[2], c[3]), u2 = UP(1, c[4], c[4]); float *o = score + i * S + (m + k) * 8; vst1q_f32(o, vextq_f32(u0, u1, 1)); vst1q_f32(o + 4, vextq_f32(u1, u2, 1)); vst1q_f32(o + S, UP(2, c[0], c[1])); vst1q_f32(o + S + 4, UP(2, c[2], c[3])); } } } }
// ---- small products from the numbers of each square: rows x (half precision) [K] times w [K] [N], sums in single precision
typedef uint16_t small; enum { SMALL_STEP = 8 }; INLINE small small_of(uint16_t half) { return half; }
INLINE void some_rows(const half *x, int K, int N, const small *w, const float *b, float *y, int n, const int R, const int C) {      // R rows, 8 C columns from n on
  float32x4_t a[R][2 * C]; for (int i = 0; i < R; i++) for (int j = 0; j < 2 * C; j++) a[i][j] = vld1q_f32(b + n + 4 * j);
  for (int k = 0; k < K; k++) { const half *v = (const half *)w + (size_t)k * N + n; float16x8_t u[C]; for (int j = 0; j < C; j++) u[j] = vld1q_f16(v + 8 * j); for (int i = 0; i < R; i++) { float16x8_t e = vld1q_dup_f16(x + i * K + k); for (int j = 0; j < C; j++) { a[i][2 * j] = vfmlalq_low_f16(a[i][2 * j], u[j], e); a[i][2 * j + 1] = vfmlalq_high_f16(a[i][2 * j + 1], u[j], e); } } }
  for (int i = 0; i < R; i++) for (int j = 0; j < 2 * C; j++) vst1q_f32(y + i * N + n + 4 * j, a[i][j]); }
// rows r0 to r1 - 1 of x [K] times w [K] [N], N a multiple of 8: 24, 16 or 8 columns at once
static void rows_product(const real *x, int r0, int r1, int K, int N, const small *w, const float *b, float *y) {
  for (int r = r0; r < r1; ) { const int four = r + 4 <= r1; const real *a = x + r * K; float *o = y + r * N; for (int n = 0; n < N; ) { const int left = N - n;
      if (left == 24) { if (four) some_rows(a, K, N, w, b, o, n, 4, 3); else some_rows(a, K, N, w, b, o, n, 1, 3); n += 24; } else if (left >= 16) { if (four) some_rows(a, K, N, w, b, o, n, 4, 2); else some_rows(a, K, N, w, b, o, n, 1, 2); n += 16; }
      else { if (four) some_rows(a, K, N, w, b, o, n, 4, 1); else some_rows(a, K, N, w, b, o, n, 1, 1); n += 8; } } r += four ? 4 : 1; } }
static void each_square(const float *x, int r0, int r1, int K, int N, const small *w, const float *b, float *y) { for (int r = r0; r < r1; r++) dense(x + r * K, K, N, w, b, y + r * N); }      // for numbers in single precision; N a multiple of 64
static void to_halves(const float *x, int n, uint16_t *o) { int i = 0; for (; i + 8 <= n; i += 8) vst1q_u16(o + i, vreinterpretq_u16_f16(both(vld1q_f32(x + i), vld1q_f32(x + i + 4)))); for (; i < n; i++) o[i] = half_of(x[i]); }
#include "layer.h"
