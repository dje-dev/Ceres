/*
  This file is part of the Ceres project at https://github.com/dje-dev/ceres.
  Copyright (C) 2020- by David Elliott and the Ceres Authors.

  Ceres is free software under the terms of the GNU General Public License v3.0.
  You should have received a copy of the GNU General Public License
  along with Ceres. If not, see <http://www.gnu.org/licenses/>.
*/

// Kernels evaluating the convolutional part of LC0 networks (residual tower with squeeze and excitation)
// using tensor cores directly (mma.sync, requires compute capability 8.0 or higher).
//
// Design goals: keep all intermediate data on chip and minimize traffic to L2 / device memory.
//   - Convolution = Winograd F(4x4,3x3), with input transform, matrix multiplication and output transform
//     in a single kernel. Data in the Winograd domain exists only in shared memory and registers.
//   - Weights are stored in the spatial domain (9 values instead of 36) and transformed on the fly in registers.
//   - Convolutions use FP16 for the inputs of the tensor cores and for accumulation, other layers accumulate in FP32.
//   - Weights are used for 8 positions after each load, which is possible because accumulators in FP16 need half the registers.
//
// ACTIVATIONS LAYOUT ("grouped"), all FP16:
//   [pos / 4][C / 16][32 square pairs][pos % 4][pair p = 0..7][2 squares][2 channels]
//   where pair p of a group of 16 channels holds channels p and p + 8.
//   A 64 bit access by one warp (lane = (pos % 4) * 8 + p) covers exactly two full 128 byte cache lines.

#include <cuda_fp16.h>
#include <cstdint>

typedef __half2 h2;
#define FI __device__ __forceinline__

constexpr int GROUP_WORDS = 2048;     // 32 bit words per [pos / 4][C / 16] entry of the activations layout
constexpr int STEP_WORDS = 9 * 128;   // weights of one K-step for 16 output channels

enum { ACT_NONE = 0, ACT_RELU = 1, ACT_TANH = 2, ACT_SELU = 4, ACT_MISH = 5 };

FI h2 AsH2(uint32_t u) { return *(h2*)&u; }
FI uint32_t AsU(h2 h) { return *(uint32_t*)&h; }
FI h2 K2(float x) { return __float2half2_rn(x); }
FI uint32_t Pack(float a, float b) { return AsU(__floats2half2_rn(a, b)); }
FI float Lo(uint32_t v) { return __low2float(AsH2(v)); }
FI float Hi(uint32_t v) { return __high2float(AsH2(v)); }

FI void MMA(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

FI float Ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
FI float Rcp(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }

// mish(x) = x * n / (n + 2) with n = e * (e + 2), e = exp(x). Clamping x inside exp keeps n finite.
FI float Mish(float x)
{
  float e = Ex2(fminf(x, 30.f) * 1.4426950408889634f);
  float n = __fmaf_rn(e, e, e + e);
  return x * n * Rcp(n + 2.0f);
}

FI float ActivateDyn(float x, int act)
{
  switch (act)
  {
    case ACT_RELU: return fmaxf(x, 0.f);
    case ACT_MISH: return Mish(x);
    case ACT_SELU: return x > 0.f ? 1.05070098f * x : 1.05070098f * 1.67326324f * (Ex2(x * 1.4426950408889634f) - 1.f);
    case ACT_TANH: return tanhf(x);
    default: return x;
  }
}

// ------------------------------------------------------------------------------------------------------------------
// Winograd transforms
// ------------------------------------------------------------------------------------------------------------------

// F(4x4,3x3) with the points 0, +-P, +-Q, infinity. The usual choice P = 1, Q = 2 magnifies rounding errors about twice as much as
// these values, which are nearly optimal and for which all constants below are exact in FP16. The reduced errors
// allow accumulating in FP16, which halves the number of registers for the accumulators.
constexpr float P = 0.625f, Q = 1.5f, A = P * P, B = Q * Q;

// 1D input transform along columns of the board, frequencies (0, +P, -P) if HALF = 0, else (+Q, -Q, infinity).
// Z0 / Z5: x0 / x5 known to be zero (outside the board).
template <int HALF, bool Z0, bool Z5>
FI void InT(h2* v, const h2* x)
{
  if (HALF == 0)
  {
    h2 t = __hfma2(K2(-(A + B)), x[2], x[4]);
    v[0] = Z0 ? t : __hfma2(K2(A * B), x[0], t);
    h2 p = __hfma2(K2(-B), x[2], x[4]), q = __hfma2(K2(-B), x[1], x[3]);
    v[1] = __hfma2(K2(P), q, p); v[2] = __hfma2(K2(-P), q, p);
  }
  else
  {
    h2 r = __hfma2(K2(-A), x[2], x[4]), d = __hfma2(K2(-A), x[1], x[3]);
    v[0] = __hfma2(K2(Q), d, r); v[1] = __hfma2(K2(-Q), d, r);
    h2 t = Z5 ? __hmul2(K2(A * B), x[1]) : __hfma2(K2(A * B), x[1], x[5]);
    v[2] = __hfma2(K2(-(A + B)), x[3], t);
  }
}

// Transform of the activations of one K-step for one tile (vertical / horizontal position TY, tx) of a channel pair per thread.
// Of the six columns of a tile, 1..4 are always on the board. The remaining column on the board is column 5 for the left tiles,
// and column 0 for the right tiles (tx). To keep the code small (instruction cache) tx is not a template argument.
template <int TY>
struct ActJob
{
  h2 x[5][6];  // [column 1..4, outer column][row]
  h2 y[5][3];

  FI void Request(const uint32_t* board, bool tx)
  {
    constexpr int r0 = TY ? 0 : 1;
    const uint32_t* inner = board + (tx ? 2 * 64 : 0);           // columns 1..4 as two pairs of squares
    const uint32_t* outer = board + (tx ? 1 * 64 + 1 : 2 * 64);  // column 0 or 5
#pragma unroll
    for (int r = 0; r < 5; r++)
    {
      const int ofs = (r + (TY ? 3 : 0)) * 4 * 64;
      uint2 v0 = *(const uint2*)(inner + ofs), v1 = *(const uint2*)(inner + ofs + 64);
      x[0][r + r0] = AsH2(v0.x); x[1][r + r0] = AsH2(v0.y); x[2][r + r0] = AsH2(v1.x); x[3][r + r0] = AsH2(v1.y);
      x[4][r + r0] = AsH2(outer[ofs]);
    }
  }

  // First part: transform along columns of the board, for the row frequencies of half H.
  template <int H> FI void Rows()
  {
#pragma unroll
    for (int c = 0; c < 5; c++) InT<H, TY == 0, TY == 1>(y[c], x[c]);
  }

  // Second part: transform along rows for row frequency i of half H, and store. The column frequencies are ordered as the pairs
  // (+P, -P), (+Q, -Q), (0, infinity), because then each intermediate result of the weights transform is needed only once.
  template <int H, int TILE_GROUPS> FI void Finish(int i, uint32_t* sh, bool tx)
  {
    h2 x1 = y[0][i], x2 = y[1][i], x3 = y[2][i], x4 = y[3][i], o = y[4][i];
    h2 v0 = __hfma2(K2(-(A + B)), x2, x4), v5 = __hfma2(K2(-(A + B)), x3, __hmul2(K2(A * B), x1));
    if (tx) v0 = __hfma2(K2(A * B), o, v0);
    if (!tx) v5 = __hadd2(v5, o);
    h2 p = __hfma2(K2(-B), x2, x4), q = __hfma2(K2(-B), x1, x3), r = __hfma2(K2(-A), x2, x4), d = __hfma2(K2(-A), x1, x3);
    constexpr int STRIDE = TILE_GROUPS * 128 / 2;  // in units of 64 bit
    uint2* dest = (uint2*)(sh + ((H * 3 + i) * 3) * (TILE_GROUPS * 128));
    dest[0] = make_uint2(AsU(__hfma2(K2(P), q, p)), AsU(__hfma2(K2(-P), q, p)));
    dest[STRIDE] = make_uint2(AsU(__hfma2(K2(Q), d, r)), AsU(__hfma2(K2(-Q), d, r)));
    dest[STRIDE * 2] = make_uint2(AsU(v0), AsU(v5));
  }

  // Pieces 0..7 of the work (JOBH: half of the row frequencies, 2 = both), used to interleave it with the multiplications.
  template <int JOBH, int TILE_GROUPS> FI void Piece(int n, uint32_t* sh, bool tx)
  {
    if (JOBH == 2)
    {
      if (n == 0) Rows<0>();
      if (n >= 1 && n <= 3) Finish<0, TILE_GROUPS>(n - 1, sh, tx);
      if (n == 4) Rows<1>();
      if (n >= 5 && n <= 7) Finish<1, TILE_GROUPS>(n - 5, sh, tx);
    }
    else
    {
      if (n == 0) Rows<JOBH>();
      if (n >= 1 && n <= 3) Finish<JOBH, TILE_GROUPS>(n - 1, sh, tx);
    }
  }
};

// 1D filter transform, frequencies (0, +P, -P) if HALF = 0, else (+Q, -Q, infinity) from taps a, b, c.
// The usual scale factors are omitted here and applied in the output transform.
template <int HALF>
FI void FiltT(h2* w, h2 a, h2 b, h2 c)
{
  constexpr float X = HALF ? Q : P;
  h2 t = __hfma2(K2(X * X), c, a), u = __hfma2(K2(X), b, t), v = __hfma2(K2(-X), b, t);
  if (HALF == 0) { w[0] = a; w[1] = u; w[2] = v; } else { w[0] = u; w[1] = v; w[2] = c; }
}

// 1D output transform (6 frequencies to 4 values) in packed FP16. The results are scaled by OUT_SCALE, which makes the constants exact
// (except the one for infinity, where the relative error is 3E-4).
constexpr float S0 = 1.f / (A * B), SP = 1.f / (2 * A * (A - B)), SQ = 1.f / (2 * B * (B - A));
constexpr float CQ = 25.f / 32, OUT_SCALE = CQ / SQ, C0 = 7.4375f, CP = -4.5f;  // C0 = S0 * OUT_SCALE, CP = SP * OUT_SCALE
FI void OutT16(h2* y, h2 m0, h2 mp, h2 mm, h2 nq, h2 nm, h2 mi)
{
  h2 s1 = __hadd2(mp, mm), d1 = __hsub2(mp, mm), s2 = __hadd2(nq, nm), d2 = __hsub2(nq, nm);
  y[0] = __hfma2(K2(C0), m0, __hfma2(K2(CP), s1, __hmul2(K2(CQ), s2)));
  y[1] = __hfma2(K2(CP * P), d1, __hmul2(K2(CQ * Q), d2));
  y[2] = __hmul2(K2(CQ * B), __hsub2(s2, s1));  // CP * A = -CQ * B
  y[3] = __hfma2(K2(OUT_SCALE), mi, __hfma2(K2(CP * P * A), d1, __hmul2(K2(CQ * Q * B), d2)));
}

// The weights of convolutions are stored multiplied by this factor (see FusedConvWeights.cs). Without this, the accumulators and the results of
// OutT16 (up to 35 times the output of the convolution) could overflow in FP16 if outputs exceed about 2000.
// The tightest limit with this are the transformed activations: overflow is possible for activations above 3300 (with the points 1, 2 it was 650).
constexpr float WEIGHTS_SCALE = 1.f / 8;

// Same in FP32 for the second dimension, frequencies in the order 0, +P, -P, +Q, -Q, infinity. Removes OUT_SCALE and WEIGHTS_SCALE.
FI void OutT(float* y, float m0, float m1, float m2, float m3, float m4, float m5)
{
  constexpr float F = 1.f / (OUT_SCALE * WEIGHTS_SCALE);
  float s1 = m1 + m2, d1 = m1 - m2, s2 = m3 + m4, d2 = m3 - m4;
  float a = s1 * (SP * F), b = d1 * (SP * P * F);
  y[0] = __fmaf_rn(s2, SQ * F, __fmaf_rn(m0, S0 * F, a));
  y[1] = __fmaf_rn(d2, SQ * Q * F, b);
  y[2] = __fmaf_rn(s2, SQ * B * F, a * A);
  y[3] = __fmaf_rn(d2, SQ * Q * B * F, __fmaf_rn(b, A, m5 * F));
}

// ------------------------------------------------------------------------------------------------------------------
// Fused convolution
// ------------------------------------------------------------------------------------------------------------------

// Tensor core instruction with accumulation in FP16.
FI void MMA16(uint32_t* c, const h2* a, uint32_t b0, uint32_t b1)
{
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(c[0]), "+r"(c[1]) : "r"(AsU(a[0])), "r"(AsU(a[1])), "r"(AsU(a[2])), "r"(AsU(a[3])), "r"(b0), "r"(b1));
}

FI void LoadWeights(uint4 g[9], const uint32_t* w, int lane)
{
#pragma unroll
  for (int t = 0; t < 9; t++) g[t] = *(const uint4*)(w + (t * 32 + lane) * 4);
}

// Transforms the weights of one K-step along the columns of the filter, result [row frequency][tap column][word].
template <int HALF>
FI void TransformWeights(h2 u[3][3][4], const uint4 g[9])
{
#pragma unroll
  for (int ct = 0; ct < 3; ct++)
#pragma unroll
    for (int k = 0; k < 4; k++)
    {
      h2 o[3], t[3];
#pragma unroll
      for (int r = 0; r < 3; r++) { const uint4& v = g[r * 3 + ct]; t[r] = AsH2(k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w); }
      FiltT<HALF>(o, t[0], t[1], t[2]);
      u[0][ct][k] = o[0]; u[1][ct][k] = o[1]; u[2][ct][k] = o[2];
    }
}

// Multiplications for row frequency i and pair jp of column frequencies: 16 output channels x (8 * TILE_GROUPS) tiles.
// The weights are transformed along the rows of the filter immediately before.
template <int TILE_GROUPS>
FI void Multiply(uint32_t acc[3][6][TILE_GROUPS][2], const h2 u[3][3][4], const uint32_t* b, int i, int jp)
{
  h2 a[2][4];
#pragma unroll
  for (int k = 0; k < 4; k++)
  {
    h2 u0 = u[i][0][k], u1 = u[i][1][k], u2 = u[i][2][k];
    if (jp == 2) { a[0][k] = u0; a[1][k] = u2; continue; }
    float x = jp ? Q : P;
    h2 t = __hfma2(K2(x * x), u2, u0);
    a[0][k] = __hfma2(K2(x), u1, t); a[1][k] = __hfma2(K2(-x), u1, t);
  }
#pragma unroll
  for (int tg = 0; tg < TILE_GROUPS; tg++)
  {
    uint4 bf = *(const uint4*)(b + tg * 128);
    MMA16(acc[i][2 * jp][tg], a[0], bf.x, bf.z);
    MMA16(acc[i][2 * jp + 1][tg], a[1], bf.y, bf.w);
  }
}

// Main loop of one warp, which computes one group of 16 output channels for half of the row frequencies.
//   HALF:         half of the row frequencies which is multiplied, and also upper / lower tiles for the activation transforms.
//   BLOCK_GROUPS: groups of 8 tiles (upper / lower half boards of 4 positions) of the block, of which
//   TILE_GROUPS:  are multiplied by each warp.
//   JOBH:         half of the row frequencies for the activation transforms (2 = both).
// The transform of the activations for the next K-step is interleaved with the multiplications of the current one, such that tensor cores
// and the other execution units work at the same time. The loops of all variants used by a kernel have to fit the
// instruction cache together (about 32 KB on Hopper, exceeding it costs 50% performance).
template <int HALF, int BLOCK_GROUPS, int TILE_GROUPS, int JOBH>
FI void ConvLoop(uint32_t acc[3][6][TILE_GROUPS][2], int coGroup, int tileGroup, int posGroup, bool tx, int lane, int Cin, const uint32_t* input, const uint32_t* weights, uint32_t* shBuf)
{
  constexpr int BUF_WORDS = 36 * BLOCK_GROUPS * 64;  // transformed activations of one K-step (16 channels), of which there are two
  // Block of multiplications after which the first piece is done. The activations have to arrive from L2 before, which takes the longer in relation
  // to the multiplications the fewer tiles there are (values determined by measurement on Hopper and Blackwell).
  constexpr int PIECES = JOBH == 2 ? 8 : 4, FIRST = TILE_GROUPS == 4 ? 2 : JOBH == 2 ? 5 : 8;
  int last = (Cin >> 4) - 1, pos = lane >> 3, p = lane & 7;
  const uint32_t* w = weights + (size_t)coGroup * (last + 1) * STEP_WORDS;
  const uint32_t* board = input + (size_t)(posGroup * (last + 1)) * GROUP_WORDS + lane * 2;
  int localGroup = (BLOCK_GROUPS == 4 ? (posGroup & 1) * 2 : 0) + HALF;
  uint32_t* sh = shBuf + localGroup * 128 + ((tx * 4 + pos) * 4 + (p & 3)) * 4 + (p >> 2) * 2;
  const uint32_t* b = shBuf + (HALF * 9) * (BLOCK_GROUPS * 128) + tileGroup * 128 + lane * 4;
  uint4 g[9]; h2 u[3][3][4];

  LoadWeights(g, w, lane);
  {
    ActJob<HALF> job;
    job.Request(board, tx);
#pragma unroll
    for (int n = 0; n < PIECES; n++) job.template Piece<JOBH, BLOCK_GROUPS>(n, sh, tx);
  }
  __syncthreads();
  for (int k = 0; k < last; k++)
  {
    const uint32_t* cur = b + (k & 1) * BUF_WORDS;
    uint32_t* nxt = sh + ((k & 1) ^ 1) * BUF_WORDS;
    ActJob<HALF> job;
    job.Request(board + (size_t)(k + 1) * GROUP_WORDS, tx);
    TransformWeights<HALF>(u, g);
#pragma unroll
    for (int n = 0; n < 9; n++)
    {
      Multiply<TILE_GROUPS>(acc, u, cur + n * (BLOCK_GROUPS * 128), n / 3, n % 3);
      if (n == 8) LoadWeights(g, w + (size_t)(k + 1) * STEP_WORDS, lane);
      if (n >= FIRST) job.template Piece<JOBH, BLOCK_GROUPS>(n - FIRST, nxt, tx);
    }
#pragma unroll
    for (int n = 9 - FIRST; n < PIECES; n++) job.template Piece<JOBH, BLOCK_GROUPS>(n, nxt, tx);
    __syncthreads();
  }
  TransformWeights<HALF>(u, g);
#pragma unroll
  for (int n = 0; n < 9; n++) Multiply<TILE_GROUPS>(acc, u, b + (last & 1) * BUF_WORDS + n * (BLOCK_GROUPS * 128), n / 3, n % 3);
}

// Arguments for the first squeeze and excitation layer (evaluated at the end of the preceding convolution, where
// the channel means are available): hidden[pos / 4][C / 32][K / 16][16 lanes][4] = partial sums of W1 * mean over
// 32 channels each (also if a block computes 64 channels, such that the order of summation and thus the result
// does not depend on which of the convolution kernels is used). w1: [K / 16][C / 16][32 lanes][4 words] in mma A-fragment order.
struct SEArgs { const uint32_t* w1; float* hidden; int numK; };

template <int COUNT>
FI void ActivateAll(float* f, int act)
{
  if (act == ACT_RELU)
  {
#pragma unroll
    for (int i = 0; i < COUNT; i++) f[i] = fmaxf(f[i], 0.f);
  }
  else if (act == ACT_MISH)
  {
#pragma unroll
    for (int i = 0; i < COUNT; i++) f[i] = Mish(f[i]);
  }
}

// First layer of squeeze and excitation for the channels of this block (NUM_CO groups), executed by one warp per group of 16 hidden units.
// shMean: [channel group][32 lanes][2 words], means as B-fragments (k = channel, column = position). With POS_GROUPS = 1 only columns 0..3 are used.
template <int NUM_CO, int POS_GROUPS, int WARPS>
FI void HiddenSE(const uint32_t* shMean, SEArgs se, int warp, int lane, int Cout)
{
  int r = lane >> 2, q = lane & 3;
  for (int kg = warp; kg < se.numK; kg += WARPS)
  {
    uint4 w[NUM_CO];
#pragma unroll
    for (int g = 0; g < NUM_CO; g++) w[g] = *(const uint4*)(se.w1 + ((size_t)(kg * (Cout / 16) + blockIdx.x * NUM_CO + g) * 32 + lane) * 4);
#pragma unroll
    for (int part = 0; part < NUM_CO / 2; part++)
    {
      float h[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int g = part * 2; g < part * 2 + 2; g++)
      {
        uint2 x = *(uint2*)(shMean + g * 64 + lane * 2);
        MMA(h, w[g].x, w[g].y, w[g].z, w[g].w, x.x, x.y);
      }
      int index = ((blockIdx.y * POS_GROUPS + (q >> 1)) * gridDim.x + blockIdx.x) * (NUM_CO / 2) + part;
      if (q < 2 * POS_GROUPS) *(float4*)(se.hidden + (((size_t)index * se.numK + kg) * 16 + r * 2 + (q & 1)) * 4) = make_float4(h[0], h[1], h[2], h[3]);
    }
  }
}

// Output transform, bias, activation and store, for blocks where each warp has upper and lower tiles.
// Processes the POS_GROUPS groups of 4 positions one after the other.
template <int HALF, int CO_GROUPS, int POS_GROUPS>
FI void ConvOutput(const uint32_t acc[3][6][2 * POS_GROUPS][2], int warp, int lane, int Cout, const float* bias, uint32_t* output, SEArgs se, int act, uint32_t* shBuf)
{
  constexpr int NTHR = CO_GROUPS * 64;
  int coGroup = blockIdx.x * CO_GROUPS + (warp >> 1), tid = warp * 32 + lane, partner = tid ^ 32;
  // Accumulators [row frequency][column frequency][tile group][e]: e = output channels r / r + 8, halves = tiles 2 * q, 2 * q + 1.
  // Tiles are ordered by left / right (t) and position in group.
  int r = lane >> 2, q = lane & 3, t = HALF * 2 + (q >> 1);
  float b[2] = {bias[coGroup * 16 + r], bias[coGroup * 16 + r + 8]}, sum[POS_GROUPS][4];
  auto columns = [&](h2* z, int tg, int e, int i) { auto& m = acc[i]; OutT16(z, AsH2(m[4][tg][e]), AsH2(m[0][tg][e]), AsH2(m[1][tg][e]), AsH2(m[2][tg][e]), AsH2(m[3][tg][e]), AsH2(m[5][tg][e])); };
#pragma unroll
  for (int pg = 0; pg < POS_GROUPS; pg++)
  {
    // Exchange with the partner warp (which has the other row frequencies): half h finishes the upper / lower tiles h.
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 2; e++)
#pragma unroll
      for (int i = 0; i < 3; i++) { h2 z[4]; columns(z, pg * 2 + 1 - HALF, e, i); *(uint4*)(shBuf + (tid + (e * 3 + i) * NTHR) * 4) = make_uint4(AsU(z[0]), AsU(z[1]), AsU(z[2]), AsU(z[3])); }
    __syncthreads();
    uint32_t z[2][6][4];
#pragma unroll
    for (int e = 0; e < 2; e++)
#pragma unroll
      for (int i = 0; i < 3; i++)
      {
        uint4 v = *(uint4*)(shBuf + (partner + (e * 3 + i) * NTHR) * 4);
        uint32_t* o = z[e][(1 - HALF) * 3 + i]; o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
        columns((h2*)z[e][HALF * 3 + i], pg * 2 + HALF, e, i);
      }

    uint32_t* out = output + (size_t)((blockIdx.y * POS_GROUPS + pg) * (Cout / 16) + coGroup) * GROUP_WORDS + ((t >> 1) * 16 + (t & 1) * 2) * 64 + ((q & 1) * 16 + r) * 2;
#pragma unroll
    for (int pp = 0; pp < 2; pp++)
    {
      float y[2][4][4];  // [channel r, r + 8][row][column]
#pragma unroll
      for (int e = 0; e < 2; e++)
      {
        float s = 0;
#pragma unroll
        for (int c = 0; c < 4; c++)
        {
          float m[6], v[4];
#pragma unroll
          for (int i = 0; i < 6; i++) m[i] = pp ? Hi(z[e][i][c]) : Lo(z[e][i][c]);
          OutT(v, m[0], m[1], m[2], m[3], m[4], m[5]);
#pragma unroll
          for (int row = 0; row < 4; row++) { y[e][row][c] = v[row] + b[e]; s += y[e][row][c]; }
        }
        sum[pg][e * 2 + pp] = s;
      }
      ActivateAll<32>(&y[0][0][0], act);
#pragma unroll
      for (int row = 0; row < 4; row++)
#pragma unroll
        for (int c = 0; c < 4; c += 2)
          *(uint2*)(out + (row * 4 + c / 2) * 64 + pp * 16) = make_uint2(Pack(y[0][row][c], y[1][row][c]), Pack(y[0][row][c + 1], y[1][row][c + 1]));
    }
  }

  if (se.w1)
  {
    float* ex = (float*)shBuf;
    uint32_t* shMean = shBuf + 2 * POS_GROUPS * 4 * NTHR / 2;  // [channel group][32 lanes][2 words]
#pragma unroll
    for (int i = 0; i < 4 * POS_GROUPS; i++) (&sum[0][0])[i] += __shfl_xor_sync(0xffffffff, (&sum[0][0])[i], 2);  // left and right half
    __syncthreads();
#pragma unroll
    for (int pg = 0; pg < POS_GROUPS; pg++) if (HALF == 1) *(float4*)(ex + (tid + pg * NTHR) * 4) = make_float4(sum[pg][0], sum[pg][1], sum[pg][2], sum[pg][3]);
    __syncthreads();
    if (HALF == 0)
#pragma unroll
      for (int pg = 0; pg < POS_GROUPS; pg++)
      {
        uint32_t* m = shMean + (warp >> 1) * 64 + (r & 3) * 2 + (r >> 2) + pg * 32;
        uint32_t m0 = 0, m1 = 0;
        if (q < 2)
        {
          float4 v = *(float4*)(ex + (partner + pg * NTHR) * 4);
          m0 = Pack((sum[pg][0] + v.x) * (1.f / 64), (sum[pg][2] + v.z) * (1.f / 64));
          m1 = Pack((sum[pg][1] + v.y) * (1.f / 64), (sum[pg][3] + v.w) * (1.f / 64));
        }
        if (POS_GROUPS == 1 || q < 2) { m[(q * 2) * 8] = m0; m[(q * 2 + 1) * 8] = m1; }  // lanes with q >= 2 clear the unused columns
      }
    __syncthreads();
    HiddenSE<CO_GROUPS, POS_GROUPS, CO_GROUPS * 2>(shMean, se, warp, lane, Cout);
  }
}

// Same for blocks where each warp has only one tile group (upper or lower half boards of 4 positions).
template <int HALF>
FI void ConvOutputSingle(const uint32_t acc[3][6][1][2], int coGroup, int tileGroup, int warp, int lane, int Cout, const float* bias, uint32_t* output, SEArgs se, int act, uint32_t* shBuf)
{
  constexpr int NTHR = 256;
  int r = lane >> 2, q = lane & 3, tx = q >> 1, posInGroup = (q & 1) * 2 + HALF, tid = warp * 32 + lane, partner = tid ^ 32;
  // Exchange with the partner warp (which has the other row frequencies): half h finishes the positions with index h of each pair.
  uint32_t z[6][4];  // [row frequency][column], channels r and r + 8
#pragma unroll
  for (int i = 0; i < 3; i++)
  {
    h2 e[2][4];
#pragma unroll
    for (int j = 0; j < 2; j++) { auto& m = acc[i]; OutT16(e[j], AsH2(m[4][0][j]), AsH2(m[0][0][j]), AsH2(m[1][0][j]), AsH2(m[2][0][j]), AsH2(m[3][0][j]), AsH2(m[5][0][j])); }
#pragma unroll
    for (int c = 0; c < 4; c++)
    {
      uint32_t lo = __byte_perm(AsU(e[0][c]), AsU(e[1][c]), 0x5410), hi = __byte_perm(AsU(e[0][c]), AsU(e[1][c]), 0x7632);
      z[HALF * 3 + i][c] = HALF ? hi : lo; z[(1 - HALF) * 3 + i][c] = HALF ? lo : hi;
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 3; i++) { const uint32_t* v = z[(1 - HALF) * 3 + i]; *(uint4*)(shBuf + (tid + i * NTHR) * 4) = make_uint4(v[0], v[1], v[2], v[3]); }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 3; i++) { uint4 v = *(uint4*)(shBuf + (partner + i * NTHR) * 4); uint32_t* o = z[(1 - HALF) * 3 + i]; o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w; }

  float y[2][4][4], sum[2];  // [channel r, r + 8][row][column]
#pragma unroll
  for (int e = 0; e < 2; e++)
  {
    float b = bias[coGroup * 16 + r + e * 8], s = 0;
#pragma unroll
    for (int c = 0; c < 4; c++)
    {
      float m[6], v[4];
#pragma unroll
      for (int i = 0; i < 6; i++) m[i] = e ? Hi(z[i][c]) : Lo(z[i][c]);
      OutT(v, m[0], m[1], m[2], m[3], m[4], m[5]);
#pragma unroll
      for (int row = 0; row < 4; row++) { y[e][row][c] = v[row] + b; s += y[e][row][c]; }
    }
    sum[e] = s;
  }
  ActivateAll<32>(&y[0][0][0], act);

  uint32_t* out = output + (size_t)(blockIdx.y * (Cout / 16) + coGroup) * GROUP_WORDS + (tileGroup * 16 + tx * 2) * 64 + (posInGroup * 8 + r) * 2;
#pragma unroll
  for (int row = 0; row < 4; row++)
#pragma unroll
    for (int c = 0; c < 4; c += 2)
      *(uint2*)(out + (row * 4 + c / 2) * 64) = make_uint2(Pack(y[0][row][c], y[1][row][c]), Pack(y[0][row][c + 1], y[1][row][c + 1]));

  if (se.w1)
  {
    float* ex = (float*)shBuf;
    uint32_t* shMean = shBuf + 4 * 256;
    int other = tid ^ 128;  // same except for the tile group (bit 2 of the warp index)
#pragma unroll
    for (int j = 0; j < 2; j++) sum[j] += __shfl_xor_sync(0xffffffff, sum[j], 2);  // left and right half
    __syncthreads();
    if (tileGroup == 1) *(float2*)(ex + tid * 2) = make_float2(sum[0], sum[1]);
    __syncthreads();
    if (tileGroup == 0)
    {
      uint32_t m = 0;
      if (q < 2)
      {
        float2 v = *(float2*)(ex + other * 2);
        m = Pack((sum[0] + v.x) * (1.f / 64), (sum[1] + v.y) * (1.f / 64));
      }
      // Lanes with q >= 2 clear the columns 4..7.
      shMean[((warp >> 1) & 1) * 64 + (r & 3) * 2 + (r >> 2) + (q * 2 + HALF) * 8] = m;
    }
    __syncthreads();
    HiddenSE<2, 1, 8>(shMean, se, warp, lane, Cout);
  }
}

#define ZERO_ACCUMULATORS(acc) { _Pragma("unroll") for (int i = 0; i < (int)(sizeof(acc) / 4); i++) ((uint32_t*)acc)[i] = 0; }
#define CONV_PARAMETERS int Cin, int Cout, const uint32_t* input, const uint32_t* weights, const float* bias, uint32_t* output, int act, const uint32_t* w1, float* hidden, int numK

// All kernels: grid x = output channel groups / (groups per block), y = positions / (positions per block), rounded up.
// They differ only in the size of the blocks (the results are identical).

// 64 output channels x 8 positions: most efficient for many positions. The buffers must have room for a multiple of 8 positions.
// Needs more shared memory than possible with static allocation, therefore it has to be specified at launch:
// 2 buffers x 36 frequencies x 4 groups of tiles x 64 words = 73728 bytes (FusedConvKernels.CONV8_SHARED_BYTES).
// Warp index: bit 0 = half of the row frequencies / upper or lower tiles, bits 1, 2 = output channel group / left or right tiles, group of 4 positions.
extern __shared__ __align__(16) uint32_t dynShared[];
extern "C" __global__ __launch_bounds__(256, 1)
void FusedConv8(CONV_PARAMETERS)
{
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, coGroup = blockIdx.x * 4 + (warp >> 1), posGroup = blockIdx.y * 2 + (warp >> 2);
  bool tx = (warp >> 1) & 1;
  uint32_t acc[3][6][4][2];
  ZERO_ACCUMULATORS(acc)
  if (warp & 1) ConvLoop<1, 4, 4, 2>(acc, coGroup, 0, posGroup, tx, lane, Cin, input, weights, dynShared);
  else ConvLoop<0, 4, 4, 2>(acc, coGroup, 0, posGroup, tx, lane, Cin, input, weights, dynShared);
  if (warp & 1) ConvOutput<1, 4, 2>(acc, warp, lane, Cout, bias, output, SEArgs{w1, hidden, numK}, act, dynShared);
  else ConvOutput<0, 4, 2>(acc, warp, lane, Cout, bias, output, SEArgs{w1, hidden, numK}, act, dynShared);
}

// 64 output channels x 4 positions. Warp index: bit 0 = half of the row frequencies / upper or lower tiles, bits 1, 2 = output channel group,
// where bit 1 also is left / right tiles and bit 2 the half of the row frequencies for the activation transforms.
extern "C" __global__ __launch_bounds__(256, 1)
void FusedConv4(CONV_PARAMETERS)
{
  __shared__ __align__(16) uint32_t shBuf[2 * 36 * 2 * 64];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, coGroup = blockIdx.x * 4 + (warp >> 1);
  bool tx = (warp >> 1) & 1;
  uint32_t acc[3][6][2][2];
  ZERO_ACCUMULATORS(acc)
  switch ((warp & 1) + (warp >> 2) * 2)
  {
    case 0: ConvLoop<0, 2, 2, 0>(acc, coGroup, 0, blockIdx.y, tx, lane, Cin, input, weights, shBuf); break;
    case 1: ConvLoop<1, 2, 2, 0>(acc, coGroup, 0, blockIdx.y, tx, lane, Cin, input, weights, shBuf); break;
    case 2: ConvLoop<0, 2, 2, 1>(acc, coGroup, 0, blockIdx.y, tx, lane, Cin, input, weights, shBuf); break;
    default: ConvLoop<1, 2, 2, 1>(acc, coGroup, 0, blockIdx.y, tx, lane, Cin, input, weights, shBuf); break;
  }
  if (warp & 1) ConvOutput<1, 4, 1>(acc, warp, lane, Cout, bias, output, SEArgs{w1, hidden, numK}, act, shBuf);
  else ConvOutput<0, 4, 1>(acc, warp, lane, Cout, bias, output, SEArgs{w1, hidden, numK}, act, shBuf);
}

// 32 output channels x 4 positions. Warp index: bit 0 = half of the row frequencies / upper or lower tiles, bit 1 = output channel group / left or right tiles.
extern "C" __global__ __launch_bounds__(128, 2)
void FusedConv2(CONV_PARAMETERS)
{
  __shared__ __align__(16) uint32_t shBuf[2 * 36 * 2 * 64];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, coGroup = blockIdx.x * 2 + (warp >> 1);
  bool tx = warp >> 1;
  uint32_t acc[3][6][2][2];
  ZERO_ACCUMULATORS(acc)
  if (warp & 1) ConvLoop<1, 2, 2, 2>(acc, coGroup, 0, blockIdx.y, tx, lane, Cin, input, weights, shBuf);
  else ConvLoop<0, 2, 2, 2>(acc, coGroup, 0, blockIdx.y, tx, lane, Cin, input, weights, shBuf);
  if (warp & 1) ConvOutput<1, 2, 1>(acc, warp, lane, Cout, bias, output, SEArgs{w1, hidden, numK}, act, shBuf);
  else ConvOutput<0, 2, 1>(acc, warp, lane, Cout, bias, output, SEArgs{w1, hidden, numK}, act, shBuf);
}

// 32 output channels x 4 positions like FusedConv2, but with twice the number of warps (each multiplying only the upper or lower tiles).
// For few positions, when there are fewer thread blocks than processors and thus the latency of a block matters.
// Warp index: bit 0 = half of the row frequencies, bit 1 = output channel group / left or right tiles, bit 2 = tile group / half for the activation transforms.
extern "C" __global__ __launch_bounds__(256, 1)
void FusedConvSmall(CONV_PARAMETERS)
{
  __shared__ __align__(16) uint32_t shBuf[2 * 36 * 2 * 64];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, coGroup = blockIdx.x * 2 + ((warp >> 1) & 1), tileGroup = warp >> 2;
  bool tx = (warp >> 1) & 1;
  uint32_t acc[3][6][1][2];
  ZERO_ACCUMULATORS(acc)
  switch ((warp & 1) + (warp >> 2) * 2)
  {
    case 0: ConvLoop<0, 2, 1, 0>(acc, coGroup, tileGroup, blockIdx.y, tx, lane, Cin, input, weights, shBuf); break;
    case 1: ConvLoop<1, 2, 1, 0>(acc, coGroup, tileGroup, blockIdx.y, tx, lane, Cin, input, weights, shBuf); break;
    case 2: ConvLoop<0, 2, 1, 1>(acc, coGroup, tileGroup, blockIdx.y, tx, lane, Cin, input, weights, shBuf); break;
    default: ConvLoop<1, 2, 1, 1>(acc, coGroup, tileGroup, blockIdx.y, tx, lane, Cin, input, weights, shBuf); break;
  }
  if (warp & 1) ConvOutputSingle<1>(acc, coGroup, tileGroup, warp, lane, Cout, bias, output, SEArgs{w1, hidden, numK}, act, shBuf);
  else ConvOutputSingle<0>(acc, coGroup, tileGroup, warp, lane, Cout, bias, output, SEArgs{w1, hidden, numK}, act, shBuf);
}

// ------------------------------------------------------------------------------------------------------------------
// Squeeze and excitation, skip connection and activation
// ------------------------------------------------------------------------------------------------------------------

// output = act(z * sigmoid(S) + B + skip) with (S, B) = W2 * act(sum of hidden + b1) + b2.
// Grid: x = channel groups / 4 (rounded up), y = positions / 4.
// Block: 16 warps = 4 channel groups x 4 quarter boards, lane = (pos % 4) * 8 + pair.
// hidden: partial sums of the first layer from the preceding convolution, numParts (C / 32) per position group.
// w2: [channel group][S, B][K / 16][32 lanes][4 words] in mma A-fragment order, b2: [C / 16][8 pairs](S p, S p+8, B p, B p+8).
// If hidden is null then no squeeze and excitation (output = act(z + skip)).
// All data is requested from L2 before anything else is done, the latency is hidden behind the matrix multiplications.
extern "C" __global__ __launch_bounds__(512, 2)
void SqueezeExcite(int C, int numK, int numParts, const uint32_t* z, const uint32_t* skip, const float* hidden, const float* b1,
                   const uint32_t* w2, const float* b2, uint32_t* output, int act)
{
  constexpr int MAX_K_GROUPS = 8, MAX_PARTS = 32;
  __shared__ __align__(16) float shPart[MAX_PARTS * 4][16][4];  // partial sums of the first layer
  __shared__ __align__(16) uint32_t shK[MAX_K_GROUPS][64];      // hidden layer as B-fragments [K / 16][lane][2]
  __shared__ __align__(16) float shSB[4][32][4];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int local = warp & 3, part = warp >> 2;
  int group = blockIdx.x * 4 + local;
  int r = lane >> 2, q = lane & 3;
  int numC = C >> 4;
  bool used = group < numC;  // false for surplus warps if C is not a multiple of 64

  size_t ofs = (size_t)(blockIdx.y * numC + (used ? group : 0)) * GROUP_WORDS + lane * 2 + part * 8 * 64;
  uint2 vz[8], vs[8];
#pragma unroll
  for (int i = 0; i < 8; i++) { vz[i] = *(const uint2*)(z + ofs + i * 64); vs[i] = *(const uint2*)(skip + ofs + i * 64); }
  float4 sb = make_float4(1.f, 1.f, 0.f, 0.f);

  if (hidden)
  {
    // Fetch the partial sums ([part][K / 16][16 lanes][4]), two entries per warp.
    int items = numParts * numK;
#pragma unroll 1
    for (int i = threadIdx.x; i < items * 16; i += 512)
      *(float4*)shPart[i >> 4][i & 15] = *(const float4*)(hidden + ((size_t)blockIdx.y * items * 16 + i) * 4);
    __syncthreads();
    // Reduce, add bias, activate and store in B-fragment order (word (pos * 4 + (k % 8) / 2) * 2 + k / 8, half k % 2).
    if (warp < numK)
    {
      __half* h = (__half*)shK[warp];
      int e = (r >> 1) * 4 + (r & 1);
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      if (q < 2)
      {
        for (int p = 0; p < numParts; p++)
        {
          float4 v = *(float4*)shPart[p * numK + warp][r * 2 + q];
          acc[0] += v.x; acc[1] += v.y; acc[2] += v.z; acc[3] += v.w;
        }
        float ba = b1[warp * 16 + r], bb = b1[warp * 16 + r + 8];
        acc[0] = ActivateDyn(acc[0] + ba, act); acc[1] = ActivateDyn(acc[1] + ba, act);
        acc[2] = ActivateDyn(acc[2] + bb, act); acc[3] = ActivateDyn(acc[3] + bb, act);
      }
      h[q * 2 * 16 + e] = __float2half(acc[0]); h[(q * 2 + 1) * 16 + e] = __float2half(acc[1]);
      h[q * 2 * 16 + e + 2] = __float2half(acc[2]); h[(q * 2 + 1) * 16 + e + 2] = __float2half(acc[3]);
    }
    __syncthreads();
    // Second layer: part 0 computes the scales and part 1 the offsets of the 16 channels.
    if (part < 2 && used)
    {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
      for (int kg = 0; kg < numK; kg++)
      {
        uint2 x = *(uint2*)(shK[kg] + lane * 2);
        uint4 w = *(const uint4*)(w2 + (((size_t)(group * 2 + part) * numK + kg) * 32 + lane) * 4);
        MMA(acc, w.x, w.y, w.z, w.w, x.x, x.y);
      }
      if (q < 2)
      {
        float2 bb = *(const float2*)(b2 + (group * 8 + r) * 4 + part * 2);
#pragma unroll
        for (int i = 0; i < 2; i++)
        {
          float v0 = acc[i] + bb.x, v1 = acc[2 + i] + bb.y;
          if (part == 0) { v0 = Rcp(1.f + Ex2(v0 * -1.4426950408889634f)); v1 = Rcp(1.f + Ex2(v1 * -1.4426950408889634f)); }
          *(float2*)(shSB[local][(q * 2 + i) * 8 + r] + part * 2) = make_float2(v0, v1);
        }
      }
    }
    __syncthreads();
    sb = *(float4*)shSB[local][lane];
  }
  if (!used) return;

  float v[8][4];
#pragma unroll
  for (int i = 0; i < 8; i++)
  {
    v[i][0] = __fmaf_rn(Lo(vz[i].x), sb.x, sb.z) + Lo(vs[i].x); v[i][1] = __fmaf_rn(Hi(vz[i].x), sb.y, sb.w) + Hi(vs[i].x);
    v[i][2] = __fmaf_rn(Lo(vz[i].y), sb.x, sb.z) + Lo(vs[i].y); v[i][3] = __fmaf_rn(Hi(vz[i].y), sb.y, sb.w) + Hi(vs[i].y);
  }
  if (act == ACT_RELU)
  {
#pragma unroll
    for (int i = 0; i < 32; i++) (&v[0][0])[i] = fmaxf((&v[0][0])[i], 0.f);
  }
  else if (act == ACT_MISH)
  {
#pragma unroll
    for (int i = 0; i < 32; i++) (&v[0][0])[i] = Mish((&v[0][0])[i]);
  }
#pragma unroll
  for (int i = 0; i < 8; i++) *(uint2*)(output + ofs + i * 64) = make_uint2(Pack(v[i][0], v[i][1]), Pack(v[i][2], v[i][3]));
}

// ------------------------------------------------------------------------------------------------------------------
// Heads
// ------------------------------------------------------------------------------------------------------------------

// 1x1 convolution (or equivalently a fully connected layer applied to every square), grouped layout to grouped layout.
// Grid: x = output channel groups / 8 (rounded up), y = positions / 4. Block: 8 warps, each for 4 square pairs.
// weights: [output group][input group][32 lanes][4 words] in mma A-fragment order.
extern "C" __global__ __launch_bounds__(256, 1)
void Conv1x1(int Cin, int Cout, const uint32_t* input, const uint32_t* weights, const float* bias, uint32_t* output, int act)
{
  constexpr int MAX_GROUPS = 8;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int r = lane >> 2, q = lane & 3;
  int steps = Cin >> 4, outGroups = Cout >> 4, first = blockIdx.x * MAX_GROUPS;
  int groups = outGroups - first < MAX_GROUPS ? outGroups - first : MAX_GROUPS;

  // B-fragment columns are (position, one of two square pairs), the two squares of a pair belong to different fragments.
  const uint32_t* in = input + (size_t)blockIdx.y * steps * GROUP_WORDS + (warp * 4 + (r >> 2)) * 64 + ((r & 3) * 8 + q) * 2;
  const uint32_t* w = weights + (size_t)first * steps * 128 + lane * 4;

  float acc[MAX_GROUPS][2][2][4];  // [output group][unit of two square pairs][square of pair][element]
#pragma unroll
  for (int i = 0; i < MAX_GROUPS * 16; i++) (&acc[0][0][0][0])[i] = 0.f;

  uint4 a[MAX_GROUPS];
  uint2 b[2][2];
  auto load = [&](int k)
  {
#pragma unroll
    for (int u = 0; u < 2; u++)
#pragma unroll
      for (int h = 0; h < 2; h++) b[u][h] = *(const uint2*)(in + k * GROUP_WORDS + u * 128 + h * 8);
#pragma unroll
    for (int g = 0; g < MAX_GROUPS; g++) if (g < groups) a[g] = *(const uint4*)(w + ((size_t)g * steps + k) * 128);
  };
  load(0);
  for (int k = 0; k < steps; k++)
  {
    uint4 ca[MAX_GROUPS];
    uint2 cb[2][2];
#pragma unroll
    for (int g = 0; g < MAX_GROUPS; g++) ca[g] = a[g];
#pragma unroll
    for (int i = 0; i < 4; i++) (&cb[0][0])[i] = (&b[0][0])[i];
    if (k + 1 < steps) load(k + 1);
#pragma unroll
    for (int g = 0; g < MAX_GROUPS; g++)
      if (g < groups)
      {
#pragma unroll
        for (int u = 0; u < 2; u++)
        {
          MMA(acc[g][u][0], ca[g].x, ca[g].y, ca[g].z, ca[g].w, cb[u][0].x, cb[u][1].x);
          MMA(acc[g][u][1], ca[g].x, ca[g].y, ca[g].z, ca[g].w, cb[u][0].y, cb[u][1].y);
        }
      }
  }

  uint32_t* out = output + (size_t)(blockIdx.y * outGroups + first) * GROUP_WORDS + (warp * 4 + (q >> 1)) * 64 + ((q & 1) * 16 + r) * 2;
#pragma unroll
  for (int g = 0; g < MAX_GROUPS; g++)
    if (g < groups)
    {
      float b0 = bias[(first + g) * 16 + r], b1 = bias[(first + g) * 16 + r + 8];
#pragma unroll
      for (int u = 0; u < 2; u++)
#pragma unroll
        for (int pp = 0; pp < 2; pp++)
          *(uint2*)(out + g * GROUP_WORDS + u * 128 + pp * 16) = make_uint2(
            Pack(ActivateDyn(acc[g][u][0][pp] + b0, act), ActivateDyn(acc[g][u][0][2 + pp] + b1, act)),
            Pack(ActivateDyn(acc[g][u][1][pp] + b0, act), ActivateDyn(acc[g][u][1][2 + pp] + b1, act)));
    }
}

// First fully connected layers of the value head (inputs: 32 channels x 64 squares) and the moves left head (8 x 64), both with 128 outputs.
// input: grouped layout with 3 groups: 0 and 1 = value channels, 2 = moves left channels (pairs 0..3).
// weights: [output group][160 K-steps][32 lanes][4 words]; K-steps 0..127 = value (group, square pair, half of pairs), 128..159 = moves left (square pair).
// hidden: [pos][256] FP32, first half for value and second half for moves left.
// Grid: x = 8 (groups of 16 outputs), y = positions / 16 (rounded up). Block: 8 warps, dividing the K-steps.
extern "C" __global__ __launch_bounds__(256, 2)
void HeadDense(const uint32_t* input, const uint32_t* weights, const float* bias, float* hidden, int act)
{
  constexpr int STEPS_VALUE = 128, STEPS = 160, WARPS = 8, UN = 4;
  __shared__ __align__(16) float shPart[WARPS][4][32][4];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int r = lane >> 2, q = lane & 3;
  const uint32_t* w = weights + (size_t)blockIdx.x * STEPS * 128 + lane * 4;
  float acc[2][2][4];  // [value / moves left][group of 8 positions][element]
#pragma unroll
  for (int i = 0; i < 16; i++) (&acc[0][0][0])[i] = 0.f;

  for (int i = 0; i < STEPS / WARPS; i += UN)
  {
    uint4 a[UN]; uint2 b[UN][2];
#pragma unroll
    for (int j = 0; j < UN; j++)
    {
      int k = (i + j) * WARPS + warp;
      int group = k < STEPS_VALUE ? k >> 6 : 2, sqPair = k < STEPS_VALUE ? (k >> 1) & 31 : k - STEPS_VALUE, half = k < STEPS_VALUE ? k & 1 : 0;
      a[j] = *(const uint4*)(w + k * 128);
#pragma unroll
      for (int t = 0; t < 2; t++)
        b[j][t] = *(const uint2*)(input + (size_t)((blockIdx.y * 4 + t * 2 + (r >> 2)) * 3 + group) * GROUP_WORDS + sqPair * 64 + ((r & 3) * 8 + half * 4 + q) * 2);
    }
#pragma unroll
    for (int j = 0; j < UN; j++)
#pragma unroll
      for (int t = 0; t < 2; t++)
      {
        if ((i + j) * WARPS < STEPS_VALUE) MMA(acc[0][t], a[j].x, a[j].y, a[j].z, a[j].w, b[j][t].x, b[j][t].y);
        else MMA(acc[1][t], a[j].x, a[j].y, a[j].z, a[j].w, b[j][t].x, b[j][t].y);
      }
  }

#pragma unroll
  for (int i = 0; i < 4; i++) *(float4*)shPart[warp][i][lane] = make_float4(acc[i >> 1][i & 1][0], acc[i >> 1][i & 1][1], acc[i >> 1][i & 1][2], acc[i >> 1][i & 1][3]);
  __syncthreads();
  if (warp < 4)
  {
    float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < WARPS; i++)
    {
      float4 x = *(float4*)shPart[i][warp][lane];
      v[0] += x.x; v[1] += x.y; v[2] += x.z; v[3] += x.w;
    }
    int o = (warp >> 1) * 128 + blockIdx.x * 16 + r;
    float* h = hidden + (size_t)(blockIdx.y * 16 + (warp & 1) * 8 + q * 2) * 256 + o;
    float b0 = bias[o], b1 = bias[o + 8];
    h[0] = ActivateDyn(v[0] + b0, act); h[256] = ActivateDyn(v[1] + b0, act);
    h[8] = ActivateDyn(v[2] + b1, act); h[256 + 8] = ActivateDyn(v[3] + b1, act);
  }
}

// Attention policy: logits[from][to] = scale * dot(Q[from], K[to]), followed by the 8 x 24 promotion logits.
// qk: grouped layout, first D channels = Q, next D channels = K. ppo: [D / 16][32 lanes][4 words], promotion weights (rows 0..3).
// Grid: x = positions. Block: 4 warps, each for 16 "from" squares (row i = square 2 * i, row i + 8 = square 2 * i + 1).
extern "C" __global__ __launch_bounds__(128, 4)
void AttentionLogits(int D, const uint32_t* qk, const uint32_t* ppo, float scale, __half* logits)
{
  constexpr int STRIDE = 64 * 64 + 8 * 24;
  __shared__ float shLogits[8][8];   // [from square - 48][to square - 56]
  __shared__ float shOffset[4][8];   // [promotion type][to square - 56]
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int r = lane >> 2, q = lane & 3;
  int steps = D >> 4;
  const uint32_t* base = qk + (size_t)(blockIdx.x >> 2) * 2 * steps * GROUP_WORDS + ((blockIdx.x & 3) * 8 + q) * 2 + r * 64;
  float acc[4][2][4], off[2][4];
#pragma unroll
  for (int i = 0; i < 32; i++) (&acc[0][0][0])[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) (&off[0][0])[i] = 0.f;

  for (int k = 0; k < steps; k++)
  {
    const uint32_t* pq = base + k * GROUP_WORDS + warp * 8 * 64;
    const uint32_t* pk = base + (steps + k) * GROUP_WORDS;
    uint2 a0 = *(const uint2*)pq, a1 = *(const uint2*)(pq + 8), b[4][2];
#pragma unroll
    for (int t = 0; t < 4; t++) { b[t][0] = *(const uint2*)(pk + t * 8 * 64); b[t][1] = *(const uint2*)(pk + t * 8 * 64 + 8); }
#pragma unroll
    for (int t = 0; t < 4; t++)
    {
      MMA(acc[t][0], a0.x, a0.y, a1.x, a1.y, b[t][0].x, b[t][1].x);
      MMA(acc[t][1], a0.x, a0.y, a1.x, a1.y, b[t][0].y, b[t][1].y);
    }
    if (warp == 0)
    {
      uint4 p = *(const uint4*)(ppo + (k * 32 + lane) * 4);
      MMA(off[0], p.x, p.y, p.z, p.w, b[3][0].x, b[3][1].x);
      MMA(off[1], p.x, p.y, p.z, p.w, b[3][0].y, b[3][1].y);
    }
  }

  __half* out = logits + (size_t)blockIdx.x * STRIDE;
#pragma unroll
  for (int t = 0; t < 4; t++)
#pragma unroll
    for (int row = 0; row < 2; row++)
    {
      int from = warp * 16 + r * 2 + row, to = t * 16 + q * 4;
      float v0 = acc[t][0][row * 2] * scale, v1 = acc[t][1][row * 2] * scale, v2 = acc[t][0][row * 2 + 1] * scale, v3 = acc[t][1][row * 2 + 1] * scale;
      *(uint2*)(out + from * 64 + to) = make_uint2(Pack(v0, v1), Pack(v2, v3));
      if (t == 3 && warp == 3 && r < 4 && q >= 2) *(float4*)&shLogits[r * 2 + row][(q - 2) * 4] = make_float4(v0, v1, v2, v3);
    }
  if (warp == 0 && r < 4 && q >= 2) *(float4*)&shOffset[r][(q - 2) * 4] = make_float4(off[0][0], off[1][0], off[0][1], off[1][1]);
  __syncthreads();
  for (int i = threadIdx.x; i < 8 * 24; i += 128)
  {
    int y = i / 24, x = i % 24, file = x / 3, type = x % 3;
    out[64 * 64 + i] = __float2half(shLogits[y][file] + shOffset[type][file] + shOffset[3][file]);
  }
}

// ------------------------------------------------------------------------------------------------------------------
// Input and output conversions
// ------------------------------------------------------------------------------------------------------------------

// Batches are evaluated in chunks (which fit the L2 cache) by launching the same captured graph repeatedly.
// The progress is kept in device memory: header[0] = first position of the chunk to expand,
// header[1] = first position of the chunk to output, header[2] = total number of positions.

// Expands packed input planes ([pos][plane] bit masks and values) to the grouped layout. Positions past the end get empty planes.
// Grid: x = positions / 4 (rounded up). Block: one warp per group of 16 planes.
extern "C" __global__ __launch_bounds__(224)
void ExpandPlanesGrouped(const uint64_t* masks, const float* values, uint32_t* output, int* header)
{
  constexpr int PLANES = 112;
  int start = header[0], numPos = header[2];
  if (blockIdx.x == 0 && threadIdx.x == 0) header[1] = start;
  int g = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int pos = start + blockIdx.x * 4 + (lane >> 3), p = g * 16 + (lane & 7);
  uint64_t m0 = 0, m1 = 0; float v0 = 0, v1 = 0;
  if (pos < numPos)
  {
    m0 = masks[pos * PLANES + p]; m1 = masks[pos * PLANES + p + 8];
    v0 = values[pos * PLANES + p]; v1 = values[pos * PLANES + p + 8];
  }
  uint32_t a = Pack(v0, 0.f) & 0xffff, b = Pack(0.f, v1) & 0xffff0000;
  uint32_t* out = output + (size_t)(blockIdx.x * (PLANES / 16) + g) * GROUP_WORDS + lane * 2;
#pragma unroll 4
  for (int i = 0; i < 32; i++)
  {
    uint32_t x = ((m0 >> (2 * i)) & 1 ? a : 0) | ((m1 >> (2 * i)) & 1 ? b : 0);
    uint32_t y = ((m0 >> (2 * i + 1)) & 1 ? a : 0) | ((m1 >> (2 * i + 1)) & 1 ? b : 0);
    *(uint2*)(out + i * 64) = make_uint2(x, y);
  }
}

// Extracts the policy logits of the legal moves (of [pos][96] move indices) and evaluates the last layer of value and moves left heads.
// The logit of move index m of position n of the chunk is logits[(n / 4) * groupStride + (n % 4) * posStride + map[m]].
// hidden: output of HeadDense. final: [128 hidden units][3 value outputs, 1 moves left output] followed by the 4 biases.
// Grid: x = positions of the chunk. Block: 128 threads (one per hidden unit).
extern "C" __global__ __launch_bounds__(128)
void GatherOutputs(const __half* logits, int groupStride, int posStride, const int* map, const int16_t* moves,
                   const float* hidden, const float4* final, int valueWidth, int actMLH, int* header, float* outPolicy, __half* outValue, __half* outMLH)
{
  constexpr int MAX_MOVES = 96;
  __shared__ float4 shSum[4];
  int start = header[1], numPos = header[2];
  int n = blockIdx.x, i = threadIdx.x;
  if (n == 0 && i == 0) header[0] = start + gridDim.x;
  int pos = start + n;
  if (pos >= numPos) return;

  float v = hidden[n * 256 + i], m = hidden[n * 256 + 128 + i];
  float4 f = final[i], bias = final[128];
  float sum[4] = {v * f.x, v * f.y, v * f.z, m * f.w};
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sum[j] += __shfl_xor_sync(0xffffffff, sum[j], mask);

  if (i < MAX_MOVES) outPolicy[pos * MAX_MOVES + i] = __half2float(logits[(size_t)(n >> 2) * groupStride + (n & 3) * posStride + map[moves[pos * MAX_MOVES + i]]]);

  if ((i & 31) == 0) shSum[i >> 5] = make_float4(sum[0], sum[1], sum[2], sum[3]);
  __syncthreads();
  if (i < valueWidth)
  {
    float x = ((float*)&bias)[i];
#pragma unroll
    for (int w = 0; w < 4; w++) x += ((float*)&shSum[w])[i];
    outValue[pos * valueWidth + i] = __float2half(valueWidth == 1 ? tanhf(x) : x);
  }
  if (i == 3 && outMLH) outMLH[pos] = __float2half(ActivateDyn(bias.w + shSum[0].w + shSum[1].w + shSum[2].w + shSum[3].w, actMLH));
}

// Converts from the grouped layout to [pos][C][64 squares] FP16. Grid: x = C / 16, y = positions / 4. Block: 32 threads.
extern "C" __global__ __launch_bounds__(32)
void GroupedToNCHW(int C, const uint32_t* input, uint16_t* output)
{
  int lane = threadIdx.x, pos = blockIdx.y * 4 + (lane >> 3), c = blockIdx.x * 16 + (lane & 7);
  const uint32_t* in = input + (size_t)(blockIdx.y * (C / 16) + blockIdx.x) * GROUP_WORDS + lane * 2;
  uint16_t* out = output + ((size_t)pos * C + c) * 64;
#pragma unroll 1
  for (int i = 0; i < 16; i++)
  {
    uint2 a = *(const uint2*)(in + 2 * i * 64), b = *(const uint2*)(in + (2 * i + 1) * 64);
    *(uint2*)(out + i * 4) = make_uint2((a.x & 0xffff) | (a.y << 16), (b.x & 0xffff) | (b.y << 16));
    *(uint2*)(out + 8 * 64 + i * 4) = make_uint2((a.x >> 16) | (a.y & 0xffff0000), (b.x >> 16) | (b.y & 0xffff0000));
  }
}
