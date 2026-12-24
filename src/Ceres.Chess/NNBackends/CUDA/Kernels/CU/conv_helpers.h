/*
  This file is part of the Ceres project at https://github.com/dje-dev/ceres.
  Copyright (C) 2020- by David Elliott and the Ceres Authors.

  Ceres is free software under the terms of the GNU General Public License v3.0.
  You should have received a copy of the GNU General Public License
  along with Ceres. If not, see <http://www.gnu.org/licenses/>.
*/

// Definitions used by several files: data layout of activations, tensor core instruction, activation functions, and 1D transforms for Winograd convolutions.

#pragma once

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
