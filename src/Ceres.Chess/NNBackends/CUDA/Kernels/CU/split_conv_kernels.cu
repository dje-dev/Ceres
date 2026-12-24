/*
  This file is part of the Ceres project at https://github.com/dje-dev/ceres.
  Copyright (C) 2020- by David Elliott and the Ceres Authors.

  Ceres is free software under the terms of the GNU General Public License v3.0.
  You should have received a copy of the GNU General Public License
  along with Ceres. If not, see <http://www.gnu.org/licenses/>.
*/

// Conversions between separate matrix multiplications (by cuBLAS), which are an alternative to the fused convolutions in fused_conv_kernels.cu.
//
// On devices with very high throughput of the tensor cores (which only cuBLAS can fully use) and a large and fast L2 cache it is better to keep the
// Winograd domain in memory. Each multiplication is followed by one of the following kernels, which converts its results to inputs for the next one.
//
// WINOGRAD LAYOUT, FP16: [positions][4 tiles][36 frequencies = row * 6 + column][512, of which C are used], frequencies in the order 0, +P, -P, +Q, -Q, infinity.
//   Thus the matrices of the 36 multiplications are interleaved. This is slightly faster than consecutive matrices, and makes the distances between the values of a tile constant.
//   The channels of each group of 16 are in the order 0, 8, 1, 9, .. 7, 15. Thus a 32 bit word contains the same pair of channels
//   as in the grouped layout, all calculations are done for both channels together, and a warp accesses full cache lines.

#include "conv_helpers.h"

// Distances in bytes between consecutive frequencies and between tiles. These are constant (sufficient for the maximum of 512 channels), therefore all addresses
// are immediate offsets relative to the first element.
constexpr int WINO_FREQ_BYTES = 1024, WINO_TILE_BYTES = 36 * WINO_FREQ_BYTES;

template <int F> FI uint32_t WinoLoad(uint64_t tile)
{ uint32_t v; asm volatile("ld.global.b32 %0, [%1+%2];" : "=r"(v) : "l"(tile), "n"(F * WINO_FREQ_BYTES)); return v; }
template <int F> FI void WinoStore(uint64_t tile, h2 v)
{ asm volatile("st.global.b32 [%0+%1], %2;" :: "l"(tile), "n"(F * WINO_FREQ_BYTES), "r"(AsU(v)) : "memory"); }

template <int F> struct WinoLoadAll { static FI void Do(h2 m[6][6], uint64_t tile) { m[F / 6][F % 6] = AsH2(WinoLoad<F>(tile)); WinoLoadAll<F + 1>::Do(m, tile); } };
template <> struct WinoLoadAll<36> { static FI void Do(h2 m[6][6], uint64_t tile) { } };
template <int F> struct WinoStoreAll { static FI void Do(uint64_t tile, const h2 v[6]) { WinoStore<F>(tile, v[F % 6]); if constexpr (F % 6 < 5) WinoStoreAll<F + 1>::Do(tile, v); } };

// In all of the following kernels each thread is responsible for one tile (upper / lower ty, left / right tx) and one pair of channels.
FI uint64_t TileAt(const uint32_t* p, int pos, int tile, int pair) { return (uint64_t)(p + pair) + ((uint64_t)pos * 4 + tile) * WINO_TILE_BYTES; }

// Output transform of a tile, sink(row, column, value of first channel, value of second channel) receives the results.
template <typename SINK>
FI void OutputTile(const h2 m[6][6], SINK&& sink)
{
  h2 z[6][4];
#pragma unroll
  for (int i = 0; i < 6; i++) OutT16(z[i], m[i][0], m[i][1], m[i][2], m[i][3], m[i][4], m[i][5]);
#pragma unroll
  for (int c = 0; c < 4; c++)
  {
    float a[4], b[4];
    OutT(a, Lo(AsU(z[0][c])), Lo(AsU(z[1][c])), Lo(AsU(z[2][c])), Lo(AsU(z[3][c])), Lo(AsU(z[4][c])), Lo(AsU(z[5][c])));
    OutT(b, Hi(AsU(z[0][c])), Hi(AsU(z[1][c])), Hi(AsU(z[2][c])), Hi(AsU(z[3][c])), Hi(AsU(z[4][c])), Hi(AsU(z[5][c])));
#pragma unroll
    for (int r = 0; r < 4; r++) sink(r, c, a[r], b[r]);
  }
}

// 1D input transform of the elements 1..4 of a tile. Of the elements 0 and 5 one is outside of the board (zero), the other one is given as nb.
// k0 = A * B if this is element 0 (else 0), k5 = 1 if this is element 5 (else 0).
FI void InTile1D(h2 v[6], h2 x1, h2 x2, h2 x3, h2 x4, h2 nb, h2 k0, h2 k5)
{
  h2 p = __hfma2(K2(-B), x2, x4), q = __hfma2(K2(-B), x1, x3), r = __hfma2(K2(-A), x2, x4), d = __hfma2(K2(-A), x1, x3);
  v[0] = __hfma2(k0, nb, __hfma2(K2(-(A + B)), x2, x4));
  v[1] = __hfma2(K2(P), q, p); v[2] = __hfma2(K2(-P), q, p);
  v[3] = __hfma2(K2(Q), d, r); v[4] = __hfma2(K2(-Q), d, r);
  v[5] = __hfma2(k5, nb, __hfma2(K2(-(A + B)), x3, __hmul2(K2(A * B), x1)));
}

// Input transform and store of a tile. d: the 4 x 4 squares belonging to the tile, nbRow / nbCol: the adjacent row and column of the neighbor tiles, corner: of the diagonal neighbor.
FI void InputTile(const h2 d[4][4], const h2 nbRow[4], const h2 nbCol[4], h2 corner, bool ty, bool tx, uint64_t out)
{
  h2 r0 = ty ? K2(A * B) : K2(0.f), r5 = ty ? K2(0.f) : K2(1.f), c0 = tx ? K2(A * B) : K2(0.f), c5 = tx ? K2(0.f) : K2(1.f), u[5][6], v[6];
#pragma unroll
  for (int c = 0; c < 4; c++) InTile1D(u[c], d[0][c], d[1][c], d[2][c], d[3][c], nbRow[c], r0, r5);
  InTile1D(u[4], nbCol[0], nbCol[1], nbCol[2], nbCol[3], corner, r0, r5);
  InTile1D(v, u[0][0], u[1][0], u[2][0], u[3][0], u[4][0], c0, c5); WinoStoreAll<0>::Do(out, v);
  InTile1D(v, u[0][1], u[1][1], u[2][1], u[3][1], u[4][1], c0, c5); WinoStoreAll<6>::Do(out, v);
  InTile1D(v, u[0][2], u[1][2], u[2][2], u[3][2], u[4][2], c0, c5); WinoStoreAll<12>::Do(out, v);
  InTile1D(v, u[0][3], u[1][3], u[2][3], u[3][3], u[4][3], c0, c5); WinoStoreAll<18>::Do(out, v);
  InTile1D(v, u[0][4], u[1][4], u[2][4], u[3][4], u[4][4], c0, c5); WinoStoreAll<24>::Do(out, v);
  InTile1D(v, u[0][5], u[1][5], u[2][5], u[3][5], u[4][5], c0, c5); WinoStoreAll<30>::Do(out, v);
}

// Exchange of the rows and columns adjacent to other tiles through shared memory (2 x uint4 per thread), followed by the input transform.
// Threads of the same channel pair but the tile to the side / below differ by the number of threads per tile.
FI void ExchangeAndInputTile(const h2 d[4][4], uint4* sh, int tid, int threadsPerTile, bool ty, bool tx, uint64_t out)
{
  int row = ty ? 0 : 1;
  sh[tid * 2] = row ? make_uint4(AsU(d[3][0]), AsU(d[3][1]), AsU(d[3][2]), AsU(d[3][3])) : make_uint4(AsU(d[0][0]), AsU(d[0][1]), AsU(d[0][2]), AsU(d[0][3]));
  sh[tid * 2 + 1] = tx ? make_uint4(AsU(d[0][0]), AsU(d[1][0]), AsU(d[2][0]), AsU(d[3][0])) : make_uint4(AsU(d[0][3]), AsU(d[1][3]), AsU(d[2][3]), AsU(d[3][3]));
  __syncthreads();
  int down = ty ? -2 * threadsPerTile : 2 * threadsPerTile, side = tx ? -threadsPerTile : threadsPerTile;
  uint4 a = sh[(tid + down) * 2], b = sh[(tid + side) * 2 + 1];
  uint32_t corner = ((const uint32_t*)&sh[(tid + down + side) * 2])[tx ? 3 : 0];
  h2 nbRow[4] = {AsH2(a.x), AsH2(a.y), AsH2(a.z), AsH2(a.w)}, nbCol[4] = {AsH2(b.x), AsH2(b.y), AsH2(b.z), AsH2(b.w)};
  InputTile(d, nbRow, nbCol, AsH2(corner), ty, tx, out);
}

template <int ACT> FI float Activate(float x) { return ACT == ACT_RELU ? fmaxf(x, 0.f) : ACT == ACT_MISH ? Mish(x) : x; }

// Address of the first square of a tile in the grouped layout. Other squares (row, column = 0 or 2) of the tile are at + (row * 4 + column / 2) * 64.
FI size_t GroupedTile(int C, int pos, int pair, bool ty, bool tx)
{ return (size_t)((pos >> 2) * (C / 16) + (pair >> 3)) * GROUP_WORDS + (ty * 16 + tx * 2) * 64 + ((pos & 3) * 8 + (pair & 7)) * 2; }

// Input transform of activations in the grouped layout. Grid: x = C / 64 (rounded up), y = positions. Block: 32 channel pairs x 4 tiles.
extern "C" __global__ __launch_bounds__(128, 8)
void SplitInput(int C, const uint32_t* input, uint32_t* output)
{
  int tile = threadIdx.x >> 5, pair = blockIdx.x * 32 + (threadIdx.x & 31), words = C / 2;
  bool ty = tile >> 1, tx = tile & 1;
  if (pair >= words) return;
  const uint32_t* in = input + GroupedTile(C, blockIdx.y, pair, ty, tx);
  int side = tx ? -1 * 64 + 1 : 2 * 64, down = ty ? -4 * 64 : 16 * 64;
  h2 d[5][4], nbCol[5];
#pragma unroll
  for (int r = 0; r < 5; r++)
  {
    const uint32_t* p = in + (r == 4 ? down : r * 4 * 64);
    uint2 a = *(const uint2*)p, b = *(const uint2*)(p + 64);
    d[r][0] = AsH2(a.x); d[r][1] = AsH2(a.y); d[r][2] = AsH2(b.x); d[r][3] = AsH2(b.y); nbCol[r] = AsH2(p[side]);
  }
  InputTile(d, d[4], nbCol, nbCol[4], ty, tx, TileAt(output, blockIdx.y, tile, pair));
}

// Squeeze and excitation needs the mean over the board of each output channel of the second convolution of a block. This is a linear function of NUM_BOARD_SUMS sums of
// the inputs of that convolution, which SplitInner calculates as a by-product:
//   total, first row, last row, first column, last column, corners (first row / first column, first / last, last / first, last / last), each divided by 64.
// Combined with the weights of the first layer of squeeze and excitation this gives the hidden units (SplitSqueeze) already before the convolution,
// with the consequence that SplitOuter can process the channels independently.
constexpr int NUM_BOARD_SUMS = 9;

// Sums over a tile for a pair of channels: all squares, outer row, outer column, corner of the board.
struct TileSums
{
  float all[2] = {0.f, 0.f}, row[2][2] = {{0.f, 0.f}, {0.f, 0.f}}, col[2][2] = {{0.f, 0.f}, {0.f, 0.f}}, corner[2][2][2];  // [first / last][..][channel]
  FI void Add(int r, int c, float a, float b)
  {
    all[0] += a; all[1] += b;
    if (r == 0 || r == 3) { row[r == 3][0] += a; row[r == 3][1] += b; }
    if (c == 0 || c == 3) { col[c == 3][0] += a; col[c == 3][1] += b; }
    if ((r == 0 || r == 3) && (c == 0 || c == 3)) { corner[r == 3][c == 3][0] = a; corner[r == 3][c == 3][1] = b; }
  }
};

// Adds the sums of the four tiles and stores the results for the board: [position][NUM_BOARD_SUMS][C / 2 channel pairs], FP16.
// Consists of two parts, before and after a barrier. sh: 2 x float4 per thread.
FI void ShareTileSums(const TileSums& u, float4* sh, int tid, bool ty, bool tx)
{
  sh[tid * 2] = make_float4(u.all[0], u.all[1], u.row[ty][0], u.row[ty][1]);
  sh[tid * 2 + 1] = make_float4(u.col[tx][0], u.col[tx][1], u.corner[ty][tx][0], u.corner[ty][tx][1]);
}
FI void StoreBoardSums(const float4* sh, int tid, bool ty, bool tx, uint32_t* sums, int words, int pair)
{
  constexpr float SCALE = 1.f / 64;
  int down = tid ^ 64, side = tid ^ 32, tile = ty * 2 + tx;
  float4 a = sh[tid * 2], b = sh[tid * 2 + 1], sa = sh[side * 2], da = sh[down * 2], db = sh[down * 2 + 1];
  uint32_t* out = sums + pair;
  out[(5 + tile) * words] = Pack(b.z * SCALE, b.w * SCALE);
  if (!tx) out[(1 + ty) * words] = Pack((a.z + sa.z) * SCALE, (a.w + sa.w) * SCALE);
  if (!ty) out[(3 + tx) * words] = Pack((b.x + db.x) * SCALE, (b.y + db.y) * SCALE);
  if (tile == 0) { float4 o = sh[(tid ^ 96) * 2]; out[0] = Pack((a.x + sa.x + (da.x + o.x)) * SCALE, (a.y + sa.y + (da.y + o.y)) * SCALE); }
}

// Between the two convolutions of a block: output transform, bias, activation, input transform, and board sums (unless sums is null). Grid and blocks like SplitInput.
template <int ACT>
FI void InnerTile(const h2 m[6][6], float b0, float b1, h2 d[4][4], TileSums* sums)
{ OutputTile(m, [&](int r, int c, float a, float b) { a = Activate<ACT>(a + b0); b = Activate<ACT>(b + b1); if (sums) sums->Add(r, c, a, b); d[r][c] = AsH2(Pack(a, b)); }); }

extern "C" __global__ __launch_bounds__(128, 8)
void SplitInner(int C, const uint32_t* input, const float* bias, uint32_t* output, int act, uint32_t* sums)
{
  __shared__ __align__(16) uint4 sh[2 * 128];
  __shared__ __align__(16) float4 shSums[2 * 128];
  int tid = threadIdx.x, tile = tid >> 5, pair = blockIdx.x * 32 + (tid & 31), words = C / 2, c = (pair >> 3) * 16 + (pair & 7);
  bool ty = tile >> 1, tx = tile & 1;
  if (pair >= words) return;
  h2 m[6][6], d[4][4];
  WinoLoadAll<0>::Do(m, TileAt(input, blockIdx.y, tile, pair));
  float b0 = bias[c], b1 = bias[c + 8];
  TileSums u;
  if (act == ACT_RELU) InnerTile<ACT_RELU>(m, b0, b1, d, &u); else InnerTile<ACT_MISH>(m, b0, b1, d, &u);
  if (sums) ShareTileSums(u, shSums, tid, ty, tx);
  ExchangeAndInputTile(d, sh, tid, 32, ty, tx, TileAt(output, blockIdx.y, tile, pair));  // includes a barrier
  if (sums) StoreBoardSums(shSums, tid, ty, tx, sums + (size_t)blockIdx.y * NUM_BOARD_SUMS * words, words, pair);
}

// Output transform, bias and activation, with output in the grouped layout. Grid and blocks like SplitInput.
extern "C" __global__ __launch_bounds__(128, 8)
void SplitOutput(int C, const uint32_t* input, const float* bias, uint32_t* output, int act)
{
  int tile = threadIdx.x >> 5, pair = blockIdx.x * 32 + (threadIdx.x & 31), words = C / 2, c = (pair >> 3) * 16 + (pair & 7);
  if (pair >= words) return;
  h2 m[6][6], d[4][4];
  WinoLoadAll<0>::Do(m, TileAt(input, blockIdx.y, tile, pair));
  float b0 = bias[c], b1 = bias[c + 8];
  if (act == ACT_RELU) InnerTile<ACT_RELU>(m, b0, b1, d, nullptr); else if (act == ACT_MISH) InnerTile<ACT_MISH>(m, b0, b1, d, nullptr); else InnerTile<ACT_NONE>(m, b0, b1, d, nullptr);
  uint32_t* out = output + GroupedTile(C, blockIdx.y, pair, tile >> 1, tile & 1);
#pragma unroll
  for (int i = 0; i < 8; i++) *(uint2*)(out + (i / 2 * 4 + i % 2) * 64) = make_uint2(AsU(d[i / 2][i % 2 * 2]), AsU(d[i / 2][i % 2 * 2 + 1]));
}

// First layer of squeeze and excitation: partial sums (over 64 channels) of the hidden units, from the board sums of SplitInner. No activation or bias here.
// weights: [C / 16 groups][NUM_BOARD_SUMS][K / 16][32 lanes][4 words] in mma A-fragment order. hidden: [position][C / 64][K].
// Grid: x = C / 64, y = positions / 16 (rounded up). Block: 8 warps = 2 groups of 8 positions x 4 groups of channels.
extern "C" __global__ __launch_bounds__(256, 2)
void SplitSqueeze(int numPos, int C, const uint32_t* sums, const uint32_t* weights, float* hidden, int numK)
{
  constexpr int MAX_K_GROUPS = 8;
  __shared__ __align__(16) float4 shPart[4][2][MAX_K_GROUPS][32];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane >> 2, q = lane & 3, set = warp & 1, local = warp >> 1, group = blockIdx.x * 4 + local, words = C / 2;
  int pos = blockIdx.y * 16 + set * 8 + r;
  const uint32_t* in = sums + ((size_t)(pos < numPos ? pos : numPos - 1) * NUM_BOARD_SUMS * words + group * 8 + q);
  const uint32_t* w = weights + ((size_t)group * NUM_BOARD_SUMS * numK * 32 + lane) * 4;
  uint32_t x[NUM_BOARD_SUMS][2];
#pragma unroll
  for (int i = 0; i < NUM_BOARD_SUMS; i++) { x[i][0] = in[i * words]; x[i][1] = in[i * words + 4]; }
  for (int kg = 0; kg < numK; kg += 2)
  {
    uint4 a[2][NUM_BOARD_SUMS];
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
      for (int i = 0; i < NUM_BOARD_SUMS; i++) if (kg + j < numK) a[j][i] = *(const uint4*)(w + (i * numK + kg + j) * 128);
#pragma unroll
    for (int j = 0; j < 2; j++)
      if (kg + j < numK)
      {
        float h[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < NUM_BOARD_SUMS; i++) MMA(h, a[j][i].x, a[j][i].y, a[j][i].z, a[j][i].w, x[i][0], x[i][1]);
        shPart[local][set][kg + j][lane] = make_float4(h[0], h[1], h[2], h[3]);
      }
  }
  __syncthreads();
  // Each warp adds the results for two positions per lane pair, one warp per set and group of hidden units.
  for (int i = warp; i < 2 * numK; i += 8)
  {
    int s = i & 1, kg = i >> 1;
    float4 v0 = shPart[0][s][kg][lane], v1 = shPart[1][s][kg][lane], v2 = shPart[2][s][kg][lane], v3 = shPart[3][s][kg][lane];
    float* out = hidden + ((size_t)(blockIdx.y * 16 + s * 8 + q * 2) * (C / 64) + blockIdx.x) * numK * 16 + kg * 16 + r;
    int next = C / 64 * numK * 16;
    if (blockIdx.y * 16 + s * 8 + q * 2 < numPos) { out[0] = v0.x + v1.x + (v2.x + v3.x); out[8] = v0.z + v1.z + (v2.z + v3.z); }
    if (blockIdx.y * 16 + s * 8 + q * 2 + 1 < numPos) { out[next] = v0.y + v1.y + (v2.y + v3.y); out[next + 8] = v0.w + v1.w + (v2.w + v3.w); }
  }
}

// Scale and offset, skip connection, activation and store.
template <int ACT>
FI void FinishTile(h2 d[4][4], const uint2 vs[8], uint32_t* sk, const float4& sb)
{
#pragma unroll
  for (int i = 0; i < 8; i++)
  {
    uint32_t s[2] = {vs[i].x, vs[i].y};
#pragma unroll
    for (int j = 0; j < 2; j++)
    {
      h2& e = d[i / 2][i % 2 * 2 + j];
      uint32_t y = AsU(e);
      e = AsH2(Pack(Activate<ACT>(__fmaf_rn(Lo(y), sb.x, sb.z) + Lo(s[j])), Activate<ACT>(__fmaf_rn(Hi(y), sb.y, sb.w) + Hi(s[j]))));
    }
    *(uint2*)(sk + (i / 2 * 4 + i % 2) * 64) = make_uint2(AsU(d[i / 2][i % 2 * 2]), AsU(d[i / 2][i % 2 * 2 + 1]));
  }
}

// Address in shared memory as needed by the following instruction.
FI uint32_t SharedAddress(const void* p) { uint32_t a; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p)); return a; }
// Asynchronous copy of 16 bytes to shared memory, not needing any register.
FI void CopyAsync(uint4* dst, const uint32_t* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(SharedAddress(dst)), "l"(src) : "memory"); }
FI void WaitCopies() { asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;" ::: "memory"); }

// After the second convolution of a block: output transform, bias, squeeze and excitation (unless w2 is null), skip connection, activation,
// store to skip (grouped layout), and input transform for the next block (unless output is null). Grid and blocks like SplitInput, C has to be a multiple of 64.
// hidden: partial sums of the first layer of squeeze and excitation from SplitSqueeze. b1: bias of this layer, including the contribution of the bias of the convolution.
// w2, b2: second layer as for the kernel SqueezeExcite, numK = hidden units / 16. Each warp calculates scales and offsets for a group of 16 channels.
// Everything is requested from the L2 cache at the beginning, such that its latency matters only once.
extern "C" __global__ __launch_bounds__(128, 8)
void SplitOuter(int C, const uint32_t* input, const float* bias, uint32_t* skip, uint32_t* output, int act,
                const float* hidden, const float* b1, const uint32_t* w2, const float* b2, int numK)
{
  constexpr int MAX_K_GROUPS = 8, MAX_PARTS = 8;
  __shared__ __align__(16) uint4 shExchange[2 * 128];
  __shared__ __align__(16) uint4 shWeights[4][4][32];           // [warp][2 groups of hidden units x scale, offset][lane]
  __shared__ __align__(16) uint32_t shHidden[MAX_K_GROUPS * 8]; // hidden layer (FP16)
  __shared__ __align__(16) float4 shSB[32];                     // scales and offsets of the channel pairs
  int tid = threadIdx.x, tile = tid >> 5, lane = tid & 31, pair = blockIdx.x * 32 + lane, group = blockIdx.x * 4 + tile;
  int c = (pair >> 3) * 16 + (pair & 7), r = lane >> 2, q = lane & 3, parts = C / 64;
  bool ty = tile >> 1, tx = tile & 1;
  auto request = [&](int kg)
  {
#pragma unroll
    for (int i = 0; i < 4; i++)
      if (kg + (i >> 1) < numK) CopyAsync(&shWeights[tile][i][lane], w2 + ((size_t)((group * 2 + (i & 1)) * numK + kg + (i >> 1)) * 32 + lane) * 4);
  };

  h2 m[6][6], d[4][4];
  WinoLoadAll<0>::Do(m, TileAt(input, blockIdx.y, tile, pair));
  float bias0 = bias[c], bias1 = bias[c + 8];
  float4 sb = make_float4(1.f, 1.f, 0.f, 0.f), bb;
  if (w2)
  {
    request(0);
    bb = *(const float4*)(b2 + pair * 4);
    if (tid < numK * 16)
    {
      const float* h = hidden + (size_t)blockIdx.y * parts * numK * 16 + tid;
      float v[MAX_PARTS], sum = b1[tid];
#pragma unroll
      for (int i = 0; i < MAX_PARTS; i++) v[i] = i < parts ? h[i * numK * 16] : 0.f;
#pragma unroll
      for (int i = 0; i < MAX_PARTS; i++) sum += v[i];
      ((__half*)shHidden)[tid] = __float2half(ActivateDyn(sum, act));
    }
  }
  OutputTile(m, [&](int row, int col, float a, float b) { d[row][col] = AsH2(Pack(a + bias0, b + bias1)); });
  uint32_t* sk = skip + GroupedTile(C, blockIdx.y, pair, ty, tx);
  uint2 vs[8];
#pragma unroll
  for (int i = 0; i < 8; i++) vs[i] = *(const uint2*)(sk + (i / 2 * 4 + i % 2) * 64);

  if (w2)
  {
    float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int kg = 0; kg < numK; kg += 2)
    {
      if (kg > 0) request(kg);
      WaitCopies();
      if (kg == 0) __syncthreads();
#pragma unroll
      for (int i = 0; i < 4; i++)
        if (kg + (i >> 1) < numK)
        {
          const uint32_t* h = shHidden + (kg + (i >> 1)) * 8 + q;
          uint4 w = shWeights[tile][i][lane];
          MMA(s[i & 1], w.x, w.y, w.z, w.w, r == 0 ? h[0] : 0, r == 0 ? h[4] : 0);
        }
    }
    if (q == 0) shSB[tile * 8 + r] = make_float4(s[0][0], s[0][2], s[1][0], s[1][2]);
    __syncthreads();
    sb = shSB[lane];
    sb = make_float4(Rcp(1.f + Ex2((sb.x + bb.x) * -1.4426950408889634f)), Rcp(1.f + Ex2((sb.y + bb.y) * -1.4426950408889634f)), sb.z + bb.z, sb.w + bb.w);
  }

  if (act == ACT_RELU) FinishTile<ACT_RELU>(d, vs, sk, sb); else FinishTile<ACT_MISH>(d, vs, sk, sb);
  if (output) ExchangeAndInputTile(d, shExchange, tid, 32, ty, tx, TileAt(output, blockIdx.y, tile, pair));
}

extern __shared__ __align__(16) uint4 dynSharedSplit[];

// 1x1 convolution, same as Conv1x1 in fused_conv_kernels.cu (with identical results), but faster on large devices, where the calculations of a step take much
// less time than the latency of the L2 cache: data is copied asynchronously to a ring of buffers in shared memory, several steps in advance.
// Grid: x = output channel groups / 8 (rounded up), y = positions / 4. Block: 8 warps, each for 4 square pairs.
// Shared memory (specified at launch): RING_1X1 * 12288 bytes (FusedConvKernels.SPLIT_CONV1X1_SHARED_BYTES).
constexpr int RING_1X1 = 6;
extern "C" __global__ __launch_bounds__(256, 1)
void SplitConv1x1(int Cin, int Cout, const uint32_t* input, const uint32_t* weights, const float* bias, uint32_t* output, int act)
{
  constexpr int MAX_GROUPS = 8, SLOT = 768;  // slot of the ring: 256 x 16 bytes of weights, 512 x 16 bytes of activations
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, r = lane >> 2, q = lane & 3;
  int steps = Cin >> 4, outGroups = Cout >> 4, first = blockIdx.x * MAX_GROUPS;
  int groups = outGroups - first < MAX_GROUPS ? outGroups - first : MAX_GROUPS;
  const uint32_t* in = input + (size_t)blockIdx.y * steps * GROUP_WORDS + tid * 4;
  const uint32_t* w = weights + (size_t)(first + warp) * steps * 128 + lane * 4;

  auto request = [&](int k)
  {
    if (k < steps)
    {
      uint4* slot = dynSharedSplit + (k % RING_1X1) * SLOT + tid;
      if (warp < groups) CopyAsync(slot, w + k * 128);
      CopyAsync(slot + 256, in + (size_t)k * GROUP_WORDS); CopyAsync(slot + 512, in + (size_t)k * GROUP_WORDS + 1024);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  float acc[MAX_GROUPS][2][2][4];  // [output group][unit of two square pairs][square of pair][element]
#pragma unroll
  for (int i = 0; i < MAX_GROUPS * 16; i++) (&acc[0][0][0][0])[i] = 0.f;

  // The buffer of a step may be overwritten after the next barrier.
#pragma unroll
  for (int k = 0; k < RING_1X1 - 1; k++) request(k);
  for (int k = 0; k < steps; k++)
  {
    asm volatile("cp.async.wait_group %0;" :: "n"(RING_1X1 - 2) : "memory");
    __syncthreads();
    request(k + RING_1X1 - 1);
    // B-fragment columns are (position, one of two square pairs), the two squares of a pair belong to different fragments.
    const uint4* slot = dynSharedSplit + (k % RING_1X1) * SLOT;
    const uint32_t* sb = (const uint32_t*)(slot + 256) + (warp * 4 + (r >> 2)) * 64 + ((r & 3) * 8 + q) * 2;
    uint2 b[2][2];
#pragma unroll
    for (int i = 0; i < 4; i++) b[i >> 1][i & 1] = *(const uint2*)(sb + (i >> 1) * 128 + (i & 1) * 8);
#pragma unroll
    for (int g = 0; g < MAX_GROUPS; g++)
      if (g < groups)
      {
        uint4 a = slot[g * 32 + lane];
#pragma unroll
        for (int u = 0; u < 2; u++)
        {
          MMA(acc[g][u][0], a.x, a.y, a.z, a.w, b[u][0].x, b[u][1].x);
          MMA(acc[g][u][1], a.x, a.y, a.z, a.w, b[u][0].y, b[u][1].y);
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
