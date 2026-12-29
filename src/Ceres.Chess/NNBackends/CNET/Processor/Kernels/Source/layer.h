// A layer of the net, the same for all processors: what it consists of is in arm.h and x64.h. Names as in BRIEF.md: A makes q, k, v together, B each of them, D follows the attention, E and F are the feed-forward block
#pragma once
#ifdef COUNT      // only for the program that chooses the windows (net.c): how often each code occurs in each input of each product
typedef struct { const float *product; int K; uint32_t (*seen)[256]; } Counted; static Counted counted[1024]; static int products;
#define REGISTER(P, inputs) counted[products++] = (Counted){(P).scale, inputs, calloc(inputs, sizeof(uint32_t[256]))};
#ifdef __ARM_NEON
#define CODE(x, r, k, K) x[(r & ~1) * K + (k & ~7) * 2 + (r & 1) * 8 + (k & 7)]
#else
#define CODE(x, r, k, K) (x[r * K + k] - OFFSET)
#endif
static void count(const code *x, int r0, int r1, int K, const Product *P) { int i = 0; while (counted[i].product != P->scale) i++; for (int r = r0; r < r1; r++) for (int k = 0; k < K; k++) counted[i].seen[k][CODE(x, r, k, K) + 128]++; }
#define product(...) COUNT_AND_PRODUCT(__VA_ARGS__)      // (in two steps, because PART stands for two arguments)
#define COUNT_AND_PRODUCT(x, r0, r1, K, N, from, to, P, ...) (count(x, r0, r1, K, P), (product)(x, r0, r1, K, N, from, to, P, __VA_ARGS__))
static void write_windows(const char *file) {      // the window with the most codes; of several equally good ones the middle one
  FILE *f = fopen(file, "wb"); double all = 0, in = 0; for (int i = 0; i < products; i++) for (int k = 0; k < counted[i].K; k++) { const uint32_t *n = counted[i].seen[k]; uint32_t t = 0, best = 0; int first = 0, last = 0; for (int c = 0; c < 256; c++) all += n[c]; for (int c = 0; c < 128; c++) t += n[c];
      for (int low = 0; ; low++) { if (low == 0 || t > best) { best = t; first = last = low; } else if (t == best && last == low - 1) last = low; if (low == 128) break; t += n[low + 128] - n[low]; } in += best; fputc((first + last) / 2 - 128, f); }
  fclose(f); printf("%.2f%% of the codes are outside their windows\n", 100 * (1 - in / all)); }
#else
#define REGISTER(P, inputs)
#endif
enum { STEPS = 13 }; static const char *const NAMES[STEPS] = {"norm, codes A", "numbers of each square", "A: q, k, v together", "norms, Mish, codes B", "B: q, k and v", "Smolgen, small layers", "scores beside q k", "attention, codes D", "D", "norm, codes E", "E, Mish, codes F", "F", "waiting for the others"};
typedef struct { uint8_t from, to, between, first; } Pair; enum { PAIR_COUNT = 518 };
typedef struct { const real *gx, *g1, *gD; float eps1, eps2, epsS, skipD, skipF; Quant qA, qB[3], qS, qD, qE, qF; Product A, B[3], S, D, E, F; const small *Wo; const float *bo, *b1, *gS1, *b2, *gS2; const uint16_t *w1, *w2; const pair *table; const Pair *pairs; } Layer;
// The intermediate results of a position; [64] rows each. x: state with its norm; z: q, k, v together; y: after the attention; u: numbers of each square, `open` made from them (one for each head and square); some: Smolgen's first small layer for two squares each; c, cf, ce: codes (c[3]: after the attention, because other threads may still read c[0] to c[2] then)
typedef struct { real *state, *x, *z, *y; pair *q, *k, *v; float *u, *some, *open, *score; code *c[4], *cf, *ce; } Work;
// ---- Smolgen: 16 numbers of each square -> 64 numbers -> 64 for each head; together with one number per head and square they are the input of the last product. The first small layer is summed up for two squares at a time (`some`), so that the threads can share it
static void prepare(const Size *z, const Layer *l, Work *t, int r0, int r1) {
  const int H = z->H, Q = z->square, M = z->M; static const float zero[LAT]; for (int r = r0; r < r1; r += 2) { float n[2 * Q], o[MOST_HEADS]; for (int i = 0; i < 2; i++) { const float *u = t->u + (r + i) * M; memcpy(n + i * Q, u, Q * sizeof(float)); memcpy(o, u + Q, H * sizeof(float)); MAP(o, H, v_softplus(x)) for (int h = 0; h < H; h++) t->open[h * S + r + i] = o[h]; }
    dense(n, 2 * Q, LAT, l->w1 + r * Q * LAT, zero, t->some + r / 2 * LAT); } }
static void latent(const Size *z, const Layer *l, const Work *t, code *cs) {
  const int H = z->H; float one[LAT], two[H * LAT]; memcpy(one, l->b1, sizeof one); for (int i = 0; i < S / 2; i++) for (int k = 0; k < LAT; k += V) v_store(one + k, v_add(v_load(one + k), v_load(t->some + i * LAT + k)));
  MAP(one, LAT, v_swish(x)) norm(one, LAT, l->gS1, l->epsS); dense(one, LAT, H * LAT, l->w2, l->b2, two); MAP(two, H * LAT, v_swish(x)) norm(two, H * LAT, l->gS2, l->epsS);
  real v[H * KS] __attribute__((aligned(64))); for (int h = 0; h < H; h++) { to_real(two + h * LAT, LAT, v + h * KS); to_real(t->open + h * S, S, v + h * KS + LAT); } codes_of(v, H, KS, &l->qS, cs); }

// ---- Opacity: every head has a number for each square, and the score of a pair of squares falls by 4 x the sum of those strictly between them (on a rank, file or diagonal): 518 pairs, each follows the one a step shorter
static void find_pairs(Pair *pairs) { int n = 0; const int dr[4] = {0, 1, 1, 1}, df[4] = {1, 0, 1, -1}; for (int i = 0; i < S; i++) for (int d = 0; d < 4; d++) for (int k = 2; k < 8; k++) { int r = i / 8 + k * dr[d], f = i % 8 + k * df[d]; if (r > 7 || f > 7 || f < 0) break; pairs[n].from = i; pairs[n].to = r * 8 + f; pairs[n].between = (r - dr[d]) * 8 + f - df[d]; pairs[n++].first = k == 2; } }
static void opacity(const Size *z, const float *u, float *open, int r0, int r1) { for (int r = r0; r < r1; r++) { float o[MOST_HEADS]; memcpy(o, u + r * z->M, z->H * sizeof(float)); MAP(o, z->H, v_softplus(x)) for (int h = 0; h < z->H; h++) open[h * S + r] = -4 * o[h]; } }
static void between(const Pair *pairs, const float *open, float *score, int r0, int r1) { float s = 0; for (int k = 0; k < PAIR_COUNT; k++) { int i = pairs[k].from, j = pairs[k].to; s = open[pairs[k].between] + (pairs[k].first ? 0 : s); if (i >= r0 && i < r1) score[i * S + j] += s; if (j >= r0 && j < r1) score[j * S + i] += s; } }

static void layer(const Size *z, const Layer *l, Work *t, const Share *m, double *time) {
  const int W = z->W, H = z->H, F = z->F, smolgen = z->square > 0, r0 = m->r0, r1 = m->r1, R0 = m->R0, R1 = m->R1; double t0 = time ? seconds() : 0, t1;
  #define STEP(i) if (time) { t1 = seconds(); time[i] += t1 - t0; t0 = t1; }
  #define MEET(b) if (m->threads > 1) { meet(m->b); STEP(12) }
  norm_codes(W, t->state, W, l->gx, l->eps2, t->x, 0, &l->qA, t->c[0], r0, r1); STEP(0) rows_product(t->x, r0, r1, W, z->M, l->Wo, l->bo, t->u); if (smolgen) prepare(z, l, t, r0, r1); else opacity(z, t->u, t->open, r0, r1); STEP(1) MEET(all)
  product(t->c[0], R0, R1, W, 3 * W, PART(3 * W), &l->A, STORE, t->z, 0, 0, 0, 0, 0); STEP(2) MEET(group)
  for (int i = 0; i < 3; i++) norm_codes(W, t->z + i * W, 3 * W, l->g1 + i * W, l->eps1, 0, 1, &l->qB[i], t->c[i], r0, r1); STEP(3) MEET(group)
  product(t->c[0], R0, R1, W, W, PART(W), &l->B[0], PAIRS, 0, 0, 0, 0, 0, t->q); product(t->c[1], R0, R1, W, W, PART(W), &l->B[1], PAIRS, 0, 0, 0, 0, 0, t->k); product(t->c[2], R0, R1, W, W, PART(W), &l->B[2], TURNED, 0, 0, 0, 0, 0, t->v); STEP(4)
  const int h0 = part(W, m->column, m->columns) / D, h1 = part(W, m->column + 1, m->columns) / D;      // heads of this thread; it has made their q itself
  if (smolgen) { code cs[H * KS] __attribute__((aligned(64))); latent(z, l, t, cs); STEP(5) product(cs, 0, H, KS, S * S, r0 * S, r1 * S, &l->S, SINGLE, 0, 0, 0, 0, 0, t->score); }
  else for (int h = h0; h < h1; h++) { relative(W, t->q, l->table, t->score + h * S * S, h, R0, R1); between(l->pairs, t->open + h * S, t->score + h * S * S, R0, R1); }
  STEP(6) if (smolgen || m->threads > m->columns) MEET(all)      // (without Smolgen a thread has made q, k, v and the scores of its heads itself, if there is only one group)
  for (int h = h0; h < h1; h++) attention(t->q, t->k, t->v, t->score + h * S * S, &l->qD, t->c[3], W, h, R0, R1); STEP(7) MEET(group)
  product(t->c[3], R0, R1, W, W, PART(W), &l->D, ADD, t->y, 0, 0, t->x, l->skipD, 0); STEP(8) MEET(group)
  norm_codes(W, t->y, W, l->gD, l->eps2, t->y, 0, &l->qE, t->c[0], r0, r1); STEP(9) MEET(group)
  product(t->c[0], R0, R1, W, F, PART(F), &l->E, CODES, 0, &l->qF, t->cf, 0, 0, 0); STEP(10) MEET(group)
  product(t->cf, R0, R1, F, W, PART(W), &l->F, ADD, t->state, 0, 0, t->y, l->skipF, 0); STEP(11) MEET(group) }
