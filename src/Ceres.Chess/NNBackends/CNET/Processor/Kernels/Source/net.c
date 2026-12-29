// A whole net on a processor. A position is calculated by one thread (most positions per second) or by several together (shortest time for a few positions). layer.h: the layers; arm.h, x64.h: what they consist of; this file: loading, input block, heads.
//   gcc -O3 -mcpu=native -fno-math-errno -fopenmp -ffp-contract=fast -o net net.c                  Arm
//   gcc -O3 -march=haswell -fno-math-errno -fopenmp -ffp-contract=fast -o net net.c                x64 with AVX2
//   net CONSTANTS POSITIONS MOVES OUT [THREADS]  positions: 64 x 137 bytes each. moves: for each position 256 numbers of 16 bits, how many legal moves and which (0 ... 1857); or -: all moves that begin on a square with a piece of one's own
//                                                (at most a few hundred, and every legal move is among them, so an engine that gets only the bytes can do without a list)
//                                                results of each: policy 1858, value 3, uncertainty 1, second value 3, action 1858 x 3 (FP32); only the numbers of the given moves are calculated
//   net CONSTANTS POSITIONS - windows OUT         compiled with -DCOUNT: counts the codes of the inputs of all products and writes the best window for each input (see avx2.h): the first of 128 codes, in the order in which the products are loaded
//   net CONSTANTS POSITIONS MOVES speed [THREADS ...]              every thread calculates positions of its own
//   net CONSTANTS POSITIONS MOVES latency [POSITIONS THREADS ...]    time for a few positions at once, each of them shared by THREADS threads (1, 2, 4, 8, 16, 32)
// The file with the constants (scripts/cpu_net.py) has them in their natural order: weights [inputs] [outputs]. They are put into the order of the processor when they are loaded
#include "shape.h"
#ifdef __ARM_NEON
#include "arm.h"
#else
#include "x64.h"
#endif
enum { RESULTS = MOVES + 7 + 3 * MOVES, TRUNK = 384, HEAD = 384, POLICY = 768, NUMBERS = 24 };      // NUMBERS: of each square, for the large heads
enum { FIRST = 448, BOTH = 192, ENDS = BOTH / 2 };      // small heads: numbers of each square: 384 for the policy, 8 each for value, second value and uncertainty, 40 zeros; the numbers of the first and last square of a move
typedef struct { const uint16_t *w; const float *b; } Dense; typedef struct { const small *w; const float *b; } Few;      // Few: applied to each square
typedef struct { const float *fa, *fb, *cap, *pa, *pb, *place_bias; const real *gain; const uint16_t *place; Product embed, E, F; Quant qE, qF; float eps, skip; } Input;
typedef struct { const float *gain; float eps, eps0; const small *w; const float *b; Dense trunk, p1, p2, v1, v2, z1, z2, u1, u2; Few first, second; Dense one[3], two[3]; const float *promotion; const int32_t *squares; int action; const float *ua, *ub; Few basis, abp; Dense c, d, v, o; const uint16_t *e; const int32_t *moves; const uint8_t *from; } Heads;
typedef struct { Size size; Input in; Layer *l; Heads h; } Net;

// ---- loading
// arrays that are only read once while loading (RAW), and copies that stay: the caller frees the constants afterwards
#define RAW32(n) (const float *)take(p, 4 * (size_t)(n))
#define F32(n) (const float *)kept(p, 4 * (size_t)(n))
#define F16(n) (const uint16_t *)kept(p, 2 * (size_t)(n))
#define ROOM(bytes) room(&p->memory, bytes)
static const void *kept(Reader *p, size_t bytes) { const void *a = take(p, bytes); void *o = ROOM(bytes); memcpy(o, a, bytes); return o; }
static const real *reals(Reader *p, int n) { real *r = ROOM(n * sizeof(real)); to_real(RAW32(n), n, r); return r; }
static Quant quant(Reader *p, int n) { Quant q; q.a = reals(p, n); q.b = reals(p, n); return q; }
static Dense layer_of(Reader *p, int K, int N) { Dense d; d.w = F16((size_t)K * N); d.b = F32(N); return d; }
// weights of the small products, [K] [N] in single or in half precision -> [K] [N filled up to a multiple of SMALL_STEP], rounded to half precision
static const small *few_from(Reader *p, int K, int N, const float *w, const uint16_t *h) { int M = up(N, SMALL_STEP); small *o = ROOM(sizeof(small) * (size_t)K * M); for (int k = 0; k < K; k++) for (int n = 0; n < M; n++) o[k * M + n] = small_of(n < N ? w ? half_of(w[(size_t)k * N + n]) : h[(size_t)k * N + n] : 0); return o; }
static const small *few(Reader *p, int K, int N) { return few_from(p, K, N, RAW32((size_t)K * N), 0); }
static Few few_layer(Reader *p, int K, int N) { Few d; d.w = few_from(p, K, N, 0, (const uint16_t *)take(p, 2 * (size_t)K * N)); d.b = F32(N); return d; }
static const float *filled(Reader *p, int N) { const float *b = RAW32(N); int M = up(N, SMALL_STEP); float *o = ROOM(4 * M); for (int n = 0; n < M; n++) o[n] = n < N ? b[n] : 0; return o; }
static Product load_product(Reader *p, int K, int N, double f) {
  const int8_t *w = (const int8_t *)take(p, (size_t)K * N); const float *scale = RAW32(N), *bias = RAW32(N); const int8_t *low = (const int8_t *)take(p, K);      // low: the first code of the window of each input, for AVX2 (avx2.h)
  const Product P = make_product(w, low, K, N, scale, bias, f, &p->memory, &p->good); REGISTER(P, K) return P; }
static size_t memory_for(size_t constants, const Size *z) { return constants + EXTRA_FOR_WEIGHTS(constants) + (4 << 20) + (size_t)z->layers * z->H * 2048; }      // what stays is not larger than in the file, except for the filling of arrays and of the tables of relative positions, and for the small products on x64 (at most 2.3 MB for 1,024 numbers per square)
// header of the constants: mark, layers, W, H, F, P, numbers of each square for Smolgen, 64, numbers for the action head, 128, kind of the heads (0: large, 1: small), version of these constants. Returns whether this program can run the net
static int read_size(const char *data, size_t bytes, Size *z) {
  const int32_t *n = (const int32_t *)data; if (bytes < 64 || n[0] != 0x31555043 || n[11] != 3) return 0; *z = (Size){n[1], n[2], n[3], n[4], n[5], n[6], n[8], n[10], up(FEATURES + n[5], 8), up(n[6] + n[3], 8)};
  return n[7] == LAT && n[9] == HIDDEN && z->W == z->H * D && z->H >= 1 && z->H <= MOST_HEADS && z->H % 2 == 0 && z->F % D == 0 && z->F >= z->W && z->P > 0 && z->P % D == 0 && z->layers >= 2 && z->square >= 0 && z->square % 8 == 0 && (z->small == 1 ? z->numbers == 8 : z->small == 0 && z->numbers == NUMBERS); }
static Net *load(const char *data, size_t size, void *memory) {      // memory: at a multiple of 128 bytes; 0 if the constants are for another net or another version of this program
  Size z; if (!read_size(data, size, &z)) return 0; Reader reader = {data, memory, 1}, *p = &reader; take(p, 64); const int W = z.W, H = z.H, F = z.F, P = z.P, EMBED = z.embed;
  Net *t = ROOM(sizeof(Net)); memset(t, 0, sizeof(Net)); t->size = z; Input *i = &t->in; i->fa = F32(FEATURES); i->fb = F32(FEATURES); i->cap = F32(FEATURES); i->pa = F32(P); i->pb = F32(P); i->place = F16(832 * S * P); i->place_bias = F32(S * P); i->embed = load_product(p, EMBED, W, 1); i->gain = reals(p, W); const float *e = RAW32(2); i->eps = e[0]; i->skip = e[1];
  i->qE = quant(p, W); i->E = load_product(p, W, F, 1); i->qF = quant(p, F); i->F = load_product(p, F, W, 1);
  Pair *pairs = ROOM(PAIR_COUNT * sizeof(Pair)); find_pairs(pairs); t->l = ROOM(z.layers * sizeof(Layer)); for (int k = 0; k < z.layers; k++) { Layer *l = t->l + k; const float *c = RAW32(6); l->eps1 = c[0]; l->eps2 = c[1]; l->epsS = c[2]; l->skipD = c[3]; l->skipF = c[4]; double root = c[5]; l->gx = reals(p, W); l->g1 = reals(p, 3 * W); l->gD = reals(p, W);
    l->qA = quant(p, W); for (int j = 0; j < 3; j++) l->qB[j] = quant(p, W); if (z.square) l->qS = quant(p, KS); l->qD = quant(p, W); l->qE = quant(p, W); l->qF = quant(p, F);
    l->A = load_product(p, W, 3 * W, 1); for (int j = 0; j < 3; j++) l->B[j] = load_product(p, W, W, j ? 1 : 1 / root); if (z.square) l->S = load_product(p, KS, S * S, 1); l->D = load_product(p, W, W, 1); l->E = load_product(p, W, F, 1); l->F = load_product(p, F, W, 1);
    l->Wo = few(p, W, z.square + H); l->bo = filled(p, z.square + H);
    if (!z.square) { pair *o = ROOM(H * 15 * 16 * D * sizeof(pair)); pack_table(H, RAW32(H * D * 15 * 15), o); l->table = o; l->pairs = pairs; continue; } l->w1 = F16(S * z.square * LAT); l->b1 = F32(LAT); l->gS1 = F32(LAT); l->w2 = F16(LAT * H * LAT); l->b2 = F32(H * LAT); l->gS2 = F32(H * LAT); }
  Heads *h = &t->h; h->from = (const uint8_t *)kept(p, MOVES);
  if (!z.small) { h->gain = F32(W); h->eps = *RAW32(1); h->w = few(p, W, NUMBERS); h->b = filled(p, NUMBERS); h->trunk = layer_of(p, S * NUMBERS, TRUNK); h->p1 = layer_of(p, TRUNK, POLICY); h->p2 = layer_of(p, POLICY, MOVES); h->v1 = layer_of(p, TRUNK, HEAD); h->v2 = layer_of(p, HEAD, 64); h->z1 = layer_of(p, TRUNK + 2, HEAD); h->z2 = layer_of(p, HEAD, 64); h->u1 = layer_of(p, TRUNK, HEAD / 2); h->u2 = layer_of(p, HEAD / 2, 64); }
  else { h->eps0 = *RAW32(1); h->eps = *RAW32(1); h->first = few_layer(p, 2 * W, FIRST); h->second = few_layer(p, 384, BOTH); h->promotion = F32(3 * 128); h->squares = (const int32_t *)kept(p, 4 * MOVES); for (int k = 0; k < 3; k++) { h->one[k] = layer_of(p, S * 8, 64); h->two[k] = layer_of(p, 64, 64); } }
  h->action = *(const int32_t *)take(p, 4); if (h->action) { h->ua = F32(z.numbers); h->ub = F32(z.numbers); h->basis = few_layer(p, W, 64); h->abp = few_layer(p, z.numbers + 64, 3 * HIDDEN); h->c = layer_of(p, 3, HIDDEN); h->d = layer_of(p, HIDDEN, HIDDEN); h->e = F16(MOVES * HIDDEN); h->v = layer_of(p, HIDDEN, 64); h->o = layer_of(p, 64, 64); h->moves = (const int32_t *)kept(p, 4 * MOVES); }
  return reader.good && reader.at == data + size && reader.memory <= (char *)memory + memory_for(size, &z) ? t : 0; }

// ---- one position, calculated by one thread or shared by several. The arrays stand elsewhere, so that teams of different sizes can share them
typedef struct { Barrier all, group[GROUPS]; Size size; Work w; float *place, *f, *numbers, *abp, *states, *more, *ends; int8_t *raw; float trunk[TRUNK + 64], a[POLICY], v[HEAD], z[HEAD], u[HEAD / 2 + 32], in8[S * 8]; } __attribute__((aligned(128))) Team;
static size_t lay_out(Team *t, void *arrays, const Size *z) {      // the places of all arrays; returns their bytes
  char *begin = arrays, *at = begin; const size_t W = z->W, H = z->H;
  #define ARRAY(p, n) t->p = room(&at, (n) * sizeof(*t->p));
  ARRAY(w.state, S * W) ARRAY(w.x, S * W) ARRAY(w.z, S * 3 * W) ARRAY(w.y, S * W) ARRAY(w.q, S * W) ARRAY(w.k, S * W) ARRAY(w.v, S * W) ARRAY(w.u, S * z->M) ARRAY(w.some, S / 2 * LAT) ARRAY(w.open, S * H) ARRAY(w.score, H * S * S) ARRAY(w.c[0], S * W) ARRAY(w.c[1], S * W) ARRAY(w.c[2], S * W) ARRAY(w.c[3], S * W) ARRAY(w.cf, S * z->F) ARRAY(w.ce, S * z->embed)
  ARRAY(place, S * z->P) ARRAY(raw, S * z->embed) ARRAY(f, S * W) ARRAY(numbers, S * NUMBERS) ARRAY(abp, S * 3 * HIDDEN) ARRAY(states, S * FIRST) ARRAY(more, S * FIRST) ARRAY(ends, S * BOTH)
  return at - begin; }
INLINE int8_t near8(float x) { union { float f; int32_t i; } u; u.f = (x < -128 ? -128 : x > 127 ? 127 : x) + 12582912.f; return (int8_t)u.i; }        // rounded, in the low byte
// input block: bytes of the squares and P numbers per square from the pieces (what empty squares give is in the bias) -> product -> Mish, norm -> feed-forward layer
static void input_block(const Input *n, const uint8_t *in, Team *w, const Share *m) {
  const Size *z = &w->size; const Work *t = &w->w; const int W = z->W, F = z->F, P = z->P, EMBED = z->embed, r0 = m->r0, r1 = m->r1, R0 = m->R0, R1 = m->R1;
  int used = 0; const uint16_t *row[S * 12]; float value[S * 12]; for (int s = 0; s < S; s++) for (int k = 1; k < 13; k++) if (in[s * FEATURES + k]) { row[used] = n->place + (size_t)(s * 13 + k) * S * P; value[used++] = in[s * FEATURES + k] / 100.f; }
  for (int k = r0 * P; k < r1 * P; k += 64) sparse(row, value, used, n->place_bias, w->place, k, k + 64);
  for (int s = r0; s < r1; s++) { const uint8_t *x = in + s * FEATURES; int8_t *o = w->raw + s * EMBED; memset(o, 0, EMBED); float v[FEATURES]; for (int k = 0; k < FEATURES; k++) v[k] = x[k] < n->cap[k] ? x[k] : n->cap[k]; for (int k = 0; k < FEATURES; k++) o[k] = near8(v[k] * n->fa[k] + n->fb[k]); for (int k = 0; k < P; k++) o[FEATURES + k] = near8(w->place[s * P + k] * n->pa[k] + n->pb[k]); }
  pack_codes(w->raw + r0 * EMBED, r1 - r0, EMBED, t->ce + r0 * EMBED); meet(m->group); product(t->ce, R0, R1, EMBED, W, PART(W), &n->embed, STORE, t->z, 0, 0, 0, 0, 0); meet(m->group);
  mish_all(t->z + r0 * W, (r1 - r0) * W); norm_codes(W, t->z, W, n->gain, n->eps, t->y, 0, &n->qE, t->c[0], r0, r1); meet(m->group);
  product(t->c[0], R0, R1, W, F, PART(F), &n->E, CODES, 0, &n->qF, t->cf, 0, 0, 0); meet(m->group); product(t->cf, R0, R1, F, W, PART(W), &n->F, ADD, t->state, 0, 0, t->y, n->skip, 0); meet(m->group); }

// the state after a layer with its norm, in f and x (rows r0 to r1 - 1)
static void normed(Team *w, float eps, int r0, int r1) { const int W = w->size.W; for (int s = r0; s < r1; s++) { float *f = w->f + s * W; to_float(w->w.state + s * W, W, f); vec q = v_set(0); for (int k = 0; k < W; k += V) { vec v = v_load(f + k); q = v_fma(q, v, v); } vec g = v_set(1.f / root(v_sum(q) / W + eps)); for (int k = 0; k < W; k += V) v_store(f + k, v_mul(v_load(f + k), g)); to_real(f, W, w->w.x + s * W); } }
// The small heads begin with one product from the states after the last two layers, both with a norm; the first part is calculated before the last layer
static void first_state(const Heads *h, Team *w, int r0, int r1) { normed(w, h->eps0, r0, r1); rows_product(w->w.x, r0, r1, w->size.W, FIRST, h->first.w, h->first.b, w->states); }
static void second_state(const Heads *h, Team *w, int r0, int r1) {
  static const float zero[FIRST]; const int W = w->size.W; rows_product(w->w.x, r0, r1, W, FIRST, h->first.w + (size_t)W * FIRST, zero, w->more); real x[(r1 - r0) * 384] __attribute__((aligned(64)));
  for (int s = r0; s < r1; s++) { float *o = w->states + s * FIRST; for (int k = 0; k < FIRST; k += V) v_store(o + k, v_add(v_load(o + k), v_load(w->more + s * FIRST + k))); memcpy(w->numbers + s * 8, o + 384, 32); MAP(o, 384, v_mish(x)) to_real(o, 384, x + (s - r0) * 384); }
  rows_product(x, 0, r1 - r0, 384, BOTH, h->second.w, h->second.b, w->ends + r0 * BOTH); }

// heads, in single precision. The threads divide the squares, then the columns of the layers, then the moves
static void heads(const Heads *h, const uint8_t *in, const int16_t *moves, float *out, Team *w, const Share *who) {      // moves: how many, and which; or 0: all that begin on a square with a piece of one's own
  const int id = who->id, T = who->threads, r0 = who->r0, r1 = who->r1, W = w->size.W, small = w->size.small, numbers = w->size.numbers; int own[S]; for (int s = 0; s < S; s++) { own[s] = 0; for (int k = 0; k < 6; k++) own[s] |= (in[s * FEATURES + 1 + k] > 0) << k; }
  int16_t mine[MOVES + 1]; if (!moves) { mine[0] = 0; for (int m = 0; m < MOVES; m++) if (own[h->from[m] & 63]) mine[++mine[0]] = m; moves = mine; }
  float value[64], v[64]; normed(w, h->eps, r0, r1); if (small) second_state(h, w, r0, r1);
  else { real *x = w->w.x; for (int s = r0; s < r1; s++) { float y[W]; for (int k = 0; k < W; k++) y[k] = w->f[s * W + k] * h->gain[k]; to_real(y, W, x + s * W); } rows_product(x, r0, r1, W, NUMBERS, h->w, h->b, w->numbers); }
  if (h->action) { const int K = numbers + 64; float n[(r1 - r0) * 64], u[(r1 - r0) * K]; each_square(w->f + r0 * W, 0, r1 - r0, W, 64, h->basis.w, h->basis.b, n);
    for (int s = r0; s < r1; s++) { float *o = u + (s - r0) * K; for (int k = 0; k < numbers; k++) o[k] = w->numbers[s * numbers + k] * h->ua[k] + h->ub[k]; memcpy(o + numbers, n + (s - r0) * 64, 64 * sizeof(float)); } each_square(u, 0, r1 - r0, K, 3 * HIDDEN, h->abp.w, h->abp.b, w->abp + r0 * 3 * HIDDEN); }
  if (!small) {
  meet(&w->all); for (int n = 64 * id; n < TRUNK; n += 64 * T) dense_part(w->numbers, S * NUMBERS, TRUNK, h->trunk.w, h->trunk.b, w->trunk, n, n + 64); if (id == 0) { w->trunk[TRUNK] = in[119] / 100.f; w->trunk[TRUNK + 1] = in[120] / 100.f; }
  meet(&w->all); const struct { const Dense *d; float *y; int K, N; } part[4] = {{&h->p1, w->a, TRUNK, POLICY}, {&h->v1, w->v, TRUNK, HEAD}, {&h->z1, w->z, TRUNK + 2, HEAD}, {&h->u1, w->u, TRUNK, HEAD / 2}};
  for (int k = 0, i = 0; k < 4; k++) for (int n = 0; n < part[k].N; n += 64, i++) if (i % T == id) { dense_part(w->trunk, part[k].K, part[k].N, part[k].d->w, part[k].d->b, part[k].y, n, n + 64); MAP(part[k].y + n, 64, v_mish(x)) }
  meet(&w->all); dense(w->v, HEAD, 64, h->v2.w, h->v2.b, value); for (int i = 1 + id; i <= moves[0]; i += T) out[moves[i]] = dot(w->a, h->p2.w + moves[i] * POLICY, POLICY) + h->p2.b[moves[i]];
  if (id == 0) { memcpy(out + MOVES, value, 12); dense(w->u, HEAD / 2, 64, h->u2.w, h->u2.b, v); out[MOVES + 3] = v[0]; dense(w->z, HEAD, 64, h->z2.w, h->z2.b, v); memcpy(out + MOVES + 4, v, 12); } }
  else {
  meet(&w->all); for (int k = 0; k < 3; k++) if (k == 0 || k % T == id) { float in8[S * 8], y[64]; for (int s = 0; s < S; s++) memcpy(in8 + s * 8, w->states + s * FIRST + 384 + 8 * k, 32); dense(in8, S * 8, 64, h->one[k].w, h->one[k].b, y); MAP(y, 64, v_mish(x)) dense(y, 64, 64, h->two[k].w, h->two[k].b, k ? v : value); if (k % T == id) memcpy(out + MOVES + (const int[]){0, 4, 3}[k], k ? v : value, k == 2 ? 4 : 12); }
  float under[25]; under[24] = 0; for (int i = 0; i < 24; i++) { under[i] = 0; for (int k = 0; k < ENDS; k++) under[i] += w->ends[(56 + i / 3) * BOTH + ENDS + k] * h->promotion[i % 3 * 128 + k]; }      // underpromotions: file and piece
  for (int i = 1 + id; i <= moves[0]; i += T) { int k = h->squares[moves[i]]; const float *a = w->ends + (k & 63) * BOTH, *b = w->ends + (k >> 6 & 63) * BOTH + ENDS; vec s = v_set(0); for (int j = 0; j < ENDS; j += V) s = v_fma(s, v_load(a + j), v_load(b + j)); out[moves[i]] = v_sum(s) + under[k >> 12]; } }
  out += MOVES + 7; if (!h->action) return;
  // action head: win, draw and loss after each move that is possible by the pieces on its two squares; the others get the value of the position from the other side
  float mean[HIDDEN] = {0}, g[HIDDEN], g2[HIDDEN]; vec zero = v_set(0); for (int s = 0; s < S; s++) for (int k = 0; k < HIDDEN; k += V) v_store(mean + k, v_fma(v_load(mean + k), v_max(v_load(w->abp + (s * 3 + 2) * HIDDEN + k), zero), v_set(1.f / S)));
  float top = value[0] > value[1] ? value[0] : value[1], q[3], z = 0; if (value[2] > top) top = value[2]; for (int k = 0; k < 3; k++) { float e[V]; v_store(e, v_exp(v_set(value[k] - top))); z += q[k] = e[0]; } float other[3] = {q[2] / z, q[1] / z, q[0] / z}; dense(other, 3, HIDDEN, h->c.w, h->c.b, g); dense(mean, HIDDEN, HIDDEN, h->d.w, h->d.b, g2); for (int k = 0; k < HIDDEN; k++) g[k] += g2[k];
  for (int i = 1 + id; i <= moves[0]; i += T) { int m = moves[i], k = h->moves[m], from = k & 63, to = k >> 6 & 63; float *o = out + 3 * m; if (!(own[from] & k >> 12 & 63) || ((k >> 18 & 1) && own[to])) { o[0] = value[2]; o[1] = value[1]; o[2] = value[0]; continue; }
    float x[HIDDEN], y[64]; for (int i = 0; i < HIDDEN; i += V) v_store(x + i, v_max(v_add(v_add(v_load(w->abp + from * 3 * HIDDEN + i), v_load(w->abp + (to * 3 + 1) * HIDDEN + i)), v_add(v_load16(h->e + m * HIDDEN + i), v_load(g + i))), zero)); dense(x, HIDDEN, 64, h->v.w, h->v.b, y); MAP(y, 64, v_max(x, v_set(0))) dense(y, 64, 64, h->o.w, h->o.b, x); memcpy(o, x, 12); } }

static void run(const Net *n, const uint8_t *in, const int16_t *moves, float *out, Team *w, int id, double *time) {      // thread id of the team; the results are complete when it returns to any of them. time: the steps of all layers, input block, heads
  meet(&w->all);      // the arrays belong to the first thread, which may have used them for another position until now
  const Share m = share(&w->all, w->group, id); double t0 = time ? seconds() : 0; input_block(&n->in, in, w, &m); if (time) time[STEPS] += seconds() - t0;
  for (int k = 0; k < n->size.layers; k++) { if (n->size.small && k == n->size.layers - 1) first_state(&n->h, w, m.r0, m.r1); layer(&n->size, n->l + k, &w->w, &m, time); }
  if (time) t0 = seconds(); heads(&n->h, in, moves, out, w, &m); if (time) time[STEPS + 1] += seconds() - t0; meet(&w->all); }
static size_t bytes_of_arrays(const Size *z) { Team unused; return lay_out(&unused, 0, z); }
static void prepare_team(Team *w, void *arrays, const Size *z, int threads, void *yield, int windows) { memset(w, 0, sizeof(Team)); lay_out(w, arrays, z); w->size = *z; barriers(&w->all, w->group, threads, z->H, yield, windows); }
#ifndef BLOB
static Team *team(const Net *n, int threads) { size_t b = bytes_of_arrays(&n->size); void *arrays = space(b); memset(arrays, 0, b); Team *w = space(sizeof(Team)); prepare_team(w, arrays, &n->size, threads, 0, 0); return w; }      // (its arrays are never freed: a program for tests)
static int by_size(const void *a, const void *b) { double d = *(const double *)a - *(const double *)b; return d < 0 ? -1 : d > 0; }

static char *file(const char *name, size_t *size) { FILE *f = fopen(name, "rb"); if (!f) { fprintf(stderr, "no file %s\n", name); exit(1); } fseek(f, 0, SEEK_END); *size = ftell(f); rewind(f); char *d = space(*size); if (fread(d, 1, *size, f) != *size) exit(1); fclose(f); return d; }
int main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "net CONSTANTS POSITIONS MOVES|- OUT|speed [THREADS ...]|latency [POSITIONS THREADS ...]\n"); return 1; }
  size_t size, bytes; char *data = file(argv[1], &size); double t0 = seconds(); Size z; Net *net = read_size(data, size, &z) ? load(data, size, space(memory_for(size, &z))) : 0; if (!net) { fprintf(stderr, "these constants are for another net or another version of this program\n"); return 1; } double loading = seconds() - t0; free(data); const uint8_t *in = (const uint8_t *)file(argv[2], &bytes); int n = bytes / (S * FEATURES), each = 256;
#ifdef COUNT
  if (!strcmp(argv[4], "windows")) { Team *w = team(net, 1); float *out = space(RESULTS * 4); for (int i = 0; i < n; i++) run(net, in + (size_t)i * S * FEATURES, 0, out, w, 0, 0); write_windows(argv[5]); return 0; }
#endif
  const int16_t *moves; if (strcmp(argv[3], "-")) moves = (const int16_t *)file(argv[3], &bytes); else moves = 0;
  if (strcmp(argv[4], "speed") && strcmp(argv[4], "latency")) { float *out = space((size_t)n * RESULTS * 4); memset(out, 0, (size_t)n * RESULTS * 4);
    #pragma omp parallel
    { Team *w = team(net, 1);
      #pragma omp for schedule(dynamic)
      for (int i = 0; i < n; i++) run(net, in + (size_t)i * S * FEATURES, moves ? moves + i * each : 0, out + (size_t)i * RESULTS, w, 0, 0);
      free(w); }
    if (argc > 5) { int T = atoi(argv[5]); Team *w = team(net, T);      // each position shared by T threads
      #pragma omp parallel num_threads(T)
      for (int i = 0; i < n; i++) { run(net, in + (size_t)i * S * FEATURES, moves ? moves + i * each : 0, out + (size_t)i * RESULTS, w, omp_get_thread_num(), 0); } }
    FILE *f = fopen(argv[4], "wb"); fwrite(out, 4 * RESULTS, n, f); return fclose(f); }
  if (!strcmp(argv[4], "latency")) { printf("%s, time for all positions of a batch together\n", VERSION); int standard[] = {1, 1, 1, 2, 1, 4, 1, 8, 1, 16, 1, 32}, pairs = argc > 5 ? (argc - 5) / 2 : 6; enum { TIMES = 300 }; double took[TIMES], steps[STEPS + 2];
    for (int a = 0; a < pairs; a++) { int N = argc > 5 ? atoi(argv[5 + 2 * a]) : standard[2 * a], T = argc > 5 ? atoi(argv[6 + 2 * a]) : standard[2 * a + 1]; if (S % T || T > 32) { fprintf(stderr, "1, 2, 4, 8, 16 or 32 threads\n"); return 1; } Barrier all = {N * T}; Team **w = space(N * sizeof(Team *)); for (int i = 0; i < N; i++) w[i] = team(net, T); static float out[256][RESULTS];
      #pragma omp parallel num_threads(N * T)
      { int me = omp_get_thread_num(), p = me / T; for (int k = -20; k < TIMES; k++) { if (me == 0 && k == 0) memset(steps, 0, sizeof steps); int i = ((k + 20) * N + p) % n; meet(&all); double t0 = seconds(); run(net, in + (size_t)i * S * FEATURES, moves ? moves + i * each : 0, out[p], w[p], me % T, me == 0 && getenv("STEPS") ? steps : 0); meet(&all); if (me == 0 && k >= 0) took[k] = seconds() - t0; } }
      qsort(took, TIMES, sizeof(double), by_size); printf("%3d positions, %2d threads each: %.3f ms (median), %.3f to %.3f for 80%% of the batches\n", N, T, 1e3 * took[TIMES / 2], 1e3 * took[TIMES / 10], 1e3 * took[TIMES * 9 / 10]); for (int i = 0; i < N; i++) free(w[i]); free(w);
      if (getenv("STEPS")) { for (int i = 0; i < STEPS; i++) printf("      %-28s %6.1f us per layer\n", NAMES[i], 1e6 * steps[i] / TIMES / net->size.layers); printf("      input block %.1f us, heads %.1f us\n", 1e6 * steps[STEPS] / TIMES, 1e6 * steps[STEPS + 1] / TIMES); } }
    return 0; }
  printf("%s; constants put in order in %.0f ms\n", VERSION, 1e3 * loading); int all = omp_get_max_threads();
  for (int a = 5; a < argc || a < 7; a++) { if (argc > 5 && a >= argc) break; int T = argc > 5 ? atoi(argv[a]) : a == 5 ? 1 : all; double steps[STEPS + 2] = {0}, begin = 0, end = 0; long done = 0;
    #pragma omp parallel num_threads(T) reduction(+ : done)
    { Team *w = team(net, 1); float out[RESULTS]; int me = omp_get_thread_num(); for (int i = 0; i < 5; i++) { int k = (me + i) % n; run(net, in + (size_t)k * S * FEATURES, moves ? moves + k * each : 0, out, w, 0, 0); }
      #pragma omp barrier
      #pragma omp master
      begin = seconds();
      #pragma omp barrier
      double until = begin + 2; while (seconds() < until) { int k = (me * 7 + done) % n; run(net, in + (size_t)k * S * FEATURES, moves ? moves + k * each : 0, out, w, 0, T == 1 ? steps : 0); done++; }
      #pragma omp barrier
      #pragma omp master
      end = seconds();
      free(w); }
    printf("%3d threads: %.3f ms per position, %.0f positions/s in all\n", T, 1e3 * (end - begin) * T / done, done / (end - begin)); if (T == 1) { for (int i = 0; i < STEPS; i++) printf("   %-26s %6.1f us per layer\n", NAMES[i], 1e6 * steps[i] / done / net->size.layers); printf("   %-26s %6.1f us\n   %-26s %6.1f us\n", "input block", 1e6 * steps[STEPS] / done, "heads", 1e6 * steps[STEPS + 1] / done); } }
  return 0; }
#endif
