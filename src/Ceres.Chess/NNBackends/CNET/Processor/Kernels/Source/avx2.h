// The int8 products for x64 processors which have AVX2 but no VNNI. Their only product of bytes, VPMADDUBSW, multiplies bytes without sign by bytes with sign and adds two results in 16 bits, which overflows with codes of 8 bits.
// Nevertheless everything here is exact, with the same sums of 32 bits as on the other processors, and about 1.3 times as fast as with products of 16 bits (VPMADDWD):
//  1. Every input has a window of 128 codes, low ... low + 127, which has nearly all of its codes (the converter has counted them with real positions). The products get code - low: 7 bits. What `low` gives is the same for all positions and is in the start of the sums
//  2. The results of four groups of four inputs are added up in 16 bits before they are widened. If such a sum starts from -64 x (sum of the eight weights), it is the sum of (code - low - 64) x weight, at most 64 x (sum of the eight absolute weights), so it fits into 16 bits up to 511.
//     These numbers are calculated from the weights once for each panel (stored beside them they would take a quarter more memory, too much for the third cache of a Zen 3), and are taken out again in the start of the sums. Panels with larger weights add up only three groups, very few only two, which always fit: 64 x 4 x 127 < 32,768
//  3. A code outside its window is cut off at the border, and the rest (at most 128) is multiplied separately and added or subtracted: 2 x 128 x 127 < 32,768. 1% of the codes are outside, 2 to 11% of the groups of four have one
#pragma once
typedef int8_t code; typedef __m256i ivec; enum { COLUMNS = 16, OFFSET = 0, BORDER = 127, MIDDLE = 64, LARGEST_SUM = 511, MANY = 2048 }; static const char *VERSION = "AVX2";
INLINE vec to_vec(ivec a) { return _mm256_cvtepi32_ps(a); }
INLINE void store_codes(code *o, vec x) { __m256i i = _mm256_cvtps_epi32(x); __m128i s = _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1)); _mm_storel_epi64((__m128i *)o, _mm_packs_epi16(s, s)); }
INLINE void put(code *o, vec x, const Quant *q, int i) { store_codes(o, v_fma(v_load(q->b + i), x, v_load(q->a + i))); }
static void pack_codes(const int8_t *c, int R, int K, code *o) { memcpy(o, c, (size_t)R * K); }
#define EXTRA_FOR_WEIGHTS(bytes) ((bytes) / 4)      // more than the weights need in the file: the start of each panel, and the filling

// A panel for 16 columns: the start of the 16 sums; the weights, [groups of four inputs, filled up to whole steps] [16 columns] [4]
typedef struct { uint32_t at, groups; } Panel;      // where it begins, in steps of 64 bytes, and how many groups of four inputs a step adds up: 4, 3 or 2
typedef struct { const int8_t *w; const float *scale, *bias; const int8_t *low; const Panel *panel; } Product;
static int steps_for(int K, int groups) { return (K + 4 * groups - 1) / (4 * groups); }
static Product make_product(const int8_t *w, const int8_t *low, int K, int N, const float *scale, const float *bias, double f, char **memory, int *good) {
  float *s = room(memory, 4 * N), *b = room(memory, 4 * N); int8_t *l = room(memory, K + 64); Panel *panel = room(memory, sizeof(Panel) * (N / COLUMNS)); int8_t *all = room(memory, 0), *o = all; for (int i = 0; i < N; i++) { s[i] = scale[i] * f; b[i] = bias[i] * f; }
  memset(l, 0, K + 64); for (int k = 0; k < K; k++) { l[k] = low[k]; if (low[k] > 0) *good = 0; } for (size_t i = 0; i < (size_t)K * N; i++) if (w[i] == -128) *good = 0;      // (no converter makes this weight, and the limits above do not allow for it)
  for (int p = 0; p < N; p += COLUMNS) {
    int32_t *start = (int32_t *)o, sum[COLUMNS] = {0}; int8_t *t = o + 64; for (int k = 0; k < K; k += 4) for (int c = 0; c < COLUMNS; c++) for (int i = 0; i < 4; i++) { const int v = w[(size_t)(k + i) * N + p + c]; *t++ = v; sum[c] += low[k + i] * v; }
    int G = 4; for (; ; G--) {      // as many groups as possible
      int largest = 0; for (int k = 0; k < K; k += 4 * G) for (int i = 0; i < 2 * COLUMNS; i++) { int t = 0; for (int j = k / 4 * 64; j < (k + 4 * G) / 4 * 64 && j < K * COLUMNS; j += 64) { const int8_t *v = o + 64 + j + 2 * i; t += (v[0] < 0 ? -v[0] : v[0]) + (v[1] < 0 ? -v[1] : v[1]); } largest = t > largest ? t : largest; }
      if (largest <= LARGEST_SUM) break; }
    const size_t filled = (size_t)64 * G * steps_for(K, G); memset(t, 0, filled - K * COLUMNS); for (int c = 0; c < COLUMNS; c++) { start[c] = sum[c]; for (int k = 0; k < K; k++) start[c] += MIDDLE * w[(size_t)k * N + p + c]; }
    panel[p / COLUMNS] = (Panel){(o - all) / 64, G}; o += 64 + filled; }
  room(memory, o - all); return (Product){all, s, b, l, panel}; }

// The numbers from which the sums of 16 bits start: for each step -64 x the sum of the weights
INLINE void beginnings(const int8_t *w, int steps, int G, __m256i *o) {
  const __m256i middle = _mm256_set1_epi8(MIDDLE), zero = _mm256_setzero_si256(); for (int g = 0; g < steps; g++, o += 2, w += 64 * G) { __m256i a = zero, b = zero; for (int j = 0; j < G; j++) { a = _mm256_sub_epi16(a, _mm256_maddubs_epi16(middle, _mm256_load_si256((const __m256i *)(w + 64 * j)))); b = _mm256_sub_epi16(b, _mm256_maddubs_epi16(middle, _mm256_load_si256((const __m256i *)(w + 64 * j + 32)))); } _mm256_store_si256(o, a); _mm256_store_si256(o + 1, b); } }

// ---- the loops: 4 rows of codes (d bytes apart) times a panel, added to the sums s, completely in assembler. w: the weights, c: the numbers from which the sums of 16 bits start, n steps
//   registers 0 ... 7: sums of 16 bits, two for each row; 10, 11: weights; 12: four codes of a row in all places; 15: ones
#define FIRST_GROUP(at, a, b) "vpbroadcastd " at ", %%ymm12\n vpmaddubsw %%ymm10, %%ymm12, %%ymm" #a "\n vpmaddubsw %%ymm11, %%ymm12, %%ymm" #b "\n"
#define NEXT_GROUP(at, a, b) "vpbroadcastd " at ", %%ymm12\n vpmaddubsw %%ymm10, %%ymm12, %%ymm13\n vpaddw %%ymm13, %%ymm" #a ", %%ymm" #a "\n vpmaddubsw %%ymm11, %%ymm12, %%ymm12\n vpaddw %%ymm12, %%ymm" #b ", %%ymm" #b "\n"
#define FOUR_ROWS(X, o) "vmovdqa 64/4*" o "(%[w]), %%ymm10\n vmovdqa 32+64/4*" o "(%[w]), %%ymm11\n" X(o "(%[x])", 0, 1) X(o "(%[x],%[d])", 2, 3) X(o "(%[x],%[d],2)", 4, 5) X(o "(%[y])", 6, 7)
#define WIDEN(a, half) "vpaddw " #half "(%[c]), %%ymm" #a ", %%ymm" #a "\n vpmaddwd %%ymm15, %%ymm" #a ", %%ymm" #a "\n vpaddd 32*" #a "(%[s]), %%ymm" #a ", %%ymm" #a "\n vmovdqa %%ymm" #a ", 32*" #a "(%[s])\n"
#define LOOP(name, INPUTS, GROUPS) static __attribute__((noinline)) void name(const uint8_t *x, int64_t d, const int8_t *w, const int8_t *c, ivec *s, int64_t n) { const uint8_t *y = x + 3 * d; \
  asm volatile("vpcmpeqw %%ymm15, %%ymm15, %%ymm15\n vpsrlw $15, %%ymm15, %%ymm15\n .balign 32\n 1:\n" GROUPS WIDEN(0, 0) WIDEN(1, 32) WIDEN(2, 0) WIDEN(3, 32) WIDEN(4, 0) WIDEN(5, 32) WIDEN(6, 0) WIDEN(7, 32) \
  "add $" INPUTS ", %[x]\n add $" INPUTS ", %[y]\n add $16*" INPUTS ", %[w]\n add $64, %[c]\n dec %[n]\n jnz 1b\n" : [x] "+r"(x), [y] "+r"(y), [w] "+r"(w), [c] "+r"(c), [n] "+r"(n) : [d] "r"(d), [s] "r"(s) \
  : "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm10", "xmm11", "xmm12", "xmm13", "xmm15", "memory", "cc"); }
#define TWO_GROUPS FOUR_ROWS(FIRST_GROUP, "0") FOUR_ROWS(NEXT_GROUP, "4")
LOOP(steps_of_2, "8", TWO_GROUPS) LOOP(steps_of_3, "12", TWO_GROUPS FOUR_ROWS(NEXT_GROUP, "8")) LOOP(steps_of_4, "16", TWO_GROUPS FOUR_ROWS(NEXT_GROUP, "8") FOUR_ROWS(NEXT_GROUP, "12"))

// ---- the windows: codes of n rows -> code - low, cut off at 0 and 127, rows d bytes apart and filled up with zeros. What is cut off goes into two lists, above and below the windows: groups of four with at least one such code. Which of the eight groups of 32 codes go into the lists is decided without a branch, because no processor could predict it.
// Eight rows take turns, so that groups which follow each other in the list mostly belong to different rows, and their sums need not wait for each other
typedef struct { int n; uint32_t *rest, *where; } List;      // where: row x 65,536 + number of the group
#define PLACE(m, i) ((uint64_t)((m) >> (i) & 1 ? (i) : 0) << 8 * __builtin_popcount((m) & ((1 << (i)) - 1)))
#define PLACES(m) (PLACE(m, 0) | PLACE(m, 1) | PLACE(m, 2) | PLACE(m, 3) | PLACE(m, 4) | PLACE(m, 5) | PLACE(m, 6) | PLACE(m, 7))
#define TIMES4(X, m) X(m), X((m) + 1), X((m) + 2), X((m) + 3)
#define TIMES16(m) TIMES4(PLACES, m), TIMES4(PLACES, (m) + 4), TIMES4(PLACES, (m) + 8), TIMES4(PLACES, (m) + 12)
#define TIMES64(m) TIMES16(m), TIMES16((m) + 16), TIMES16((m) + 32), TIMES16((m) + 48)
static const uint64_t CHOSEN[256] = {TIMES64(0), TIMES64(64), TIMES64(128), TIMES64(192)};      // [mask of 8 bits]: the places of its ones, one after the other
INLINE void append(List *l, __m256i rest, int where) {      // those of the 8 groups which are not zero
  const unsigned m = ~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(rest, _mm256_setzero_si256()))) & 255; const __m256i places = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(CHOSEN + m)));
  _mm256_storeu_si256((__m256i *)(l->rest + l->n), _mm256_permutevar8x32_epi32(rest, places)); _mm256_storeu_si256((__m256i *)(l->where + l->n), _mm256_add_epi32(places, _mm256_set1_epi32(where))); l->n += __builtin_popcount(m); }
static void windows(const code *x, int row, int n, int K, const int8_t *low, uint8_t *u, int d, List *above, List *below) {
  const __m256i zero = _mm256_setzero_si256(), border = _mm256_set1_epi8(BORDER);
  for (int k = 0; k < K; k += 32) for (int r = 0; r < n; r++) { __m256i c; const __m256i l = _mm256_loadu_si256((const __m256i *)(low + k));
      if (k + 32 <= K) c = _mm256_loadu_si256((const __m256i *)(x + r * K + k)); else { int8_t t[32] __attribute__((aligned(32))); memcpy(t, low + k, 32); for (int i = 0; i < K - k; i++) t[i] = x[r * K + k + i]; c = _mm256_load_si256((const __m256i *)t); }      // (behind the end: code = low, which gives 0)
      const __m256i v = _mm256_sub_epi8(c, l), higher = _mm256_cmpgt_epi8(c, l); _mm256_store_si256((__m256i *)(u + r * d + k), _mm256_and_si256(higher, _mm256_min_epu8(v, border)));      // v without sign: 0 ... 127 in the window, more outside
      if (_mm256_movemask_epi8(v)) { append(above, _mm256_and_si256(higher, _mm256_subs_epu8(v, border)), (row + r) << 16 | k / 4); append(below, _mm256_andnot_si256(higher, _mm256_sub_epi8(zero, v)), (row + r) << 16 | k / 4); } }
  for (int k = up(K, 32); k < d; k += 32) for (int r = 0; r < n; r++) _mm256_store_si256((__m256i *)(u + r * d + k), zero); }
// one: 1 or -1
INLINE void add_rests(const List *l, const int8_t *w, ivec (*s)[2], int one) {
  const __m256i ones = _mm256_set1_epi16(one); for (int i = 0; i < l->n; i++) { const uint32_t at = l->where[i]; const ivec *v = (const ivec *)(w + (size_t)64 * (at & 0xffff)), rest = _mm256_set1_epi32(l->rest[i]); ivec *t = s[at >> 16];
      const ivec a = _mm256_madd_epi16(_mm256_maddubs_epi16(rest, v[0]), ones), b = _mm256_madd_epi16(_mm256_maddubs_epi16(rest, v[1]), ones); t[0] = _mm256_add_epi32(a, t[0]); t[1] = _mm256_add_epi32(b, t[1]); } }

INLINE void product(const code *x, int r0, int r1, int K, int N, int from, int to, const Product *P, int then, float *y, const Quant *q, code *c, const float *old, float f, void *z) {      // rows r0 to r1 - 1, columns from ... to - 1
  if (then >= PAIRS) y = z; const int d = up(12 * steps_for(K, 3), 32), most = MANY + 2 * K + 8; uint8_t u[(size_t)up(r1 - r0, 4) * d] __attribute__((aligned(64))); uint32_t lists[4][most]; ivec s[S + 4][2], begin[2 * steps_for(K, 2)];
  while (r0 < r1) {      // all rows at once, unless a strange position has very many codes outside
    int rows = 0; List above = {0, lists[0], lists[1]}, below = {0, lists[2], lists[3]}; while (rows < r1 - r0 && above.n + below.n < MANY) { const int n = r1 - r0 - rows < 8 ? r1 - r0 - rows : 8; windows(x + (r0 + rows) * K, rows, n, K, P->low, u + rows * d, d, &above, &below); rows += n; }
    for (int p = from; p < to; p += COLUMNS) {
      const Panel *panel = P->panel + p / COLUMNS; const int G = panel->groups, steps = steps_for(K, G); const int8_t *start = P->w + (size_t)64 * panel->at, *w = start + 64; const ivec t0 = _mm256_load_si256((const ivec *)start), t1 = _mm256_load_si256((const ivec *)start + 1);
      for (int r = 0; r < rows; r++) { s[r][0] = t0; s[r][1] = t1; } beginnings(w, steps, G, begin);
      const char *next = (const char *)(w + (size_t)64 * steps * G); const int lines = (K / 4 + 3) / ((rows + 3) / 4) + 1;      // the next panel is fetched into the second cache meanwhile, a part of it for each four rows
      for (int r = 0; r < rows; r += 4) { for (int i = 0; i < lines; i++) __builtin_prefetch(next + 64 * i, 0, 2); next += 64 * lines; if (G == 4) steps_of_4(u + r * d, d, w, (const int8_t *)begin, s[r], steps); else if (G == 3) steps_of_3(u + r * d, d, w, (const int8_t *)begin, s[r], steps); else steps_of_2(u + r * d, d, w, (const int8_t *)begin, s[r], steps); }
      add_rests(&above, w, s, 1); add_rests(&below, w, s, -1);
      for (int r = 0; r < rows; r++) for (int j = 0; j < 2; j++) { const int i = p + j * V, at = (r0 + r) * N + i; vec v = v_fma(v_load(P->bias + i), to_vec(s[r][j]), v_load(P->scale + i));
          if (then == CODES) put(c + at, mish(v), q, i); else { if (then == ADD) v = v_fma(v, v_load(old + at), v_set(f)); v_store(y + at, v); } } }
    r0 += rows; } }
