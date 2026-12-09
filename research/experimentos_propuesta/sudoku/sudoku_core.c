/*
 * Core routines for the random-graph Sudoku of arXiv:2612.12049 (Fajas Descamps, Koller, Sergo,
 * Duranthon, Zdeborova). Own implementation; the authors' public repository only contains the
 * cavity solvers. Build: cc -O3 -shared -fPIC -o libsudoku.dylib sudoku_core.c
 *
 * Layout: adj is N*d ints, neighbours of v at adj[v*d .. v*d+d-1]; col[v] in {0..q-1};
 * hint[v] in {0,1}; t[v] = DD round at which v is coloured (0 for hints, -1 if never).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state;
static uint64_t next_u64(void) {            /* splitmix64 */
    uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static int rand_below(int n) { return (int)(next_u64() % (uint64_t)n); }

static int has_edge(const int *adj, const int *deg, int d, int a, int b) {
    for (int k = 0; k < deg[a]; k++) if (adj[a * d + k] == b) return 1;
    return 0;
}

/* Planted construction (paper, App. A.1): colours uniform at random, then a random d-regular graph
 * built by pairing half-edges sequentially, only between nodes of different colours, without
 * self-loops or multi-edges, restarting when a half-edge cannot be paired.
 * Returns the number of restarts used, or -1 on failure. */
int gen_planted(int N, int d, int q, uint64_t seed, int *adj, int *col, int max_restarts) {
    rng_state = seed;
    int *deg = malloc(sizeof(int) * N), *stubs = malloc(sizeof(int) * N * d);
    for (int v = 0; v < N; v++) col[v] = rand_below(q);
    for (int attempt = 0; attempt <= max_restarts; attempt++) {
        memset(deg, 0, sizeof(int) * N);
        int m = 0;
        for (int v = 0; v < N; v++) for (int k = 0; k < d; k++) stubs[m++] = v;
        int ok = 1;
        while (m > 0 && ok) {
            int i = rand_below(m), a = stubs[i];
            stubs[i] = stubs[m - 1]; m--;
            int paired = 0;
            for (int tries = 0; tries < 2000 && m > 0; tries++) {
                int j = rand_below(m), b = stubs[j];
                if (b == a || col[b] == col[a] || has_edge(adj, deg, d, a, b)) continue;
                stubs[j] = stubs[m - 1]; m--;
                adj[a * d + deg[a]++] = b;
                adj[b * d + deg[b]++] = a;
                paired = 1;
                break;
            }
            if (!paired) ok = 0;
        }
        if (ok) { free(deg); free(stubs); return attempt; }
    }
    free(deg); free(stubs);
    return -1;
}

/* Local search turning a proper colouring into a proper *fall* colouring (every vertex sees all
 * other q-1 colours among its neighbours). Energy = 16 x monochromatic edge-ends + missing colours,
 * so properness is never traded for fall-ness. Returns the final energy (0 = proper fall colouring;
 * 0 < E < 16 = proper colouring with E missing colour slots). */
#define MONO_W 16   /* properness is a hard constraint: a monochromatic edge-end costs 16 */
static int local_bad(const int *cnt, const int *col, int q, int v) {
    int b = MONO_W * cnt[v * q + col[v]];
    for (int c = 0; c < q; c++) if (c != col[v] && cnt[v * q + c] == 0) b++;
    return b;
}
int fall_repair(int N, int d, int q, const int *adj, int *col, uint64_t seed, long max_steps) {
    /* Focused min-conflicts with a tabu list (in the spirit of Tabucol): pick a violating vertex v,
     * evaluate recolouring v or any neighbour of v, take the best non-tabu move (ties at random),
     * with a small probability of a random move from the same neighbourhood. */
    rng_state = seed;
    int *cnt = calloc((size_t)N * q, sizeof(int));
    long *tabu = calloc((size_t)N * q, sizeof(long));
    for (int v = 0; v < N; v++) for (int k = 0; k < d; k++) cnt[v * q + col[adj[v * d + k]]]++;
    long E = 0;
    for (int v = 0; v < N; v++) E += local_bad(cnt, col, q, v);
    int *cu = malloc(sizeof(int) * (d + 1) * q), *cb = malloc(sizeof(int) * (d + 1) * q);
    long *cd = malloc(sizeof(long) * (d + 1) * q);
    for (long step = 1; step <= max_steps && E > 0; step++) {
        int v;
        do { v = rand_below(N); } while (local_bad(cnt, col, q, v) == 0);
        int nc = 0;                                               /* the start colouring must be proper */
        for (int s = -1; s < d; s++) {
            int u = s < 0 ? v : adj[v * d + s];
            int a = col[u];
            long old = local_bad(cnt, col, q, u);
            for (int k = 0; k < d; k++) old += local_bad(cnt, col, q, adj[u * d + k]);
            for (int b = 0; b < q; b++) {
                if (b == a || cnt[u * q + b] > 0) continue;       /* never create a monochromatic edge */
                col[u] = b;
                for (int k = 0; k < d; k++) { int w = adj[u * d + k]; cnt[w * q + a]--; cnt[w * q + b]++; }
                long nw = local_bad(cnt, col, q, u);
                for (int k = 0; k < d; k++) nw += local_bad(cnt, col, q, adj[u * d + k]);
                col[u] = a;
                for (int k = 0; k < d; k++) { int w = adj[u * d + k]; cnt[w * q + a]++; cnt[w * q + b]--; }
                cu[nc] = u; cb[nc] = b; cd[nc] = nw - old; nc++;
            }
        }
        int pick = -1;
        int quench = step > max_steps - max_steps / 10;          /* last 10%: no noise */
        if (!quench && (next_u64() % 1000) < 20) {
            int nok = 0;                                          /* random move that keeps properness */
            for (int i = 0; i < nc; i++) if (cd[i] < MONO_W && rand_below(++nok) == 0) pick = i;
        }
        if (pick < 0) {
            long best = 1L << 60; int nties = 0;
            for (int i = 0; i < nc; i++) {
                int istabu = tabu[(long)cu[i] * q + cb[i]] > step;
                if (istabu && E + cd[i] >= E) continue;          /* aspiration: allow if improving */
                if (cd[i] < best) { best = cd[i]; pick = i; nties = 1; }
                else if (cd[i] == best && rand_below(++nties) == 0) pick = i;
            }
            if (pick < 0) continue;
        }
        if (nc == 0) continue;
        int u = cu[pick], a = col[u], b = cb[pick];
        col[u] = b;
        for (int k = 0; k < d; k++) { int w = adj[u * d + k]; cnt[w * q + a]--; cnt[w * q + b]++; }
        E += cd[pick];
        tabu[(long)u * q + a] = step + 7 + rand_below(10);
    }
    free(cnt); free(tabu); free(cu); free(cb); free(cd);
    return (int)E;
}

/* Direct Deduction, synchronous rounds: at round r, colour every uncoloured vertex whose
 * neighbours coloured by round r-1 display q-1 distinct colours. Fills t[]. Returns T (number of
 * rounds) if everything gets coloured, otherwise -(number of uncoloured vertices). */
int dd_run(int N, int d, int q, const int *adj, const int *col, const unsigned char *hint, int *t) {
    unsigned *seen = calloc(N, sizeof(unsigned));
    int *front = malloc(sizeof(int) * N), *nw = malloc(sizeof(int) * N);
    int nf = 0, ncol = 0, r = 0;
    for (int v = 0; v < N; v++) {
        if (hint[v]) { t[v] = 0; front[nf++] = v; } else t[v] = -1;
    }
    ncol = nf;
    for (int i = 0; i < nf; i++) { int v = front[i]; for (int k = 0; k < d; k++) seen[adj[v * d + k]] |= 1u << col[v]; }
    while (nf > 0) {
        int nn = 0;
        for (int i = 0; i < nf; i++) {
            int v = front[i];
            for (int k = 0; k < d; k++) {
                int w = adj[v * d + k];
                if (t[w] < 0 && __builtin_popcount(seen[w]) >= q - 1) { t[w] = r + 1; nw[nn++] = w; }
            }
        }
        if (nn == 0) break;
        r++;
        for (int i = 0; i < nn; i++) { int w = nw[i]; for (int k = 0; k < d; k++) seen[adj[w * d + k]] |= 1u << col[w]; }
        ncol += nn;
        int *tmp = front; front = nw; nw = tmp; nf = nn;
    }
    free(seen); free(front); free(nw);
    return ncol == N ? r : -(N - ncol);
}

/* Greedy design (paper, Sec. II and App. A.2): start fully revealed, visit vertices in the given
 * order, hide each one and keep it hidden if DD still reconstructs the full colouring.
 * Writes the accepted removals, in order, to seq; returns how many were accepted. */
int greedy(int N, int d, int q, const int *adj, const int *col, const int *order, int *seq) {
    unsigned char *hint = malloc(N);
    int *t = malloc(sizeof(int) * N);
    memset(hint, 1, N);
    int ns = 0;
    for (int i = 0; i < N; i++) {
        int v = order[i];
        hint[v] = 0;
        if (dd_run(N, d, q, adj, col, hint, t) >= 0) seq[ns++] = v;
        else hint[v] = 1;
    }
    free(hint); free(t);
    return ns;
}

/* One step of Min-T hint addition (paper, Sec. IV b): among the candidate hidden vertices, reveal
 * the one whose revelation minimises T. Ties go to the first candidate in the given order.
 * Returns the chosen vertex and writes its T to *bestT. */
int mint_step(int N, int d, int q, const int *adj, const int *col, unsigned char *hint,
              const int *cand, int ncand, int *bestT) {
    int *t = malloc(sizeof(int) * N);
    int best = -1, bT = 1 << 30;
    for (int i = 0; i < ncand; i++) {
        int v = cand[i];
        if (hint[v]) continue;
        hint[v] = 1;
        int T = dd_run(N, d, q, adj, col, hint, t);
        hint[v] = 0;
        if (T >= 0 && T < bT) { bT = T; best = v; }
    }
    free(t);
    *bestT = bT;
    return best;
}

/* Min-T step with an explicit tie-break. tiebreak = 0: first minimiser in the given order (as
 * mint_step); tiebreak = 1: among the minimisers of T, the one with the smallest sum of DD times
 * (a secondary progress measure the paper does not specify). Also reports how many candidates attain
 * the minimum T. Returns the chosen vertex. */
int mint_step2(int N, int d, int q, const int *adj, const int *col, unsigned char *hint,
               const int *cand, int ncand, int tiebreak, int *bestT, int *nties, long *bestS) {
    int *t = malloc(sizeof(int) * N);
    int best = -1, bT = 1 << 30, nt = 0;
    long bS = 1L << 62;
    for (int i = 0; i < ncand; i++) {
        int v = cand[i];
        if (hint[v]) continue;
        hint[v] = 1;
        int T = dd_run(N, d, q, adj, col, hint, t);
        hint[v] = 0;
        if (T < 0) continue;
        long S = 0;
        if (tiebreak == 1 || T <= bT) for (int u = 0; u < N; u++) S += t[u];
        if (T < bT) { bT = T; best = v; bS = S; nt = 1; }
        else if (T == bT) {
            nt++;
            if (tiebreak == 1 && S < bS) { bS = S; best = v; }
        }
    }
    free(t);
    *bestT = bT; *nties = nt; *bestS = bS;
    return best;
}
