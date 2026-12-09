"""ctypes wrapper around sudoku_core.c plus instance helpers.

Instance = random d-regular graph with a planted proper q-colouring (paper, App. A.1), optionally
repaired into a fall colouring by local search, and a hint set produced by the paper's greedy
procedure. Everything is seeded and reproducible.
"""
import ctypes, os, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "libsudoku.dylib")
SRC = os.path.join(HERE, "sudoku_core.c")
if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC):
    subprocess.check_call(["cc", "-O3", "-shared", "-fPIC", "-o", LIB, SRC])
_lib = ctypes.CDLL(LIB)

_i = ctypes.c_int
_p = np.ctypeslib.ndpointer
I32 = _p(dtype=np.int32, flags="C_CONTIGUOUS")
U8 = _p(dtype=np.uint8, flags="C_CONTIGUOUS")
_lib.gen_planted.argtypes = [_i, _i, _i, ctypes.c_uint64, I32, I32, _i]
_lib.gen_planted.restype = _i
_lib.fall_repair.argtypes = [_i, _i, _i, I32, I32, ctypes.c_uint64, ctypes.c_long]
_lib.fall_repair.restype = _i
_lib.dd_run.argtypes = [_i, _i, _i, I32, I32, U8, I32]
_lib.dd_run.restype = _i
_lib.greedy.argtypes = [_i, _i, _i, I32, I32, I32, I32]
_lib.greedy.restype = _i
_lib.mint_step.argtypes = [_i, _i, _i, I32, I32, U8, I32, _i, ctypes.POINTER(_i)]
_lib.mint_step.restype = _i
_lib.mint_step2.argtypes = [_i, _i, _i, I32, I32, U8, I32, _i, _i, ctypes.POINTER(_i), ctypes.POINTER(_i), ctypes.POINTER(ctypes.c_long)]
_lib.mint_step2.restype = _i


def planted_fall(N, d, q, seed, max_fix=200000):
    """Planted proper *fall* colouring with equal colour classes.

    Each vertex of colour a draws how many neighbours it has of each other colour from the
    multinomial(d; uniform over the q-1 other colours) conditioned on every count being >= 1
    (that is the fall condition). Counts are then balanced between classes (the number of a->b
    half-edges must equal the number of b->a half-edges) by resampling single vertices, and the
    half-edges of each colour pair are matched uniformly at random, with swaps to remove
    multi-edges. Self-loops cannot occur (endpoints have different colours).
    This is a planted ensemble, not the paper's (uniform random graph + fall colouring found by
    reinforced BP); see the report for the comparison of the resulting greedy densities.
    """
    assert N % q == 0
    rng = np.random.default_rng(seed)
    col = np.repeat(np.arange(q), N // q)
    rng.shuffle(col)
    others = [np.array([c for c in range(q) if c != a]) for a in range(q)]

    def draw_spec():
        while True:
            n = rng.multinomial(d, np.full(q - 1, 1.0 / (q - 1)))
            if np.all(n >= 1):
                return n

    spec = np.zeros((N, q), dtype=np.int64)          # spec[v, b] = neighbours of colour b
    for v in range(N):
        spec[v, others[col[v]]] = draw_spec()
    H = np.zeros((q, q), dtype=np.int64)             # H[a, b] = half-edges from class a to class b
    for a in range(q):
        H[a] = spec[col == a].sum(0)
    imb = lambda H: int(np.abs(H - H.T).sum())
    D = imb(H)
    it = 0
    while D > 0:
        it += 1
        if it > max_fix:
            raise RuntimeError("could not balance colour-pair half-edges")
        v = rng.integers(N)
        a = col[v]
        new = np.zeros(q, dtype=np.int64)
        new[others[a]] = draw_spec()
        H2 = H.copy()
        H2[a] += new - spec[v]
        D2 = imb(H2)
        if D2 <= D:
            spec[v], H, D = new, H2, D2
    adj = [[] for _ in range(N)]
    for a in range(q):
        for b in range(a + 1, q):
            La = np.repeat(np.flatnonzero(col == a), spec[col == a, b])
            Lb = np.repeat(np.flatnonzero(col == b), spec[col == b, a])
            assert len(La) == len(Lb)
            rng.shuffle(Lb)
            for _ in range(10000):
                key = La * N + Lb
                _, first = np.unique(key, return_index=True)
                dup = np.setdiff1d(np.arange(len(La)), first)
                if len(dup) == 0:
                    break
                for i in dup:                        # swap partner with a random position
                    j = rng.integers(len(Lb))
                    Lb[i], Lb[j] = Lb[j], Lb[i]
            else:
                raise RuntimeError("could not remove multi-edges")
            for u, w in zip(La.tolist(), Lb.tolist()):
                adj[u].append(w)
                adj[w].append(u)
    A = np.array(adj, dtype=np.int32)
    assert A.shape == (N, d)
    perm = rng.permutation(d)                         # neighbour order carries no information
    return np.ascontiguousarray(A[:, perm]).ravel(), col.astype(np.int32)


class Instance:
    def __init__(self, N, d, q, seed, coloring="fall"):
        """coloring='fall': planted fall colouring (planted_fall);
        coloring='random': the paper's planted random proper colouring (App. A.1)."""
        self.N, self.d, self.q, self.seed, self.coloring = N, d, q, seed, coloring
        if coloring == "fall":
            self.adj, self.col = planted_fall(N, d, q, seed)
            self.fall = True
        elif coloring == "random":
            self.adj = np.zeros(N * d, dtype=np.int32)
            self.col = np.zeros(N, dtype=np.int32)
            if _lib.gen_planted(N, d, q, seed, self.adj, self.col, 200) < 0:
                raise RuntimeError("planted graph generation failed")
            self.fall = False
        else:
            raise ValueError(coloring)
        self.A = self.adj.reshape(N, d)
        self.check()

    def check(self):
        A, c = self.A, self.col
        assert np.all(c[A] != c[:, None]), "colouring not proper"
        for v in range(self.N):                      # simple graph, symmetric
            row = A[v]
            assert len(set(row.tolist())) == self.d and v not in row
        nb = np.zeros((self.N, self.q), dtype=bool)
        nb[np.repeat(np.arange(self.N), self.d), c[A].ravel()] = True
        self.is_fall_vertex = nb.sum(1) == self.q - 1
        if self.fall:
            assert self.is_fall_vertex.all()

    def dd(self, hint):
        t = np.empty(self.N, dtype=np.int32)
        T = _lib.dd_run(self.N, self.d, self.q, self.adj, self.col, np.ascontiguousarray(hint, dtype=np.uint8), t)
        return T, t

    def greedy(self, rng):
        order = rng.permutation(self.N).astype(np.int32)
        seq = np.empty(self.N, dtype=np.int32)
        n = _lib.greedy(self.N, self.d, self.q, self.adj, self.col, order, seq)
        return seq[:n].copy()

    def hint_after(self, seq, k):
        """Hint set after the first k accepted greedy removals."""
        h = np.ones(self.N, dtype=np.uint8)
        h[seq[:k]] = 0
        return h

    def hint_at_density(self, seq, rho):
        """Stop the greedy procedure at target density rho; None if not reached."""
        k = self.N - int(round(rho * self.N))
        if k > len(seq):
            return None
        return self.hint_after(seq, k)

    def add_random(self, hint, n_add, rng):
        h = hint.copy()
        hidden = np.flatnonzero(h == 0)
        h[rng.choice(hidden, size=n_add, replace=False)] = 1
        return h

    def mint_step(self, hint, rng):
        hidden = np.flatnonzero(hint == 0).astype(np.int32)
        cand = rng.permutation(hidden).astype(np.int32)
        bT = _i(0)
        v = _lib.mint_step(self.N, self.d, self.q, self.adj, self.col, hint, cand, len(cand), ctypes.byref(bT))
        return v, bT.value


def mint_step2(I, hint, rng, tiebreak):
    """Min-T step with tie-break 0 (first in random order) or 1 (smallest sum of DD times).
    Returns (vertex, T, number of candidates attaining the minimum T)."""
    hidden = np.flatnonzero(hint == 0).astype(np.int32)
    cand = rng.permutation(hidden).astype(np.int32)
    bT, nt, bS = _i(0), _i(0), ctypes.c_long(0)
    v = _lib.mint_step2(I.N, I.d, I.q, I.adj, I.col, hint, cand, len(cand), tiebreak,
                        ctypes.byref(bT), ctypes.byref(nt), ctypes.byref(bS))
    return v, bT.value, nt.value


def seriality(t):
    T = t.max()
    return 0.0 if T == 0 else float(np.mean(t / T))
