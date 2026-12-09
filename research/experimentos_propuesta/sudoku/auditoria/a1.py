import sys, numpy as np
sys.path.insert(0, "/Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/sudoku")
import core, bp
sys.path.insert(0, "/Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/sudoku")
import importlib.util

def naive_dd(A, col, hint, q):
    N = len(col); t = np.where(hint == 1, 0, -1); r = 0
    while True:
        new = []
        for v in range(N):
            if t[v] >= 0: continue
            cs = {col[u] for u in A[v] if t[u] >= 0}
            if len(cs) >= q - 1: new.append(v)
        if not new: break
        r += 1
        for v in new: t[v] = r
    return (r if (t >= 0).all() else -int((t < 0).sum())), t

rng = np.random.default_rng(1)
nchk = 0
for (N, d, q, colr) in [(600, 7, 4, "fall"), (600, 5, 4, "fall"), (600, 7, 4, "random"), (500, 6, 5, "fall")]:
    for s in range(3):
        I = core.Instance(N, d, q, seed=31 + s, coloring=colr)
        seq = I.greedy(np.random.default_rng(s))
        hints = [I.hint_after(seq, len(seq)), I.hint_after(seq, len(seq) // 2),
                 (rng.random(N) < 0.3).astype(np.uint8), (rng.random(N) < 0.6).astype(np.uint8)]
        for h in hints:
            T1, t1 = I.dd(h); T2, t2 = naive_dd(I.A, I.col, h, q)
            if T1 >= 0:
                assert T1 == T2 and np.array_equal(t1, t2), (N, d, q, s)
            else:
                assert T1 == T2 and np.array_equal(np.where(t1 < 0, -1, t1), t2), ("partial", T1, T2)
            nchk += 1
            # greedy minimality: every remaining hint is necessary
        h = I.hint_after(seq, len(seq))
        # greedy invariant: removing any single remaining hint breaks DD
        bad = 0
        for v in np.flatnonzero(h == 1)[:60]:
            h2 = h.copy(); h2[v] = 0
            if I.dd(h2)[0] >= 0: bad += 1
        print(N, d, q, colr, s, "greedy rho", round(h.mean(), 4), "removable remaining hints (of 60)", bad)
print("DD naive == dd_run on", nchk, "cases")
