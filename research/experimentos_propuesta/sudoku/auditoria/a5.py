import sys, numpy as np, functools
from fractions import Fraction
sys.path.insert(0, "/Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/sudoku")
import core, bp
q = 4
I = core.Instance(1000, 7, 4, seed=8)
seq = I.greedy(np.random.default_rng(0)); h = I.hint_after(seq, len(seq)); T, t = I.dd(h)
rev = bp.reverse_index(I.A)
A = [tuple(x) for x in I.A.tolist()]; col = I.col.tolist(); hl = h.tolist()
for r in [4, 9]:
    marg, forced, fc = bp.bp(I.A, I.col, h, q, r - 1, rev)
    unf = np.flatnonzero(~forced); conf = marg[unf].max(1)
    print("r", r, "unforced", len(unf), "conf==1.0 exactly:", int((conf == 1.0).sum()), " conf>1-1e-9:", int((conf > 1 - 1e-9).sum()))
    @functools.lru_cache(None)
    def cnt(u, parent, depth):   # number of colourings of subtree with u = c, for each c (exact ints)
        base = [1] * q
        if hl[u]: base = [1 if c == col[u] else 0 for c in range(q)]
        if depth == 0: return tuple(base)
        out = list(base)
        for w in A[u]:
            if w == parent: continue
            cw = cnt(w, u, depth - 1); tot = sum(cw)
            for c in range(q): out[c] *= (tot - cw[c])
        return tuple(out)
    # pick most confident unforced vertices
    sel = unf[np.argsort(-conf, kind="stable")][:5]
    for v in sel:
        cv = cnt(int(v), -1, r)
        Z = sum(cv); ex = [Fraction(x, Z) for x in cv]
        exmax = max(ex); one_minus = 1 - exmax
        print("   v", v, "bp max", repr(marg[v].max()), "bp argmax", marg[v].argmax(), "exact argmax", int(np.argmax([float(x) for x in ex])), "exact 1-max ~ %.3e" % float(one_minus), "true col", col[v])
    cnt.cache_clear()
