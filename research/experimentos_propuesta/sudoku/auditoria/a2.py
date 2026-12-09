import sys, numpy as np, functools
sys.path.insert(0, "/Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/sudoku")
sys.setrecursionlimit(100000)
import core, bp
exec(open("/Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/sudoku/s2_fibraciones.py").read().split("# ---------- S2a")[1].split("res[\"S2a\"] = []")[0].split("\n",1)[1])  # defines lift
# --- covering check of lift
for s in range(2):
    I = core.Instance(600, 7, 4, seed=5 + s)
    seq = I.greedy(np.random.default_rng(s)); h = I.hint_after(seq, len(seq))
    T, t = I.dd(h)
    for k in [2, 7]:
        L, hl = lift(I, h, k, np.random.default_rng(9 + k))
        ok = True
        for x in range(L.N):
            base_nb = sorted((L.A[x] // k).tolist())
            if base_nb != sorted(I.A[x // k].tolist()): ok = False; break
            for y in L.A[x]:
                if x not in L.A[y]: ok = False
        Tl, tl = L.dd(hl)
        print("lift k", k, "covering", ok, "simple", all(len(set(r)) == 7 for r in L.A.tolist()), "times equal", np.array_equal(tl, np.repeat(t, k)), T, Tl)
# --- independent tree-forcing via explicit recursive supports
SUPC = {}
def tree_support(A, col, h, q, v, r):
    def sup(u, parent, depth):
        key = (u, parent, depth)
        if key in SUPC: return SUPC[key]
        SUPC[key] = res = sup_(u, parent, depth); return res
    def sup_(u, parent, depth):        # support of u in its subtree (excluding parent) of remaining depth
        if h[u]: return frozenset([col[u]])
        allowed = set(range(q))
        if depth > 0:
            for w in A[u]:
                if w == parent: continue
                s = sup(w, u, depth - 1)
                if len(s) == 1: allowed -= s
        return frozenset(allowed)
    if h[v]: return {col[v]}
    allowed = set(range(q))
    for w in A[v]:
        s = sup(w, -1 if False else v, r - 1)
        if len(s) == 1: allowed -= s
    return allowed
mism_bp = mism_t = 0; n = 0
for s in range(2):
    I = core.Instance(300, 7, 4, seed=70 + s)
    seq = I.greedy(np.random.default_rng(s))
    for h in [I.hint_after(seq, len(seq)), I.hint_after(seq, len(seq) - 30)]:
        SUPC.clear(); T, t = I.dd(h); rev = bp.reverse_index(I.A)
        A = [tuple(x) for x in I.A.tolist()]; col = I.col.tolist(); hl = h.tolist()
        for r in list(range(1, 12)) + [T // 2, T - 1, T, T + 1]:
            _, forced, fc = bp.bp(I.A, I.col, h, I.q, r - 1, rev)
            for v in range(I.N):
                S = tree_support(A, col, hl, 4, v, r)
                f = len(S) == 1
                mism_bp += f != forced[v]; mism_t += f != (t[v] <= r); n += 1
                assert col[v] in S
print("tree-forcing pairs", n, "mismatch vs bp", mism_bp, "mismatch vs t<=r", mism_t)
