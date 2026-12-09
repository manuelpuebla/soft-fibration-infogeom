import sys, numpy as np, math
sys.path.insert(0, "/Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/sudoku")
import core, bp
src = open("/Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/sudoku/s5_localidad.py").read()
exec(src[src.index("def check_certificate"):src.index("for N in [2000")])
# --- certificate negative control: non-forcing hint set
I = core.Instance(1000, 7, 4, seed=3)
seq = I.greedy(np.random.default_rng(0)); h = I.hint_after(seq, len(seq)); T, t = I.dd(h)
acc = 0; tried = 0
for v in np.flatnonzero(h == 1)[:40]:
    h2 = h.copy(); h2[v] = 0
    assert I.dd(h2)[0] < 0
    for tv in list(range(1, T + 3)):
        t2 = t.copy(); t2[v] = tv
        tried += 1; acc += check_certificate(I, h2, I.col.copy(), t2)
    # also: DD-on-h2 partial times + huge time for undeduced
    T3, t3 = I.dd(h2); t3 = np.where(t3 < 0, 10**6, t3)
    tried += 1; acc += check_certificate(I, h2, I.col.copy(), t3)
print("non-forcing hint sets: accepted", acc, "of", tried)
# inflated times pass (valid certs, non-canonical)
print("2t accepted:", check_certificate(I, h, I.col.copy(), 2 * t), " T claimed", (2*t).max())
# --- S4 critical restricted to t>=2, and D with D-optimal providers
I = core.Instance(8000, 7, 4, seed=4000 + 10 * 8000)
seq = I.greedy(np.random.default_rng(0)); h = I.hint_after(seq, len(seq)); T, t = I.dd(h)
A, col, q = I.A, I.col, 4
crit = np.zeros(I.N, int); Dopt = np.zeros(I.N, int)
for v in np.argsort(t, kind="stable"):
    if t[v] == 0: continue
    nb = A[v]; ec = []; dd = []
    for c in range(q):
        if c == col[v]: continue
        us = nb[(col[nb] == c) & (t[nb] < t[v])]
        ec.append(t[us].min()); dd.append(Dopt[us].min())
    crit[v] = sum(1 for x in ec if x == t[v] - 1)
    Dopt[v] = 1 + max(dd)
ded = t > 0; deep = t >= 2
print("T", T, "crit==1 among deduced", round(np.mean(crit[ded] == 1), 4), "among t>=2", round(np.mean(crit[deep] == 1), 4),
      "t==1 frac of deduced", round(np.mean(t[ded] == 1), 4))
print("max over v of (1+max_c min_provider D) without chains =", Dopt.max(), "(should equal T)")
