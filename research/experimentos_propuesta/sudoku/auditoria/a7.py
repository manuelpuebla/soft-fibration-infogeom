import sys, numpy as np
sys.path.insert(0, "/Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/sudoku")
import core, bp
I = core.Instance(4000, 7, 4, seed=8100)
seq = I.greedy(np.random.default_rng(0)); h = I.hint_after(seq, len(seq))
rev = bp.reverse_index(I.A)
marg, forced, fc = bp.bp(I.A, I.col, h, 4, 15, rev)
unf = np.flatnonzero(~forced); conf = marg[unf].max(1)
o = np.argsort(-conf)
print("top-40 1-conf:", ["%.1e" % (1 - c) for c in conf[o[:40:4]]])
print("n with 1-conf<1e-6:", int((1-conf < 1e-6).sum()), " acc of those:", float(np.mean(fc[unf[o]][:int((1-conf<1e-6).sum())] == I.col[unf[o]][:int((1-conf<1e-6).sum())])))
