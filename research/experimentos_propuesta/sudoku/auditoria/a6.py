import sys, numpy as np
sys.path.insert(0, "/Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/sudoku")
import core, bp
# S5e-like instance: how many unforced vertices tie at float conf == 1.0, and their accuracy
for seed in range(2):
    I = core.Instance(4000, 7, 4, seed=8100 + seed)
    seq = I.greedy(np.random.default_rng(seed)); h = I.hint_after(seq, len(seq))
    rev = bp.reverse_index(I.A)
    for r in [4, 16]:
        marg, forced, fc = bp.bp(I.A, I.col, h, 4, r - 1, rev)
        unf = np.flatnonzero(~forced); conf = marg[unf].max(1)
        sat = unf[conf == 1.0]
        print(seed, "r", r, "unforced", len(unf), "conf==1.0 (float-saturated, tie-broken by index):", len(sat),
              "acc of saturated:", round(float(np.mean(fc[sat] == I.col[sat])), 3) if len(sat) else None)
