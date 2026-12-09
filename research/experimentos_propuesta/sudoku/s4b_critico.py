"""S4b (audit fix): share of deduced vertices with exactly one critical COLOUR (a colour whose earliest
provider arrives in round t_v - 1), split into t_v = 1 (trivially 3 critical colours, all hints) and
t_v >= 2. Same instance seeds as s4_composicion.py. Writes results/s4b.json."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import core
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
res = []
for rho_name, rho in [("min", None), ("0.22", 0.22), ("0.26", 0.26)]:
    for N in [2000, 8000, 32000]:
        for seed in range(2):
            I = core.Instance(N, 7, 4, seed=4000 + 10 * N + seed)
            seq = I.greedy(np.random.default_rng(seed))
            h = I.hint_after(seq, len(seq)) if rho is None else I.hint_at_density(seq, rho)
            T, t = I.dd(h)
            A, col = I.A, I.col
            tn = np.where(col[A][:, :, None] == np.arange(4)[None, None, :], t[A][:, :, None], 10**9).min(1)
            tn[np.arange(N), col] = -1                      # own colour excluded
            crit = (tn == (t - 1)[:, None]).sum(1)
            d1, d2 = t == 1, t >= 2
            row = dict(rho=rho_name, N=N, seed=seed, T=int(T),
                       one_crit_all=float(np.mean(crit[t >= 1] == 1)),
                       one_crit_t_ge2=float(np.mean(crit[d2] == 1)),
                       frac_t1=float(np.mean(d1[t >= 1])))
            res.append(row); print(row, flush=True)
json.dump(res, open(os.path.join(OUT, "s4b.json"), "w"), indent=1)
print("done")
