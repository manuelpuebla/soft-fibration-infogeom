"""S5f -- where are the local-Bayes most confident (unforced) vertices in the DD order?
Compares t_v / T of the top-k most confident unforced vertices with that of all hidden vertices, and
the depth reduction from revealing k CORRECT colours chosen as (a) the k most confident, (b) random,
(c) the k vertices with largest t (latest deduced). Writes results/s5f.json."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import core, bp
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
res = []
for seed in range(3):
    I = core.Instance(4000, 7, 4, seed=8100 + seed)          # same instances as S5e
    rng = np.random.default_rng(seed)
    seq = I.greedy(np.random.default_rng(seed))
    h = I.hint_after(seq, len(seq))
    T, t = I.dd(h)
    rev = bp.reverse_index(I.A)
    hidden = np.flatnonzero(h == 0)
    for r in [4, 16]:
        marg, forced, fc = bp.bp(I.A, I.col, h, I.q, r - 1, rev)
        unf = np.flatnonzero(~forced)
        order = unf[np.argsort(-marg[unf].max(1), kind="stable")]
        for k in [4, 20, 40]:
            sel = order[:k]
            def T_with(nodes):
                s = h.copy(); s[nodes] = 1
                return int(I.dd(s)[0])
            rand_T = [T_with(rng.choice(hidden, k, replace=False)) for _ in range(5)]
            row = dict(seed=seed, T=int(T), r=r, k=k,
                       mean_t_over_T_confident=float(np.mean(t[sel] / T)),
                       mean_t_over_T_hidden=float(np.mean(t[hidden] / T)),
                       T_reveal_confident_true=T_with(sel),
                       T_reveal_random_mean=float(np.mean(rand_T)),
                       T_reveal_latest=T_with(hidden[np.argsort(-t[hidden])][:k]))
            res.append(row)
            print(row, flush=True)
json.dump(res, open(os.path.join(OUT, "s5f.json"), "w"), indent=1)
print("done")
