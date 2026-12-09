"""S3 -- information geometry: which intermediate states carry 'equivalent information'?

Fact (no experiment needed): every state on any path (hints plus correctly revealed colours) of a
DD-solvable instance has H(colouring | state) = 0, so Shannon information cannot tell them apart.
Experiment: build many states with the SAME number of revealed vertices, chosen by different
procedures (DD-first prefix, random, latest-deduced, mixtures, windows of the DD order, Min-T), measure
their remaining DD depth T_S, and ask whether cheap 'bounded-observer' information measures rank them:
  AC   : sum over hidden v of log2 |colours not shown by revealed neighbours|   (one round)
  BP-k : marginal entropy (bits) of k-iteration BP and cross-entropy of the truth under it
Spearman correlation between each measure and T_S, per count level. Writes results/s3.json.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
import core, bp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
N, d, q = 4000, 7, 4
res = {"instances": []}


def ac_entropy(I, s):
    rev_cols = np.where(s[I.A] == 1, I.col[I.A], -1)
    seen = np.zeros((I.N, q), dtype=bool)
    rows = np.repeat(np.arange(I.N), d)
    m = rev_cols.ravel() >= 0
    seen[rows[m], rev_cols.ravel()[m]] = True
    dom = q - seen.sum(1)
    return float(np.log2(dom[s == 0]).sum())


def measures(I, s, rev):
    out = {"AC_bits": ac_entropy(I, s)}
    for k in [2, 8, 32]:
        marg, forced, fc = bp.bp(I.A, I.col, s, q, k, rev)
        hid = s == 0
        out[f"BP{k}_H_bits"] = float(bp.entropy_bits(marg[hid]).sum())
        out[f"BP{k}_xent_bits"] = float(-np.log2(np.maximum(marg[hid, I.col[hid]], 1e-300)).sum())
        out[f"BP{k}_acc_unforced"] = float((fc == I.col)[hid & ~forced].mean()) if (hid & ~forced).any() else 1.0
    return out


for seed in range(3):
    I = core.Instance(N, d, q, seed=900 + seed)
    rng = np.random.default_rng(seed)
    seq = I.greedy(rng)
    h0 = I.hint_after(seq, len(seq))
    T0, t0 = I.dd(h0)
    rev = bp.reverse_index(I.A)
    hidden = np.flatnonzero(h0 == 0)
    by_t = hidden[np.argsort(t0[hidden], kind="stable")]       # DD order
    inst = dict(seed=seed, rho0=float(h0.mean()), T0=int(T0), levels={})
    # Min-T path, recorded at the count levels
    levels = [40, 120]
    mint_states = {}
    hm = h0.copy()
    for step in range(1, max(levels) + 1):
        v, _ = I.mint_step(hm, rng)
        hm[v] = 1
        if step in levels:
            mint_states[step] = hm.copy()
    for m in levels:
        states = []

        def add(name, nodes):
            s = h0.copy(); s[nodes] = 1
            states.append((name, s))
        add("ddfirst", by_t[:m])
        add("latest", by_t[-m:])
        for a in np.linspace(0, len(by_t) - m, 8).astype(int):
            add(f"window@{a}", by_t[a:a + m])
        for r in range(12):
            add("random", rng.choice(hidden, m, replace=False))
        for f in [0.25, 0.5, 0.75]:
            for r in range(4):
                k = int(f * m)
                add(f"mix_latest{f}", np.concatenate([by_t[-k:], rng.choice(by_t[:-k], m - k, replace=False)]))
        states.append(("minT", mint_states[m]))
        rows = []
        for name, s in states:
            T, _ = I.dd(s)
            assert T >= 0
            rows.append(dict(name=name, T=int(T), **measures(I, s, rev)))
        Ts = np.array([r["T"] for r in rows])
        corr = {}
        for key in rows[0]:
            if key in ("name", "T"):
                continue
            vals = np.array([r[key] for r in rows])
            rho_s, p = spearmanr(vals, Ts)
            corr[key] = dict(spearman=float(rho_s), p=float(p))
        inst["levels"][m] = dict(states=rows, spearman_vs_T=corr,
                                 T_range=[int(Ts.min()), int(Ts.max())])
        print("seed", seed, "m", m, "T0", T0, "T range", Ts.min(), Ts.max(),
              {k: round(v["spearman"], 2) for k, v in corr.items()},
              {nm: int(np.mean([r["T"] for r in rows if r["name"] == nm])) for nm in ["ddfirst", "latest", "random", "minT"]},
              flush=True)
    res["instances"].append(inst)

json.dump(res, open(os.path.join(OUT, "s3.json"), "w"), indent=1)
print("done")
