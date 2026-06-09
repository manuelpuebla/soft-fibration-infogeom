"""Fase 5 consolidation: the rescue (a) and the fidelity-vs-separability decoupling (b).

    python src/run_structural.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from features import make_random_instance
from metrics import embedding_bias_by_round
from structural import MATCHED, MISMATCHED, cluster, messagepass, recover

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
F = lambda x: f"{x:.3f}"


def _K(i):
    return len(set(i.phi.values()))


def _nodes_truth(i):
    ns = list(i.G.nodes)
    return ns, [i.phi[v] for v in ns]


def _ari_by_round(inst, agg_centroid, cluster_div, nr, sigma, noise, rng):
    _, hist = messagepass(inst.G, inst.clean, agg_centroid=agg_centroid, n_rounds=nr,
                          round_noise=(sigma, noise), rng=rng, return_history=True)
    nodes, truth = _nodes_truth(inst)
    return [adjusted_rand_score(truth, [cluster(hist[t], nodes, cluster_div=cluster_div,
                                                n_clusters=_K(inst))[v] for v in nodes])
            for t in range(nr + 1)]


def main():
    os.makedirs(OUT, exist_ok=True)
    seeds = range(30)

    # --- (a) the rescue: ARI vs n_rounds, weak pooling (m=0) vs strong (m=8), S1 ---
    print("== (a) El grafo rescata: ARI vs n_rounds (S1, sigma=0.5, ruido additive) ==")
    print(f"{'m':>2s}  {'nr=0':>6s} {'nr=1':>6s} {'nr=2':>6s} {'nr=3':>6s}")
    for m in (0, 8):
        out = []
        for nr in (0, 1, 2, 3):
            aris = []
            for s in seeds:
                inst = make_random_instance(5, 0.4, d=5, sigma=0.5, seed=s,
                                            fiber_size_range=(max(m + 1, 2), max(m + 1, 2) + 8),
                                            noise_model="additive", intra_fiber_m=m)
                nodes, truth = _nodes_truth(inst)
                col = recover(inst.G, inst.noisy, agg_centroid="arithmetic", cluster_div="kl",
                              n_rounds=nr, n_clusters=_K(inst))
                aris.append(adjusted_rand_score(truth, [col[v] for v in nodes]))
            out.append(np.mean(aris))
        print(f"{m:>2d}  " + " ".join(f"{x:6.3f}" for x in out))

    # --- (b) decoupling: fidelity (bias) vs separability (ARI), additive (interior), S2 ---
    noise, sigma, M, NR = "additive", 0.12, 4, 5
    bias = {"matched": [[] for _ in range(NR + 1)], "mismatch": [[] for _ in range(NR + 1)]}
    aris = {k: [[] for _ in range(NR + 1)] for k in ("matched", "mismatch", "L2")}
    for s in seeds:
        inst = make_random_instance(5, 0.4, d=5, sigma=0.0, seed=s, fiber_size_range=(M + 1, M + 9),
                                    noise_model=noise, intra_fiber_m=M)
        for role, cen in (("matched", MATCHED[noise]), ("mismatch", MISMATCHED[noise])):
            for t, r in enumerate(embedding_bias_by_round(inst, cen, NR, setting="S2",
                                  round_sigma=sigma, round_model=noise,
                                  rng=np.random.default_rng(7000 + s))):
                bias[role][t].append(r["bias"])
            for t, a in enumerate(_ari_by_round(inst, cen, "kl", NR, sigma, noise,
                                  np.random.default_rng(7000 + s))):
                aris[role][t].append(a)
        for t, a in enumerate(_ari_by_round(inst, "arithmetic", "l2", NR, sigma, noise,
                              np.random.default_rng(7000 + s))):
            aris["L2"][t].append(a)

    rows = []
    for t in range(NR + 1):
        for role in ("matched", "mismatch"):
            rows.append(dict(round=t, condition=role, bias=float(np.mean(bias[role][t])),
                             ari=float(np.mean(aris[role][t]))))
        rows.append(dict(round=t, condition="L2", bias=np.nan, ari=float(np.mean(aris["L2"][t]))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "decoupling.csv"), index=False)
    print("\n== (b) Desacople fidelidad (sesgo) vs separabilidad (ARI) -- additive interior, S2 ==")
    print(df.to_string(index=False, float_format=F))

    from plots import plot_decoupling
    print("\nfig:", plot_decoupling(df))


if __name__ == "__main__":
    main()
