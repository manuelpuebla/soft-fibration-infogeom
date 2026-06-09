"""Fase 6 headline (H6.1/H6.2): trace the fidelity<->separability Pareto frontier with
the alpha-centroid (power mean). For each alpha: fidelity = embedding bias to the
noiseless trajectory; separability = recovery ARI. Realistic depth T=4, S2.

    python src/run_alpha.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

from divergences import power_centroid
from features import make_random_instance
from metrics import bregman_information, embedding_bias_by_round
from structural import cluster, messagepass

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
A_GRID = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
SIGMA = {"additive": 0.12, "logit": 0.5}   # per-noise scale (different coordinate systems)


def _K(i):
    return len(set(i.phi.values()))


def main():
    os.makedirs(OUT, exist_ok=True)
    seeds, T, M = range(25), 4, 4
    rows = []
    for noise in ("additive", "logit"):
        sg = SIGMA[noise]
        for a in A_GRID:
            cen = power_centroid(a)
            biases, aris, ratios = [], [], []
            for s in seeds:
                inst = make_random_instance(5, 0.4, d=5, sigma=0.0, seed=s,
                                            fiber_size_range=(M + 1, M + 9),
                                            noise_model=noise, intra_fiber_m=M)
                nodes = list(inst.G.nodes)
                truth = [inst.phi[v] for v in nodes]
                biases.append(embedding_bias_by_round(inst, cen, T, setting="S2",
                              round_sigma=sg, round_model=noise,
                              rng=np.random.default_rng(9000 + s))[-1]["bias"])
                emb = messagepass(inst.G, inst.clean, agg_centroid=cen, n_rounds=T,
                                  round_noise=(sg, noise), rng=np.random.default_rng(9000 + s))
                col = cluster(emb, nodes, cluster_div="kl", n_clusters=_K(inst))
                aris.append(adjusted_rand_score(truth, [col[v] for v in nodes]))
                ratios.append(bregman_information(emb, inst.phi, "kl")["ratio"])
            rows.append(dict(noise=noise, a=a, bias=float(np.mean(biases)),
                             ari=float(np.mean(aris)), ratio=float(np.mean(ratios))))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "alpha.csv"), index=False)
    print("== Fase 6 (H6.1/H6.2): frontera por alpha (T=4, S2) ==")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    for noise in ("additive", "logit"):
        d = df[df.noise == noise]
        a_rec = d.loc[d.ari.idxmax(), "a"]
        a_fid = d.loc[d.bias.idxmin(), "a"]
        print(f"  {noise:9s}: a*(recuperación)={a_rec:g}  vs  a(fidelidad)={a_fid:g}")

    print("\n== Fase 6 (H6.3): ¿el ratio between/within de Bregman predice el ARI? ==")
    for noise in ("additive", "logit"):
        d = df[df.noise == noise]
        rho, p = spearmanr(d["ratio"], d["ari"])
        print(f"  {noise:9s}: Spearman(ratio, ARI) = {rho:+.3f}  (p={p:.1e})")

    from plots import plot_bregman_anova, plot_pareto
    print("\nfigs:", plot_pareto(df), plot_bregman_anova(df))


if __name__ == "__main__":
    main()
