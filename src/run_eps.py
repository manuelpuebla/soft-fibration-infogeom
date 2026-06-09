"""Fase 6 (H6.6): robustness to the eps threshold WITHOUT oracle K.

Cluster noisy per-fiber distributions by an eps threshold (AgglomerativeClustering,
distance_threshold, no n_clusters), sweeping eps normalized by each divergence's median
pairwise distance (so windows are comparable). Question: do KL / Fisher-Rao give a wider
eps-window of good recovery than L2 (more forgiving to eps mis-specification)?

    python src/run_eps.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from divergences import DIVERGENCES
from features import make_random_instance
from structural import _pairwise_sym

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
DIVS = ["l2", "kl", "fisher_rao"]


def _cluster_eps(D, eps):
    m = AgglomerativeClustering(n_clusters=None, distance_threshold=eps,
                               metric="precomputed", linkage="average")
    return m.fit_predict(D)


def main():
    os.makedirs(OUT, exist_ok=True)
    seeds, sigma, noise = range(25), 0.06, "additive"
    eps_rel = np.logspace(np.log10(0.05), np.log10(4.0), 30)
    rows = []
    for dname in DIVS:
        div = DIVERGENCES[dname]
        for er in eps_rel:
            aris = []
            for s in seeds:
                inst = make_random_instance(5, 0.4, d=5, sigma=sigma, seed=s,
                                            fiber_size_range=(4, 10), noise_model=noise)
                nodes = list(inst.G.nodes)
                truth = [inst.phi[v] for v in nodes]
                X = np.array([inst.noisy[v] for v in nodes])
                D = _pairwise_sym(div, X)
                med = np.median(D[np.triu_indices_from(D, 1)])
                labels = _cluster_eps(D, er * med)
                aris.append(adjusted_rand_score(truth, labels))
            rows.append(dict(div=dname, eps_rel=float(er), ari=float(np.mean(aris))))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "eps.csv"), index=False)
    print(f"== Fase 6 (H6.6): robustez a eps sin oraculo ({noise} sigma={sigma}) ==")
    print(f"{'div':>11s}  {'pico ARI':>9s}  {'ventana(ARI>=0.5) factor x':>26s}")
    for dname in DIVS:
        d = df[df["div"] == dname]
        peak = d.ari.max()
        good = d[d.ari >= 0.5]["eps_rel"]
        width = (good.max() / good.min()) if len(good) > 1 else (1.0 if len(good) == 1 else 0.0)
        print(f"{dname:>11s}  {peak:9.3f}  {width:24.1f}x")

    from plots import plot_eps
    print("\nfig:", plot_eps(df))


if __name__ == "__main__":
    main()
