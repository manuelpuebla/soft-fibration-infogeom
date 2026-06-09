"""H7.4: is the 'L2 wins' result a CONFOUND of the clustering algorithm? Compare the
distance-only agglomerative-average (Fases 4-6) vs centroid-based Bregman/Fisher k-means,
for L2/KL/Fisher, in (A) the few-fibers regime where info-geom won, and (B,C) the real
high-K regime where L2 won. If KL/Fisher catch up to / beat L2 under k-means, H7.4a holds.

    python src/run_algo.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from clustering import kmeans_div
from features import make_random_instance
from realdata import real_instance
from structural import cluster

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
GEOMS = ["l2", "kl", "fisher_rao"]


def _ari_agglo(noisy, nodes, truth, K, g):
    col = cluster(noisy, nodes, cluster_div=g, n_clusters=K)
    return adjusted_rand_score(truth, [col[v] for v in nodes])


def _ari_kmeans(X, truth, K, g, rng):
    return adjusted_rand_score(truth, kmeans_div(X, K, g, rng=rng, n_init=4, max_iter=40))


def _block(label, instances):
    rows = []
    for g in GEOMS:
        agg, km = [], []
        for s, inst in enumerate(instances):
            nodes = list(inst.G.nodes)
            truth = [inst.phi[v] for v in nodes]
            K = len(set(truth))
            X = np.array([inst.noisy[v] for v in nodes])
            agg.append(_ari_agglo(inst.noisy, nodes, truth, K, g))
            km.append(_ari_kmeans(X, truth, K, g, np.random.default_rng(500 + s)))
        rows.append(dict(regime=label, geom=g, agglo=float(np.mean(agg)), kmeans=float(np.mean(km))))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    seeds = range(12)
    rows = []
    rows += _block("A: pocas fibras (random K~5, σ=0.3)",
                   [make_random_instance(6, 0.35, d=5, sigma=0.3, seed=s, fiber_size_range=(2, 7))
                    for s in seeds])
    for name in ("les_miserables", "karate"):
        rows += _block(f"{name} (K alto, σ=0.05)",
                       [real_instance(name, d=20, sigma=0.05, seed=s) for s in seeds])

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "algo.csv"), index=False)
    print("== H7.4: agglomerative (distancia-only) vs Bregman/Fisher k-means (centroide) ==")
    for reg in df.regime.unique():
        d = df[df.regime == reg]
        a = {r.geom: r.agglo for r in d.itertuples()}
        k = {r.geom: r.kmeans for r in d.itertuples()}
        print(f"\n  {reg}")
        print(f"    agglo : L2={a['l2']:.3f}  KL={a['kl']:.3f}  FR={a['fisher_rao']:.3f}"
              f"   (gana {max(a, key=a.get)})")
        print(f"    kmeans: L2={k['l2']:.3f}  KL={k['kl']:.3f}  FR={k['fisher_rao']:.3f}"
              f"   (gana {max(k, key=k.get)})")


if __name__ == "__main__":
    main()
