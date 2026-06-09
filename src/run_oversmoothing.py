"""Fase 5 (c): fine depth sweep -- does the sharpening (e) centroid resist over-smoothing?

  C1 (clean): pure over-smoothing -- inter-fiber separation vs depth T per centroid.
  C2 (noisy, S1): useful depth -- ARI vs T per centroid (denoising rises, over-smoothing falls).

    python src/run_oversmoothing.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from features import make_random_instance
from metrics import fiber_separation
from structural import cluster, messagepass

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
CENS = ["arithmetic", "geometric", "fisher_rao"]


def _K(i):
    return len(set(i.phi.values()))


def _nodes_truth(i):
    ns = list(i.G.nodes)
    return ns, [i.phi[v] for v in ns]


def main():
    os.makedirs(OUT, exist_ok=True)
    seeds, TMAX = range(25), 12
    rows = []

    # C1 -- pure over-smoothing: clean features, separation vs T
    for cen in CENS:
        sep = [[] for _ in range(TMAX + 1)]
        for s in seeds:
            inst = make_random_instance(5, 0.4, d=5, sigma=0.0, seed=s,
                                        fiber_size_range=(3, 8), noise_model="additive",
                                        intra_fiber_m=0)
            _, hist = messagepass(inst.G, inst.clean, agg_centroid=cen, n_rounds=TMAX,
                                  return_history=True)
            for t in range(TMAX + 1):
                sep[t].append(fiber_separation(hist[t], inst.phi, "kl"))
        for t in range(TMAX + 1):
            rows.append(dict(regime="clean", centroid=cen, round=t,
                             separation=float(np.mean(sep[t])), ari=np.nan))

    # C2 -- depth under realistic noisy message-passing: S2 (noise per round), ARI vs T
    for cen in CENS:
        ari = [[] for _ in range(TMAX + 1)]
        sep = [[] for _ in range(TMAX + 1)]
        for s in seeds:
            inst = make_random_instance(5, 0.4, d=5, sigma=0.0, seed=s,
                                        fiber_size_range=(5, 13), noise_model="additive",
                                        intra_fiber_m=4)
            nodes, truth = _nodes_truth(inst)
            _, hist = messagepass(inst.G, inst.clean, agg_centroid=cen, n_rounds=TMAX,
                                  round_noise=(0.12, "additive"),
                                  rng=np.random.default_rng(5000 + s), return_history=True)
            for t in range(TMAX + 1):
                col = cluster(hist[t], nodes, cluster_div="kl", n_clusters=_K(inst))
                ari[t].append(adjusted_rand_score(truth, [col[v] for v in nodes]))
                sep[t].append(fiber_separation(hist[t], inst.phi, "kl"))
        for t in range(TMAX + 1):
            rows.append(dict(regime="noisy", centroid=cen, round=t,
                             separation=float(np.mean(sep[t])), ari=float(np.mean(ari[t]))))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "oversmoothing.csv"), index=False)

    print("== (c) profundidad útil (noisy): pico de ARI por centroide ==")
    for cen in CENS:
        d = df[(df.regime == "noisy") & (df.centroid == cen)].sort_values("round")
        best = d.loc[d.ari.idxmax()]
        last = d[d["round"] == TMAX].ari.iloc[0]
        print(f"  {cen:11s}: pico ARI={best.ari:.3f} en T={int(best['round'])} | ARI(T={TMAX})={last:.3f}")

    print("\n== (c) over-smoothing puro (clean): separación inter-fibra normalizada vs T ==")
    print(f"{'T':>3s} " + " ".join(f"{c[:6]:>7s}" for c in CENS))
    for t in (0, 1, 2, 4, 8, 12):
        vals = []
        for cen in CENS:
            d = df[(df.regime == "clean") & (df.centroid == cen)].sort_values("round")
            s0 = d[d["round"] == 0].separation.iloc[0]
            st = d[d["round"] == t].separation.iloc[0]
            vals.append(st / s0 if s0 > 0 else 0.0)
        print(f"{t:>3d} " + " ".join(f"{v:7.3f}" for v in vals))

    from plots import plot_depth
    print("\nfig:", plot_depth(df))


if __name__ == "__main__":
    main()
