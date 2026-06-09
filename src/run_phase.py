"""H7.7: la frontera de fase L2 vs info-geom en coordenadas OBSERVABLES (no K, que no se
conoce). Barre #fibras (K) y dimensión d a oráculo; mide gap = ARI(KL) − ARI(L2). Hipótesis
H7.7a: el cruce (gap=0) lo gobierna el cociente d/K (apiñamiento) -> info-geom gana a d/K
alto (fibras separadas), L2 gana a d/K bajo (apiñadas).

    python src/run_phase.py
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from features import make_random_instance  # noqa: E402
from structural import cluster  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    os.makedirs(OUT, exist_ok=True)
    Ks, ds, sigma, seeds = [5, 8, 12, 16, 24], [3, 5, 8, 15, 30], 0.3, range(12)
    rows = []
    for K in Ks:
        for d in ds:
            l2, kl = [], []
            for s in seeds:
                inst = make_random_instance(K, 0.4, d=d, sigma=sigma, seed=s,
                                            fiber_size_range=(2, 7))
                nodes = list(inst.G.nodes)
                truth = [inst.phi[v] for v in nodes]
                Kt = len(set(truth))
                for g, acc in (("l2", l2), ("kl", kl)):
                    col = cluster(inst.noisy, nodes, cluster_div=g, n_clusters=Kt)
                    acc.append(adjusted_rand_score(truth, [col[v] for v in nodes]))
            rows.append(dict(K=K, d=d, dK=d / K, ari_l2=float(np.mean(l2)),
                             ari_kl=float(np.mean(kl)), gap=float(np.mean(kl) - np.mean(l2))))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "phase.csv"), index=False)
    print("== H7.7: gap = ARI(KL) − ARI(L2) por (K, d) -- ¿colapsa en d/K? ==")
    print(df.sort_values("dK").to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    d2 = df.sort_values("dK")
    sc = ax.scatter(d2["dK"], d2["gap"], c=d2["K"], cmap="viridis", s=60)
    ax.axhline(0, ls="--", c="k", alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlabel("d / K  (separabilidad ≈ dimensión por fibra)")
    ax.set_ylabel("gap = ARI(KL) − ARI(L2)   (+ info-geom gana, − L2 gana)")
    ax.set_title("H7.7 — la frontera de fase en una coordenada observable (d/K)")
    fig.colorbar(sc, label="K (#fibras)")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_phase.png"), dpi=150)
    plt.close(fig)
    print("\nfig:", os.path.join(OUT, "fig_phase.png"))


if __name__ == "__main__":
    main()
