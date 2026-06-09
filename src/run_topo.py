"""H7.1: topology noise (quasifibration). The exact coloring is BRITTLE to edge
perturbations; is the soft (feature-based) fibration ROBUST? Métrica = recuperación de la
fibración LIMPIA bajo rewiring de aristas. Comparar:
  - exact(G')      : coloreo exacto del grafo perturbado            (quebradizo)
  - soft nr=0 (KL) : clusterizar features (ignora el grafo)         (inmune a topología)
  - soft nr=1 (L2/KL): message-passing en G' perturbado + cluster    (¿el grafo es lastre?)

    python src/run_topo.py
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from balanced_coloring import balanced_coloring  # noqa: E402
from features import make_random_instance  # noqa: E402
from graphgen import perturb_edges  # noqa: E402
from structural import cluster, recover  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    os.makedirs(OUT, exist_ok=True)
    rates = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    seeds, sigma = range(20), 0.3
    rows = []
    for r in rates:
        ex, s0, s1l2, s1kl = [], [], [], []
        for s in seeds:
            inst = make_random_instance(6, 0.35, d=5, sigma=sigma, seed=s, fiber_size_range=(2, 7))
            G = inst.G
            nodes = list(G.nodes)
            phi = [inst.phi[v] for v in nodes]
            K = len(set(phi))
            Gp = perturb_edges(G, r, np.random.default_rng(7000 + s))
            col = balanced_coloring(Gp)                       # exact coloring of perturbed graph
            ex.append(adjusted_rand_score(phi, [col[v] for v in nodes]))
            c0 = cluster(inst.noisy, nodes, cluster_div="kl", n_clusters=K)   # features only
            s0.append(adjusted_rand_score(phi, [c0[v] for v in nodes]))
            for geom, acc in (("l2", s1l2), ("kl", s1kl)):    # message-pass on perturbed G'
                c1 = recover(Gp, inst.noisy, agg_centroid="arithmetic", cluster_div=geom,
                             n_rounds=1, n_clusters=K)
                acc.append(adjusted_rand_score(phi, [c1[v] for v in nodes]))
        rows.append(dict(rate=r, exact=float(np.mean(ex)), soft_nr0_kl=float(np.mean(s0)),
                         soft_nr1_l2=float(np.mean(s1l2)), soft_nr1_kl=float(np.mean(s1kl))))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "topo.csv"), index=False)
    print("== H7.1: recuperación de la fibración LIMPIA bajo rewiring de aristas (ARI) ==")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    style = {"exact": ("tab:purple", "coloreo exacto (G')"),
             "soft_nr0_kl": ("tab:green", "suave nr=0 (features, KL)"),
             "soft_nr1_l2": ("tab:gray", "suave nr=1 (G', L2)"),
             "soft_nr1_kl": ("tab:red", "suave nr=1 (G', KL)")}
    for col, (c, lab) in style.items():
        ax.plot(df["rate"], df[col], marker="o", color=c, label=lab)
    ax.set_xlabel("tasa de rewiring de aristas")
    ax.set_ylabel("ARI a la fibración limpia  (↑)")
    ax.set_title("H7.1 — ¿el suave (features) resiste el ruido de topología que rompe al exacto?")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_topo.png"), dpi=150)
    plt.close(fig)
    print("\nfig:", os.path.join(OUT, "fig_topo.png"))


if __name__ == "__main__":
    main()
