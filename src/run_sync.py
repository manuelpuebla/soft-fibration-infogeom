"""H7.5: sincronización. Golubitsky-Stewart: las celdas de una fibra sincronizan bajo
cualquier dinámica admisible (= nuestra fibración = synchrony subspace). La mirada
DINÁMICA observa el estado sincronizado en el TIEMPO (T observaciones ruidosas), no un
snapshot único. Hipótesis: la trayectoria (a) denoisa (ARI ↑ con T) y (b) da un K más
estable que el snapshot -> resuelve en parte la dificultad de K (H7.2).

    python src/run_sync.py
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from divergences import DIVERGENCES  # noqa: E402
from features import add_noise, make_random_instance  # noqa: E402
from structural import _pairwise_sym, cluster  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
EPS = np.logspace(-3, 1, 150)


def _persistence_k(X, n, geom):
    D = _pairwise_sym(DIVERGENCES[geom], X)
    Z = linkage(squareform(D, checks=False), method="average")
    Ks = [len(set(fcluster(Z, t=e, criterion="distance"))) for e in EPS]
    loge = np.log(EPS)
    width = {}
    for i in range(1, len(Ks)):
        k = Ks[i]
        if 1 < k < n:
            width[k] = width.get(k, 0.0) + (loge[i] - loge[i - 1])
    return max(width, key=width.get) if width else n


def main():
    os.makedirs(OUT, exist_ok=True)
    Ts, sigma, seeds, geom = [1, 2, 4, 8, 16, 32], 0.4, range(20), "kl"
    rows = []
    for T in Ts:
        sa, ta, sk, tk = [], [], [], []
        for s in seeds:
            inst = make_random_instance(6, 0.35, d=5, sigma=0.0, seed=s, fiber_size_range=(2, 7))
            nodes = list(inst.G.nodes)
            phi = [inst.phi[v] for v in nodes]
            K, n = len(set(phi)), len(nodes)
            rng = np.random.default_rng(8000 + s)
            obs = [add_noise(inst.clean, sigma, rng, "additive") for _ in range(T)]
            snap = {v: obs[0][v] for v in nodes}
            tr = {v: np.mean([obs[t][v] for t in range(T)], axis=0) for v in nodes}
            tr = {v: tr[v] / tr[v].sum() for v in nodes}
            for X, a_acc, k_acc in ((snap, sa, sk), (tr, ta, tk)):
                col = cluster(X, nodes, cluster_div=geom, n_clusters=K)
                a_acc.append(adjusted_rand_score(phi, [col[v] for v in nodes]))
                k_acc.append(_persistence_k(np.array([X[v] for v in nodes]), n, geom) - K)
        rows.append(dict(T=T, ari_snapshot=float(np.mean(sa)), ari_trajectory=float(np.mean(ta)),
                         Kerr_snapshot=float(np.mean(sk)), Kerr_trajectory=float(np.mean(tk))))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "sync.csv"), index=False)
    print("== H7.5: snapshot (T=1) vs trayectoria (promedio de T obs.) -- ARI y error de K ==")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
    a1.plot(df["T"], df["ari_snapshot"], "o-", label="snapshot (T=1)", color="tab:gray")
    a1.plot(df["T"], df["ari_trajectory"], "o-", label="trayectoria", color="tab:red")
    a1.set_xscale("log", base=2)
    a1.set_xlabel("T (observaciones en el tiempo)")
    a1.set_ylabel("ARI (↑)")
    a1.set_title("(a) recuperación: la dinámica denoisa")
    a1.legend()
    a1.grid(alpha=0.3)
    a2.plot(df["T"], df["Kerr_snapshot"], "o-", label="snapshot", color="tab:gray")
    a2.plot(df["T"], df["Kerr_trajectory"], "o-", label="trayectoria", color="tab:red")
    a2.axhline(0, ls="--", c="k", alpha=0.4)
    a2.set_xscale("log", base=2)
    a2.set_xlabel("T")
    a2.set_ylabel("K(persistencia) − K real")
    a2.set_title("(b) estabilidad de K: ¿la dinámica resuelve H7.2?")
    a2.legend()
    a2.grid(alpha=0.3)
    fig.suptitle("H7.5 — la mirada dinámica (observar en el tiempo) vs el snapshot")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_sync.png"), dpi=150)
    plt.close(fig)
    print("\nfig:", os.path.join(OUT, "fig_sync.png"))


if __name__ == "__main__":
    main()
