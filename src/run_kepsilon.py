"""H7.2: K como RESOLUCIÓN. La fibración suave es una jerarquía K(ε). ¿Aparece el K
topológico como una *meseta estable* (persistencia)? ¿Una selección no supervisada por
persistencia (la mayor brecha log entre merges del dendrograma) recupera el K verdadero?
¿La geometría (KL vs L2) da una meseta más clara? Conexión: K(ε) = la curva rate-distortion
(distortion = within-Bregman a resolución K); la meseta = un código estable.

    python src/run_kepsilon.py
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
from features import make_random_instance  # noqa: E402
from realdata import real_instance  # noqa: E402
from structural import _pairwise_sym  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def _linkage(X, geom):
    D = _pairwise_sym(DIVERGENCES[geom], X)
    return linkage(squareform(D, checks=False), method="average")


def _k_of_eps(Z, eps):
    return [len(set(fcluster(Z, t=e, criterion="distance"))) for e in eps]


def _persistence_k(Z, n, eps):
    """The K with the WIDEST plateau (constant K over the widest log-ε range)."""
    Ks = _k_of_eps(Z, eps)
    loge = np.log(eps)
    width = {}
    for i in range(1, len(Ks)):
        k = Ks[i]
        if 1 < k < n:
            width[k] = width.get(k, 0.0) + (loge[i] - loge[i - 1])
    return max(width, key=width.get) if width else n


def _block(label, instances):
    rows = []
    eps = np.logspace(-3, 1, 200)
    for geom in ("l2", "kl"):
        kerr, ap, at = [], [], []
        for inst in instances:
            nodes = list(inst.G.nodes)
            truth = [inst.phi[v] for v in nodes]
            K, n = len(set(truth)), len(nodes)
            X = np.array([inst.noisy[v] for v in nodes])
            Z = _linkage(X, geom)
            kp = _persistence_k(Z, n, eps)
            ap.append(adjusted_rand_score(truth, fcluster(Z, kp, "maxclust")))
            at.append(adjusted_rand_score(truth, fcluster(Z, K, "maxclust")))
            kerr.append(kp - K)
        rows.append(dict(regime=label, geom=geom, K_err_persist=float(np.mean(kerr)),
                         ari_persistK=float(np.mean(ap)), ari_oracleK=float(np.mean(at))))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    seeds = range(15)
    rows = []
    rows += _block("A: pocas fibras (random, σ=0.3)",
                   [make_random_instance(6, 0.35, d=5, sigma=0.3, seed=s, fiber_size_range=(2, 7))
                    for s in seeds])
    rows += _block("les_miserables (K=52, σ=0.05)",
                   [real_instance("les_miserables", d=20, sigma=0.05, seed=s) for s in seeds])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "kepsilon.csv"), index=False)
    print("== H7.2: K por persistencia (dendrograma) vs K topológico, y ARI ==")
    print("  K_err_persist = K(persistencia) − K_topológico  (0 = recupera el K verdadero)")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # figura: K(ε) para una instancia de pocas fibras (¿meseta en K topológico?)
    inst = make_random_instance(6, 0.35, d=5, sigma=0.3, seed=0, fiber_size_range=(2, 7))
    nodes = list(inst.G.nodes)
    X = np.array([inst.noisy[v] for v in nodes])
    K = len(set(inst.phi.values()))
    eps = np.logspace(-3, 1, 80)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for geom, c in (("l2", "tab:gray"), ("kl", "tab:red")):
        ax.plot(eps, _k_of_eps(_linkage(X, geom), eps), label=geom, color=c)
    ax.axhline(K, ls="--", c="k", alpha=0.6, label=f"K topológico = {K}")
    ax.set_xscale("log")
    ax.set_xlabel("ε (tolerancia / resolución)")
    ax.set_ylabel("K(ε)")
    ax.set_title("H7.2 — jerarquía K(ε): ¿meseta en el K topológico?")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_kepsilon.png"), dpi=150)
    plt.close(fig)
    print("\nfig:", os.path.join(OUT, "fig_kepsilon.png"))


if __name__ == "__main__":
    main()
