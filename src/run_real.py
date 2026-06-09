"""Real-data transfer test: do the toy findings (H2 with oracle K; H6.6 eps caveat) hold on
REAL graph topologies (skewed fiber-size distributions)?

Plant per-fiber distributions + noise on a real graph's exact fibration; cluster the noisy
features (no message-passing) with each divergence, both with oracle K and by best eps.

    python src/run_real.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from divergences import DIVERGENCES
from realdata import fibration_stats, load_real_graph, real_instance
from structural import _pairwise_sym, cluster

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
DIVS = ["l2", "kl", "fisher_rao"]


def _cluster_eps(D, eps):
    return AgglomerativeClustering(n_clusters=None, distance_threshold=eps,
                                  metric="precomputed", linkage="average").fit_predict(D)


def main():
    os.makedirs(OUT, exist_ok=True)
    graphs, sigmas, seeds, d = ["les_miserables", "karate"], [0.05, 0.12], range(15), 20
    eps_rel = np.logspace(np.log10(0.1), np.log10(3.0), 20)

    print("== Estructura de fibración (real, coloreo exacto) ==")
    for name in graphs:
        print(f"  {name:16s}: {fibration_stats(load_real_graph(name))}")

    rows = []
    for name in graphs:
        for sigma in sigmas:
            for div in DIVS:
                ora, epk = [], []
                for s in seeds:
                    inst = real_instance(name, d, sigma, s, "additive")
                    nodes = list(inst.G.nodes)
                    truth = [inst.phi[v] for v in nodes]
                    K = len(set(truth))
                    col = cluster(inst.noisy, nodes, cluster_div=div, n_clusters=K)
                    ora.append(adjusted_rand_score(truth, [col[v] for v in nodes]))
                    X = np.array([inst.noisy[v] for v in nodes])
                    D = _pairwise_sym(DIVERGENCES[div], X)
                    med = np.median(D[np.triu_indices_from(D, 1)])
                    epk.append(max(adjusted_rand_score(truth, _cluster_eps(D, er * med))
                                   for er in eps_rel))
                rows.append(dict(graph=name, sigma=sigma, div=div,
                                 ari_oracleK=float(np.mean(ora)), ari_epsPeak=float(np.mean(epk))))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "real.csv"), index=False)
    print("\n== Transferencia a topología real: ARI (K oráculo) y ARI (mejor ε) ==")
    for name in graphs:
        for sigma in sigmas:
            d_ = df[(df.graph == name) & (df.sigma == sigma)]
            o = {r["div"]: r["ari_oracleK"] for _, r in d_.iterrows()}
            e = {r["div"]: r["ari_epsPeak"] for _, r in d_.iterrows()}
            print(f"  {name:16s} σ={sigma}:  K-oráculo  L2={o['l2']:.3f} KL={o['kl']:.3f} "
                  f"FR={o['fisher_rao']:.3f}  |  ε  L2={e['l2']:.3f} KL={e['kl']:.3f} "
                  f"FR={e['fisher_rao']:.3f}")


if __name__ == "__main__":
    main()
