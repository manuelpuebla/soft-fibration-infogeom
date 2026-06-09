"""Fase 6 follow-up: can a Bregman cluster-validity index pick eps WITHOUT oracle K, and
does it recover the info-geometric advantage that H6.6 lost?

For each clustering divergence, sweep eps; at each eps compute a Bregman Calinski-Harabasz
index on the PREDICTED clusters (no ground truth): CH = [between/(k-1)] / [within/(n-k)].
Select eps* = argmax CH. Compare ARI(selected) to ARI(oracle-best-eps), and the picked k
to the true K.

    python src/run_eps_select.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from divergences import DIVERGENCES
from features import make_random_instance
from metrics import bregman_information
from structural import _pairwise_sym

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
DIVS = ["l2", "kl", "fisher_rao"]


def _cluster_eps(D, eps):
    return AgglomerativeClustering(n_clusters=None, distance_threshold=eps,
                                  metric="precomputed", linkage="average").fit_predict(D)


def main():
    os.makedirs(OUT, exist_ok=True)
    seeds, sigma, noise = range(25), 0.06, "additive"
    eps_rel = np.logspace(np.log10(0.05), np.log10(4.0), 30)
    rows = []
    for dname in DIVS:
        div = DIVERGENCES[dname]
        sel_ari, best_ari, ksel, ktrue = [], [], [], []
        for s in seeds:
            inst = make_random_instance(5, 0.4, d=5, sigma=sigma, seed=s,
                                        fiber_size_range=(4, 10), noise_model=noise)
            nodes = list(inst.G.nodes)
            truth = [inst.phi[v] for v in nodes]
            K, n = len(set(truth)), len(nodes)
            emb = {v: inst.noisy[v] for v in nodes}
            X = np.array([inst.noisy[v] for v in nodes])
            D = _pairwise_sym(div, X)
            med = np.median(D[np.triu_indices_from(D, 1)])
            best_ch, sel_labels, sel_k, peak = -np.inf, None, None, -np.inf
            for er in eps_rel:
                labels = _cluster_eps(D, er * med)
                k = len(set(labels))
                peak = max(peak, adjusted_rand_score(truth, labels))
                if 2 <= k <= n - 1:
                    lab = {v: int(labels[i]) for i, v in enumerate(nodes)}
                    bi = bregman_information(emb, lab, dname)
                    if bi["within"] > 1e-12:
                        ch = bi["between"] * (n - k) / (bi["within"] * (k - 1))
                        if ch > best_ch:
                            best_ch, sel_labels, sel_k = ch, labels, k
            sel_ari.append(adjusted_rand_score(truth, sel_labels) if sel_labels is not None else 0.0)
            best_ari.append(peak)
            ksel.append(sel_k or 0)
            ktrue.append(K)
        rows.append(dict(div=dname, ari_selected=float(np.mean(sel_ari)),
                         ari_bestEps=float(np.mean(best_ari)), k_selected=float(np.mean(ksel)),
                         k_true=float(np.mean(ktrue))))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "eps_select.csv"), index=False)
    print("== Selección de eps por Calinski-Harabasz de Bregman (sin K oraculo) ==")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n  ari_selected = recuperación sin oraculo (eps elegido por el indice)")
    print("  ari_bestEps  = mejor eps posible (referencia oraculo)")


if __name__ == "__main__":
    main()
