"""Re-verificación de H6.6: ¿el 'L2 más ε-robusto' (ventana de ε más ancha sin oráculo K)
era un artefacto del ruido `additive`? Re-corremos el barrido de ε para los tres modelos de
ruido. Predicción (H7.7): bajo logit/dirichlet, la ventana ancha pasa a KL/Fisher (apareados).

    python src/run_eps_noise.py
"""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from divergences import DIVERGENCES
from features import make_random_instance
from structural import _pairwise_sym

DIVS = ["l2", "kl", "fisher_rao"]
NOISE = {"additive": 0.06, "logit": 0.40, "dirichlet": 0.40}


def _cluster_eps(D, eps):
    return AgglomerativeClustering(n_clusters=None, distance_threshold=eps,
                                   metric="precomputed", linkage="average").fit_predict(D)


def _window(d):
    good = d[d.ari >= 0.5]["eps_rel"]
    return (good.max() / good.min()) if len(good) > 1 else (1.0 if len(good) == 1 else 0.0)


def main():
    seeds = range(25)
    eps_rel = np.logspace(np.log10(0.05), np.log10(4.0), 30)
    print("== H6.6 re-verificado: pico ARI y ventana de ε (ARI≥0.5) por ruido × divergencia ==")
    for noise, sigma in NOISE.items():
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
                    aris.append(adjusted_rand_score(truth, _cluster_eps(D, er * med)))
                rows.append(dict(div=dname, eps_rel=float(er), ari=float(np.mean(aris))))
        df = pd.DataFrame(rows)
        widths = {dn: _window(df[df["div"] == dn]) for dn in DIVS}
        peaks = {dn: df[df["div"] == dn]["ari"].max() for dn in DIVS}
        win = max(widths, key=widths.get)
        print(f"\n  ruido {noise:9s} (σ={sigma}):")
        for dn in DIVS:
            print(f"    {dn:11s}: pico={peaks[dn]:.3f}  ventana={widths[dn]:5.1f}x")
        print(f"    -> ventana más ancha: {win}")


if __name__ == "__main__":
    main()
