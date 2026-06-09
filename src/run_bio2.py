"""H7.6b (¿la dualidad geometría↔ruido transfiere a topología GRN real?) +
H7.6d (¿ruido de topología: exacto quebradizo / suave robusto, en E. coli?).

Clustering con kmeans_div (vectorizado) por escala de los grafos (n≈700-1800); H7.4 mostró
que el ranking de geometría es invariante al algoritmo de clustering.

    python src/run_bio2.py
"""
import numpy as np
from sklearn.metrics import adjusted_rand_score as ARI

from balanced_coloring import balanced_coloring
from biodata import bio_instance, load_bio
from clustering import kmeans_div
from features import add_noise, clean_features
from graphgen import perturb_edges


def _ari(X, truth, K, geom, seed):
    return ARI(truth, kmeans_div(X, K, geom, rng=np.random.default_rng(seed), n_init=3, max_iter=30))


def h76b():
    print("== H7.6b: dualidad geometría↔ruido en topología GRN real (ARI a K oráculo) ==")
    print(f"{'red':11s} {'ruido':9s} | {'ARI_L2':>7s} {'ARI_KL':>7s} | gana")
    for name in ("ecoli", "yeast_evid", "bsubtilis"):
        G = load_bio(name)
        nodes = list(G.nodes)
        for noise, sig in (("additive", 0.05), ("logit", 0.3), ("dirichlet", 0.3)):
            l2, kl = [], []
            for s in range(3):
                rng = np.random.default_rng(s)
                phi, _, noisy = bio_instance(G, 20, sig, rng, noise_model=noise)
                truth = [phi[v] for v in nodes]
                K = len(set(truth))
                X = np.array([noisy[v] for v in nodes])
                l2.append(_ari(X, truth, K, "l2", 500 + s))
                kl.append(_ari(X, truth, K, "kl", 500 + s))
            g = "L2" if np.mean(l2) > np.mean(kl) else "KL"
            print(f"{name:11s} {noise:9s} | {np.mean(l2):7.3f} {np.mean(kl):7.3f} | {g}", flush=True)


def h76d():
    print("\n== H7.6d: ruido de topología en E. coli (exacto vs suave, ARI a fibración limpia) ==")
    G = load_bio("ecoli")
    nodes = list(G.nodes)
    phi0 = balanced_coloring(G)
    truth = [phi0[v] for v in nodes]
    K = len(set(truth))
    clean, _ = clean_features(phi0, 20, np.random.default_rng(0))
    print(f"{'rewiring':>9s} | {'exacto':>7s} | {'suave(features,KL)':>18s}")
    for r in (0.0, 0.02, 0.05, 0.1, 0.2):
        ex, soft = [], []
        for s in range(3):
            rng = np.random.default_rng(100 + s)
            colp = balanced_coloring(perturb_edges(G, r, rng))
            ex.append(ARI(truth, [colp[v] for v in nodes]))
            noisy = add_noise(clean, 0.3, rng, "logit")
            X = np.array([noisy[v] for v in nodes])
            soft.append(_ari(X, truth, K, "kl", 700 + s))
        print(f"{r:9.2f} | {np.mean(ex):7.3f} | {np.mean(soft):18.3f}", flush=True)


if __name__ == "__main__":
    h76b()
    h76d()
