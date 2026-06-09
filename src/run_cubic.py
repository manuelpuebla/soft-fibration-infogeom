"""Fase 6 (H6.5): is the Amari-Chentsov cubic |T| the motor of the tension?

Vary the fiber-signal concentration (center 1/d -> small |T|; boundary/vertices -> large
|T|). Measure (a) the e-m centroid gap (a direct |T| proxy) and (b) the recovery gain from
sharpening (ARI_sharp - ARI_m). Prediction: they scale together -- small |T| => e~m => no
gain; large |T| => e!=m => sharpening helps.

    python src/run_cubic.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

from divergences import centroid_arithmetic, centroid_geometric, kl, power_centroid
from features import add_noise, make_random_instance
from structural import cluster, messagepass

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
CONC = [0.3, 0.5, 1.0, 2.0, 5.0, 15.0]      # boundary -> center
SIGMA, NOISE, T, M = 0.12, "additive", 4, 4


def _sym(p, q):
    return 0.5 * (kl(p, q) + kl(q, p))


def _K(i):
    return len(set(i.phi.values()))


def _em_gap(mu, n, rng):
    noisy = add_noise({i: mu for i in range(n)}, SIGMA, rng, NOISE)
    P = np.array([noisy[i] for i in range(n)])
    return _sym(centroid_geometric(P), centroid_arithmetic(P))


def main():
    os.makedirs(OUT, exist_ok=True)
    seeds = range(25)
    rows = []
    for conc in CONC:
        gaps, gains, ari_m, ari_s = [], [], [], []
        for s in seeds:
            inst = make_random_instance(5, 0.4, d=5, sigma=0.0, seed=s,
                                        fiber_size_range=(M + 1, M + 9), noise_model=NOISE,
                                        intra_fiber_m=M, concentration=conc)
            rng_gap = np.random.default_rng(22000 + s)
            gaps.append(np.mean([_em_gap(inst.fiber_dist[f], 20, rng_gap)
                                 for f in inst.fiber_dist]))
            nodes = list(inst.G.nodes)
            truth = [inst.phi[v] for v in nodes]

            def ari_a(a):
                emb = messagepass(inst.G, inst.clean, agg_centroid=power_centroid(a), n_rounds=T,
                                  round_noise=(SIGMA, NOISE), rng=np.random.default_rng(11000 + s))
                col = cluster(emb, nodes, cluster_div="kl", n_clusters=_K(inst))
                return adjusted_rand_score(truth, [col[v] for v in nodes])

            am = ari_a(1.0)
            ash = max(ari_a(0.0), ari_a(-0.25))
            ari_m.append(am)
            ari_s.append(ash)
            gains.append(ash - am)
        rows.append(dict(conc=conc, em_gap=float(np.mean(gaps)), ari_m=float(np.mean(ari_m)),
                         ari_sharp=float(np.mean(ari_s)), gain=float(np.mean(gains))))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "cubic.csv"), index=False)
    print("== Fase 6 (H6.5): concentración (centro→borde) vs gap e-m (‖T‖) vs ganancia ==")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    rho, p = spearmanr(df["em_gap"], df["gain"])
    print(f"\n  Spearman(gap e-m [‖T‖], ganancia al afilar) = {rho:+.3f}  (p={p:.1e})")

    from plots import plot_cubic
    print("fig:", plot_cubic(df))


if __name__ == "__main__":
    main()
