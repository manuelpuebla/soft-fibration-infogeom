"""Q3.1 / Q3.2: ¿importa la estructura del SOPORTE para detectar fibras, y OT↔transporte?
Tabla (modelo-de-señal × tipo-de-ruido) × geometría, ARI a K oráculo.

  señal:  exchangeable (Dirichlet, soporte intercambiable)  vs  structured (bump por posición)
  ruido:  additive / logit (puntuales)                       vs  transport (mueve masa en el soporte)
  geom:   L2, KL, Fisher-Rao, Hilbert (info-geom, perm-invariante)  vs  Wasserstein (support-aware)

Q3.1: OT > info-geom en structured+transport; info-geom ≥ OT en exchangeable.
Q3.2: cada geometría gana bajo SU ruido (additive→L2, logit→KL, transport→OT).

    python src/run_ot.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from features import (add_noise, clean_features, structured_clean_features, transport_noise)
from graphgen import lift, random_minimal_base
from structural import cluster

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
GEOMS = ["l2", "kl", "fisher_rao", "hilbert", "wasserstein"]


def _run(signal, noise, sig, seeds, d, n_base):
    accs = {g: [] for g in GEOMS}
    for s in seeds:
        rng = np.random.default_rng(9000 + s)
        B = random_minimal_base(n_base, 0.4, rng)
        sizes = {b: int(rng.integers(2, 7)) for b in B.nodes}
        G, phi = lift(B, sizes, rng)
        nodes = list(G.nodes)
        truth = [phi[v] for v in nodes]
        K = len(set(truth))
        if signal == "structured":
            clean, _, _ = structured_clean_features(phi, d, rng, width=1.0)
        else:
            clean, _ = clean_features(phi, d, rng)
        noisy = transport_noise(clean, sig, rng) if noise == "transport" \
            else add_noise(clean, sig, rng, noise)
        for g in GEOMS:
            col = cluster(noisy, nodes, cluster_div=g, n_clusters=K)
            accs[g].append(adjusted_rand_score(truth, [col[v] for v in nodes]))
    return {g: float(np.mean(accs[g])) for g in GEOMS}


def main():
    os.makedirs(OUT, exist_ok=True)
    seeds, d, n_base = range(20), 20, 6
    cells = [("exchangeable", "additive", 0.08), ("exchangeable", "logit", 0.40),
             ("structured", "additive", 0.08), ("structured", "logit", 0.40),
             ("structured", "transport", 1.5)]
    rows = []
    for signal, noise, sig in cells:
        r = _run(signal, noise, sig, seeds, d, n_base)
        r.update(signal=signal, noise=noise, sigma=sig)
        rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "ot.csv"), index=False)
    print("== Q3.1/Q3.2: ARI por (señal × ruido) × geometría ==")
    print(f"{'señal × ruido':26s} | " + " ".join(f"{g[:5]:>6s}" for g in GEOMS) + " | gana")
    for r in rows:
        best = max(GEOMS, key=lambda g: r[g])
        print(f"{r['signal']:12s} × {r['noise']:9s} | "
              + " ".join(f"{r[g]:6.2f}" for g in GEOMS) + f" | {best}")


if __name__ == "__main__":
    main()
