"""Q3.4 (baricentro de Wasserstein y la dualidad del centroide) + Q3.5 (costo).

Q3.4: ¿el baricentro de Wasserstein es el centroide APAREADO al ruido de transporte
(extiende la dualidad del centroide: additive→aritmético, logit→geométrico, transporte→W)?
Fidelidad = W1(agregado, bump verdadero), menor = más fiel.

Q3.5: costo por distancia y por baricentro. En 1D el W1 es cerrado (O(d)) -> barato; en
soporte general OT requiere Sinkhorn O(d^2) -> caro (se anota).

    python src/run_otbary.py
"""
import os
import time

import numpy as np
import pandas as pd

from divergences import (DIVERGENCES, centroid_arithmetic, centroid_fisher_rao,
                         centroid_geometric, centroid_wasserstein_1d, wasserstein_1d)
from features import add_noise, structured_clean_features, transport_noise
from graphgen import lift, random_minimal_base

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
CENTS = {"arithmetic": centroid_arithmetic, "geometric": centroid_geometric,
         "wasserstein": centroid_wasserstein_1d}


def q34():
    print("== Q3.4: fidelidad W1(agregado, verdad) por centroide × ruido (menor = más fiel) ==")
    print(f"{'ruido':>10s} | " + " ".join(f"{c[:6]:>7s}" for c in CENTS) + " | más fiel")
    seeds, d = range(20), 30
    for noise, sig in (("additive", 0.08), ("logit", 0.4), ("transport", 2.0)):
        fid = {c: [] for c in CENTS}
        for s in seeds:
            rng = np.random.default_rng(9000 + s)
            B = random_minimal_base(5, 0.4, rng)
            sizes = {b: int(rng.integers(4, 9)) for b in B.nodes}
            G, phi = lift(B, sizes, rng)
            clean, fd, _ = structured_clean_features(phi, d, rng, width=1.0)
            noisy = transport_noise(clean, sig, rng) if noise == "transport" \
                else add_noise(clean, sig, rng, noise)
            for f in fd:
                Pf = np.array([noisy[v] for v in G.nodes if phi[v] == f])
                for c, cfn in CENTS.items():
                    fid[c].append(wasserstein_1d(cfn(Pf), fd[f]))
        m = {c: float(np.mean(fid[c])) for c in CENTS}
        best = min(m, key=m.get)
        print(f"{noise:>10s} | " + " ".join(f"{m[c]:7.3f}" for c in CENTS) + f" | {best}")


def q35():
    print("\n== Q3.5: costo (µs por operación) ==")
    rng = np.random.default_rng(0)
    for d in (20, 100):
        P = rng.dirichlet(np.ones(d), size=200)
        print(f"  d={d}:")
        for name in ("l2", "kl", "fisher_rao", "hilbert", "wasserstein"):
            D = DIVERGENCES[name]
            t0 = time.perf_counter()
            for i in range(0, 200, 2):
                D(P[i], P[i + 1])
            print(f"    dist {name:11s}: {(time.perf_counter()-t0)/100*1e6:7.1f} µs/par")
        for cn, cf in (("arithmetic", centroid_arithmetic), ("geometric", centroid_geometric),
                       ("fisher_rao", centroid_fisher_rao), ("wasserstein", centroid_wasserstein_1d)):
            t0 = time.perf_counter()
            for _ in range(50):
                cf(P[:8])
            print(f"    bary {cn:11s}: {(time.perf_counter()-t0)/50*1e6:7.1f} µs (8 dists)")
    print("  NOTA: el W1 1D es cerrado (O(d)) -> barato; OT en soporte general (LLM, métrica")
    print("        de embeddings) requiere Sinkhorn O(d^2) -> caro. La objeción de costo es")
    print("        del caso general, no del 1D.")


def main():
    os.makedirs(OUT, exist_ok=True)
    q34()
    q35()


if __name__ == "__main__":
    main()
