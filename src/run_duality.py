"""Experiment (b): isolated e-vs-m centroid duality test (no graph).

Tests the MLE/Pythagoras prediction: the noise-flat-matched centroid is unbiased
(error -> 0 with fiber size n); the mismatched one plateaus at a bias floor.

    python src/run_duality.py
"""
import os

import pandas as pd

from experiment import run_centroid_estimation_sweep, summarize
from plots import plot_centroid_estimation

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = run_centroid_estimation_sweep(
        fiber_sizes=(2, 4, 8, 16, 32, 64, 128, 256),
        sigmas=(0.3, 0.5, 0.7), noise_models=("logit", "dirichlet"),
        d=5, trials=300, seed0=0)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "duality.csv"), index=False)

    for sigma in (0.5,):
        sub = [r for r in rows if r["sigma"] == sigma]
        print(f"== Error de estimación a la verdad vs n  (σ={sigma}; menor=mejor) ==")
        s = summarize(sub, ["noise", "centroid", "n"], "error")
        print(s.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        # ratio m/e at the largest n: >1 means e beats m (logit), <1 means m beats e (dirichlet)
        big = max(r["n"] for r in sub)
        print(f"\n-- ratio error(arithmetic)/error(geometric) en n={big} (>1 => e gana) --")
        for noise in ("logit", "dirichlet"):
            ar = [r["error"] for r in sub if r["noise"] == noise and r["n"] == big
                  and r["centroid"] == "arithmetic"]
            ge = [r["error"] for r in sub if r["noise"] == noise and r["n"] == big
                  and r["centroid"] == "geometric"]
            import numpy as np
            print(f"   {noise:9s}: {np.mean(ar) / np.mean(ge):.3f}")

    print("\nfig:", plot_centroid_estimation(pd.DataFrame(rows), sigma=0.5))


if __name__ == "__main__":
    main()
