"""Run the Fase 4 sweeps; save CSVs to results/ and print the H1/H2/H3 summaries.

    python src/run_main.py
"""
import os

import pandas as pd

from experiment import paired_advantage, run_compression_sweep, run_recovery_sweep, summarize

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
F = lambda x: f"{x:.3f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    seeds = range(25)
    sigmas = (0.0, 0.05, 0.15, 0.3, 0.5, 0.7)
    noises = ("logit", "dirichlet")

    # --- recovery (H1, H2): nr=0 (cluster per-fiber distributions) and nr=1 (one graph hop)
    rec = []
    for nr in (0, 1):
        rec += run_recovery_sweep(sigmas=sigmas, seeds=seeds, n_rounds=nr, noise_models=noises)
    pd.DataFrame(rec).to_csv(os.path.join(OUT, "recovery.csv"), index=False)

    print("== H1 (consistencia): ARI a sigma=0 (debe ser 1.0) ==")
    s0 = summarize([r for r in rec if r["sigma"] == 0.0 and r["n_rounds"] == 0],
                   ["method"], "ari")
    print(s0[["method", "mean"]].to_string(index=False, float_format=F))

    print("\n== Mean ARI por noise x method x sigma (n_rounds=0) ==")
    s = summarize([r for r in rec if r["n_rounds"] == 0], ["noise", "method", "sigma"], "ari")
    print(s.to_string(index=False, float_format=F))

    rec0 = [r for r in rec if r["n_rounds"] == 0]
    for m in ("kl_e", "fisher_rao", "kl_m"):
        print(f"\n== H2: ventaja pareada de {m} sobre euclidean (n_rounds=0) ==")
        print(paired_advantage(rec0, m).to_string(index=False, float_format=F))

    print("\n== Efecto del grafo (over-smoothing): mean ARI nr=0 vs nr=1 (logit) ==")
    sg = summarize([r for r in rec if r["noise"] == "logit"],
                   ["method", "n_rounds", "sigma"], "ari")
    print(sg.to_string(index=False, float_format=F))

    # --- compression (H3)
    comp = run_compression_sweep(sigmas=sigmas, seeds=seeds, noise_models=noises)
    pd.DataFrame(comp).to_csv(os.path.join(OUT, "compression.csv"), index=False)
    print("\n== H3: error de agregación de fibra por centroide x noise x sigma (menor=mejor) ==")
    print(summarize(comp, ["noise", "centroid", "sigma"], "error")
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
