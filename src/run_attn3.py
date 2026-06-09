"""H7.8b profundizado: ¿la geometría info-geométrica del ruido de atención (β>umbral)
GENERALIZA a otros modelos/arquitecturas? distilbert (6c), bert-base (12c), gpt2 (causal).

    python src/run_attn3.py
"""
import numpy as np

from attention import attentions, noise_geometry_beta
from run_attn import TEXTS, calibrate

MODELS = ["distilbert-base-uncased", "bert-base-uncased", "gpt2"]


def model_beta(name, T=10, noise=0.05):
    betas = []
    for text in TEXTS:
        stack, n = [], None
        for t in range(T):
            att, n = attentions(text, name=name, emb_noise=noise, seed=t)
            stack.append(att)
        stack = np.stack(stack)
        L, H = stack.shape[1], stack.shape[2]
        for ll in range(L):
            for hh in range(H):
                for qy in range(min(n, 10)):
                    b = noise_geometry_beta(stack[:, ll, hh, qy, :n])
                    if not np.isnan(b):
                        betas.append(b)
    return float(np.mean(betas)), float(np.std(betas)), len(betas)


def main():
    print("== H7.8b generalización: ¿el ruido de atención es info-geométrico en varios modelos? ==")
    thr = calibrate()
    print(f"  {'modelo':26s} | {'β global':>14s} | verdicto")
    for m in MODELS:
        try:
            mb, sd, n = model_beta(m)
            v = "INFO-GEOM (KL/Fisher)" if mb > thr else "ADDITIVE (L2)"
            print(f"  {m:26s} | β={mb:+.2f} ± {sd:.2f}   | {v}  (n={n})", flush=True)
        except Exception as e:
            print(f"  {m:26s} | ERROR: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
