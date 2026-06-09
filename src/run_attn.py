"""H7.8b: ¿la geometría del 'ruido' de la atención es ADDITIVE (euclídea, β~0) o
LOGIT/e-flat (info-geométrica, β~1)? Si es info-geométrica, H7.7 predice que KL/Fisher > L2
para agrupar atención. Diagnóstico: pendiente β de log(std_k) vs log(media_k) bajo
perturbación del input. PRIMERO calibramos β con ruido additive y logit conocidos.

    python src/run_attn.py
"""
from collections import defaultdict

import numpy as np

from attention import attentions, noise_geometry_beta

TEXTS = [
    "The cat sat on the mat and looked at the dog.",
    "Quantum computing promises to revolutionize modern cryptography.",
    "She walked slowly through the quiet ancient forest at dawn.",
    "The stock market crashed after the unexpected policy announcement.",
    "Photosynthesis converts sunlight into chemical energy in green plants.",
    "He carefully repaired the old wooden clock in his workshop.",
    "The orchestra played a beautiful symphony for the cheering crowd.",
    "Climate change threatens coastal cities around the entire world.",
    "A balanced diet and regular exercise improve long term health.",
    "The detective examined the mysterious letter for hidden clues.",
    "Neural networks learn complex patterns from large training datasets.",
    "The river flowed gently past the small fishing village.",
    "Ancient philosophers debated the nature of truth and justice.",
    "The rocket launched successfully and entered orbit within minutes.",
    "Children laughed and played in the sunny park all afternoon.",
]


def _softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def calibrate(reps=400):
    rng = np.random.default_rng(0)
    add, log = [], []
    for _ in range(reps):
        k = 14
        z = rng.standard_normal(k) * 2.0
        p = _softmax(z)
        rows_a = []
        for _ in range(12):
            q = np.clip(p + 0.02 * rng.standard_normal(k), 1e-6, None)
            rows_a.append(q / q.sum())
        rows_l = [_softmax(z + 0.3 * rng.standard_normal(k)) for _ in range(12)]
        ba, bl = noise_geometry_beta(rows_a), noise_geometry_beta(rows_l)
        if not np.isnan(ba):
            add.append(ba)
        if not np.isnan(bl):
            log.append(bl)
    thr = (np.mean(add) + np.mean(log)) / 2
    print(f"  CALIBRACIÓN β:  additive={np.mean(add):+.2f}   logit={np.mean(log):+.2f}   "
          f"-> umbral={thr:+.2f}")
    return thr


def main():
    print("== H7.8b: geometría del ruido de atención (distilbert, ruido en embeddings) ==")
    thr = calibrate()
    T = 12
    betas, ents = defaultdict(list), defaultdict(list)
    for text in TEXTS:
        stack, n = [], None
        for t in range(T):
            att, n = attentions(text, emb_noise=0.05, seed=t)
            stack.append(att)
        stack = np.stack(stack)                       # [T, L, H, q, k]
        att0, _ = attentions(text)
        Ln, Hn = stack.shape[1], stack.shape[2]
        for ll in range(Ln):
            for hh in range(Hn):
                for qy in range(min(n, 12)):
                    b = noise_geometry_beta(stack[:, ll, hh, qy, :n])
                    if not np.isnan(b):
                        betas[ll].append(b)
                    p = att0[ll, hh, qy, :n]
                    p = p / p.sum()
                    ents[ll].append(float(-np.sum(p * np.log(p + 1e-12))))
    print("  β real por capa:")
    allb = []
    for ll in sorted(betas):
        allb += betas[ll]
        print(f"    capa {ll}: β={np.mean(betas[ll]):+.2f} ± {np.std(betas[ll]):.2f}  "
              f"(n={len(betas[ll])})   entropía media={np.mean(ents[ll]):.2f}")
    gb = float(np.mean(allb))
    verdict = "INFO-GEOM (logit/e-flat) -> KL/Fisher" if gb > thr else "ADDITIVE (euclídeo) -> L2"
    print(f"  GLOBAL β={gb:+.2f}  (umbral {thr:+.2f})  ->  {verdict}")


if __name__ == "__main__":
    main()
