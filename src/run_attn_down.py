"""H7.8 downstream: KL vs L2 sobre filas de atención CRUDAS (no agregadas). Predicción
afilada de la dualidad completa: H7.8c mostró que en perfiles AGREGADOS gana L2 (promediar
-> ruido additive); H7.8b dice que la atención CRUDA es e-flat -> en filas crudas debería
ganar KL/Fisher. Tarea: kNN sobre el perfil de offset relativo de cada token (crudo,
por cabeza), prediciendo (1) la cabeza-de-origen y (2) contenido-vs-función (downstream real).

    python src/run_attn_down.py
"""
from collections import Counter

import numpy as np
import torch

from attention import get_model

W = 8                                                # ventana de offset -> 2W+1 = 17 dim
EPS = 1e-9

FUNCTION = set("the a an of to in on at by for with from into over under and or but nor so "
               "yet is am are was were be been being have has had do does did will would can "
               "could shall should may might must this that these those i you he she it we they "
               "me him her us them my your his its our their as if then than not no".split())

TEXTS = [
    "the cat sat on the mat and looked at the dog",
    "quantum computing promises to revolutionize modern cryptography",
    "she walked slowly through the quiet ancient forest at dawn",
    "the stock market crashed after the unexpected policy announcement",
    "photosynthesis converts sunlight into chemical energy in green plants",
    "he carefully repaired the old wooden clock in his workshop",
    "the orchestra played a beautiful symphony for the cheering crowd",
    "climate change threatens coastal cities around the entire world",
    "a balanced diet and regular exercise improve long term health",
    "the detective examined the mysterious letter for hidden clues",
    "neural networks learn complex patterns from large training datasets",
    "the river flowed gently past the small fishing village",
    "ancient philosophers debated the nature of truth and justice",
    "the rocket launched successfully and entered orbit within minutes",
    "children laughed and played in the sunny park all afternoon",
    "the engineer designed a bridge that could withstand strong earthquakes",
    "migratory birds travel thousands of miles every single year",
    "the chef prepared a delicious meal for the special guests",
    "volcanoes erupt when molten rock rises through the crust",
    "the students studied hard for their final mathematics exam",
    "a gentle breeze carried the scent of blooming flowers",
    "the company announced record profits in the latest quarter",
    "deep beneath the ocean strange creatures glow in darkness",
    "the painter mixed vivid colors on her wooden palette",
    "satellites orbit the earth and relay signals across continents",
    "the old library held thousands of rare and valuable books",
    "farmers planted seeds before the first heavy autumn rains",
    "the athlete trained every morning to break the world record",
    "electric cars are becoming popular in many large cities",
    "the storm knocked down trees and flooded several streets",
]


def collect():
    tok, mdl = get_model()
    rows, head, isfun, tid = [], [], [], []
    for ti, text in enumerate(TEXTS):
        words = text.split()
        enc = tok(words, is_split_into_words=True, return_tensors="pt",
                  truncation=True, max_length=64)
        wids = enc.word_ids()
        with torch.no_grad():
            out = mdl(**enc, output_attentions=True)
        att = torch.stack(out.attentions).squeeze(1).numpy()      # [L, H, q, k]
        L, H, n = att.shape[0], att.shape[1], att.shape[2]
        first = {}
        for tpos, wid in enumerate(wids):
            if wid is not None and wid not in first:
                first[wid] = tpos
        for wid, tpos in first.items():
            f = words[wid].strip(".,;:!?").lower() in FUNCTION
            lo, hi = max(0, tpos - W), min(n, tpos + W + 1)
            for ll in range(L):
                for hh in range(H):
                    prof = np.zeros(2 * W + 1)
                    prof[lo - tpos + W:hi - tpos + W] = att[ll, hh, tpos, lo:hi]
                    s = prof.sum()
                    if s > EPS:
                        rows.append(prof / s)
                        head.append(ll * H + hh)
                        isfun.append(int(f))
                        tid.append(ti)
    return (np.array(rows), np.array(head), np.array(isfun), np.array(tid))


def _pair(Xte, Xtr, geom):
    if geom == "l2":
        return (Xte ** 2).sum(1)[:, None] + (Xtr ** 2).sum(1)[None, :] - 2 * Xte @ Xtr.T
    if geom == "kl":
        Xc, Tc = np.clip(Xte, 1e-12, None), np.clip(Xtr, 1e-12, None)
        return (Xc * np.log(Xc)).sum(1)[:, None] - Xc @ np.log(Tc).T
    if geom in ("fisher_rao", "hellinger"):
        bc = np.clip(np.sqrt(np.clip(Xte, 0, None)) @ np.sqrt(np.clip(Xtr, 0, None)).T, -1, 1)
        return 2 * np.arccos(bc) if geom == "fisher_rao" else np.sqrt(np.clip(1 - bc, 0, None))
    raise ValueError(geom)


def _knn(Xtr, ytr, Xte, yte, geom, k=15):
    D = _pair(Xte, Xtr, geom)
    idx = np.argpartition(D, k, axis=1)[:, :k]
    pred = np.array([Counter(ytr[idx[i]]).most_common(1)[0][0] for i in range(len(Xte))])
    return float(np.mean(pred == yte))


def main():
    print("== H7.8 downstream: kNN sobre filas de atención CRUDAS (KL vs L2 vs Fisher) ==")
    X, head, isfun, tid = collect()
    rng = np.random.default_rng(0)
    ntext = tid.max() + 1
    test_texts = set(rng.choice(ntext, ntext // 3, replace=False).tolist())
    te = np.array([t in test_texts for t in tid])
    print(f"  {len(X)} filas crudas (dim {X.shape[1]}), {(~te).sum()} train / {te.sum()} test")

    print("\n  TAREA 1 (test teórico del flip) — predecir CABEZA-de-origen (72 clases):")
    # submuestrear por balance/velocidad
    sub = rng.permutation(len(X))[:6000]
    Xs, hs, ts = X[sub], head[sub], te[sub]
    for g in ("l2", "kl", "fisher_rao", "hellinger"):
        acc = _knn(Xs[~ts], hs[~ts], Xs[ts], hs[ts], g)
        print(f"    {g:11s}: accuracy = {acc:.3f}")

    print("\n  TAREA 2 (downstream real) — contenido vs función, promedio por cabeza:")
    H = head.max() + 1
    accs = {g: [] for g in ("l2", "kl", "fisher_rao")}
    for hh in range(H):
        m = head == hh
        Xh, fh, th = X[m], isfun[m], te[m]
        if th.sum() < 5 or (~th).sum() < 5 or len(set(fh[~th])) < 2:
            continue
        for g in accs:
            accs[g].append(_knn(Xh[~th], fh[~th], Xh[th], fh[th], g, k=9))
    base = max(np.mean(isfun), 1 - np.mean(isfun))
    print(f"    baseline (clase mayoritaria) = {base:.3f}")
    for g in accs:
        print(f"    {g:11s}: accuracy media = {np.mean(accs[g]):.3f}  (sobre {len(accs[g])} cabezas)")


if __name__ == "__main__":
    main()
