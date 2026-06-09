"""H7.8c (¿las cabezas forman fibras suaves? ¿qué geometría las agrupa de forma más estable?)
+ H7.8d (over-smoothing real: ¿colapsan las representaciones con la profundidad?).

H7.8c: cada cabeza -> perfil de atención por OFFSET RELATIVO (k-q), una distribución (soporte
ordenado). Agrupar las 72 cabezas; ESTABILIDAD = ARI entre el agrupamiento en dos mitades de
los textos. Mayor estabilidad = la geometría captura mejor la estructura de fibras.

    python src/run_attn2.py
"""
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score as ARI

from attention import attentions, get_model
from run_attn import TEXTS
from structural import cluster


def head_profiles(texts, W=10):
    profs = None
    for text in texts:
        att, n = attentions(text)
        a = att.reshape(att.shape[0] * att.shape[1], att.shape[2], att.shape[3])  # [LH, q, k]
        if profs is None:
            profs = np.zeros((a.shape[0], 2 * W + 1))
        for q in range(n):
            for k in range(max(0, q - W), min(n, q + W + 1)):
                profs[:, k - q + W] += a[:, q, k]
    return profs / np.clip(profs.sum(1, keepdims=True), 1e-12, None)


def h78c():
    print("== H7.8c: cabezas como fibras suaves (perfil por offset relativo); estabilidad ==")
    A = head_profiles(TEXTS[:8])
    B = head_profiles(TEXTS[8:])
    nodes = list(range(A.shape[0]))
    print(f"  {A.shape[0]} cabezas, perfil dim {A.shape[1]} (soporte ordenado)")
    for geom in ("l2", "kl", "fisher_rao", "wasserstein"):
        ca = cluster({i: A[i] for i in nodes}, nodes, cluster_div=geom, n_clusters=12)
        cb = cluster({i: B[i] for i in nodes}, nodes, cluster_div=geom, n_clusters=12)
        st = ARI([ca[i] for i in nodes], [cb[i] for i in nodes])
        print(f"    {geom:11s}: estabilidad ARI(mitad A vs B) = {st:.3f}", flush=True)


def h78d():
    print("\n== H7.8d: over-smoothing (coseno medio inter-token por capa) ==")
    tok, mdl = get_model()
    sims = defaultdict(list)
    for text in TEXTS:
        enc = tok(text, return_tensors="pt", truncation=True, max_length=64)
        with torch.no_grad():
            out = mdl(**enc, output_hidden_states=True)
        for ll, h in enumerate(out.hidden_states):
            X = h.squeeze(0).numpy()
            Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
            S = Xn @ Xn.T
            n = len(X)
            sims[ll].append((S.sum() - n) / (n * (n - 1)))
    for ll in sorted(sims):
        bar = "█" * int(40 * max(0, np.mean(sims[ll])))
        print(f"  capa {ll}: coseno medio = {np.mean(sims[ll]):+.3f}  {bar}")


if __name__ == "__main__":
    h78c()
    h78d()
