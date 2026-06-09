"""Divergence-parametrized k-means (Lloyd) -- the CENTROID-based algorithm, to contrast
with the distance-only agglomerative-average used in Fases 4-6 (H7.4).

For a Bregman divergence the optimal centroid is the arithmetic mean (Banerjee et al. 2005,
*Clustering with Bregman Divergences*); for Fisher-Rao it is the Frechet mean. So this is
Bregman k-means (KL) / Euclidean k-means (L2) / Fisher k-means, sharing one Lloyd loop.
Reference implementations: bregclus (juselara1), klkmeans (flaviovdf). We implement our own
(vectorized assignment) for control + numpy-1.26/py3.14 compatibility.
"""
from __future__ import annotations

import numpy as np

from divergences import centroid_arithmetic, centroid_fisher_rao

EPS = 1e-12
_CENTROID = {"l2": centroid_arithmetic, "kl": centroid_arithmetic,  # right-sided Bregman = mean
             "fisher_rao": centroid_fisher_rao}


def _assign_dist(X, C, geom):
    """Vectorized n x K distance D[i,k] (data x_i in the first slot)."""
    if geom == "l2":
        return ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    Xc, Cc = np.clip(X, EPS, None), np.clip(C, EPS, None)
    if geom == "kl":                       # KL(x||c) = sum x log x - x . log c
        return (Xc * np.log(Xc)).sum(1)[:, None] - Xc @ np.log(Cc).T
    if geom == "fisher_rao":               # 2 arccos( sum sqrt(x c) )
        bc = np.clip(np.sqrt(Xc) @ np.sqrt(Cc).T, -1.0, 1.0)
        return 2.0 * np.arccos(bc)
    raise ValueError(geom)


def kmeans_div(X, K, geom="kl", rng=None, n_init=6, max_iter=60):
    """Lloyd's k-means with a divergence assignment + the matching centroid. Returns labels."""
    rng = np.random.default_rng() if rng is None else rng
    X = np.asarray(X, dtype=float)
    cen = _CENTROID[geom]
    n = len(X)
    best_labels, best_cost = None, np.inf
    for _ in range(n_init):
        C = X[rng.choice(n, K, replace=False)].copy()
        labels = -np.ones(n, dtype=int)
        for _ in range(max_iter):
            new = _assign_dist(X, C, geom).argmin(1)
            if np.array_equal(new, labels):
                break
            labels = new
            for k in range(K):
                pts = X[labels == k]
                C[k] = cen(pts) if len(pts) else X[rng.integers(n)]
        cost = float(_assign_dist(X, C, geom)[np.arange(n), labels].sum())
        if cost < best_cost:
            best_cost, best_labels = cost, labels.copy()
    return best_labels
