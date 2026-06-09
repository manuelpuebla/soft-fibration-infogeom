"""Soft balanced coloring: Velarde's fibration, softened with a geometry.

Each node carries a distribution. We smooth it over the closed in-neighborhood for a
few rounds using the method's CENTROID (the aggregation), then cluster the resulting
embeddings under the (symmetrized) method's DIVERGENCE (the grouping). A *method* --
one of {euclidean, kl_m, kl_e, fisher_rao} -- fixes BOTH the centroid and the divergence,
so the only thing that changes between the L2 baseline and the info-geometric variants
is the geometry. Output: a soft fibration, node -> cluster id.

Notes
-----
* Few rounds (small ``n_rounds``) on purpose: many rounds over-smooth (the GNN
  over-smoothing problem) and collapse fibers. ``n_rounds`` is a hyperparameter
  (like #GNN layers), swept in Fase 4.
* Grouping uses the *symmetrized* divergence (Jeffreys for KL; identity for L2 /
  Fisher-Rao). The asymmetry of KL lives in the centroid (m- vs e-side), not the
  clustering metric.
* The tolerance ``eps`` is method-specific (KL, L2, Fisher-Rao have different scales),
  so Fase 4 sweeps eps per method. Pass ``n_clusters`` instead to use an oracle K and
  isolate the geometry from the eps-selection confound.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from divergences import get_method


def _refine(G, emb, centroid, n_rounds):
    """Smooth embeddings over the closed in-neighborhood with the method's centroid."""
    nodes = list(G.nodes)
    for _ in range(n_rounds):
        nxt = {}
        for v in nodes:
            group = [emb[v]] + [emb[u] for u in G.predecessors(v)]
            nxt[v] = centroid(np.asarray(group, dtype=float))
        emb = nxt
    return emb


def _pairwise_sym(divergence, X):
    """Symmetric distance matrix D[i,j] = (div(i,j)+div(j,i))/2."""
    n = len(X)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = 0.5 * (divergence(X[i], X[j]) + divergence(X[j], X[i]))
    return D


def soft_coloring(G, feats, method="euclidean", n_rounds=1, eps=None,
                  n_clusters=None, linkage="average"):
    """Soft fibration of G under `method`. Give exactly one of `eps` / `n_clusters`.

    Returns
    -------
    dict node -> int  (cluster / soft-fiber id)
    """
    if (eps is None) == (n_clusters is None):
        raise ValueError("give exactly one of eps / n_clusters")
    divergence, centroid = get_method(method)
    nodes = list(G.nodes)
    emb = {v: np.asarray(feats[v], dtype=float) for v in nodes}
    emb = _refine(G, emb, centroid, n_rounds)

    X = np.array([emb[v] for v in nodes])
    D = _pairwise_sym(divergence, X)
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        distance_threshold=eps,
        metric="precomputed",
        linkage=linkage,
    )
    labels = model.fit_predict(D)
    return {v: int(c) for v, c in zip(nodes, labels)}
