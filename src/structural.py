"""Fase 5: message-passing with intra-fiber pooling, decoupled aggregation/clustering.

Unlike `soft_coloring` (which couples divergence+centroid via a 'method'), here the
AGGREGATION centroid and the CLUSTERING divergence are chosen *separately*, so we can hold
the clustering fixed and isolate the effect of the aggregation geometry -- the centroid
duality (e/m) that Fase 5 puts to the test.

Noise settings:
  - S1 (round_noise=None): noise enters once, in the input features; message-passing
    denoises the fixed noisy samples over the intra-fiber pool.
  - S2 (round_noise=(sigma, model)): fresh noise is injected after each aggregation round
    (a noisy GNN layer); a mismatched centroid's bias accumulates across rounds.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from divergences import CENTROIDS, DIVERGENCES
from features import add_noise


def messagepass(G, feats, agg_centroid="arithmetic", n_rounds=1, round_noise=None,
                rng=None, return_history=False):
    """Smooth features over the closed in-neighborhood with `agg_centroid`.

    round_noise: None (S1) or (sigma, model) to inject fresh noise after each round (S2);
    S2 requires `rng`. Returns final {node: embedding}, plus the per-round history
    (list of {node: embedding}, index 0 = input) if `return_history`.
    """
    if round_noise is not None and rng is None:
        raise ValueError("round_noise (S2) requires rng")
    centroid = agg_centroid if callable(agg_centroid) else CENTROIDS[agg_centroid]
    nodes = list(G.nodes)
    emb = {v: np.asarray(feats[v], dtype=float) for v in nodes}
    history = [dict(emb)]
    for _ in range(n_rounds):
        nxt = {}
        for v in nodes:
            group = [emb[v]] + [emb[u] for u in G.predecessors(v)]
            nxt[v] = centroid(np.asarray(group, dtype=float))
        if round_noise is not None:
            sigma, model = round_noise
            nxt = add_noise(nxt, sigma, rng, model=model)
        emb = nxt
        history.append(dict(emb))
    return (emb, history) if return_history else emb


def _pairwise_sym(divergence, X):
    n = len(X)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = 0.5 * (divergence(X[i], X[j]) + divergence(X[j], X[i]))
    return D


def cluster(emb, nodes, cluster_div="kl", eps=None, n_clusters=None, linkage="average"):
    """Cluster the embeddings under the (symmetrized) `cluster_div`. Returns node->cluster."""
    if (eps is None) == (n_clusters is None):
        raise ValueError("give exactly one of eps / n_clusters")
    nodes = list(nodes)
    X = np.array([emb[v] for v in nodes])
    D = _pairwise_sym(DIVERGENCES[cluster_div], X)
    model = AgglomerativeClustering(n_clusters=n_clusters, distance_threshold=eps,
                                    metric="precomputed", linkage=linkage)
    labels = model.fit_predict(D)
    return {v: int(c) for v, c in zip(nodes, labels)}


def recover(G, feats, agg_centroid="arithmetic", cluster_div="kl", n_rounds=1,
            round_noise=None, rng=None, eps=None, n_clusters=None, linkage="average"):
    """Message-pass with `agg_centroid`, then cluster with `cluster_div`. node->cluster."""
    emb = messagepass(G, feats, agg_centroid=agg_centroid, n_rounds=n_rounds,
                      round_noise=round_noise, rng=rng)
    return cluster(emb, G.nodes, cluster_div=cluster_div, eps=eps,
                   n_clusters=n_clusters, linkage=linkage)


# noise model -> (matched centroid [unbiased], mismatched centroid [biased]) -- the duality.
# `additive` is m-flat like dirichlet (arithmetic matched) but interior (no boundary).
MATCHED = {"logit": "geometric", "dirichlet": "arithmetic", "additive": "arithmetic"}
MISMATCHED = {"logit": "arithmetic", "dirichlet": "geometric", "additive": "geometric"}
