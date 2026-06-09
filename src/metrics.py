"""Metrics for the soft fibration experiment.

  - recovery_scores       : ARI / NMI of a soft coloring vs the planted fibers (H1, H2).
  - fiber_aggregation_error : with the TRUE fibers, aggregate each fiber's noisy features
                              by a centroid and measure divergence to the true fiber
                              distribution -- which centroid conserves the fiber info best
                              (H3), isolated from the clustering quality.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from divergences import CENTROIDS, DIVERGENCES, get_method


def recovery_scores(col, phi):
    """ARI / NMI of a coloring `col` (node->cluster) vs ground-truth fibers `phi`."""
    nodes = list(phi)
    truth = [phi[v] for v in nodes]
    pred = [col[v] for v in nodes]
    return {
        "ari": float(adjusted_rand_score(truth, pred)),
        "nmi": float(normalized_mutual_info_score(truth, pred)),
        "n_clusters_found": int(len(set(pred))),
        "n_fibers_true": int(len(set(truth))),
    }


def _sym(div, a, b):
    return 0.5 * (div(a, b) + div(b, a))


def fiber_aggregation_error(instance, centroid_name, div_name="kl"):
    """H3: aggregate each TRUE fiber's noisy features by `centroid_name`; return the mean
    (symmetrized) divergence between the aggregate and the fiber's true distribution.

    Lower = the centroid recovers the fiber distribution better from noisy samples.
    """
    cen = CENTROIDS[centroid_name]
    div = DIVERGENCES[div_name]
    groups = defaultdict(list)
    for v in instance.G.nodes:
        groups[instance.phi[v]].append(instance.noisy[v])
    errs = [_sym(div, instance.fiber_dist[f], cen(np.array(P))) for f, P in groups.items()]
    return float(np.mean(errs))


def compression_error_endtoend(instance, col, method, div_name="kl"):
    """Secondary: collapse G into the RECOVERED clusters of `col`, aggregate by the
    method's centroid, and measure reconstruction of each node's true fiber distribution.
    Conflates clustering quality with centroid quality (unlike fiber_aggregation_error).
    """
    _, cen = get_method(method)
    div = DIVERGENCES[div_name]
    groups = defaultdict(list)
    for v in instance.G.nodes:
        groups[col[v]].append(instance.noisy[v])
    rep = {c: cen(np.array(P)) for c, P in groups.items()}
    errs = [_sym(div, instance.fiber_dist[instance.phi[v]], rep[col[v]])
            for v in instance.G.nodes]
    return float(np.mean(errs))


def embedding_bias_by_round(inst, agg_centroid, n_rounds, setting="S1", round_sigma=None,
                            round_model=None, rng=None, div_name="kl"):
    """Per-round diagnostic of message-passing embeddings vs the *noiseless* trajectory.

    Reference = message-passing on clean features with the same centroid (what the loop
    would compute without noise). Compares the noisy run to it, round by round:
      - bias    : div( fiber-mean of noisy embeddings , clean-trajectory embedding )
                  -- the *systematic* drift (variance cancels in the fiber-mean).
      - within  : mean div( node embedding , fiber-mean ) -- within-fiber spread (denoising).
      - min_entry: smallest simplex entry seen -- boundary proximity (geometric-centroid
                   artifact, esp. under dirichlet noise where samples hit the boundary).
    Returns a list of dicts (length n_rounds+1).
    """
    from structural import messagepass

    div = DIVERGENCES[div_name]
    _, ref = messagepass(inst.G, inst.clean, agg_centroid=agg_centroid, n_rounds=n_rounds,
                         return_history=True)
    if setting == "S1":
        _, hist = messagepass(inst.G, inst.noisy, agg_centroid=agg_centroid,
                              n_rounds=n_rounds, return_history=True)
    else:  # S2: fresh noise each round
        _, hist = messagepass(inst.G, inst.clean, agg_centroid=agg_centroid, n_rounds=n_rounds,
                              round_noise=(round_sigma, round_model), rng=rng,
                              return_history=True)

    fibers = defaultdict(list)
    for v in inst.G.nodes:
        fibers[inst.phi[v]].append(v)

    out = []
    for t in range(n_rounds + 1):
        biases, withins, min_entry = [], [], 1.0
        for vs in fibers.values():
            emb = np.array([hist[t][v] for v in vs])
            fmean = emb.mean(axis=0)
            fmean = fmean / fmean.sum()
            biases.append(_sym(div, fmean, ref[t][vs[0]]))
            withins.append(float(np.mean([_sym(div, hist[t][v], fmean) for v in vs])))
            min_entry = min(min_entry, float(emb.min()))
        out.append(dict(round=t, bias=float(np.mean(biases)),
                        within=float(np.mean(withins)), min_entry=min_entry))
    return out


def fiber_separation(emb, phi, div_name="kl"):
    """Mean symmetrized divergence between fiber-mean embeddings -- inter-fiber separation.
    Over-smoothing drives this to 0 (all fibers converge to a consensus). Measured in a
    FIXED divergence so it is comparable across aggregation centroids."""
    div = DIVERGENCES[div_name]
    groups = defaultdict(list)
    for v, e in emb.items():
        groups[phi[v]].append(e)
    means = {}
    for f, P in groups.items():
        m = np.mean(P, axis=0)
        means[f] = m / m.sum()
    fs = list(means)
    ds = [_sym(div, means[fs[i]], means[fs[j]])
          for i in range(len(fs)) for j in range(i + 1, len(fs))]
    return float(np.mean(ds)) if ds else 0.0


def bregman_information(emb, phi, div_name="kl"):
    """Bregman-ANOVA of the embeddings (Banerjee et al.): Total = Within + Between, exact
    for the arithmetic-mean representative and a Bregman divergence (KL).
      within  : (1/n) sum_i D(x_i, fiber-mean)            [intra-fiber spread]
      between : (1/n) sum_f n_f D(fiber-mean_f, global)   [inter-fiber spread]
      ratio   : between / within                          [separability index, H6.3]
    """
    div = DIVERGENCES[div_name]
    nodes = list(emb)
    n = len(nodes)
    X = np.array([emb[v] for v in nodes])
    gmean = X.mean(axis=0)
    gmean = gmean / gmean.sum()
    groups = defaultdict(list)
    for v in nodes:
        groups[phi[v]].append(emb[v])
    within = between = 0.0
    for P in groups.values():
        P = np.array(P)
        mu = P.mean(axis=0)
        mu = mu / mu.sum()
        within += sum(div(p, mu) for p in P)
        between += len(P) * div(mu, gmean)
    within, between = within / n, between / n
    total = float(np.mean([div(emb[v], gmean) for v in nodes]))
    ratio = between / within if within > 1e-12 else float("inf")
    return dict(within=float(within), between=float(between), total=total, ratio=float(ratio))
