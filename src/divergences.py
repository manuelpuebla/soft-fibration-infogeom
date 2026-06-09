"""Divergences and centroids on the probability simplex --- the three geometries.

  - L2          : Euclidean (squared). The "wrong" baseline.
  - KL          : the Bregman divergence of the simplex's dually-flat structure
                  (potential phi = negative Shannon entropy). Asymmetric, so two
                  sided centroids (Nielsen):
                    * right-sided  argmin_c sum_i KL(p_i || c)  = ARITHMETIC mean  (m-centroid)
                    * left-sided   argmin_c sum_i KL(c || p_i)  = norm. GEOMETRIC mean (e-centroid)
  - Fisher-Rao  : Riemannian geodesic geometry of the Fisher metric.
                  distance  d(p,q) = 2 * arccos( sum_i sqrt(p_i q_i) );
                  centroid  = Frechet mean via Karcher iteration on the sqrt-sphere.

Comparing dually-flat (KL/Bregman) vs Riemannian (Fisher-Rao) lets us ask not only
"info-geometry vs Euclidean" but *which* info-geometry matters.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def _clip(p):
    p = np.clip(np.asarray(p, float), EPS, None)
    return p / p.sum()


def _clip_rows(P):
    P = np.clip(np.asarray(P, float), EPS, None)
    return P / P.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------- divergences
def l2(p, q):
    """Squared Euclidean distance."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    return float(np.sum((p - q) ** 2))


def kl(p, q):
    """KL(p || q) = Bregman divergence for phi = -H on the simplex."""
    p, q = _clip(p), _clip(q)
    return float(np.sum(p * np.log(p / q)))


def fisher_rao(p, q):
    """Fisher-Rao geodesic distance on the simplex."""
    p, q = _clip(p), _clip(q)
    bc = float(np.sum(np.sqrt(p * q)))            # Bhattacharyya coefficient
    return float(2.0 * np.arccos(min(1.0, max(-1.0, bc))))


def hilbert(p, q):
    """Hilbert (Birkhoff) projective metric on the simplex: log(max(p/q)/min(p/q)).
    Info-monotone, non-Riemannian, cheap (Nielsen-Sun). Permutation-invariant (info-geom)."""
    r = _clip(p) / _clip(q)
    return float(np.log(r.max()) - np.log(r.min()))


def hellinger(p, q):
    """Hellinger distance (1/sqrt(2))||sqrt(p)-sqrt(q)||. Permutation-invariant (info-geom)."""
    p, q = _clip(p), _clip(q)
    return float(np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))


def wasserstein_1d(p, q):
    """W1 on an ORDERED support {0..d-1} (ground metric |i-j|) = L1 between CDFs.
    SUPPORT-AWARE (uses the geometry of the coordinates) -- NOT permutation-invariant."""
    p, q = _clip(p), _clip(q)
    return float(np.sum(np.abs(np.cumsum(p) - np.cumsum(q))))


# ----------------------------------------------------------------------- centroids
def centroid_arithmetic(P, weights=None):
    """m-centroid = right-sided KL/Bregman centroid = (weighted) center of mass."""
    P = np.asarray(P, float)
    w = _weights(weights, len(P))
    c = (w[:, None] * P).sum(axis=0)
    return c / c.sum()


def centroid_geometric(P, weights=None):
    """e-centroid = left-sided KL/Bregman centroid = normalized weighted geometric mean."""
    P = _clip_rows(P)
    w = _weights(weights, len(P))
    logc = (w[:, None] * np.log(P)).sum(axis=0)
    c = np.exp(logc - logc.max())
    return c / c.sum()


def centroid_fisher_rao(P, weights=None, n_iter=30):
    """Frechet mean under Fisher-Rao: Karcher iteration on the sqrt-sphere."""
    P = _clip_rows(P)
    w = _weights(weights, len(P))
    U = np.sqrt(P)                                # unit vectors on the nonneg sphere
    mu = (w[:, None] * U).sum(axis=0)
    mu = mu / np.linalg.norm(mu)                  # init: projected mean
    for _ in range(n_iter):
        dots = np.clip(U @ mu, -1.0, 1.0)
        thetas = np.arccos(dots)
        V = U - dots[:, None] * mu                # tangent components
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        logs = np.where(norms > EPS, V / np.maximum(norms, EPS) * thetas[:, None], 0.0)
        avg = (w[:, None] * logs).sum(axis=0)
        n = np.linalg.norm(avg)
        if n < 1e-12:
            break
        mu = np.cos(n) * mu + np.sin(n) * (avg / n)
        mu = mu / np.linalg.norm(mu)
    p = mu ** 2
    return p / p.sum()


def centroid_power(P, a, weights=None):
    """alpha-centroid: the (weighted) power/Holder mean per coordinate, normalized.

        a -> 0  : geometric mean (e-centroid)      a = 1 : arithmetic mean (m-centroid)
        a < 0   : sharper than geometric           a > 1 : smoother than arithmetic

    A single knob interpolating/extending the e<->m axis (Fase 6). Connects to Amari's
    alpha-family; the e/m gap is governed by the Amari-Chentsov cubic tensor (=0 -> e=m)."""
    P = _clip_rows(P)
    w = _weights(weights, len(P))
    if abs(a) < 1e-9:
        logc = (w[:, None] * np.log(P)).sum(axis=0)
        c = np.exp(logc - logc.max())
    else:
        c = ((w[:, None] * P ** a).sum(axis=0)) ** (1.0 / a)
    return c / c.sum()


def power_centroid(a):
    """Return a centroid callable M_a (for passing into messagepass / experiments)."""
    return lambda P, weights=None: centroid_power(P, a, weights)


def centroid_wasserstein_1d(P, weights=None, n_q=400):
    """Wasserstein-2 barycenter on an ordered support {0..d-1}: average of the QUANTILE
    functions (McCann/displacement interpolation). Averages POSITIONS (transport), unlike
    the m/e centroids that average MASSES. The matched centroid for transport noise (Q3.4)."""
    P = _clip_rows(np.atleast_2d(P))
    n, d = P.shape
    w = _weights(weights, n)
    grid = np.arange(d)
    qs = (np.arange(n_q) + 0.5) / n_q
    qbar = np.zeros(n_q)
    for i in range(n):
        qbar += w[i] * np.interp(qs, np.cumsum(P[i]), grid)   # quantile fn = inverse CDF
    bary, _ = np.histogram(qbar, bins=np.arange(d + 1) - 0.5)
    bary = bary.astype(float)
    s = bary.sum()
    return bary / s if s > 0 else np.ones(d) / d


def _weights(weights, n):
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    return w / w.sum()


# --------------------------------------------------------------------- method registry
# A "method" = (divergence used for grouping, centroid used for aggregation).
DIVERGENCES = {"l2": l2, "kl": kl, "fisher_rao": fisher_rao,
               "hilbert": hilbert, "hellinger": hellinger, "wasserstein": wasserstein_1d}
CENTROIDS = {"arithmetic": centroid_arithmetic,
             "geometric": centroid_geometric,
             "fisher_rao": centroid_fisher_rao}

METHODS = {
    "euclidean":  ("l2", "arithmetic"),          # baseline: L2 + arithmetic mean
    "kl_m":       ("kl", "arithmetic"),          # KL grouping + m-aggregation
    "kl_e":       ("kl", "geometric"),           # KL grouping + e-aggregation (full Bregman)
    "fisher_rao": ("fisher_rao", "fisher_rao"),  # Riemannian
}


def get_method(name):
    """name -> (divergence_fn, centroid_fn)."""
    dname, cname = METHODS[name]
    return DIVERGENCES[dname], CENTROIDS[cname]
