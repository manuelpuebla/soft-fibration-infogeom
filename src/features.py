"""Distributional node features on the simplex + a tunable noise model.

Each node gets a probability distribution (a point on Δ^{d-1}), mimicking a softmax
attention row. In the CLEAN case, nodes in the same fiber share the same
distribution (the empirical analogue of Velarde's Theorem 3). A noise model of
magnitude ``sigma`` then makes same-fiber distributions close-but-not-equal -- the
realistic regime where the exact fibration breaks and a *soft* fibration is needed.

Two noise models (both keep E[noisy] ~ clean and live on the simplex):
  - "logit"     : softmax( log(p) + sigma * N(0, I) )   -- natural for softmax rows.
  - "dirichlet" : Dirichlet( p / sigma^2 )              -- concentration ~ 1/sigma^2.

NOTE (methodology): the noise model carries its own geometry, so Fase 4 must sweep
BOTH models -- otherwise the L2-vs-Bregman comparison (H2) could be biased by the
noise being aligned with one geometry.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from graphgen import lift, random_minimal_base


def _softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def random_simplex_points(k, d, rng, concentration=1.0):
    """k points on Δ^{d-1} ~ Dirichlet(concentration,...). concentration=1 uniform on the
    simplex; <1 peaked near the vertices (boundary, large Amari-Chentsov cubic |T|); >1
    concentrated near the center 1/d (small |T|). Shape (k, d)."""
    return rng.dirichlet(concentration * np.ones(d), size=k)


def clean_features(phi, d, rng, concentration=1.0):
    """Assign each node the (distinct) distribution of its fiber.

    Returns (clean, fiber_dist): clean is node->vector (equal within a fiber);
    fiber_dist is fiber->vector. `concentration` controls where the fiber signals live on
    the simplex (center vs boundary -- used to vary |T| for H6.5).
    """
    fibers = sorted(set(phi.values()), key=repr)
    pts = random_simplex_points(len(fibers), d, rng, concentration=concentration)
    fiber_dist = {f: pts[i] for i, f in enumerate(fibers)}
    clean = {v: fiber_dist[phi[v]].copy() for v in phi}
    return clean, fiber_dist


def add_noise(feats, sigma, rng, model="logit"):
    """Perturb each node's distribution by magnitude sigma; returns a new dict."""
    out = {}
    for v, p in feats.items():
        if model == "logit":
            logits = np.log(np.clip(p, 1e-12, None)) + sigma * rng.standard_normal(len(p))
            out[v] = _softmax(logits)
        elif model == "dirichlet":
            alpha = np.clip(p, 1e-6, None) / (sigma ** 2 + 1e-12)
            out[v] = rng.dirichlet(alpha)
        elif model == "additive":
            # m-flat (E[.] = p, like dirichlet) but kept in the INTERIOR: centered Gaussian
            # on the simplex tangent + a floor, so no boundary -> no log blow-up of the
            # geometric centroid. Used to disambiguate the dirichlet/geometric artifact.
            eps = rng.standard_normal(len(p))
            eps = eps - eps.mean()                    # sum-zero -> stays on the simplex tangent
            q = np.clip(p + sigma * eps, 1e-3, None)  # floor keeps entries away from 0
            out[v] = q / q.sum()
        else:
            raise ValueError(f"unknown noise model: {model}")
    return out


def structured_clean_features(phi, d, rng, width=1.5):
    """SUPPORT-STRUCTURED signals (H7.3): each fiber is a bump on an ordered grid {0..d-1};
    fibers differ by the bump POSITION (a transport/shift). Returns (clean, fiber_dist, mu)."""
    fibers = sorted(set(phi.values()), key=repr)
    pos = np.linspace(1.5, d - 2.5, len(fibers))
    mu = {f: float(pos[i]) for i, f in enumerate(fibers)}
    grid = np.arange(d)

    def bump(c):
        b = np.exp(-((grid - c) ** 2) / (2.0 * width ** 2))
        return b / b.sum()

    fiber_dist = {f: bump(mu[f]) for f in fibers}
    clean = {v: fiber_dist[phi[v]].copy() for v in phi}
    return clean, fiber_dist, mu


def transport_noise(feats, shift_sigma, rng):
    """TRANSPORT noise: move mass along the ordered support by a random per-node shift.
    OT sees a shifted bump as close; KL/L2 see it as far (the support-aware vs pointwise gap)."""
    out = {}
    for v, p in feats.items():
        grid = np.arange(len(p))
        q = np.interp(grid - shift_sigma * rng.standard_normal(), grid, p, left=0.0, right=0.0)
        s = q.sum()
        out[v] = q / s if s > 1e-12 else np.asarray(p, dtype=float).copy()
    return out


def features_to_array(feat_dict, nodes=None):
    """Stack node->vector dict into an array [len(nodes), d] in `nodes` order."""
    if nodes is None:
        nodes = sorted(feat_dict)
    return np.array([feat_dict[v] for v in nodes]), list(nodes)


@dataclass
class Instance:
    """A reproducible toy instance: graph + ground-truth fibers + clean/noisy features."""
    G: Any
    phi: dict            # node -> fiber (ground truth)
    fiber_dist: dict     # fiber -> clean distribution
    clean: dict          # node -> clean distribution
    noisy: dict          # node -> noisy distribution
    sigma: float
    d: int
    seed: int
    noise_model: str


def make_instance(B, fiber_sizes, d, sigma, seed, noise_model="logit", intra_fiber_m=0,
                  concentration=1.0):
    """Lift base B, attach clean fiber distributions, add sigma-noise. Reproducible by seed.

    intra_fiber_m > 0 adds intra-fiber pooling (Fase 5); see graphgen.lift.
    concentration controls where the fiber signals live on the simplex (H6.5).
    """
    rng = np.random.default_rng(seed)
    G, phi = lift(B, fiber_sizes, rng, intra_fiber_m=intra_fiber_m)
    clean, fiber_dist = clean_features(phi, d, rng, concentration=concentration)
    noisy = add_noise(clean, sigma, rng, model=noise_model)
    return Instance(G=G, phi=phi, fiber_dist=fiber_dist, clean=clean, noisy=noisy,
                    sigma=float(sigma), d=int(d), seed=int(seed), noise_model=noise_model)


def make_random_instance(n_base, p, d, sigma, seed, fiber_size_range=(1, 5),
                         noise_model="logit", intra_fiber_m=0, concentration=1.0):
    """Same as make_instance but with a random fibration-minimal base of n_base nodes.

    intra_fiber_m > 0 enables intra-fiber pooling (Fase 5): a loop-free base is used so the
    intra-fiber multiplicity is exactly m; fiber sizes must be >= m + 1.
    concentration controls where the fiber signals live on the simplex (H6.5).
    """
    rng = np.random.default_rng(seed)
    self_loop_p = 0.0 if intra_fiber_m > 0 else None
    B = random_minimal_base(n_base, p, rng, self_loop_p=self_loop_p)
    sizes = {b: int(rng.integers(*fiber_size_range)) for b in B.nodes}
    G, phi = lift(B, sizes, rng, intra_fiber_m=intra_fiber_m)
    clean, fiber_dist = clean_features(phi, d, rng, concentration=concentration)
    noisy = add_noise(clean, sigma, rng, model=noise_model)
    return Instance(G=G, phi=phi, fiber_dist=fiber_dist, clean=clean, noisy=noisy,
                    sigma=float(sigma), d=int(d), seed=int(seed), noise_model=noise_model)
