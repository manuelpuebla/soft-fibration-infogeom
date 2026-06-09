"""Own correctness of divergences + centroids.

The sided KL/Bregman centroids are validated with an *optimization oracle*: we check
that our closed-form centroid attains an objective no worse than a numerical minimizer
over the simplex -- i.e. it really is the argmin that defines the sided centroid.
"""
import numpy as np
import pytest
from scipy.optimize import minimize

from divergences import (EPS, centroid_arithmetic, centroid_fisher_rao,
                         centroid_geometric, fisher_rao, get_method, kl, l2)

RNG = np.random.default_rng(0)


def _softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def rand_dists(n, d):
    return RNG.dirichlet(np.ones(d), size=n)


def on_simplex(p, tol=1e-9):
    return bool(np.all(p >= -tol) and abs(p.sum() - 1.0) < 1e-6)


def _min_on_simplex(f, d, restarts=8):
    best = None
    for _ in range(restarts):
        res = minimize(lambda z: f(_softmax(z)), RNG.standard_normal(d),
                       method="Nelder-Mead",
                       options=dict(xatol=1e-9, fatol=1e-12, maxiter=8000))
        c = _softmax(res.x)
        v = f(c)
        if best is None or v < best:
            best = v
    return best


def test_identities_and_symmetry():
    p = np.array([0.2, 0.3, 0.5])
    q = np.array([0.4, 0.4, 0.2])
    assert kl(p, p) == 0.0 and l2(p, p) == 0.0 and abs(fisher_rao(p, p)) < 1e-9
    assert abs(l2(p, q) - l2(q, p)) < 1e-12              # L2 symmetric
    assert abs(fisher_rao(p, q) - fisher_rao(q, p)) < 1e-12  # Fisher-Rao symmetric
    assert abs(kl(p, q) - kl(q, p)) > 1e-3               # KL asymmetric


def test_kl_equals_bregman_of_negentropy():
    p, q = rand_dists(2, 4)
    phi = lambda x: np.sum(x * np.log(np.clip(x, EPS, None)))      # negative Shannon entropy
    grad = lambda x: np.log(np.clip(x, EPS, None)) + 1.0
    breg = phi(p) - phi(q) - np.dot(grad(q), p - q)
    assert abs(breg - kl(p, q)) < 1e-9


def test_arithmetic_is_right_sided_kl_centroid():
    P = rand_dists(5, 4)
    ours = centroid_arithmetic(P)
    f = lambda c: sum(kl(p, c) for p in P)      # right-sided: min_c sum KL(p_i || c)
    assert f(ours) <= _min_on_simplex(f, 4) + 1e-6


def test_geometric_is_left_sided_kl_centroid():
    P = rand_dists(5, 4)
    ours = centroid_geometric(P)
    f = lambda c: sum(kl(c, p) for p in P)      # left-sided: min_c sum KL(c || p_i)
    assert f(ours) <= _min_on_simplex(f, 4) + 1e-6


def test_fisher_rao_centroid_is_frechet_mean():
    P = rand_dists(5, 4)
    ours = centroid_fisher_rao(P)
    f = lambda c: sum(fisher_rao(c, p) ** 2 for p in P)
    assert f(ours) <= _min_on_simplex(f, 4) + 1e-4


def test_centroids_on_simplex():
    P = rand_dists(6, 5)
    for cen in (centroid_arithmetic, centroid_geometric, centroid_fisher_rao):
        assert on_simplex(cen(P))


def test_geometric_differs_from_arithmetic():
    # the e- and m-centroids genuinely differ (this is what makes the experiment non-trivial)
    P = rand_dists(5, 4)
    assert not np.allclose(centroid_arithmetic(P), centroid_geometric(P), atol=1e-3)


def test_method_registry():
    div, cen = get_method("kl_e")
    assert div is kl and cen is centroid_geometric
    div, cen = get_method("euclidean")
    assert div is l2 and cen is centroid_arithmetic


def test_wasserstein_barycenter_averages_positions():
    from divergences import centroid_arithmetic, centroid_wasserstein_1d, wasserstein_1d
    d = 21
    g = np.arange(d)

    def bump(c, w=1.0):
        b = np.exp(-((g - c) ** 2) / (2 * w ** 2))
        return b / b.sum()

    P = np.array([bump(5), bump(15)])
    bary = centroid_wasserstein_1d(P)
    assert abs(int(np.argmax(bary)) - 10) <= 1                  # single bump at avg position
    # closer to bump@10 (in W1) than the arithmetic mean (which is bimodal)
    assert wasserstein_1d(bary, bump(10)) < wasserstein_1d(centroid_arithmetic(P), bump(10))


def test_new_divergences_metric_properties():
    from divergences import hellinger, hilbert, wasserstein_1d
    p = np.array([0.2, 0.3, 0.5])
    q = np.array([0.5, 0.2, 0.3])
    for D in (hilbert, hellinger, wasserstein_1d):
        assert abs(D(p, p)) < 1e-9                      # identity
        assert abs(D(p, q) - D(q, p)) < 1e-9            # symmetric
        assert D(p, q) >= 0
    # W1 on ordered support: deltas at positions 0 and 2 -> transport cost 2
    assert abs(wasserstein_1d(np.array([1.0, 0, 0]), np.array([0, 0, 1.0])) - 2.0) < 1e-6


def test_centroid_power_interpolates_e_and_m():
    from divergences import centroid_power, power_centroid
    P = rand_dists(6, 4)
    assert np.allclose(centroid_power(P, 1.0), centroid_arithmetic(P), atol=1e-9)  # a=1 -> m
    assert np.allclose(centroid_power(P, 0.0), centroid_geometric(P), atol=1e-6)   # a->0 -> e
    for a in (-1.0, 0.0, 0.5, 1.0, 2.0):                                           # on simplex
        c = power_centroid(a)(P)
        assert abs(c.sum() - 1.0) < 1e-9 and np.all(c >= 0)
