from collections import defaultdict

import networkx as nx
import numpy as np

from graphgen import lift
from features import (add_noise, clean_features, features_to_array, make_instance,
                      make_random_instance, random_simplex_points)

BASE = nx.DiGraph([(0, 1), (1, 2), (2, 2), (0, 2)])  # fibration-minimal


def on_simplex(vecs, tol=1e-9):
    A = np.array(list(vecs))
    return bool(np.all(A >= -tol) and np.allclose(A.sum(axis=1), 1.0, atol=1e-6))


def test_structured_features_and_transport_noise():
    from features import structured_clean_features, transport_noise
    from divergences import wasserstein_1d
    inst = make_random_instance(6, 0.35, d=20, sigma=0.0, seed=0, fiber_size_range=(2, 7))
    clean, fd, mu = structured_clean_features(inst.phi, 20, np.random.default_rng(0))
    assert on_simplex(clean.values())
    fds = list(fd.values())
    assert not np.allclose(fds[0], fds[1])              # different bump positions
    noisy = transport_noise(clean, 1.5, np.random.default_rng(1))
    assert on_simplex(noisy.values())                  # transport keeps on the simplex
    moved = [wasserstein_1d(noisy[v], clean[v]) for v in inst.G.nodes]
    assert np.mean(moved) > 0.0                         # mass actually transported


def test_concentration_controls_signal_spread():
    # high concentration -> near the center 1/d (small |T|); low -> near the boundary
    rng = np.random.default_rng(0)
    center = random_simplex_points(200, 5, rng, concentration=20.0)
    boundary = random_simplex_points(200, 5, rng, concentration=0.2)
    u = np.ones(5) / 5
    assert np.mean(np.linalg.norm(center - u, axis=1)) < np.mean(np.linalg.norm(boundary - u, axis=1))


def test_additive_noise_is_interior_and_denoises():
    # interior (entries bounded away from 0 -> no log blow-up like dirichlet) and the
    # arithmetic mean (the m-flat / matched estimator) denoises toward the true fiber dist.
    inst = make_instance(BASE, {0: 60, 1: 60, 2: 60}, d=5, sigma=0.12, seed=0,
                         noise_model="additive")
    A = np.array(list(inst.noisy.values()))
    assert on_simplex(inst.noisy.values()) and A.min() > 1e-4   # interior
    for f in inst.fiber_dist:
        vs = [v for v in inst.G.nodes if inst.phi[v] == f]
        fmean = np.mean([inst.noisy[v] for v in vs], axis=0)
        single = np.mean([np.linalg.norm(inst.noisy[v] - inst.fiber_dist[f]) for v in vs])
        assert np.linalg.norm(fmean - inst.fiber_dist[f]) < single  # mean reduces the error


def test_random_simplex_points_on_simplex():
    rng = np.random.default_rng(0)
    P = random_simplex_points(5, 4, rng)
    assert P.shape == (5, 4)
    assert on_simplex(P)


def test_clean_equal_within_fiber_distinct_across():
    rng = np.random.default_rng(0)
    _, phi = lift(BASE, {0: 3, 1: 3, 2: 2}, rng)
    clean, fiber_dist = clean_features(phi, d=4, rng=rng)
    assert on_simplex(clean.values())
    byf = defaultdict(list)
    for v, p in clean.items():
        byf[phi[v]].append(p)
    for ps in byf.values():                       # equal within a fiber
        assert all(np.allclose(ps[0], q) for q in ps)
    fds = list(fiber_dist.values())               # distinct across fibers
    for i in range(len(fds)):
        for j in range(i + 1, len(fds)):
            assert not np.allclose(fds[i], fds[j])


def test_noisy_on_simplex_both_models():
    for model in ("logit", "dirichlet"):
        inst = make_instance(BASE, {0: 3, 1: 3, 2: 2}, d=5, sigma=0.5, seed=1,
                             noise_model=model)
        assert on_simplex(inst.noisy.values())


def test_sigma_zero_logit_recovers_clean():
    inst = make_instance(BASE, {0: 2, 1: 2, 2: 2}, d=4, sigma=0.0, seed=2,
                         noise_model="logit")
    for v in inst.G.nodes:
        assert np.allclose(inst.clean[v], inst.noisy[v], atol=1e-8)


def test_within_fiber_noisy_differs():
    inst = make_instance(BASE, {0: 4, 1: 1, 2: 1}, d=4, sigma=0.7, seed=3)
    f0 = [inst.noisy[v] for v in inst.G.nodes if inst.phi[v] == 0]
    assert len(f0) == 4
    assert not all(np.allclose(f0[0], q) for q in f0)


def test_reproducible_by_seed():
    a = make_instance(BASE, {0: 3, 1: 2, 2: 2}, d=4, sigma=0.4, seed=7)
    b = make_instance(BASE, {0: 3, 1: 2, 2: 2}, d=4, sigma=0.4, seed=7)
    for v in a.G.nodes:
        assert np.allclose(a.noisy[v], b.noisy[v])
        assert np.allclose(a.clean[v], b.clean[v])


def test_noise_increases_with_sigma():
    def avg_dev(sigma):
        devs = []
        for s in range(8):
            inst = make_instance(BASE, {0: 5, 1: 5, 2: 5}, d=4, sigma=sigma, seed=s)
            for v in inst.G.nodes:
                devs.append(np.linalg.norm(inst.noisy[v] - inst.clean[v]))
        return float(np.mean(devs))
    assert avg_dev(0.1) < avg_dev(0.8)


def test_features_to_array_order():
    inst = make_instance(BASE, {0: 2, 1: 2, 2: 2}, d=4, sigma=0.3, seed=5)
    A, nodes = features_to_array(inst.noisy)
    assert A.shape == (inst.G.number_of_nodes(), 4)
    for i, v in enumerate(nodes):
        assert np.allclose(A[i], inst.noisy[v])


def test_random_instance_runs():
    inst = make_random_instance(n_base=6, p=0.35, d=4, sigma=0.3, seed=11)
    assert on_simplex(inst.clean.values())
    assert on_simplex(inst.noisy.values())
