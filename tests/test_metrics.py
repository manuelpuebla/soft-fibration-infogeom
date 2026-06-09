import networkx as nx
import numpy as np

from features import make_instance, make_random_instance
from metrics import (bregman_information, compression_error_endtoend, embedding_bias_by_round,
                     fiber_aggregation_error, fiber_separation, recovery_scores)

BASE = nx.DiGraph([(0, 1), (1, 2), (2, 2), (0, 2)])


def test_recovery_perfect_and_trivial():
    inst = make_instance(BASE, {0: 3, 1: 3, 2: 2}, d=4, sigma=0.0, seed=0)
    perfect = dict(inst.phi)                      # col == ground truth
    s = recovery_scores(perfect, inst.phi)
    assert s["ari"] == 1.0 and s["nmi"] == 1.0
    allone = {v: 0 for v in inst.phi}             # everything one cluster
    assert recovery_scores(allone, inst.phi)["ari"] < 1e-6


def test_fiber_aggregation_error_zero_when_clean():
    inst = make_instance(BASE, {0: 4, 1: 4, 2: 3}, d=5, sigma=0.0, seed=1, noise_model="logit")
    for cen in ("arithmetic", "geometric", "fisher_rao"):
        assert fiber_aggregation_error(inst, cen) < 1e-9


def test_fiber_aggregation_error_positive_with_noise():
    inst = make_instance(BASE, {0: 6, 1: 6, 2: 5}, d=5, sigma=0.4, seed=2)
    assert fiber_aggregation_error(inst, "arithmetic") > 0.0


def test_endtoend_compression_zero_when_clean():
    inst = make_instance(BASE, {0: 4, 1: 4, 2: 3}, d=5, sigma=0.0, seed=3, noise_model="logit")
    err = compression_error_endtoend(inst, dict(inst.phi), method="kl_e")
    assert err < 1e-9


def test_embedding_bias_zero_when_clean_then_positive():
    inst = make_random_instance(5, 0.4, d=5, sigma=0.0, seed=0,
                                fiber_size_range=(4, 8), intra_fiber_m=3, noise_model="logit")
    clean = embedding_bias_by_round(inst, "arithmetic", n_rounds=3, setting="S1")
    assert len(clean) == 4 and all(r["bias"] < 1e-9 and r["within"] < 1e-9 for r in clean)

    inst2 = make_random_instance(5, 0.4, d=5, sigma=0.5, seed=0,
                                 fiber_size_range=(4, 8), intra_fiber_m=3, noise_model="logit")
    noisy = embedding_bias_by_round(inst2, "arithmetic", n_rounds=3, setting="S1")
    assert noisy[0]["within"] > 0.0  # noise creates within-fiber spread


def test_fiber_separation():
    phi = {0: 0, 1: 0, 2: 1, 3: 1}
    sep = {0: np.array([.8, .1, .1]), 1: np.array([.8, .1, .1]),
           2: np.array([.1, .1, .8]), 3: np.array([.1, .1, .8])}
    same = {v: np.array([1 / 3, 1 / 3, 1 / 3]) for v in phi}
    assert fiber_separation(sep, phi, "kl") > 0.5      # distinct fibers -> separated
    assert fiber_separation(same, phi, "kl") < 1e-6    # collapsed (over-smoothed) -> ~0


def test_bregman_anova_identity():
    inst = make_random_instance(5, 0.4, d=5, sigma=0.4, seed=0, fiber_size_range=(3, 7))
    bi = bregman_information(inst.noisy, inst.phi, "kl")
    assert abs(bi["within"] + bi["between"] - bi["total"]) < 1e-9   # Total = Within + Between
    inst0 = make_random_instance(5, 0.4, d=5, sigma=0.0, seed=0, fiber_size_range=(3, 7),
                                 noise_model="logit")
    bi0 = bregman_information(inst0.clean, inst0.phi, "kl")
    assert bi0["within"] < 1e-9 and bi0["between"] > 0.0           # clean: tight, separated
