import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from features import make_random_instance
from structural import MATCHED, MISMATCHED, cluster, messagepass, recover


def _ari(col, inst):
    nodes = list(inst.G.nodes)
    return adjusted_rand_score([inst.phi[v] for v in nodes], [col[v] for v in nodes])


def _K(inst):
    return len(set(inst.phi.values()))


def _inst(sigma=0.0, seed=0, m=2):
    return make_random_instance(6, 0.35, d=5, sigma=sigma, seed=seed,
                                fiber_size_range=(3, 7), intra_fiber_m=m)


def test_s1_clean_exact_recovery():
    inst = _inst(sigma=0.0, seed=0)
    col = recover(inst.G, inst.clean, agg_centroid="arithmetic", cluster_div="kl",
                  n_rounds=2, n_clusters=_K(inst))
    assert _ari(col, inst) == 1.0


def test_decoupled_aggregation_and_clustering():
    inst = _inst(sigma=0.3, seed=1)
    col = recover(inst.G, inst.noisy, agg_centroid="geometric", cluster_div="fisher_rao",
                  n_rounds=2, n_clusters=_K(inst))
    assert set(col) == set(inst.G.nodes)


def test_messagepass_history_on_simplex():
    inst = _inst(sigma=0.4, seed=2)
    emb, hist = messagepass(inst.G, inst.noisy, agg_centroid="arithmetic", n_rounds=3,
                            return_history=True)
    assert len(hist) == 4  # input + 3 rounds
    A = np.array([emb[v] for v in inst.G.nodes])
    assert np.all(A >= -1e-9) and np.allclose(A.sum(axis=1), 1.0, atol=1e-6)


def test_s2_round_noise_requires_rng():
    inst = _inst(sigma=0.0, seed=3)
    with pytest.raises(ValueError):
        messagepass(inst.G, inst.clean, n_rounds=2, round_noise=(0.3, "logit"))


def test_s2_runs_and_perturbs_within_fiber():
    inst = _inst(sigma=0.0, seed=4)
    rng = np.random.default_rng(0)
    emb = messagepass(inst.G, inst.clean, agg_centroid="arithmetic", n_rounds=2,
                      round_noise=(0.5, "logit"), rng=rng)
    A = np.array([emb[v] for v in inst.G.nodes])
    assert np.allclose(A.sum(axis=1), 1.0, atol=1e-6)        # still on simplex
    f0 = [emb[v] for v in inst.G.nodes if inst.phi[v] == 0]  # noise broke within-fiber equality
    assert not all(np.allclose(f0[0], q) for q in f0)


def test_recover_requires_one_of_eps_nclusters():
    inst = _inst(sigma=0.1, seed=5)
    with pytest.raises(ValueError):
        recover(inst.G, inst.noisy, n_rounds=1)


def test_duality_maps():
    assert MATCHED["logit"] == "geometric" and MATCHED["dirichlet"] == "arithmetic"
    assert MISMATCHED["logit"] == "arithmetic" and MISMATCHED["dirichlet"] == "geometric"


def test_messagepass_accepts_callable_centroid():
    from divergences import power_centroid
    inst = _inst(sigma=0.2, seed=0)
    emb = messagepass(inst.G, inst.noisy, agg_centroid=power_centroid(0.5), n_rounds=2)
    A = np.array([emb[v] for v in inst.G.nodes])
    assert np.allclose(A.sum(axis=1), 1.0, atol=1e-6)
