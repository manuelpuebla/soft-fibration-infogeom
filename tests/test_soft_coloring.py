import networkx as nx
import pytest
from sklearn.metrics import adjusted_rand_score

from features import make_instance
from soft_coloring import soft_coloring

BASE = nx.DiGraph([(0, 1), (1, 2), (2, 2), (0, 2)])
METHODS = ["euclidean", "kl_m", "kl_e", "fisher_rao"]


def _ari(col, inst):
    nodes = list(inst.G.nodes)
    return adjusted_rand_score([inst.phi[v] for v in nodes], [col[v] for v in nodes])


def _K(inst):
    return len(set(inst.phi.values()))


@pytest.mark.parametrize("method", METHODS)
def test_clean_recovery_all_methods(method):
    inst = make_instance(BASE, {0: 4, 1: 4, 2: 3}, d=4, sigma=0.0, seed=0)
    col = soft_coloring(inst.G, inst.clean, method=method, n_rounds=1, n_clusters=_K(inst))
    assert _ari(col, inst) == 1.0          # noiseless -> every geometry recovers exactly


def test_output_is_valid_coloring():
    inst = make_instance(BASE, {0: 3, 1: 3, 2: 2}, d=4, sigma=0.3, seed=1)
    col = soft_coloring(inst.G, inst.noisy, method="kl_e", n_rounds=2, n_clusters=3)
    assert set(col.keys()) == set(inst.G.nodes)
    assert all(isinstance(c, int) for c in col.values())


def test_deterministic():
    inst = make_instance(BASE, {0: 3, 1: 3, 2: 2}, d=4, sigma=0.4, seed=2)
    a = soft_coloring(inst.G, inst.noisy, method="kl_m", n_rounds=2, eps=0.5)
    b = soft_coloring(inst.G, inst.noisy, method="kl_m", n_rounds=2, eps=0.5)
    assert a == b


def test_recovers_under_low_noise():
    # low noise + minimal smoothing: every method recovers well (avg over seeds for stability)
    import numpy as np
    for m in METHODS:
        aris = []
        for seed in range(5):
            inst = make_instance(BASE, {0: 8, 1: 8, 2: 6}, d=5, sigma=0.15, seed=seed)
            col = soft_coloring(inst.G, inst.noisy, method=m, n_rounds=1, n_clusters=_K(inst))
            aris.append(_ari(col, inst))
        assert np.mean(aris) > 0.7, (m, np.mean(aris))


def test_infogeom_not_worse_than_l2_under_noise():
    # observed effect (the toy version of H2): at moderate noise the info-geometric
    # methods recover at least as well as the L2 baseline, on average.
    import numpy as np
    def mean_ari(method, sigma, nr):
        out = []
        for seed in range(8):
            inst = make_instance(BASE, {0: 8, 1: 8, 2: 6}, d=5, sigma=sigma, seed=seed)
            col = soft_coloring(inst.G, inst.noisy, method=method, n_rounds=nr,
                                n_clusters=_K(inst))
            out.append(_ari(col, inst))
        return float(np.mean(out))
    l2 = mean_ari("euclidean", 0.3, 0)
    for m in ("kl_m", "kl_e", "fisher_rao"):
        assert mean_ari(m, 0.3, 0) >= l2 - 1e-9, (m, mean_ari(m, 0.3, 0), l2)


def test_methods_can_differ_on_hard_noise():
    inst = make_instance(BASE, {0: 6, 1: 6, 2: 5}, d=4, sigma=0.6, seed=4)
    nodes = list(inst.G.nodes)
    parts = {m: tuple(soft_coloring(inst.G, inst.noisy, method=m, n_rounds=2,
                                    n_clusters=_K(inst))[v] for v in nodes)
             for m in METHODS}
    assert len(set(parts.values())) >= 2   # the geometry choice changes the partition


def test_eps_threshold_mode_clean():
    inst = make_instance(BASE, {0: 4, 1: 4, 2: 3}, d=4, sigma=0.0, seed=5)
    col = soft_coloring(inst.G, inst.clean, method="euclidean", n_rounds=1, eps=1e-6)
    assert _ari(col, inst) == 1.0


def test_requires_exactly_one_of_eps_nclusters():
    inst = make_instance(BASE, {0: 2, 1: 2, 2: 2}, d=4, sigma=0.1, seed=6)
    with pytest.raises(ValueError):
        soft_coloring(inst.G, inst.noisy, method="kl_m", n_rounds=1)
    with pytest.raises(ValueError):
        soft_coloring(inst.G, inst.noisy, method="kl_m", n_rounds=1, eps=0.5, n_clusters=3)
