from balanced_coloring import partition_from_coloring
from realdata import fibration_stats, load_real_graph, real_instance


def test_real_graph_loads_and_has_fibration():
    G = load_real_graph("les_miserables")
    st = fibration_stats(G)
    assert st["n"] == 77 and st["K"] < st["n"] and st["n_nontrivial"] >= 1  # non-trivial symmetry


def test_real_instance_features_match_exact_fibration():
    inst = real_instance("karate", d=8, sigma=0.0, seed=0, noise_model="logit")
    # clean features equal within each exact fiber, on the simplex
    import numpy as np
    from collections import defaultdict
    byf = defaultdict(list)
    for v in inst.G.nodes:
        byf[inst.phi[v]].append(inst.clean[v])
    for ps in byf.values():
        assert all(np.allclose(ps[0], q) for q in ps)
    A = np.array([inst.noisy[v] for v in inst.G.nodes])
    assert np.allclose(A.sum(axis=1), 1.0, atol=1e-6)
