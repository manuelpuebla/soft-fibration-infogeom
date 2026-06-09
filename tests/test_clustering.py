import os

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from clustering import kmeans_div
from features import make_random_instance


def test_load_bio_rich_fibration():
    from biodata import DATA, fibration_stats, load_bio
    if not os.path.exists(os.path.join(DATA, "Ecoli.txt")):
        pytest.skip("Makse biological data not downloaded")
    G = load_bio("ecoli")
    assert G.number_of_nodes() > 500
    s = fibration_stats(G)
    assert s["K"] < s["n"] and s["n_nontrivial"] > 10          # rich, non-trivial fibration
    assert fibration_stats(G, edge_type="sign")["K"] >= s["K"]  # signs refine (or equal)


def test_kmeans_div_recovers_clean():
    inst = make_random_instance(5, 0.4, d=6, sigma=0.0, seed=0, fiber_size_range=(3, 7),
                                noise_model="logit")
    nodes = list(inst.G.nodes)
    truth = [inst.phi[v] for v in nodes]
    K = len(set(truth))
    X = np.array([inst.clean[v] for v in nodes])
    for g in ("l2", "kl", "fisher_rao"):
        labels = kmeans_div(X, K, g, rng=np.random.default_rng(0))
        assert adjusted_rand_score(truth, labels) == 1.0   # per-fiber distinct -> exact


def test_kmeans_div_valid_output():
    inst = make_random_instance(5, 0.4, d=5, sigma=0.3, seed=1, fiber_size_range=(3, 7))
    nodes = list(inst.G.nodes)
    X = np.array([inst.noisy[v] for v in nodes])
    K = len(set(inst.phi.values()))
    labels = kmeans_div(X, K, "kl", rng=np.random.default_rng(0))
    assert len(labels) == len(nodes) and set(labels) <= set(range(K))
