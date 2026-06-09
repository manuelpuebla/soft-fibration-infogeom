from collections import defaultdict

import networkx as nx
import numpy as np
import pytest

from balanced_coloring import balanced_coloring, is_fibration_minimal, partition_from_coloring
from graphgen import lift, random_minimal_base


def planted_partition(phi):
    d = defaultdict(set)
    for v, b in phi.items():
        d[b].add(v)
    return frozenset(frozenset(s) for s in d.values())


BASE = nx.DiGraph([(0, 1), (1, 2), (2, 2), (0, 2)])  # fibration-minimal


def test_base_is_minimal():
    assert is_fibration_minimal(BASE)


def test_lift_recovers_planted_fibration():
    rng = np.random.default_rng(0)
    G, phi = lift(BASE, {0: 3, 1: 4, 2: 2}, rng)
    c = balanced_coloring(G)
    assert partition_from_coloring(c) == planted_partition(phi)


def test_lift_in_multiset_matches_base():
    rng = np.random.default_rng(1)
    G, phi = lift(BASE, {0: 2, 1: 2, 2: 3}, rng)
    for v in G.nodes:
        b = phi[v]
        got = sorted(phi[u] for u in G.predecessors(v))
        want = sorted(BASE.predecessors(b))
        assert got == want


def test_random_minimal_bases_lift_correctly():
    rng = np.random.default_rng(42)
    for _ in range(12):
        B = random_minimal_base(6, 0.35, rng)
        assert is_fibration_minimal(B)
        sizes = {b: int(rng.integers(1, 5)) for b in B.nodes}
        G, phi = lift(B, sizes, rng)
        c = balanced_coloring(G)
        assert partition_from_coloring(c) == planted_partition(phi)


# --- Fase 5: intra-fiber pooling (self-loop of multiplicity m) ---
def test_intra_fiber_lift_preserves_fibration():
    # the FOUNDATIONAL check: intra-fiber pooling keeps the planted fibers as the
    # coarsest equitable partition, for several multiplicities m.
    rng = np.random.default_rng(7)
    for m in (0, 1, 2, 4):
        B = random_minimal_base(6, 0.35, rng, self_loop_p=0.0)  # loop-free base
        assert is_fibration_minimal(B)
        sizes = {b: int(rng.integers(m + 1, m + 6)) for b in B.nodes}  # >= m+1
        G, phi = lift(B, sizes, rng, intra_fiber_m=m)
        assert partition_from_coloring(balanced_coloring(G)) == planted_partition(phi)


def test_intra_fiber_count_is_exactly_m():
    rng = np.random.default_rng(1)
    B = random_minimal_base(6, 0.35, rng, self_loop_p=0.0)
    m, G_sizes = 3, {b: 5 for b in B.nodes}  # >= m+1 = 4
    G, phi = lift(B, G_sizes, rng, intra_fiber_m=m)
    for v in G.nodes:
        intra = sum(1 for u in G.predecessors(v) if phi[u] == phi[v])
        assert intra == m


def test_intra_fiber_too_small_raises():
    rng = np.random.default_rng(2)
    B = random_minimal_base(5, 0.4, rng, self_loop_p=0.0)
    with pytest.raises(ValueError):
        lift(B, {b: 2 for b in B.nodes}, rng, intra_fiber_m=3)  # size 2 < m+1 = 4


def test_perturb_edges():
    from graphgen import perturb_edges
    G = nx.gnp_random_graph(25, 0.3, directed=True, seed=1)
    Gp = perturb_edges(G, 0.3, np.random.default_rng(0))
    assert Gp.number_of_nodes() == G.number_of_nodes()
    assert set(Gp.edges()) != set(G.edges())                       # structure changed
    assert abs(Gp.number_of_edges() - G.number_of_edges()) <= 2    # ~ edge-count preserved
    assert set(perturb_edges(G, 0.0, np.random.default_rng(0)).edges()) == set(G.edges())
