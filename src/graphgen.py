"""Directed graphs with a PLANTED fibration: a lift of a base graph B.

A lift replaces each base node b by `fiber_sizes[b]` copies and wires each copy's
in-edges so that every copy of b receives the same multiset of base in-neighbors.
The map phi(copy of b) = b is then a graph fibration, and -- if B is itself
fibration-minimal -- the coarsest equitable partition of the lift G equals exactly
these planted fibers (G's coloring is the pullback of B's coloring).
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from balanced_coloring import is_fibration_minimal


def lift(B, fiber_sizes, rng, intra_fiber_m=0):
    """Return (G, phi) where G has B as a fibration via phi : node -> base node.

    For each base in-edge (b' -> b) and each copy v of b, attach v to a uniformly
    random copy of b'. G has integer node ids 0..N-1 with node attribute
    ``fiber`` = base node.

    ``intra_fiber_m`` > 0 adds, for every node, that many in-edges from *distinct other
    copies of its own fiber* -- intra-fiber pooling (Fase 5). It is equivalent to a base
    self-loop of multiplicity m: uniform self-loops preserve fibration minimality, so the
    coarsest equitable partition of G still equals the planted fibers, while each node now
    receives m independent noisy views of its fiber's signal (the denoising mechanism).
    Requires every fiber to have size >= m + 1. Use a loop-free base so the intra-fiber
    multiplicity is exactly m.
    """
    copies, phi, nid = {}, {}, 0
    for b in B.nodes:
        sz = int(fiber_sizes[b])
        copies[b] = list(range(nid, nid + sz))
        for v in copies[b]:
            phi[v] = b
        nid += sz

    G = nx.DiGraph()
    for v, b in phi.items():
        G.add_node(v, fiber=b)
    for b in B.nodes:
        for bp in B.predecessors(b):  # each base in-edge b' -> b
            for v in copies[b]:
                u = copies[bp][int(rng.integers(len(copies[bp])))]
                G.add_edge(u, v)

    if intra_fiber_m > 0:
        for b in B.nodes:
            cs = copies[b]
            if len(cs) < intra_fiber_m + 1:
                raise ValueError(
                    f"fiber {b} has size {len(cs)} < intra_fiber_m + 1 = {intra_fiber_m + 1}")
            for v in cs:
                others = [u for u in cs if u != v]
                for u in rng.choice(others, size=intra_fiber_m, replace=False):
                    G.add_edge(int(u), v)
    return G, phi


def perturb_edges(G, rate, rng):
    """Rewire a fraction `rate` of edges (quasifibration regime, H7.1): remove rate*|E|
    random edges and add as many random non-edges. Returns a new DiGraph (same nodes)."""
    H = G.copy()
    edges = list(H.edges())
    m = len(edges)
    k = int(round(rate * m))
    for i in rng.choice(m, size=min(k, m), replace=False):
        H.remove_edge(*edges[i])
    nodes = list(H.nodes())
    added, tries = 0, 0
    while added < k and tries < 50 * (k + 1):
        u, v = nodes[rng.integers(len(nodes))], nodes[rng.integers(len(nodes))]
        if u != v and not H.has_edge(u, v):
            H.add_edge(u, v)
            added += 1
        tries += 1
    return H


def random_minimal_base(n, p, rng, self_loop_p=None, max_tries=500):
    """Random fibration-minimal DiGraph on n nodes (resample until minimal)."""
    if self_loop_p is None:
        self_loop_p = p
    for _ in range(max_tries):
        B = nx.gnp_random_graph(n, p, directed=True, seed=int(rng.integers(2**31 - 1)))
        for v in list(B.nodes):
            if rng.random() < self_loop_p:
                B.add_edge(v, v)
        if is_fibration_minimal(B):
            return B
    raise RuntimeError(f"no fibration-minimal base on {n} nodes after {max_tries} tries")
