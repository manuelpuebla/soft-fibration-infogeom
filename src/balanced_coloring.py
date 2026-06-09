"""Minimal balanced coloring (coarsest equitable partition) for DIRECTED graphs.

Velarde et al.'s fibration: two nodes share a fiber iff they receive the same
multiset of fiber-colors from their *in-neighbors*, recursively. This is color
refinement / 1-WL on in-neighbors, and its stable partition is the coarsest
equitable partition = the minimal fibration base's node->fiber map.

Works on nx.DiGraph and nx.MultiDiGraph; self-loops allowed.
"""
from __future__ import annotations

from collections import defaultdict

import networkx as nx


def _relabel(sig_by_node):
    """node -> signature  ==>  node -> int color (canonical, deterministic)."""
    order = {s: i for i, s in enumerate(sorted(set(sig_by_node.values()), key=repr))}
    return {n: order[s] for n, s in sig_by_node.items()}


def _in_neighbor_colors(G, v, color, edge_type):
    """Sorted multiset of in-neighbor colors (optionally tagged by edge type)."""
    out = []
    if G.is_multigraph():
        for u, _, _k, data in G.in_edges(v, keys=True, data=True):
            out.append((data.get(edge_type), color[u]) if edge_type else color[u])
    else:
        for u, _, data in G.in_edges(v, data=True):
            out.append((data.get(edge_type), color[u]) if edge_type else color[u])
    return tuple(sorted(out, key=repr))


def balanced_coloring(G, node_label=None, edge_type=None, return_history=False):
    """Coarsest equitable partition (minimal fibration) of a directed graph G.

    Parameters
    ----------
    G : nx.DiGraph | nx.MultiDiGraph
    node_label : str | None
        Node attribute used as the initial color (default: all nodes equal).
    edge_type : str | None
        Edge attribute included in the in-multiset (default: ignore edge types).
    return_history : bool
        If True, also return the list of #colors per refinement round.

    Returns
    -------
    color : dict node -> int  (fiber id, canonical 0..k-1)
    """
    if node_label is None:
        color = {v: 0 for v in G.nodes}
    else:
        color = _relabel({v: G.nodes[v].get(node_label) for v in G.nodes})

    history = [len(set(color.values()))]
    while True:
        sig = {v: (color[v], _in_neighbor_colors(G, v, color, edge_type)) for v in G.nodes}
        color = _relabel(sig)
        k = len(set(color.values()))
        history.append(k)
        if k == history[-2]:  # no refinement this round -> stable fixpoint
            break

    color = _relabel(color)
    return (color, history) if return_history else color


def partition_from_coloring(color):
    """node -> color  ==>  frozenset of fibers (frozensets of nodes)."""
    fibers = defaultdict(set)
    for v, c in color.items():
        fibers[c].add(v)
    return frozenset(frozenset(s) for s in fibers.values())


def same_partition(c1, c2):
    """True iff two colorings induce the same partition (ignoring color labels)."""
    return partition_from_coloring(c1) == partition_from_coloring(c2)


def is_fibration_minimal(G, **kw):
    """True iff the coarsest equitable partition is all-singletons (B is its own base)."""
    color = balanced_coloring(G, **kw)
    return len(set(color.values())) == G.number_of_nodes()
