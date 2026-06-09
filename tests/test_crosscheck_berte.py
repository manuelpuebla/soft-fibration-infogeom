"""Cross-check our directed balanced coloring against Bertè's kameicock_coloring.

Bertè's `utilities_fibration.kameicock_coloring` computes the coarsest equitable
partition for *undirected* graphs (Kamei & Cock 2013). We compare it against our
directed coloring run on the bidirectional orientation (in-neighbors = neighbors).

The module imports `hypergraphx` only for unrelated hypergraph helpers, so we stub
that dependency to import just the function we need.
"""
import sys
import types
from pathlib import Path

import networkx as nx
import pytest

# --- stub hypergraphx so utilities_fibration imports without the heavy dep ---
for _m in ("hypergraphx", "hypergraphx.core", "hypergraphx.core.hypergraph",
           "hypergraphx.representations", "hypergraphx.representations.projections"):
    sys.modules.setdefault(_m, types.ModuleType(_m))
sys.modules["hypergraphx.core.hypergraph"].Hypergraph = object
sys.modules["hypergraphx.representations.projections"].bipartite_projection = lambda *a, **k: None

_BERTE = Path(__file__).resolve().parents[1] / "external" / "berte-fibration" / "Utilities"
try:
    sys.path.insert(0, str(_BERTE))
    from utilities_fibration import kameicock_coloring  # noqa: E402
    _HAVE = True
except Exception:  # pragma: no cover
    _HAVE = False

from balanced_coloring import balanced_coloring, same_partition  # noqa: E402

pytestmark = pytest.mark.skipif(not _HAVE, reason="Bertè utilities not importable")


@pytest.mark.parametrize(
    "edges,n",
    [
        ([(0, 1), (1, 2), (2, 3)], 4),                       # path
        ([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)], 6),  # two triangles
        ([(0, 1), (0, 2), (1, 3), (2, 3)], 4),               # diamond
        ([(0, 1), (1, 2), (2, 0), (0, 3)], 4),               # triangle + pendant
    ],
)
def test_crosscheck_undirected(edges, n):
    H = nx.Graph()
    H.add_nodes_from(range(n))
    H.add_edges_from(edges)
    p_berte = kameicock_coloring(H)
    p_ours = balanced_coloring(H.to_directed())  # bidirectional -> in-neighbors = neighbors
    assert same_partition(p_berte, p_ours)
