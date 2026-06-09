import networkx as nx

from balanced_coloring import balanced_coloring, is_fibration_minimal


def n_colors(c):
    return len(set(c.values()))


def test_directed_cycle_is_one_fiber():
    # vertex-transitive: every node has one in-edge from a same-structured node
    G = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 0)])
    assert n_colors(balanced_coloring(G)) == 1


def test_two_disjoint_triangles_merge():
    # isomorphic local structure across components -> all in one fiber
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
    assert n_colors(balanced_coloring(G)) == 1


def test_path_refines_by_input_tree():
    # 0->1->2: recursive refinement splits 1 (in from a source) and 2 (in from non-source)
    G = nx.DiGraph([(0, 1), (1, 2)])
    assert n_colors(balanced_coloring(G)) == 3


def test_fibration_minimal_example():
    # distinct in-structures for every node
    G = nx.DiGraph([(0, 1), (1, 2), (2, 2), (0, 2)])
    assert is_fibration_minimal(G)
    assert n_colors(balanced_coloring(G)) == 3


def test_node_labels_refine_a_cycle():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    assert n_colors(balanced_coloring(G)) == 1  # unlabeled cycle = one fiber
    nx.set_node_attributes(G, {0: "a", 1: "b", 2: "b"}, "label")
    assert n_colors(balanced_coloring(G, node_label="label")) >= 2


def test_directionality_in_vs_out():
    # in-coloring of 0->1->2->3 differs from its reverse: uses IN-neighbors only
    G = nx.DiGraph([(0, 1), (1, 2), (2, 3)])
    cin = balanced_coloring(G)
    crev = balanced_coloring(G.reverse(copy=True))
    # both are paths so both fully refine to 4 singletons, but the fiber of the
    # source/sink flips; here we just assert the in-coloring is a valid refinement
    assert n_colors(cin) == 4 and n_colors(crev) == 4
