"""Real directed (+signed) biological networks from the Makse fibration dataset
(github.com/makselab/fibrationData). Gene regulatory networks: edges are TF -> target
(regulator -> regulated); the fibration uses IN-neighbours (input trees), as in Makse 2020.
"""
import os

import networkx as nx

from balanced_coloring import balanced_coloring, partition_from_coloring
from features import add_noise, clean_features

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "makse")

# name -> (file, has_sign)
BIO = {
    "ecoli":      ("Ecoli.txt", True),
    "yeast_full": ("full_yeast_TF-G.txt", False),
    "yeast_evid": ("evidence_yeast_TF-G.txt", False),
    "bsubtilis":  ("B_subtilis_quantitative_transcription_network.txt", True),
}


def load_bio(name):
    """Directed graph; edge attribute 'sign' in {positive, negative, dual, ...} or None."""
    fn, has_sign = BIO[name]
    G = nx.DiGraph()
    with open(os.path.join(DATA, fn)) as fh:
        for line in fh:
            p = line.split()
            if len(p) < 2:
                continue
            G.add_edge(p[0], p[1], sign=(p[2].lower() if (has_sign and len(p) > 2) else None))
    return G


def fibration_stats(G, edge_type=None):
    part = partition_from_coloring(balanced_coloring(G, edge_type=edge_type))
    sizes = sorted((len(c) for c in part), reverse=True)
    nontriv = [s for s in sizes if s >= 2]
    n = G.number_of_nodes()
    return dict(n=n, m=G.number_of_edges(), K=len(part), KoverN=round(len(part) / n, 3),
                n_nontrivial=len(nontriv), largest=sizes[0] if sizes else 0,
                nodes_in_fibers=sum(nontriv))


def bio_instance(G, d, sigma, rng, noise_model="logit", edge_type=None, concentration=1.0):
    """Real GRN topology + planted per-fiber features (ground truth = exact coloring) + noise."""
    phi = balanced_coloring(G, edge_type=edge_type)
    clean, fiber_dist = clean_features(phi, d, rng, concentration=concentration)
    noisy = add_noise(clean, sigma, rng, noise_model)
    return phi, clean, noisy
