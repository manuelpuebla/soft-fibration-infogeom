"""Real-graph topologies with their EXACT fibration as ground truth (semi-synthetic).

The exact balanced coloring is the legitimate ground-truth fibration of a real graph -- a
deterministic property of its topology. We plant per-fiber distributions + noise on top to
test whether the toy findings transfer to the real, *skewed* fiber-size distribution
(many singletons + a few large fibers), WITH the caveats (oracle K vs eps).
"""
from __future__ import annotations

from collections import Counter

import networkx as nx
import numpy as np

from balanced_coloring import balanced_coloring
from features import Instance, add_noise, clean_features

REAL = {
    "karate": nx.karate_club_graph,
    "les_miserables": nx.les_miserables_graph,
    "krackhardt_kite": nx.krackhardt_kite_graph,
    "davis_women": nx.davis_southern_women_graph,
}


def load_real_graph(name):
    G = REAL[name]()
    return G if G.is_directed() else G.to_directed()


def fibration_stats(G):
    col = balanced_coloring(G)
    sizes = Counter(col.values())
    nontrivial = sorted([s for s in sizes.values() if s >= 2], reverse=True)
    return dict(n=G.number_of_nodes(), K=len(set(col.values())),
                n_nontrivial=len(nontrivial), nontrivial=nontrivial)


def real_instance(name, d, sigma, seed, noise_model="additive", concentration=1.0):
    """Real topology + its exact fibration (ground truth) + planted per-fiber features."""
    G = load_real_graph(name)
    rng = np.random.default_rng(seed)
    phi = dict(balanced_coloring(G))
    clean, fiber_dist = clean_features(phi, d, rng, concentration=concentration)
    noisy = add_noise(clean, sigma, rng, model=noise_model)
    return Instance(G=G, phi=phi, fiber_dist=fiber_dist, clean=clean, noisy=noisy,
                    sigma=float(sigma), d=int(d), seed=int(seed), noise_model=noise_model)
