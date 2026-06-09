"""Cross-check our divergences/centroids against independent references.

  - KL          vs scipy.special.rel_entr
  - Fisher-Rao  vs geomstats (distance + Frechet mean)        [skips if geomstats absent]
  - pyBregMan   smoke check (categorical Bregman manifold)    [skips if absent]

The sided KL/Bregman centroids are validated by the optimization oracle in
test_divergences.py (the defining property that pyBregMan's barycenters compute), so we
do not rely on pyBregMan's deeply-nested barycenter API here.
"""
import numpy as np
import pytest
from scipy.special import rel_entr

from divergences import centroid_fisher_rao, fisher_rao, kl

RNG = np.random.default_rng(1)


def test_kl_matches_scipy():
    for _ in range(20):
        p = RNG.dirichlet(np.ones(4))
        q = RNG.dirichlet(np.ones(4))
        assert abs(kl(p, q) - float(rel_entr(p, q).sum())) < 1e-10


# ---------------------------------------------------------------- geomstats (Fisher-Rao)
try:
    from geomstats.information_geometry.categorical import CategoricalDistributions
    from geomstats.learning.frechet_mean import FrechetMean
    _HAVE_GS = True
except Exception:  # pragma: no cover
    _HAVE_GS = False


@pytest.mark.skipif(not _HAVE_GS, reason="geomstats unavailable")
def test_fisher_rao_distance_matches_geomstats():
    m = CategoricalDistributions(2)  # 3 categories
    for _ in range(15):
        p = RNG.dirichlet(np.ones(3))
        q = RNG.dirichlet(np.ones(3))
        assert abs(fisher_rao(p, q) - float(m.metric.dist(p, q))) < 1e-9


@pytest.mark.skipif(not _HAVE_GS, reason="geomstats unavailable")
def test_fisher_rao_centroid_matches_geomstats_frechet_mean():
    m = CategoricalDistributions(2)
    P = RNG.dirichlet(np.ones(3), size=6)
    fm = FrechetMean(m)
    fm.fit(P)
    assert np.allclose(centroid_fisher_rao(P), fm.estimate_, atol=1e-3)


# ----------------------------------------------------------------- pyBregMan (smoke)
try:
    from bregman.application.distribution.exponential_family.categorical.categorical import (
        CategoricalManifold,
    )
    _HAVE_BREG = True
except Exception:  # pragma: no cover
    _HAVE_BREG = False


@pytest.mark.skipif(not _HAVE_BREG, reason="pyBregMan unavailable")
def test_pybregman_categorical_manifold_builds():
    m = CategoricalManifold(3)
    assert m.k == 3
    assert hasattr(m, "bregman_generator")  # the dually-flat potential phi exists
