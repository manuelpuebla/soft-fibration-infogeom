"""Sweep runner + statistics for the soft fibration experiment (Fase 4).

run_recovery_sweep   -> rows of (method, sigma, noise, seed, ari, nmi, ...)   [H1, H2]
run_compression_sweep-> rows of (centroid, sigma, noise, seed, error)         [H3]
summarize            -> mean / 95% CI per group
paired_advantage     -> per-seed paired (method - baseline) advantage         [H2 test]

Each `seed` indexes a random fibration-minimal base + clean features; `sigma` only scales
the noise (graph/clean fixed per seed), so comparisons across methods/sigma are paired.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from divergences import CENTROIDS as CENTROID_FNS, DIVERGENCES
from features import add_noise, make_random_instance
from metrics import fiber_aggregation_error, recovery_scores
from soft_coloring import soft_coloring

METHODS = ["euclidean", "kl_m", "kl_e", "fisher_rao"]
CENTROIDS = ["arithmetic", "geometric", "fisher_rao"]


def run_recovery_sweep(methods=None, sigmas=(0.05, 0.15, 0.3, 0.5), seeds=range(20),
                       n_base=6, p=0.35, d=5, fiber_size_range=(2, 7), n_rounds=1,
                       noise_models=("logit", "dirichlet"), mode="n_clusters", eps=None):
    methods = list(methods or METHODS)
    rows = []
    for nm in noise_models:
        for sigma in sigmas:
            for seed in seeds:
                inst = make_random_instance(n_base, p, d, sigma, int(seed),
                                            fiber_size_range=fiber_size_range, noise_model=nm)
                K = len(set(inst.phi.values()))
                for method in methods:
                    kw = {"n_clusters": K} if mode == "n_clusters" else {"eps": eps}
                    col = soft_coloring(inst.G, inst.noisy, method=method,
                                        n_rounds=n_rounds, **kw)
                    rows.append(dict(method=method, sigma=float(sigma), noise=nm,
                                     seed=int(seed), n_rounds=n_rounds,
                                     n_nodes=inst.G.number_of_nodes(),
                                     **recovery_scores(col, inst.phi)))
    return rows


def run_compression_sweep(centroids=None, sigmas=(0.05, 0.15, 0.3, 0.5), seeds=range(20),
                          n_base=6, p=0.35, d=5, fiber_size_range=(2, 7),
                          noise_models=("logit", "dirichlet"), div_name="kl"):
    centroids = list(centroids or CENTROIDS)
    rows = []
    for nm in noise_models:
        for sigma in sigmas:
            for seed in seeds:
                inst = make_random_instance(n_base, p, d, sigma, int(seed),
                                            fiber_size_range=fiber_size_range, noise_model=nm)
                for cen in centroids:
                    rows.append(dict(centroid=cen, sigma=float(sigma), noise=nm,
                                     seed=int(seed), div=div_name,
                                     error=fiber_aggregation_error(inst, cen, div_name)))
    return rows


def summarize(rows, group, value):
    """mean / std / 95% CI of `value` per `group` (list of columns)."""
    df = pd.DataFrame(rows)
    out = df.groupby(group)[value].agg(["mean", "std", "count"]).reset_index()
    out["ci95"] = 1.96 * out["std"] / np.sqrt(out["count"])
    return out


def paired_advantage(rows, method, baseline="euclidean", value="ari", by=("noise", "sigma")):
    """Per-(by) paired advantage of `method` over `baseline`: mean diff, 95% CI, and the
    fraction of seeds where `method` strictly beats `baseline`. The core H2 statistic."""
    df = pd.DataFrame(rows)
    keys = ["seed", *by]
    wide = df.pivot_table(index=keys, columns="method", values=value).reset_index()
    wide["diff"] = wide[method] - wide[baseline]

    def _agg(g):
        n = len(g)
        s = g["diff"].std()
        return pd.Series({"mean_diff": g["diff"].mean(),
                          "ci95": 1.96 * s / np.sqrt(n) if n > 1 else 0.0,
                          "frac_better": float((g["diff"] > 1e-9).mean()),
                          "n": n})

    return wide.groupby(list(by)).apply(_agg, include_groups=False).reset_index()


def run_centroid_estimation_sweep(centroids=("arithmetic", "geometric", "fisher_rao"),
                                  fiber_sizes=(2, 4, 8, 16, 32, 64, 128), sigmas=(0.3, 0.5, 0.7),
                                  noise_models=("logit", "dirichlet"), d=5, trials=200,
                                  err_div="kl", seed0=0):
    """Isolated e-vs-m duality test (NO graph): for a random true distribution p, draw n
    noisy samples around it, aggregate by each centroid, and measure the (symmetrized)
    divergence of the aggregate to the true p. Sweeps fiber size n, sigma, noise model.

    Prediction (MLE/Pythagoras): the centroid 'flat-matched' to the noise is unbiased and
    its error -> 0 as n grows; the mismatched centroid plateaus at a bias floor.
      logit (theta-/e-flat)     -> geometric (e) unbiased
      dirichlet (eta-/m-flat)   -> arithmetic (m) unbiased
    """
    rng = np.random.default_rng(seed0)
    edf = DIVERGENCES[err_div]
    rows = []
    for nm in noise_models:
        for sigma in sigmas:
            for n in fiber_sizes:
                for t in range(trials):
                    p = rng.dirichlet(np.ones(d))
                    noisy = add_noise({i: p for i in range(n)}, sigma, rng, model=nm)
                    P = np.array([noisy[i] for i in range(n)])
                    for cn in centroids:
                        agg = CENTROID_FNS[cn](P)
                        err = 0.5 * (edf(p, agg) + edf(agg, p))
                        rows.append(dict(centroid=cn, n=int(n), sigma=float(sigma),
                                         noise=nm, trial=int(t), error=float(err)))
    return rows
