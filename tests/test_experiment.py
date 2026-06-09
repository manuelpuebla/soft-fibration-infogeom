import pandas as pd

from experiment import (paired_advantage, run_compression_sweep, run_recovery_sweep,
                        summarize)


def test_recovery_sweep_shape_and_keys():
    rows = run_recovery_sweep(methods=["euclidean", "kl_e"], sigmas=(0.1, 0.4),
                              seeds=range(3), noise_models=("logit",), n_base=5)
    assert len(rows) == 2 * 2 * 3       # methods * sigmas * seeds
    r = rows[0]
    for k in ("method", "sigma", "noise", "seed", "ari", "nmi", "n_clusters_found"):
        assert k in r
    assert all(-1.0 <= row["ari"] <= 1.0 for row in rows)


def test_summarize():
    rows = run_recovery_sweep(methods=["euclidean", "kl_e"], sigmas=(0.1, 0.4),
                              seeds=range(4), noise_models=("logit",), n_base=5)
    s = summarize(rows, group=["method", "sigma"], value="ari")
    assert isinstance(s, pd.DataFrame)
    assert {"method", "sigma", "mean", "ci95"} <= set(s.columns)
    assert len(s) == 2 * 2


def test_paired_advantage():
    rows = run_recovery_sweep(methods=["euclidean", "kl_e"], sigmas=(0.1, 0.4),
                              seeds=range(5), noise_models=("logit",), n_base=5)
    adv = paired_advantage(rows, method="kl_e", baseline="euclidean", by=("sigma",))
    assert {"sigma", "mean_diff", "ci95", "frac_better"} <= set(adv.columns)
    assert len(adv) == 2


def test_centroid_duality():
    # large fibers: noise-flat-matched centroid wins (the MLE/Pythagoras prediction)
    from experiment import run_centroid_estimation_sweep, summarize
    rows = run_centroid_estimation_sweep(fiber_sizes=(128,), sigmas=(0.5,),
                                         noise_models=("logit", "dirichlet"), trials=100)
    s = summarize(rows, ["noise", "centroid"], "error")

    def err(noise, cen):
        return float(s[(s.noise == noise) & (s.centroid == cen)]["mean"].iloc[0])

    assert err("logit", "geometric") < err("logit", "arithmetic")        # e-flat -> e wins
    assert err("dirichlet", "arithmetic") < err("dirichlet", "geometric")  # m-flat -> m wins


def test_compression_sweep():
    rows = run_compression_sweep(centroids=["arithmetic", "geometric"], sigmas=(0.1, 0.4),
                                 seeds=range(3), noise_models=("logit",), n_base=5)
    assert len(rows) == 2 * 2 * 3
    assert all(row["error"] >= 0.0 for row in rows)
