import os

from experiment import run_compression_sweep, run_recovery_sweep
import pandas as pd

from plots import plot_compression, plot_recovery


def test_plot_recovery_writes_png(tmp_path):
    rows = run_recovery_sweep(methods=["euclidean", "kl_e"], sigmas=(0.1, 0.4),
                              seeds=range(3), noise_models=("logit",), n_base=5, n_rounds=0)
    out = plot_recovery(pd.DataFrame(rows), out=str(tmp_path / "rec.png"),
                        methods=("euclidean", "kl_e"))
    assert os.path.exists(out) and os.path.getsize(out) > 0


def test_plot_compression_writes_png(tmp_path):
    rows = run_compression_sweep(centroids=["arithmetic", "geometric"], sigmas=(0.1, 0.4),
                                 seeds=range(3), noise_models=("logit",), n_base=5)
    out = plot_compression(pd.DataFrame(rows), out=str(tmp_path / "comp.png"),
                           centroids=("arithmetic", "geometric"))
    assert os.path.exists(out) and os.path.getsize(out) > 0
