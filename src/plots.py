"""Figures for Fase 4. Reads results/*.csv (from run_main.py) or a passed DataFrame;
writes PNGs to results/.

    python src/plots.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")

_C = {"euclidean": "tab:gray", "kl_e": "tab:red", "kl_m": "tab:orange",
      "fisher_rao": "tab:blue", "arithmetic": "tab:gray", "geometric": "tab:red"}


def _agg(df, by, value):
    g = df.groupby(by)[value].agg(["mean", "std", "count"]).reset_index()
    g["ci95"] = 1.96 * g["std"] / np.sqrt(g["count"])
    return g.sort_values(by)


def _curve(ax, sub, label, value):
    g = _agg(sub, ["sigma"], value)
    ax.plot(g.sigma, g["mean"], marker="o", label=label, color=_C.get(label))
    ax.fill_between(g.sigma, g["mean"] - g.ci95, g["mean"] + g.ci95, alpha=0.2,
                    color=_C.get(label))


def plot_recovery(df=None, out=None, n_rounds=0, methods=("euclidean", "kl_e", "fisher_rao")):
    if df is None:
        df = pd.read_csv(os.path.join(RES, "recovery.csv"))
    df = df[df.n_rounds == n_rounds]
    noises = sorted(df.noise.unique())
    fig, axes = plt.subplots(1, len(noises), figsize=(5.4 * len(noises), 4.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, noise in zip(axes, noises):
        sub = df[df.noise == noise]
        for m in methods:
            _curve(ax, sub[sub.method == m], m, "ari")
        ax.set_title(f"ruido: {noise}")
        ax.set_xlabel("σ (nivel de ruido)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("ARI vs fibración  (↑ mejor)")
    axes[0].legend(title="método")
    fig.suptitle(f"H2 — Recuperación de fibras vs ruido (n_rounds={n_rounds})")
    fig.tight_layout()
    out = out or os.path.join(RES, "fig_recovery.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_compression(df=None, out=None, centroids=("arithmetic", "geometric", "fisher_rao")):
    if df is None:
        df = pd.read_csv(os.path.join(RES, "compression.csv"))
    noises = sorted(df.noise.unique())
    fig, axes = plt.subplots(1, len(noises), figsize=(5.4 * len(noises), 4.3))
    axes = np.atleast_1d(axes)
    for ax, noise in zip(axes, noises):
        sub = df[df.noise == noise]
        for c in centroids:
            _curve(ax, sub[sub.centroid == c], c, "error")
        ax.set_title(f"ruido: {noise}")
        ax.set_xlabel("σ")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("error de reconstrucción de fibra  (↓ mejor)")
    axes[0].legend(title="centroide")
    fig.suptitle("H3 — ¿qué centroide conserva la fibra al comprimir?")
    fig.tight_layout()
    out = out or os.path.join(RES, "fig_compression.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_oversmoothing(df=None, out=None, method="kl_e", noise="logit"):
    if df is None:
        df = pd.read_csv(os.path.join(RES, "recovery.csv"))
    df = df[(df.noise == noise) & (df.method == method)]
    fig, ax = plt.subplots(figsize=(6, 4.3))
    for nr in sorted(df.n_rounds.unique()):
        g = _agg(df[df.n_rounds == nr], ["sigma"], "ari")
        ax.plot(g.sigma, g["mean"], marker="o", label=f"n_rounds={nr}")
        ax.fill_between(g.sigma, g["mean"] - g.ci95, g["mean"] + g.ci95, alpha=0.2)
    ax.set_xlabel("σ")
    ax.set_ylabel("ARI")
    ax.set_title(f"Over-smoothing del grafo ({method}, ruido {noise})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = out or os.path.join(RES, "fig_oversmoothing.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_centroid_estimation(df=None, sigma=0.5, out=None,
                             centroids=("arithmetic", "geometric", "fisher_rao")):
    if df is None:
        df = pd.read_csv(os.path.join(RES, "duality.csv"))
    df = df[df.sigma == sigma]
    noises = sorted(df.noise.unique())
    fig, axes = plt.subplots(1, len(noises), figsize=(5.4 * len(noises), 4.3))
    axes = np.atleast_1d(axes)
    for ax, noise in zip(axes, noises):
        sub = df[df.noise == noise]
        for c in centroids:
            g = _agg(sub[sub.centroid == c], ["n"], "error")
            ax.plot(g.n, g["mean"], marker="o", label=c, color=_C.get(c))
            ax.fill_between(g.n, g["mean"] - g.ci95, g["mean"] + g.ci95, alpha=0.2,
                           color=_C.get(c))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("tamaño de fibra  n")
        ax.set_title(f"ruido: {noise}")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("error de estimación a la verdad  (log, ↓ mejor)")
    axes[0].legend(title="centroide")
    fig.suptitle(f"Dualidad e/m — ¿qué centroide estima la fibra? (σ={sigma})")
    fig.tight_layout()
    out = out or os.path.join(RES, "fig_duality.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_decoupling(df=None, out=None):
    """Fase 5: fidelity (centroid bias) vs separability (recovery) decoupling."""
    if df is None:
        df = pd.read_csv(os.path.join(RES, "decoupling.csv"))
    col = {"matched": "tab:green", "mismatch": "tab:red", "L2": "tab:gray"}
    fig, (axb, axa) = plt.subplots(1, 2, figsize=(11, 4.3))
    for cond in ("matched", "mismatch"):
        d = df[df.condition == cond].sort_values("round")
        axb.plot(d["round"], d["bias"], marker="o", label=cond, color=col[cond])
    axb.set_xlabel("ronda de message-passing")
    axb.set_ylabel("sesgo del embedding a la verdad  (↓ más fiel)")
    axb.set_title("Fidelidad (compresión): apareado = menos sesgo")
    axb.legend()
    axb.grid(alpha=0.3)
    for cond in ("matched", "mismatch", "L2"):
        d = df[df.condition == cond].sort_values("round")
        axa.plot(d["round"], d["ari"], marker="o", label=cond, color=col[cond])
    axa.set_xlabel("ronda de message-passing")
    axa.set_ylabel("ARI  (↑ mejor recuperación)")
    axa.set_title("Recuperación: el desapareado (que afila) gana")
    axa.legend()
    axa.grid(alpha=0.3)
    fig.suptitle("Fase 5 — fidelidad vs separabilidad: el centroide menos sesgado recupera peor")
    fig.tight_layout()
    out = out or os.path.join(RES, "fig_decoupling.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_depth(df=None, out=None, centroids=("arithmetic", "geometric", "fisher_rao")):
    """Fase 5 (c): useful depth (noisy ARI bell curve) + pure over-smoothing (clean
    separation decay), per aggregation centroid."""
    if df is None:
        df = pd.read_csv(os.path.join(RES, "oversmoothing.csv"))
    col = {"arithmetic": "tab:gray", "geometric": "tab:red", "fisher_rao": "tab:blue"}
    fig, (axa, axs) = plt.subplots(1, 2, figsize=(11, 4.3))
    for c in centroids:
        d = df[(df.regime == "noisy") & (df.centroid == c)].sort_values("round")
        axa.plot(d["round"], d["ari"], marker="o", label=c, color=col[c])
    axa.set_xlabel("profundidad T (rondas)")
    axa.set_ylabel("ARI  (↑ mejor)")
    axa.set_title("Profundidad útil (noisy): denoising → over-smoothing")
    axa.legend()
    axa.grid(alpha=0.3)
    for c in centroids:
        d = df[(df.regime == "clean") & (df.centroid == c)].sort_values("round")
        s0 = d[d["round"] == 0]["separation"].iloc[0]
        axs.plot(d["round"], d["separation"] / s0, marker="o", label=c, color=col[c])
    axs.set_xlabel("profundidad T (rondas)")
    axs.set_ylabel("separación inter-fibra (norm., ↓ = over-smooth)")
    axs.set_title("Over-smoothing puro (clean): ¿quién resiste?")
    axs.legend()
    axs.grid(alpha=0.3)
    fig.suptitle("Fase 5 (c) — profundidad y over-smoothing por centroide de agregación")
    fig.tight_layout()
    out = out or os.path.join(RES, "fig_depth.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_pareto(df=None, out=None):
    """Fase 6 (H6.1): fidelity (embedding bias) vs separability (ARI), parametrized by alpha."""
    if df is None:
        df = pd.read_csv(os.path.join(RES, "alpha.csv"))
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for noise, color in (("additive", "tab:blue"), ("logit", "tab:red")):
        d = df[df.noise == noise].sort_values("a")
        ax.plot(d["bias"], d["ari"], "-o", color=color, label=noise, alpha=0.85)
        for _, r in d.iterrows():
            ax.annotate(f"{r['a']:g}", (r["bias"], r["ari"]), fontsize=7, alpha=0.7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("sesgo del embedding  (← más fiel / compresión)")
    ax.set_ylabel("ARI  (↑ mejor recuperación / separación)")
    ax.set_title("Fase 6 (H6.1) — frontera de Pareto fidelidad ↔ separabilidad (knob α)")
    ax.legend(title="ruido")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = out or os.path.join(RES, "fig_pareto.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_bregman_anova(df=None, out=None):
    """Fase 6 (H6.3): ARI vs the Bregman between/within ratio (separability index), per alpha."""
    if df is None:
        df = pd.read_csv(os.path.join(RES, "alpha.csv"))
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for noise, color in (("additive", "tab:blue"), ("logit", "tab:red")):
        d = df[df.noise == noise].sort_values("ratio")
        ax.plot(d["ratio"], d["ari"], "-o", color=color, label=noise, alpha=0.85)
        for _, r in d.iterrows():
            ax.annotate(f"{r['a']:g}", (r["ratio"], r["ari"]), fontsize=7, alpha=0.7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("ratio Bregman between/within  (índice de separabilidad)")
    ax.set_ylabel("ARI  (↑ mejor recuperación)")
    ax.set_title("Fase 6 (H6.3) — el ratio de Bregman predice la recuperación")
    ax.legend(title="ruido")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    out = out or os.path.join(RES, "fig_bregman_anova.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_eps(df=None, out=None, divs=("l2", "kl", "fisher_rao")):
    """Fase 6 (H6.6): ARI vs (relative) eps threshold, per clustering divergence -- no oracle K."""
    if df is None:
        df = pd.read_csv(os.path.join(RES, "eps.csv"))
    color = {"l2": "tab:gray", "kl": "tab:red", "fisher_rao": "tab:blue"}
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for d in divs:
        dd = df[df["div"] == d].sort_values("eps_rel")
        ax.plot(dd["eps_rel"], dd["ari"], "-o", color=color[d], label=d, alpha=0.85, ms=4)
    ax.axhline(0.5, ls="--", c="k", alpha=0.3)
    ax.set_xscale("log")
    ax.set_xlabel("ε relativo  (× distancia mediana) — sin K oráculo")
    ax.set_ylabel("ARI  (↑)")
    ax.set_title("Fase 6 (H6.6) — robustez a ε sin oráculo, por divergencia de clustering")
    ax.legend(title="divergencia")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    out = out or os.path.join(RES, "fig_eps.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_cubic(df=None, out=None):
    """Fase 6 (H6.5): sharpening recovery-gain vs the e-m centroid gap (|T| proxy)."""
    if df is None:
        df = pd.read_csv(os.path.join(RES, "cubic.csv"))
    df = df.sort_values("em_gap")
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot(df["em_gap"], df["gain"], "-o", color="tab:purple")
    for _, r in df.iterrows():
        ax.annotate(f"c={r['conc']:g}", (r["em_gap"], r["gain"]), fontsize=7,
                    xytext=(4, 3), textcoords="offset points")
    ax.axhline(0, ls="--", c="k", alpha=0.3)
    ax.set_xlabel("gap e–m del centroide  (proxy de ‖T‖, cúbico de Amari–Čencov)")
    ax.set_ylabel("ganancia al afilar  (ARI$_{sharp}$ − ARI$_m$)")
    ax.set_title("Fase 6 (H6.5) — el cúbico ‖T‖ es el motor de la tensión")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = out or os.path.join(RES, "fig_cubic.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    for f in (plot_recovery, plot_compression, plot_oversmoothing):
        print(f())


if __name__ == "__main__":
    main()
