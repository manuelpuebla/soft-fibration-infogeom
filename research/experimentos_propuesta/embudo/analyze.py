"""Analisis del piloto del embudo: fidelidad de ranking entre etapas, senal contra ruido y sensibilidad al LR.

Lee results/runs.csv (plan == "main") y escribe en results/:
  summary_by_arch.csv   media, desvio entre semillas y rango por condicion y arquitectura
  snr.csv               varianza entre arquitecturas frente a varianza entre semillas, ICC, test-retest
  concordance.csv       proxy -> objetivo: Spearman con IC (bootstrap sobre arquitecturas y sobre semillas),
                        Kendall, % de pares concordantes, pares invertidos, supervivencia del top-k
  pairs_S_to_L.csv      cada par de arquitecturas: diferencia a tamano chico y grande, invertido o no
  lr_sensitivity.csv    perdida por LR para las arquitecturas barridas, LR optimo, arrepentimiento del LR comun
  seeds_needed.csv      semillas necesarias para resolver diferencias de distinto tamano con el ruido medido
  tables.md             las tablas en markdown para el INFORME
Uso: $PY analyze.py
"""
import itertools
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
LR_S, LR_L = 2e-3, 2e-3
SYN = ["mqar", "selcopy", "parity"]
RNG = np.random.default_rng(0)
NBOOT = 4000


def load():
    df = pd.read_csv(os.path.join(RES, "runs.csv"))
    df = df[df.plan == "main"].copy()
    rows = []
    for _, r in df.iterrows():
        if r.kind == "syn":
            rows.append(dict(cond=r.task, arch=r.arch, seed=r.seed, score=r.metric_end, raw=r.metric_end))
            rows.append(dict(cond=r.task + "@mid", arch=r.arch, seed=r.seed, score=r.metric_mid, raw=r.metric_mid))
        else:
            lr_shared = LR_S if r["size"] == "S" else LR_L
            if not math.isclose(r.lr, lr_shared):
                continue
            c = "lm" + r["size"]
            # puntaje: mas alto = mejor -> menos la perdida de validacion (nats/token)
            rows.append(dict(cond=c, arch=r.arch, seed=r.seed, score=-r.loss_end, raw=r.loss_end))
            rows.append(dict(cond=c + "@mid", arch=r.arch, seed=r.seed, score=-r.loss_mid, raw=r.loss_mid))
    return df, pd.DataFrame(rows)


def per_arch(long, cond):
    d = long[long.cond == cond]
    return d.pivot_table(index="arch", columns="seed", values="score")


def spearman(a, b):
    return stats.spearmanr(a, b).statistic


def pair_stats(pa, pb):
    """pa, pb: Series de medias por arquitectura (mismo indice). Devuelve concordancia de a pares."""
    archs = list(pa.index)
    conc = inv = 0
    for i, j in itertools.combinations(archs, 2):
        s = np.sign(pa[i] - pa[j]) * np.sign(pb[i] - pb[j])
        if s > 0:
            conc += 1
        elif s < 0:
            inv += 1
    return conc, inv


def topk_survival(proxy, target, k_keep, k_top):
    keep = set(proxy.sort_values(ascending=False).index[:k_keep])
    top = list(target.sort_values(ascending=False).index[:k_top])
    return sum(a in keep for a in top) / k_top


def summary(long):
    out = []
    for cond, d in long.groupby("cond"):
        g = d.groupby("arch")
        m = g.score.mean()
        rk = m.rank(ascending=False)
        for a in m.index:
            raw = d[d.arch == a].raw
            out.append(dict(cond=cond, arch=a, n=len(raw), mean_raw=raw.mean(), sd_raw=raw.std(ddof=1),
                            rank=int(rk[a])))
    return pd.DataFrame(out)


def snr(long):
    out = []
    for cond, d in long.groupby("cond"):
        P = per_arch(long, cond).dropna(axis=1)
        k, n = P.shape[1], P.shape[0]
        if k < 2:
            continue
        msw = P.var(axis=1, ddof=1).mean()  # varianza entre semillas (pooled)
        msb = k * P.mean(axis=1).var(ddof=1)
        F = msb / msw
        p = 1 - stats.f.cdf(F, n - 1, n * (k - 1))
        icc = (msb - msw) / (msb + (k - 1) * msw)
        var_arch = max(0.0, (msb - msw) / k)  # componente de varianza entre arquitecturas
        # test-retest: Spearman entre rankings de semillas distintas (promedio sobre pares de semillas)
        tr = np.mean([spearman(P.iloc[:, i], P.iloc[:, j]) for i, j in itertools.combinations(range(k), 2)])
        # pares resueltos: |diferencia de medias| > 2 * SE de la diferencia (SE con varianza pooled)
        m = P.mean(axis=1)
        se = math.sqrt(2 * msw / k)
        diffs = [abs(m[i] - m[j]) for i, j in itertools.combinations(m.index, 2)]
        resolved = np.mean([dd > 2 * se for dd in diffs])
        # brecha entre vecinos en el ranking (mediana) en unidades de desvio de semilla
        ms = np.sort(m.values)[::-1]
        gaps = -np.diff(ms)
        out.append(dict(cond=cond, n_arch=n, n_seed=k, sd_seed=math.sqrt(msw), sd_between_arch_means=m.std(ddof=1),
                        var_ratio_arch_over_seed=var_arch / msw if msw > 0 else np.inf, F=F, p=p, ICC=icc,
                        test_retest_rho=tr, frac_pairs_resolved_2se=resolved,
                        median_adjacent_gap_over_sd=np.median(gaps) / math.sqrt(msw) if msw > 0 else np.inf,
                        mean_raw=d.raw.mean()))
    return pd.DataFrame(out)


def concordance(long, proxy, target):
    Pp, Pt = per_arch(long, proxy), per_arch(long, target)
    archs = sorted(set(Pp.index) & set(Pt.index))
    Pp, Pt = Pp.loc[archs], Pt.loc[archs]
    mp, mt = Pp.mean(axis=1), Pt.mean(axis=1)
    rho = spearman(mp, mt)
    tau = stats.kendalltau(mp, mt).statistic
    n = len(archs)
    # IC por bootstrap sobre arquitecturas (incertidumbre de muestreo del conjunto de arquitecturas)
    bs = []
    for _ in range(NBOOT):
        idx = RNG.integers(0, n, n)
        if len(set(idx)) < 4:
            continue
        r = spearman(mp.values[idx], mt.values[idx])
        if np.isfinite(r):
            bs.append(r)
    lo_a, hi_a = np.percentile(bs, [2.5, 97.5])
    # IC por bootstrap sobre semillas (incertidumbre de medicion: re-muestrear corridas dentro de cada arq.)
    bs2 = []
    for _ in range(NBOOT):
        a = np.array([RNG.choice(Pp.loc[x].dropna().values, len(Pp.loc[x].dropna())).mean() for x in archs])
        b = np.array([RNG.choice(Pt.loc[x].dropna().values, len(Pt.loc[x].dropna())).mean() for x in archs])
        bs2.append(spearman(a, b))
    lo_s, hi_s = np.nanpercentile(bs2, [2.5, 97.5])
    conc, inv = pair_stats(mp, mt)
    # pares "resueltos" en el objetivo: |diferencia| > 2 SE
    msw_t = Pt.var(axis=1, ddof=1).mean()
    se_t = math.sqrt(2 * msw_t / Pt.shape[1])
    cr = ir = 0
    for i, j in itertools.combinations(archs, 2):
        if abs(mt[i] - mt[j]) > 2 * se_t:
            s = np.sign(mp[i] - mp[j]) * np.sign(mt[i] - mt[j])
            cr += s > 0
            ir += s < 0
    p_perm = stats.spearmanr(mp, mt).pvalue
    return dict(proxy=proxy, target=target, n_arch=n, spearman=rho, ci_arch_lo=lo_a, ci_arch_hi=hi_a,
                ci_seed_lo=lo_s, ci_seed_hi=hi_s, p_value=p_perm, kendall=tau, pairs=n * (n - 1) // 2,
                pairs_concordant=conc, pairs_inverted=inv, pair_acc=conc / (n * (n - 1) // 2),
                resolved_pairs=cr + ir, resolved_inverted=ir,
                top1_in_keep4=topk_survival(mp, mt, 4, 1), top2_in_keep4=topk_survival(mp, mt, 4, 2),
                top3_in_keep4=topk_survival(mp, mt, 4, 3), top3_in_keep3=topk_survival(mp, mt, 3, 3),
                proxy_top=mp.idxmax(), target_top=mt.idxmax())


def composite(long):
    """Puntaje sintetico agregado: promedio de exactitudes estandarizadas (z) por tarea, por semilla."""
    rows = []
    for seed in sorted(long.seed.unique()):
        parts = []
        for t in SYN:
            d = long[(long.cond == t) & (long.seed == seed)].set_index("arch").score
            parts.append((d - d.mean()) / d.std(ddof=1))
        z = pd.concat(parts, axis=1).mean(axis=1)
        for a, v in z.items():
            rows.append(dict(cond="syn_mean", arch=a, seed=seed, score=v, raw=v))
    return pd.DataFrame(rows)


def pairs_S_to_L(long):
    PS, PL = per_arch(long, "lmS"), per_arch(long, "lmL")
    mS, mL = PS.mean(axis=1), PL.mean(axis=1)
    # SE de la diferencia con la varianza entre semillas pooled de cada condicion
    seS = math.sqrt(2 * PS.var(axis=1, ddof=1).mean() / PS.shape[1])
    seL = math.sqrt(2 * PL.var(axis=1, ddof=1).mean() / PL.shape[1])
    out = []
    for i, j in itertools.combinations(sorted(mS.index), 2):
        dS, dL = -(mS[i] - mS[j]), -(mL[i] - mL[j])  # en perdida: positivo = i peor
        out.append(dict(a=i, b=j, dloss_S=dS, dloss_L=dL, inverted=int(np.sign(dS) * np.sign(dL) < 0),
                        se_S=seS, se_L=seL, resolved_S=int(abs(dS) > 2 * seS), resolved_L=int(abs(dL) > 2 * seL)))
    return pd.DataFrame(out)


def lr_table(df):
    d = df[(df.kind == "lm") & (df["size"] == "S") & (df.seed == 0)]
    swept = [a for a, g in d.groupby("arch") if g.lr.nunique() >= 2]
    out = []
    for a in swept:
        g = d[d.arch == a].sort_values("lr")
        best = g.loc[g.loss_end.idxmin()]
        shared = g[np.isclose(g.lr, LR_S)].loss_end.values[0]
        for _, r in g.iterrows():
            out.append(dict(arch=a, lr=r.lr, loss=r.loss_end, diverged=r.diverged, best_lr=best.lr,
                            best_loss=best.loss_end, regret_shared=shared - best.loss_end,
                            best_is_interior=int(best.lr not in (g.lr.min(), g.lr.max()))))
    return pd.DataFrame(out), swept


def lr_rank_effect(df, LRT):
    """Semilla 0, tamano S: ranking de las 8 con LR comun frente al ranking si las barridas usan su mejor LR."""
    d = df[(df.kind == "lm") & (df["size"] == "S") & (df.seed == 0)]
    shared = d[np.isclose(d.lr, LR_S)].set_index("arch").loss_end
    tuned = shared.copy()
    for a, g in LRT.groupby("arch"):
        tuned[a] = g.best_loss.iloc[0]
    r0, r1 = shared.rank(), tuned.rank()
    conc, inv = pair_stats(-shared, -tuned)
    t = pd.DataFrame({"arch": shared.index, "loss_lr_comun": shared.values, "loss_lr_propio": tuned.values,
                      "rango_comun": r0.values.astype(int), "rango_propio": r1.values.astype(int)})
    return t.sort_values("loss_lr_comun"), inv


def seeds_needed(sd, gaps, z=2.0):
    """n por brazo para que |gap| > z * SE de la diferencia, con SE = sd * sqrt(2/n)."""
    return {g: int(math.ceil(2 * (z * sd / g) ** 2)) for g in gaps}


def md_table(df, cols, fmt=None):
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt:
                cells.append(fmt[c].format(v))
            elif isinstance(v, float):
                cells.append(f"{v:.3g}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    df, long = load()
    long = pd.concat([long, composite(long)], ignore_index=True)
    S = summary(long)
    S.to_csv(os.path.join(RES, "summary_by_arch.csv"), index=False)
    N = snr(long)
    N.to_csv(os.path.join(RES, "snr.csv"), index=False)
    pairs = [(t, "lmS") for t in SYN + ["syn_mean"]] + [(t, "lmL") for t in SYN + ["syn_mean"]]
    pairs += [("lmS", "lmL"), ("lmS@mid", "lmS"), ("lmL@mid", "lmL"), ("lmS@mid", "lmL")]
    pairs += [(t + "@mid", t) for t in SYN]
    have = set(long.cond.unique())
    C = pd.DataFrame([concordance(long, p, t) for p, t in pairs if p in have and t in have])
    C.to_csv(os.path.join(RES, "concordance.csv"), index=False)
    if {"lmS", "lmL"} <= have:
        P = pairs_S_to_L(long)
        P.to_csv(os.path.join(RES, "pairs_S_to_L.csv"), index=False)
    LRT, swept = lr_table(df)
    LRT.to_csv(os.path.join(RES, "lr_sensitivity.csv"), index=False)
    if len(LRT):
        LRR, lr_inv = lr_rank_effect(df, LRT)
        LRR.to_csv(os.path.join(RES, "lr_rank_effect.csv"), index=False)

    # semillas necesarias con el ruido medido (perdida LM, nats/token) para brechas absolutas y relativas
    sn_rows = []
    for c in [c for c in ["lmS", "lmL"] if len(N) and c in set(N.cond)]:
        r = N[N.cond == c].iloc[0]
        L = r.mean_raw
        for rel in [0.003, 0.005, 0.01, 0.02]:
            gap = rel * L
            sn_rows.append(dict(cond=c, sd_seed=r.sd_seed, sd_seed_rel=r.sd_seed / L, gap_rel=rel, gap_nats=gap,
                                seeds_per_arm_2se=seeds_needed(r.sd_seed, [gap])[gap]))
    SN = pd.DataFrame(sn_rows, columns=["cond", "sd_seed", "sd_seed_rel", "gap_rel", "gap_nats", "seeds_per_arm_2se"])
    SN.to_csv(os.path.join(RES, "seeds_needed.csv"), index=False)

    # ------------------------------------------------------------------ tablas markdown
    md = []
    wide = S.pivot_table(index="arch", columns="cond", values="mean_raw")
    sdw = S.pivot_table(index="arch", columns="cond", values="sd_raw")
    cols = ["mqar", "selcopy", "parity", "lmS", "lmL"]
    t = pd.DataFrame({"arch": wide.index})
    for c in cols:
        if c in wide:
            p = 4 if c.startswith("lm") else 3
            t[c] = [f"{wide.loc[a, c]:.{p}f} ± {sdw.loc[a, c]:.{p}f}" for a in wide.index]
    order = wide["lmL"].sort_values().index if "lmL" in wide else (wide["lmS"].sort_values().index if "lmS" in wide
                                                                   else wide.index)
    t = t.set_index("arch").loc[order].reset_index()
    md.append("#### Resultados por arquitectura (media ± desvío entre semillas; sintéticas: exactitud; LM: loss de validación)\n")
    md.append(md_table(t, ["arch"] + [c for c in cols if c in t]))
    rk = S.pivot_table(index="arch", columns="cond", values="rank").loc[order]
    rk = rk[[c for c in ["mqar", "selcopy", "parity", "syn_mean", "lmS@mid", "lmS", "lmL@mid", "lmL"] if c in rk]]
    md.append("\n#### Rangos (1 = mejor; @mid = al 50 % del entrenamiento; syn_mean = promedio de z por tarea)\n")
    md.append(md_table(rk.reset_index().fillna(-1).astype({c: int for c in rk.columns}), ["arch"] + list(rk.columns)))
    md.append("\n#### Señal contra ruido por condición\n")
    md.append(md_table(N, ["cond", "n_seed", "mean_raw", "sd_seed", "sd_between_arch_means", "var_ratio_arch_over_seed",
                           "ICC", "test_retest_rho", "frac_pairs_resolved_2se", "median_adjacent_gap_over_sd", "p"],
                       {"p": "{:.2g}"}))
    md.append("\n#### Concordancia proxy → objetivo (rho de Spearman [IC 95 % bootstrap sobre arquitecturas] [IC 95 % bootstrap sobre semillas])\n")
    Cm = C.copy()
    Cm["rho [IC arq] [IC sem]"] = [f"{r.spearman:.2f} [{r.ci_arch_lo:.2f}, {r.ci_arch_hi:.2f}] [{r.ci_seed_lo:.2f}, {r.ci_seed_hi:.2f}]"
                                  for r in C.itertuples()]
    Cm["pares ok/inv (de 28)"] = [f"{r.pairs_concordant}/{r.pairs_inverted}" for r in C.itertuples()]
    Cm["inv. entre resueltos"] = [f"{r.resolved_inverted}/{r.resolved_pairs}" for r in C.itertuples()]
    md.append(md_table(Cm, ["proxy", "target", "rho [IC arq] [IC sem]", "kendall", "pair_acc", "pares ok/inv (de 28)",
                            "inv. entre resueltos", "top2_in_keep4", "top3_in_keep4", "proxy_top", "target_top"]))
    if len(LRT) and LRT.arch.nunique() > 0:
        md.append("\n#### Barrido de LR (tamaño S, semilla 0; loss de validación)\n")
        piv = LRT.pivot_table(index="arch", columns="lr", values="loss")
        piv.columns = [f"lr={c:g}" for c in piv.columns]
        extra = LRT.groupby("arch").first()[["best_lr", "regret_shared", "best_is_interior"]]
        md.append(md_table(piv.join(extra).reset_index(), ["arch"] + list(piv.columns) +
                           ["best_lr", "regret_shared", "best_is_interior"], {"best_lr": "{:.0e}"}))
    if len(LRT):
        md.append(f"\n#### Ranking a tamaño S (semilla 0) con LR común frente a LR propio para las 3 barridas "
                  f"(pares invertidos: {lr_inv} de 28)\n")
        md.append(md_table(LRR, ["arch", "loss_lr_comun", "loss_lr_propio", "rango_comun", "rango_propio"],
                           {"loss_lr_comun": "{:.4f}", "loss_lr_propio": "{:.4f}"}))
    md.append("\n#### Semillas por brazo para resolver una brecha a 2 SE con el ruido medido (n = ⌈2(2σ/brecha)²⌉)\n")
    md.append(md_table(SN, ["cond", "sd_seed", "sd_seed_rel", "gap_rel", "gap_nats", "seeds_per_arm_2se"],
                       {"sd_seed_rel": "{:.4f}", "gap_rel": "{:.3f}"}))
    open(os.path.join(RES, "tables.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
