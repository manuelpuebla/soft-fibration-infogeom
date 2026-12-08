"""Análisis del piloto E3-lite (lee e3_isolated.csv, e3_combos.csv, e3_mip.csv).

(a)/(b) ¿la suma de costos aislados predice el costo conjunto? en cada moneda:
    KL (Puzzle), d_H = sqrt(media H^2) (métrica), H^2 (pitagórica), sqrt(JS) (métrica), dCE.
    Además: ¿qué suma ordena mejor la pérdida real (dCE)? y exponente p de la media de potencias
    d_joint ~ (sum d_i^p)^(1/p) (p=1: lineal/alineado; p=2: pitagórico/ortogonal).
(c) cota telescópica: d_joint <= sum_j d(p_{j-1}, p_j) con cada término medido en contexto.
(d) selección tipo Puzzle (MIP) con cada regla: ¿cambia la elección? ¿y su costo real?
Salidas: e3_predict.csv, e3_interaction.csv, e3_telescope.csv, e3_mip_summary.csv + texto por stdout.
"""
import json

import numpy as np
import pandas as pd
from scipy import optimize, stats

from common import OUT

iso = pd.read_csv(OUT / "e3_isolated.csv")
cmb = pd.read_csv(OUT / "e3_combos.csv")
mip = pd.read_csv(OUT / "e3_mip.csv")
isod = {f"{int(r.block)}:{r.type}": r for r in iso.itertuples()}
CUR = ["kl", "dh", "h2", "djs", "dce"]


def parts(spec):
    return spec.split("|")


for m in CUR:
    cmb[f"sum_{m}"] = [sum(getattr(isod[p], m) for p in parts(s)) for s in cmb.spec]
    cmb[f"int_{m}"] = cmb[m] - cmb[f"sum_{m}"]
    cmb[f"rint_{m}"] = cmb[f"int_{m}"] / cmb[f"sum_{m}"]


def blocks(spec):
    return [int(p.split(":")[0]) for p in parts(spec)]


cmb["span"] = [max(blocks(s)) - min(blocks(s)) for s in cmb.spec]
cmb["types"] = [",".join(p.split(":")[1] for p in parts(s)) for s in cmb.spec]

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
print("== Costos aislados (KL a padre, nats) ==")
print(iso.pivot(index="block", columns="type", values="kl").round(3))
print("\nCorrelación entre monedas en las 60 aisladas (Spearman):")
print(iso[CUR].corr(method="spearman").round(3))

# ------------------------------------------------------------------ (a)/(b)
rows = []
for k in (2, 3, "todos"):
    d = cmb if k == "todos" else cmb[cmb.k == k]
    for m in CUR:
        pred, act = d[f"sum_{m}"].values, d[m].values
        ok = (pred > 0) & (act > 0)
        lr = np.log(act[ok] / pred[ok])
        rows.append({"k": k, "moneda": m, "n": len(d), "pearson": stats.pearsonr(pred, act)[0],
                     "pearson_log": stats.pearsonr(np.log(pred[ok]), np.log(act[ok]))[0],
                     "spearman": stats.spearmanr(pred, act)[0],
                     "err_mult_mediana": float(np.exp(np.median(np.abs(lr)))),
                     "sesgo_log_medio": float(lr.mean()), "frac_superaditivo": float((act > pred).mean()),
                     "spearman_vs_dCE_real": stats.spearmanr(pred, d["dce"].values)[0],
                     "spearman_vs_KL_real": stats.spearmanr(pred, d["kl"].values)[0]})
pr = pd.DataFrame(rows)
# predicción pitagórica en moneda distancia: sqrt(sum dh_i^2) contra dh real
for k in (2, 3, "todos"):
    d = cmb if k == "todos" else cmb[cmb.k == k]
    pred = np.sqrt([sum(getattr(isod[p], "dh") ** 2 for p in parts(s)) for s in d.spec])
    lr = np.log(d.dh.values / pred)
    pr.loc[len(pr)] = {"k": k, "moneda": "dh_pitag", "n": len(d), "pearson": stats.pearsonr(pred, d.dh)[0],
                       "pearson_log": stats.pearsonr(np.log(pred), np.log(d.dh))[0],
                       "spearman": stats.spearmanr(pred, d.dh)[0],
                       "err_mult_mediana": float(np.exp(np.median(np.abs(lr)))),
                       "sesgo_log_medio": float(lr.mean()), "frac_superaditivo": float((d.dh.values > pred).mean()),
                       "spearman_vs_dCE_real": stats.spearmanr(pred, d.dce)[0],
                       "spearman_vs_KL_real": stats.spearmanr(pred, d.kl)[0]}
pr.to_csv(OUT / "e3_predict.csv", index=False)
print("\n== (a)/(b) Suma de aislados contra conjunto ==")
print(pr.round(3).to_string(index=False))


# exponente de la media de potencias
def fit_p(m, d):
    iso_v = [[getattr(isod[p], m) for p in parts(s)] for s in d.spec]
    act = d[m].values

    def loss(p):
        pred = np.array([np.sum(np.power(v, p)) ** (1 / p) for v in iso_v])
        return np.mean(np.log(act / pred) ** 2)

    r = optimize.minimize_scalar(loss, bounds=(0.3, 6), method="bounded")
    return r.x, loss(r.x), loss(1.0), loss(2.0)


print("\nExponente p en d_joint ~ (sum d_i^p)^(1/p):")
fitrows = []
for m in ["dh", "djs", "kl", "h2"]:
    for k in (2, 3):
        p, l_opt, l1, l2 = fit_p(m, cmb[cmb.k == k])
        fitrows.append({"moneda": m, "k": k, "p_opt": p, "rmse_log_opt": np.sqrt(l_opt),
                        "rmse_log_p1": np.sqrt(l1), "rmse_log_p2": np.sqrt(l2)})
fp = pd.DataFrame(fitrows)
print(fp.round(3).to_string(index=False))

# término de interacción por estructura
print("\n== Interacción relativa (conjunto/suma - 1), mediana [p10, p90] ==")
irows = []
for lab, mask in [("pares mismo bloque", (cmb.k == 2) & (cmb.span == 0)),
                  ("pares adyacentes (|di|=1)", (cmb.k == 2) & (cmb.span == 1)),
                  ("pares |di| 2-4", (cmb.k == 2) & cmb.span.between(2, 4)),
                  ("pares |di| >= 5", (cmb.k == 2) & (cmb.span >= 5)),
                  ("tríos", cmb.k == 3)]:
    d = cmb[mask]
    row = {"grupo": lab, "n": len(d)}
    for m in ["kl", "dh", "dce"]:
        q = d[f"rint_{m}"].quantile([0.1, 0.5, 0.9]).values
        row[f"rint_{m}_med"] = q[1]
        row[f"rint_{m}_p10"] = q[0]
        row[f"rint_{m}_p90"] = q[2]
    irows.append(row)
ir = pd.DataFrame(irows)
ir.to_csv(OUT / "e3_interaction.csv", index=False)
print(ir.round(3).to_string(index=False))
cmb.to_csv(OUT / "e3_combos_enriched.csv", index=False)

# ------------------------------------------------------------------ (c) telescópica
allc = pd.concat([cmb.assign(origen="azar"), mip.drop_duplicates("spec").assign(origen="mip")],
                 ignore_index=True)
trows = []
for r in allc.itertuples():
    if r.k < 2:
        continue
    tdh, tkl, tjs = json.loads(r.tele_dh), json.loads(r.tele_kl), json.loads(r.tele_djs)
    s_iso_dh = sum(getattr(isod[p], "dh") for p in parts(r.spec))
    s_iso_kl = sum(getattr(isod[p], "kl") for p in parts(r.spec))
    trows.append({"spec": r.spec, "k": r.k, "origen": r.origen, "dh": r.dh, "tele_dh": sum(tdh), "iso_dh": s_iso_dh,
                  "djs": r.djs, "tele_djs": sum(tjs), "kl": r.kl, "tele_kl": sum(tkl), "iso_kl": s_iso_kl})
tl = pd.DataFrame(trows)
tl["viol_dh"] = tl.dh > tl.tele_dh * (1 + 1e-6)
tl["viol_djs"] = tl.djs > tl.tele_djs * (1 + 1e-6)
tl["viol_kl"] = tl.kl > tl.tele_kl * (1 + 1e-6)
tl["ajuste_dh"] = tl.dh / tl.tele_dh
tl["ajuste_djs"] = tl.djs / tl.tele_djs
tl["ajuste_kl"] = tl.kl / tl.tele_kl
tl["iso_sobre_tele_dh"] = tl.iso_dh / tl.tele_dh
tl.to_csv(OUT / "e3_telescope.csv", index=False)
print("\n== (c) Cota telescópica ==")
g = tl.groupby(["origen", "k"]).agg(n=("dh", "size"), viol_dh=("viol_dh", "sum"), viol_djs=("viol_djs", "sum"),
                                     viol_kl=("viol_kl", "sum"), ajuste_dh_med=("ajuste_dh", "median"),
                                     ajuste_dh_min=("ajuste_dh", "min"), ajuste_djs_med=("ajuste_djs", "median"),
                                     ajuste_kl_med=("ajuste_kl", "median"), ajuste_kl_max=("ajuste_kl", "max"),
                                     iso_sobre_tele_dh=("iso_sobre_tele_dh", "median"))
print(g.round(3).to_string())
lr_iso = np.log(tl.dh / tl.iso_dh)
lr_tel = np.log(tl.dh / tl.tele_dh)
print(f"error log medio |log(d/pred)|: suma aislada {np.abs(lr_iso).mean():.3f}  telescópica {np.abs(lr_tel).mean():.3f}")

# ------------------------------------------------------------------ (d) MIP
print("\n== (d) Selección tipo Puzzle (una opción por bloque, ahorro >= objetivo) ==")
mip["types"] = [",".join(sorted(p.split(":")[1] for p in parts(s))) for s in mip.spec]
show = mip[["target", "rule", "k", "save", "kl", "dh", "dce", "spec"]].copy()
print(show.sort_values(["target", "rule"]).round(4).to_string(index=False))
srows = []
for tg, d in mip.groupby("target"):
    dd = d.set_index("rule")
    row = {"target": tg, "n_distintas": d.spec.nunique()}
    for rule in dd.index:
        row[f"dce_{rule}"] = dd.loc[rule, "dce"]
        row[f"kl_{rule}"] = dd.loc[rule, "kl"]
        row[f"k_{rule}"] = dd.loc[rule, "k"]
    a, b = set(parts(dd.loc["kl", "spec"])), set(parts(dd.loc["dh", "spec"]))
    row["jaccard_kl_dh"] = len(a & b) / len(a | b)
    a2 = set(parts(dd.loc["h2", "spec"]))
    row["jaccard_kl_h2"] = len(a & a2) / len(a | a2)
    srows.append(row)
ms = pd.DataFrame(srows)
ms.to_csv(OUT / "e3_mip_summary.csv", index=False)
print(ms.round(4).to_string(index=False))
for crit in ["dce", "kl"]:
    w = {r: 0 for r in ["kl", "dh", "h2", "djs"]}
    for _, row in ms.iterrows():
        vals = {r: row[f"{crit}_{r}"] for r in w}
        best = min(vals.values())
        for r in w:
            if vals[r] <= best + 1e-9:
                w[r] += 1
    print(f"veces que cada regla logra el menor {crit} real (empates cuentan para todas): {w}")
d_kl_vs_dh = (ms.dce_kl - ms.dce_dh)
print("dCE real (regla KL) - dCE real (regla d_H) por objetivo:", d_kl_vs_dh.round(4).tolist())

# ------------------------------------------------------------------ (d') reglas que modelan la composición
# y costo real fuera de muestra (ventanas 4-7), si existen e3_mip_extra.csv / e3_holdout.csv
if (OUT / "e3_mip_extra.csv").exists():
    ext = pd.read_csv(OUT / "e3_mip_extra.csv")
    allm = pd.concat([mip, ext], ignore_index=True)
    print("\n== (d') Todas las reglas: dCE real en muestra (ventanas 0-3) ==")
    piv_in = allm.pivot_table(index="target", columns="rule", values="dce")
    print(piv_in.round(3).to_string())
    print("suma sobre objetivos:", piv_in.sum().round(3).to_dict())
    print(pd.read_csv(OUT / "e3_interaction_model.csv").round(3).to_string(index=False))
    if (OUT / "e3_holdout.csv").exists():
        ho = pd.read_csv(OUT / "e3_holdout.csv")
        piv_out = ho.pivot_table(index="target", columns="rule", values="dce_out")
        print("\n== (d') dCE real FUERA de muestra (ventanas 4-7) ==")
        print(piv_out.round(3).to_string())
        print("suma sobre objetivos:", piv_out.sum().round(3).to_dict())
        rel = (piv_out.div(piv_out["kl"], axis=0) - 1)
        print("cambio relativo contra la regla KL (Puzzle):")
        print(rel.round(3).to_string())
        summ = pd.DataFrame({"dce_in_suma": piv_in.sum(), "dce_out_suma": piv_out.sum(),
                             "gana_o_empata_out": [(piv_out[c] <= piv_out.min(axis=1) + 1e-9).sum()
                                                   for c in piv_out.columns]})
        summ.to_csv(OUT / "e3_rules_summary.csv")
        print(summ.round(3).to_string())
