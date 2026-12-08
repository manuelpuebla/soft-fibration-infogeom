"""Revisión de E3-lite (2): análisis de rev_e3_fisher.py.

1. Reproducción en CPU contra los CSV del piloto (MPS); las combinaciones, con rev_e3_windows.csv si existe.
2. ¿El término cruzado de Fisher G_cd = Cov_p0(l_c, l_d), calculado SÓLO con corridas aisladas, predice la
   interacción medida en los pares/tríos al azar y en las selecciones del MIP? Contra: suma aditiva (Puzzle) y
   la regla gamma(|Δbloque|) del piloto (ajustada en pares medidos; en los pares se evalúa leave-one-out).
3. Regla MIP nueva `kl_fisher`: min sum KL_c x_c + sum_{c<d} G_cd x_c x_d (sin pares medidos), y la variante
   `kl_fisher_pos` con max(G_cd, 0) (agregada al ver las selecciones, antes de medir su costo).
   Escribe rev_e3_fisher_sel.csv con sus selecciones, para medirlas en rev_e3_windows.py.
Salidas: rev_e3_fisher_pred.csv, rev_e3_fisher_sel.csv; texto por stdout.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

HERE = Path(__file__).resolve().parent
AG = HERE.parent
sys.path.insert(0, str(AG))
from e3_lite import F_TOTAL, NL, SAVE, TARGETS, T  # noqa: E402

pd.set_option("display.width", 220)
iso_ag = pd.read_csv(AG / "e3_isolated.csv")
iso_ag["spec"] = [f"{b}:{t}" for b, t in zip(iso_ag.block, iso_ag.type)]
cmb = pd.read_csv(AG / "e3_combos.csv")
mip = pd.concat([pd.read_csv(AG / "e3_mip.csv"), pd.read_csv(AG / "e3_mip_extra.csv")], ignore_index=True)
iso_c = pd.read_csv(HERE / "rev_e3_iso_cpu.csv")
gz = np.load(HERE / "rev_e3_gram.npz")
lz = pd.read_csv(HERE / "rev_e3_logz.csv")
nW = gz["G"].shape[0]
npos = nW * T
cand = [str(x) for x in gz["cand"]]
ci = {c: i for i, c in enumerate(cand)}
Gbar = gz["G"].sum(0) / npos
KLc = gz["kl_w"].sum(0) / npos
LZbar = dict(zip(lz.spec, lz[[f"logz_w{w}" for w in range(nW)]].sum(axis=1) / npos))

# ------------------------------------------------------------------ 1. reproducción
print("== 1. Reproducción en CPU (float64) contra el piloto (MPS) ==")
m = iso_ag.merge(iso_c, on="spec")
for a, b in (("kl", "kl_cpu"), ("h2", "h2_cpu"), ("dce", "dce_cpu")):
    rel = np.abs(m[a] - m[b]) / np.abs(m[a]).clip(1e-9)
    print(f"  aisladas {a}: dif. relativa mediana {np.median(rel):.2e}, máx {rel.max():.2e}; "
          f"dif. absoluta máx {np.abs(m[a] - m[b]).max():.2e}")
wf = HERE / "rev_e3_windows.csv"
if wf.exists():
    W = pd.read_csv(wf)
    for lab, ws, refdf, col in (("ventanas 0-3", range(0, 4), pd.concat([cmb, mip])[["spec", "kl", "dce"]], ("kl", "dce")),
                                ("ventanas 4-7", range(4, 8), pd.read_csv(AG / "e3_holdout.csv")[["spec", "kl_out", "dce_out"]]
                                 .rename(columns={"kl_out": "kl", "dce_out": "dce"}), ("kl", "dce"))):
        w = W[(W.texto == "libro") & W.ventana.isin(ws)].groupby("spec")[["kl", "dce"]].mean()
        mm = refdf.drop_duplicates("spec").set_index("spec").join(w, rsuffix="_cpu", how="inner")
        for a in col:
            rel = np.abs(mm[a] - mm[a + "_cpu"]) / np.abs(mm[a]).clip(1e-9)
            print(f"  {lab}, {len(mm)} combinaciones, {a}: dif. relativa mediana {np.median(rel):.2e}, máx {rel.max():.2e}")
meta = json.loads((HERE / "rev_e3_meta.json").read_text())
print(f"  CE padre CPU {meta['ce_parent_cpu']:.5f} (piloto 3.19241)")


# ------------------------------------------------------------------ 2. predicción de la interacción
def parts(s):
    return s.split("|")


def blk(p):
    return int(p.split(":")[0])


# gamma(delta) del piloto (ajustada en los 120 pares al azar)
pairs_df = cmb[cmb.k == 2].copy()
isoKL = dict(zip(iso_ag.spec, iso_ag.kl))
pairs_df["delta"] = [min(abs(blk(a) - blk(b)), 5) for a, b in (parts(s) for s in pairs_df.spec)]
pairs_df["g"] = [(r.kl - isoKL[a] - isoKL[b]) / np.sqrt(isoKL[a] * isoKL[b])
                 for r, (a, b) in zip(pairs_df.itertuples(), (parts(s) for s in pairs_df.spec))]
gam_all = pairs_df.groupby("delta").g.median().to_dict()
for d in range(6):
    gam_all.setdefault(d, gam_all[min(gam_all, key=lambda x: abs(x - d))])


def gamma_pred(spec, gam):
    ps = parts(spec)
    s = sum(isoKL[p] for p in ps)
    for a, b in itertools.combinations(ps, 2):
        s += gam[min(abs(blk(a) - blk(b)), 5)] * np.sqrt(isoKL[a] * isoKL[b])
    return s


rows = []
allspecs = pd.concat([cmb.assign(origen="azar"), mip.drop_duplicates("spec").assign(origen="mip")])
allspecs = allspecs[allspecs.k >= 2].drop_duplicates("spec")
for r in allspecs.itertuples():
    ps = parts(r.spec)
    ix = [ci[p] for p in ps]
    s_iso = sum(isoKL[p] for p in ps)
    s_cpu = sum(KLc[i] for i in ix)
    cross = sum(Gbar[i, j] for i, j in itertools.combinations(ix, 2))
    if r.origen == "azar" and r.k == 2:  # leave-one-out para gamma
        d = pairs_df[pairs_df.spec != r.spec]
        g = d.groupby("delta").g.median().to_dict()
        for dd in range(6):
            g.setdefault(dd, g[min(g, key=lambda x: abs(x - dd))])
        gp = gamma_pred(r.spec, g)
    else:
        gp = gamma_pred(r.spec, gam_all)
    span = max(blk(p) for p in ps) - min(blk(p) for p in ps)
    mind = min(abs(blk(a) - blk(b)) for a, b in itertools.combinations(ps, 2))
    rows.append({"spec": r.spec, "origen": r.origen, "k": r.k, "span": span, "dmin": mind,
                 "types": ",".join(p.split(":")[1] for p in ps), "kl_real": r.kl, "suma": s_iso,
                 "fisher2": s_cpu + cross, "e_afin": s_cpu + LZbar.get(r.spec, np.nan), "gamma": gp,
                 "int_real": r.kl - s_iso, "int_fisher2": cross, "int_e_afin": LZbar.get(r.spec, np.nan) + s_cpu - s_iso,
                 "int_gamma": gp - s_iso})
F = pd.DataFrame(rows)
F.to_csv(HERE / "rev_e3_fisher_pred.csv", index=False)

print("\n== 2. Predicción del costo conjunto (KL) ==")
print("   error = |log(real/pred)| (mediana); r = Spearman de la interacción predicha con la medida")
for lab, msk in (("pares al azar", (F.origen == "azar") & (F.k == 2)), ("tríos al azar", (F.origen == "azar") & (F.k == 3)),
                 ("selecciones MIP", F.origen == "mip")):
    d = F[msk]
    out = [f"  {lab} (n={len(d)}):"]
    for p, ip in (("suma", None), ("gamma", "int_gamma"), ("fisher2", "int_fisher2"), ("e_afin", "int_e_afin")):
        e = np.abs(np.log(d.kl_real / d[p]))
        s = f" {p}: err {np.median(e):.3f} (media {e.mean():.3f})"
        if ip:
            s += f", r_int {stats.spearmanr(d[ip], d.int_real).statistic:+.2f}"
        out.append(s)
    print(";".join(out))
print("\n   interacción relativa (int/suma) por distancia mínima entre bloques, pares al azar (mediana):")
d = F[(F.origen == "azar") & (F.k == 2)].copy()
d["grp"] = pd.cut(d.dmin, [-1, 1, 4, 99], labels=["adyacentes", "2-4", ">=5"])
for c in ["int_real", "int_fisher2", "int_e_afin", "int_gamma"]:
    d[c + "_rel"] = d[c] / d.suma
print(d.groupby("grp", observed=True)[["int_real_rel", "int_fisher2_rel", "int_e_afin_rel", "int_gamma_rel"]]
      .median().round(3).to_string())
print("\n   selecciones del MIP: real / predicho")
d = F[F.origen == "mip"].copy()
for p in ("suma", "gamma", "fisher2", "e_afin"):
    d["r_" + p] = d.kl_real / d[p]
print(d[["spec", "kl_real", "r_suma", "r_gamma", "r_fisher2", "r_e_afin"]].sort_values("kl_real").round(3)
      .to_string(index=False))
for p in ("suma", "gamma", "fisher2", "e_afin"):
    v = d["r_" + p]
    print(f"   {p}: real/pred en [{v.min():.2f}, {v.max():.2f}], mediana {v.median():.2f}")

# ------------------------------------------------------------------ 3. regla kl_fisher
keys = sorted(cand, key=lambda k: (int(k.split(":")[0]), k))
n = len(keys)
bl = [int(k.split(":")[0]) for k in keys]
sav = np.array([SAVE[k.split(":")[1]] / F_TOTAL for k in keys])
lin = np.array([isoKL[k] for k in keys])
prs = [(i, j) for i in range(n) for j in range(i + 1, n) if bl[i] != bl[j]]


def solve(target, use_cross=True, clip=False):
    nv = n + len(prs)
    c = np.zeros(nv)
    c[:n] = lin
    if use_cross:
        for q, (i, j) in enumerate(prs):
            g = Gbar[ci[keys[i]], ci[keys[j]]]
            c[n + q] = max(g, 0.0) if clip else g
    A = lil_matrix((NL + 1 + 3 * len(prs), nv))
    lo, hi = [], []
    for l in range(NL):
        for i in range(n):
            if bl[i] == l:
                A[l, i] = 1
        lo.append(0); hi.append(1)
    A[NL, :n] = sav
    lo.append(target); hi.append(np.inf)
    r = NL + 1
    for q, (i, j) in enumerate(prs):
        A[r, n + q], A[r, i], A[r, j] = 1, -1, -1; lo.append(-1); hi.append(np.inf); r += 1
        A[r, n + q], A[r, i] = 1, -1; lo.append(-np.inf); hi.append(0); r += 1
        A[r, n + q], A[r, j] = 1, -1; lo.append(-np.inf); hi.append(0); r += 1
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=np.ones(nv), bounds=Bounds(0, 1),
               options={"time_limit": 120})
    sel = [keys[i] for i in range(n) if res.x[i] > 0.5]
    return "|".join(sorted(sel, key=lambda s: (int(s.split(":")[0]), 0 if s.split(":")[1] in ("attn_svd", "local", "mean") else 1))), res.fun


sel_rows = []
for tg in TARGETS:
    s, f = solve(tg)
    sel_rows.append({"target": tg, "rule": "kl_fisher", "spec": s, "pred_obj": f})
    # variante agregada al ver que kl_fisher elige 11:skip (KL aislada 1.57) apoyándose en términos cruzados
    # negativos; se fijó ANTES de medir el costo real de cualquiera de las dos.
    s, f = solve(tg, clip=True)
    sel_rows.append({"target": tg, "rule": "kl_fisher_pos", "spec": s, "pred_obj": f})
S = pd.DataFrame(sel_rows)
S.to_csv(HERE / "rev_e3_fisher_sel.csv", index=False)
print("\n== 3. Selecciones de la regla kl_fisher (sólo corridas aisladas) ==")
print(S.round(3).to_string(index=False))
