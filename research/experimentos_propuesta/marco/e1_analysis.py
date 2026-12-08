"""Análisis del piloto E1 (lee $MARCO_DATA/e1_pos.npz, e1_cells.npz y los CSV de e1_pilot.py).

(a) distancia entre arquitecturas contra distancia entre semillas (a 160m), y contra tamaño y datos;
(b) qué divergencia separa mejor: cociente R = media(contraste)/media(semillas), z de nivel de par,
    separación de nivel de par, y efecto por token pareado (tokens necesarios para detectar al 95 %);
    IC por bootstrap de ventanas;
(c) modelo de ruido de semilla: varianza del clr en función de pbar (pendiente 0 = logit isótropo,
    pendiente -1 = Fisher/multinomial), curtosis de residuos estandarizados y Shapiro-Wilk por celda.
(c') lo mismo con log-cocientes log p_v - log p_top1, que no dependen del centrado del clr.
Además: control por calidad (|dCE|) dentro de la familia Pythia, y (a') exceso de la distancia sobre
piso de semilla + beta*|dCE|.
Salidas: e1_pairs.csv, e1_contrasts.csv, e1_seedfloor.csv, e1_quality.csv, e1_excess.csv,
e1_noise_model.csv, e1_logratio_noise.csv.
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import DATA, OUT
from e1_models import E1_MODELS

z = np.load(DATA / "e1_pos.npz")
names = [str(x) for x in z["names"]]
pairs = [tuple(int(v) for v in p) for p in z["pairs"]]
grp = {n: g for n, _, g in E1_MODELS}
ce = pd.read_csv(OUT / "e1_model_ce.csv").set_index("model")["ce"]
N = z["kl_ab"].shape[0]
T = 1024
NW = N // T
DIV = {"KLsym": 0.5 * (z["kl_ab"] + z["kl_ba"]), "H2": z["h2"], "JS": z["js"], "A2": z["ait2"], "A2w": z["ait2w"]}
DL = list(DIV)
SIZES = ["14m", "31m", "70m", "160m", "410m"]


def size_of(g):
    for s in SIZES:
        if g == f"pythia-{s}":
            return s
    return None


def ptype(a, b):
    ga, gb = grp[a], grp[b]
    if ga == gb:
        return f"seed@{ga}"
    sa, sb = size_of(ga), size_of(gb)
    if sa and sb:
        lo, hi = sorted([sa, sb], key=SIZES.index)
        return f"size:{lo}-{hi}"
    s = {ga, gb}
    if s == {"pythia-160m-dedup", "pythia-160m"}:
        return "data@160m"
    if s == {"mamba-130m", "pythia-160m"}:
        return "arch:mamba-pythia160m"
    if s == {"rwkv4-169m", "pythia-160m"}:
        return "arch:rwkv-pythia160m"
    if s == {"mamba-130m", "rwkv4-169m"}:
        return "arch:mamba-rwkv"
    if s == {"mamba-130m", "pythia-160m-dedup"} or s == {"rwkv4-169m", "pythia-160m-dedup"}:
        return "arch:vs-dedup"
    if s & {"mamba-130m", "rwkv4-169m"}:
        return "arch:vs-otros-tamaños"
    return "otro"


rows = []
for k, (a, b) in enumerate(pairs):
    na, nb = names[a], names[b]
    r = {"k": k, "a": na, "b": nb, "tipo": ptype(na, nb), "ce_a": ce[na], "ce_b": ce[nb],
         "dce_abs": abs(ce[na] - ce[nb])}
    for d in DL:
        r[d] = float(DIV[d][:, k].mean())
    rows.append(r)
P = pd.DataFrame(rows)
P.to_csv(OUT / "e1_pairs.csv", index=False)

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
print("== CE por modelo (nats/token, texto fijo) ==")
print(pd.read_csv(OUT / "e1_model_ce.csv")[["model", "ce", "entropy"]].round(4).to_string(index=False))
print("\n== Media por tipo de par ==")
print(P.groupby("tipo")[DL + ["dce_abs"]].agg(["mean", "count"]).iloc[:, [0, 2, 4, 6, 8, 10, 1]].round(4)
      .to_string())

# ------------------------------------------------------------------ suelo de semilla por tamaño
sf = []
for s in SIZES + ["pythia-160m-dedup"]:
    g = f"pythia-{s}" if s in SIZES else s
    d = P[P.tipo == f"seed@{g}"]
    if len(d):
        sf.append({"grupo": g, "n_pares": len(d), **{d_: d[d_].mean() for d_ in DL}})
sf = pd.DataFrame(sf)
sf.to_csv(OUT / "e1_seedfloor.csv", index=False)
print("\n== Distancia media entre semillas por tamaño ==")
print(sf.round(4).to_string(index=False))

# ------------------------------------------------------------------ contrastes contra semillas a 160m
seed_idx = P.index[P.tipo == "seed@pythia-160m"].values
s160 = [n for n in names if grp[n] == "pythia-160m"]
CONTR = {
    "arch (Mamba y RWKV vs Pythia-160m)": ["arch:mamba-pythia160m", "arch:rwkv-pythia160m"],
    "arch: Mamba-130m vs Pythia-160m": ["arch:mamba-pythia160m"],
    "arch: RWKV-169m vs Pythia-160m": ["arch:rwkv-pythia160m"],
    "datos: Pythia-160m-dedup vs Pythia-160m": ["data@160m"],
    "tamaño: 70m vs 160m": ["size:70m-160m"],
    "tamaño: 160m vs 410m": ["size:160m-410m"],
}
# medias por ventana para bootstrap
WM = {d: DIV[d].reshape(NW, T, -1).mean(1) for d in DL}  # (NW, npairs)
rng = np.random.default_rng(0)
BOOT = rng.integers(0, NW, size=(2000, NW))
pidx = {(names[a], names[b]): k for k, (a, b) in enumerate(pairs)}


def kpair(x, y):
    return pidx.get((x, y), pidx.get((y, x)))


crow = []
for lab, tipos in CONTR.items():
    cidx = P.index[P.tipo.isin(tipos)].values
    for d in DL:
        sv, cv = P.loc[seed_idx, d].values, P.loc[cidx, d].values
        Rr = cv.mean() / sv.mean()
        wm = WM[d]
        rb = wm[BOOT][:, :, cidx].mean((1, 2)) / wm[BOOT][:, :, seed_idx].mean((1, 2))
        # efecto por token pareado: D(s_i, X) - D(s_i, s_j)
        dps, wins = [], []
        for si in s160:
            partners = [names[pairs[k][0]] if names[pairs[k][1]] == si else names[pairs[k][1]]
                        for k in cidx if si in (names[pairs[k][0]], names[pairs[k][1]])]
            for X in partners:
                kx = kpair(si, X)
                for sj in s160:
                    if sj == si:
                        continue
                    diff = DIV[d][:, kx] - DIV[d][:, kpair(si, sj)]
                    dps.append(diff.mean() / diff.std())
                    wins.append((diff > 0).mean())
        dp = np.median(dps) if dps else np.nan
        crow.append({"contraste": lab, "div": d, "n_pares": len(cidx), "R": Rr,
                     "R_ic95_lo": np.quantile(rb, 0.025), "R_ic95_hi": np.quantile(rb, 0.975),
                     "z_par": (cv.mean() - sv.mean()) / sv.std(ddof=1),
                     "sep_min_contraste_sobre_max_semilla": cv.min() / sv.max(),
                     "AUC_par": stats.mannwhitneyu(cv, sv).statistic / (len(cv) * len(sv)),
                     "d_token_mediana": dp, "n95_tokens": (1.645 / dp) ** 2 if dp and dp > 0 else np.inf,
                     "frac_tokens_gana": np.median(wins) if wins else np.nan})
C = pd.DataFrame(crow)
C.to_csv(OUT / "e1_contrasts.csv", index=False)
print("\n== (a)/(b) Contrastes contra semillas de Pythia-160m (45 pares de semillas) ==")
print(C.round(3).to_string(index=False))

# ------------------------------------------------------------------ control por calidad
fam = P[P.tipo.str.startswith("size:") & (P.dce_abs > 0.02)]
qrows = []
for d in DL:
    x, y = np.log(fam.dce_abs.values), np.log(fam[d].values)
    sl, ic, rr, _, _ = stats.linregress(x, y)
    resid_sd = np.std(y - (ic + sl * x), ddof=2)
    for t in ["arch:mamba-pythia160m", "arch:rwkv-pythia160m", "arch:mamba-rwkv", "data@160m",
              "seed@pythia-160m"]:
        dd = P[P.tipo == t]
        pred = np.exp(ic + sl * np.log(np.maximum(dd.dce_abs.values, 1e-3)))
        lr = np.log(dd[d].values / pred)
        qrows.append({"div": d, "tipo": t, "pendiente_familia": sl, "r_familia": rr, "sd_resid_familia": resid_sd,
                      "dce_abs_medio": dd.dce_abs.mean(), "obs_sobre_pred_mediana": float(np.exp(np.median(lr))),
                      "z_resid_mediano": float(np.median(lr) / resid_sd)})
Q = pd.DataFrame(qrows)
Q.to_csv(OUT / "e1_quality.csv", index=False)
print("\n== Control por calidad: log D ~ log|dCE| ajustado en pares de tamaño de Pythia ==")
print(Q.round(3).to_string(index=False))

# ------------------------------------------------------------------ (a') exceso sobre piso + calidad
# Modelo: D(a,b) = (F_a + F_b)/2 + beta*|dCE|, con F_g el piso de semilla del grupo g (media de sus pares de
# semillas) y beta ajustado (por el origen) en los pares de tamaño de Pythia con |dCE| < 0.5. Para Mamba,
# RWKV y dedup no hay semillas: se usa el piso de Pythia-160m (supuesto, no medido). El exceso se reporta
# relativo al piso: (D_obs - D_pred)/piso. IC por bootstrap de ventanas.
ga = np.array([grp[a] for a in P.a])
gb = np.array([grp[b] for b in P.b])
xq = P.dce_abs.values
fitm = (P.tipo.str.startswith("size:") & (P.dce_abs < 0.5)).values
ETIP = ["arch:mamba-pythia160m", "arch:rwkv-pythia160m", "arch:mamba-rwkv", "data@160m"]
tipo_arr = P.tipo.values


def excess(vals):
    F = {}
    for g in set(grp.values()):
        m = tipo_arr == f"seed@{g}"
        if m.any():
            F[g] = vals[m].mean()
    for g in ("mamba-130m", "rwkv4-169m", "pythia-160m-dedup"):
        F[g] = F["pythia-160m"]
    fl = np.array([0.5 * (F[x] + F[y]) for x, y in zip(ga, gb)])
    yv = vals - fl
    beta = (xq[fitm] * yv[fitm]).sum() / (xq[fitm] ** 2).sum()
    r2 = 1 - ((yv[fitm] - beta * xq[fitm]) ** 2).sum() / ((yv[fitm] - yv[fitm].mean()) ** 2).sum()
    pred = fl + beta * xq
    return beta, r2, {t: (vals[tipo_arr == t].mean() - pred[tipo_arr == t].mean()) / fl[tipo_arr == t].mean()
                      for t in ETIP}


erows = []
for d in DL:
    beta, r2, ex = excess(P[d].values)
    bs = [excess(WM[d][BOOT[i]].mean(0))[2] for i in range(400)]
    for t in ETIP:
        v = np.array([b[t] for b in bs])
        erows.append({"div": d, "tipo": t, "beta_por_nat": beta, "R2_ajuste_tamaños": r2,
                      "exceso_sobre_piso": ex[t], "ic95_lo": np.quantile(v, 0.025), "ic95_hi": np.quantile(v, 0.975)})
E = pd.DataFrame(erows)
E.to_csv(OUT / "e1_excess.csv", index=False)
print("\n== (a') Exceso sobre piso de semilla + beta*|dCE| (beta ajustado en pares de tamaño |dCE|<0.5) ==")
print("   exceso = (D_obs - D_pred)/piso; 0 = la diferencia de pérdida explica toda la distancia")
print(E.round(3).to_string(index=False))

# ------------------------------------------------------------------ (c) modelo de ruido de semilla
nb = pd.read_csv(OUT / "e1_noise_bins.csv")
nb["logp_c"] = nb.bin_lo_log10p + 0.125
ok = (nb["count"] > 1000) & (nb.logp_c > -9) & (nb.logp_c < -0.5)
x, y, w = nb.logp_c[ok].values, np.log10(nb.mean_var_clr[ok].values), nb["count"][ok].values
sl_cnt = np.polyfit(x, y, 1, w=np.sqrt(w))[0]
okm = ok & (nb.logp_c > -6)
sl_hi = np.polyfit(nb.logp_c[okm], np.log10(nb.mean_var_clr[okm]), 1)[0]
oklo = ok & (nb.logp_c <= -6)
sl_lo = np.polyfit(nb.logp_c[oklo], np.log10(nb.mean_var_clr[oklo]), 1)[0]
tot_cnt_var = (nb["count"] * nb.mean_var_clr).sum()
frac_a2_rare = (nb["count"] * nb.mean_var_clr)[nb.logp_c < -4].sum() / tot_cnt_var
frac_mass_rare = nb.mass[nb.logp_c < -4].sum() / nb.mass.sum()
fisher_w = nb.mass * nb.mean_var_clr
frac_fisher_rare = fisher_w[nb.logp_c < -4].sum() / fisher_w.sum()
# referencia gaussiana para residuos estandarizados con n=10 (desvío insesgado)
K = 10
sim = rng.standard_normal((200000, K))
zs = (sim - sim.mean(1, keepdims=True)) / sim.std(1, ddof=1, keepdims=True)
ref_z4 = float((zs ** 4).mean())
print("\n== (c) Ruido de semilla en clr (10 semillas de Pythia-160m) ==")
show = nb[nb["count"] > 0][["bin_lo_log10p", "count", "mean_var_clr", "mean_z3", "mean_z4"]]
print(show.iloc[::4].round(4).to_string(index=False))
print(f"pendiente log10 var(clr) vs log10 pbar: global {sl_cnt:.3f}; pbar>1e-6 {sl_hi:.3f}; pbar<=1e-6 {sl_lo:.3f}")
print(f"  (logit isótropo predice 0; ruido multinomial/Dirichlet/Fisher predice -1)")
print(f"fracción del Aitchison^2 de semilla que viene de tokens con pbar<1e-4: {frac_a2_rare:.3f} "
      f"(masa de probabilidad en esos tokens: {frac_mass_rare:.4f}; peso Fisher: {frac_fisher_rare:.4f})")
print(f"E[z^4] gaussiano de referencia con n={K}: {ref_z4:.3f}")
cl = np.load(DATA / "e1_cells.npz")
cells, pc = cl["cells"], cl["p"]
istop = np.tile(np.r_[np.ones(20, bool), np.zeros(200, bool)], len(cells) // 220)
pv = np.array([stats.shapiro(c).pvalue for c in cells])
nrows = []
for lab, mask in [("top-20 por pbar", istop), ("al azar", ~istop),
                  ("pbar > 1e-2", pc > 1e-2), ("1e-6 < pbar <= 1e-2", (pc > 1e-6) & (pc <= 1e-2)),
                  ("pbar <= 1e-6", pc <= 1e-6)]:
    zz = (cells[mask] - cells[mask].mean(1, keepdims=True)) / cells[mask].std(1, ddof=1, keepdims=True)
    nrows.append({"estrato": lab, "n_celdas": int(mask.sum()), "frac_shapiro_p<0.05": float((pv[mask] < 0.05).mean()),
                  "E_z4": float((zz ** 4).mean()), "E_z4_ref_gauss": ref_z4,
                  "E_z3": float((zz ** 3).mean()), "sd_clr_mediana": float(np.median(cells[mask].std(1, ddof=1)))})
nm = pd.DataFrame(nrows)
nm["pendiente_global"] = sl_cnt
nm["pendiente_pbar>1e-6"] = sl_hi
nm["pendiente_pbar<=1e-6"] = sl_lo
nm["frac_A2_semilla_pbar<1e-4"] = frac_a2_rare
nm.to_csv(OUT / "e1_noise_model.csv", index=False)
print(nm.round(4).to_string(index=False))

# ------------------------------------------------------------------ (c') test limpio del modelo logit: log-cocientes
# El clr se centra con la media de los 50277 logits, que arrastra a los tokens "muertos" (pbar < 1e-12,
# varianza de semilla enorme). Los log-cocientes log p_v - log p_top1 dentro de una posición no dependen
# del centrado: son la coordenada natural del modelo logit. Logit isótropo => var(log-cociente)
# constante en pbar_v; ruido tipo Fisher/multinomial => var ~ 1/pbar_v (pendiente -1).
nblk = len(cells) // 220
C3 = cells[: nblk * 220].reshape(nblk, 220, -1)
P3 = pc[: nblk * 220].reshape(nblk, 220)
LR = (C3[:, 1:, :] - C3[:, :1, :]).reshape(-1, C3.shape[-1])
PV = P3[:, 1:].reshape(-1)
vlr = LR.var(1, ddof=1)
nz = vlr > 0  # el token al azar puede ser el propio top-1 (log-cociente 0 en todas las semillas)
LR, PV, vlr = LR[nz], PV[nz], vlr[nz]
sub = rng.choice(len(LR), size=min(20000, len(LR)), replace=False)
pv_sw = np.full(len(LR), np.nan)
pv_sw[sub] = [stats.shapiro(x).pvalue for x in LR[sub]]
zlr = (LR - LR.mean(1, keepdims=True)) / LR.std(1, ddof=1, keepdims=True)
lrows = []
edges = [1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 0.0]
for hi, lo in zip(edges[:-1], edges[1:]):
    msk = (PV <= hi) & (PV > lo)
    if msk.sum() < 20:
        continue
    ms = msk & ~np.isnan(pv_sw)
    lrows.append({"pbar_en": f"({lo:g}, {hi:g}]", "n": int(msk.sum()), "var_logcociente_mediana": float(np.median(vlr[msk])),
                  "frac_shapiro_p<0.05": float((pv_sw[ms] < 0.05).mean()) if ms.sum() else np.nan,
                  "E_z4": float((zlr[msk] ** 4).mean()), "E_z4_ref": ref_z4})
LRt = pd.DataFrame(lrows)
live = (PV > 1e-8) & (PV < 0.5)
sl_lr = stats.linregress(np.log10(PV[live]), np.log10(vlr[live])).slope
LRt["pendiente_live(1e-8<p<0.5)"] = sl_lr
LRt.to_csv(OUT / "e1_logratio_noise.csv", index=False)
print("\n== (c') Log-cocientes log p_v - log p_top1 entre las 10 semillas (no dependen del centrado) ==")
print(LRt.round(4).to_string(index=False))
print(f"pendiente log10 var(log-cociente) vs log10 pbar_v en 1e-8 < pbar < 0.5: {sl_lr:.3f}")


# ------------------------------------------------------------------ (e) posiciones de inducción (sonda de A3)
# Posición t (que predice ids[t+1]) es "de inducción" si el bigrama (ids[t-1], ids[t]) ya apareció antes en
# la misma ventana; "copia correcta" si además el token que siguió a la última aparición es ids[t+1].
# Zoology predice que las arquitecturas recurrentes difieren de la atención justo ahí (recall asociativo).
ids = z["ids"]
rec = np.zeros(N, bool)
rec_ok = np.zeros(N, bool)
for w in range(NW):
    x = ids[w * T:(w + 1) * T]
    last = {}
    for t in range(1, T):
        key = (int(x[t - 1]), int(x[t]))
        if key in last:
            s_ = last[key]
            rec[w * T + t] = True
            if t + 1 < T and x[s_ + 1] == x[t + 1]:
                rec_ok[w * T + t] = True
        last[key] = t
CEm = z["CE"]
GROUPS = {"Mamba vs Pythia-160m": ["arch:mamba-pythia160m"], "RWKV vs Pythia-160m": ["arch:rwkv-pythia160m"],
          "control: Pythia 160m vs 410m": ["size:160m-410m"], "control: dedup vs Pythia-160m": ["data@160m"]}
erow = []
for lab, tipos in GROUPS.items():
    cidx = P.index[P.tipo.isin(tipos)].values
    for d in ["KLsym", "H2", "JS"]:
        X = DIV[d]
        sv_t = X[:, seed_idx].mean(1)  # por posición: media de los 45 pares de semillas
        cv_t = X[:, cidx].mean(1)
        def ratio(m, ww=None):
            return cv_t[m].mean() / sv_t[m].mean()
        exc = cv_t - sv_t
        r_rec, r_rest = ratio(rec), ratio(~rec)
        # bootstrap de ventanas del cociente R_inducción / R_resto
        bb = []
        for i in range(500):
            sel = np.concatenate([np.arange(w * T, (w + 1) * T) for w in BOOT[i]])
            mr, mo = rec[sel], ~rec[sel]
            bb.append((cv_t[sel][mr].mean() / sv_t[sel][mr].mean()) / (cv_t[sel][mo].mean() / sv_t[sel][mo].mean()))
        erow.append({"contraste": lab, "div": d, "frac_pos_induccion": rec.mean(), "frac_pos_copia_ok": rec_ok.mean(),
                     "R_induccion": r_rec, "R_copia_ok": ratio(rec_ok), "R_resto": r_rest,
                     "R_ind_sobre_R_resto": r_rec / r_rest, "ic95_lo": np.quantile(bb, 0.025),
                     "ic95_hi": np.quantile(bb, 0.975),
                     "frac_exceso_en_induccion": exc[rec].sum() / exc.sum() if exc.sum() > 0.05 * sv_t.sum() else np.nan})
EI = pd.DataFrame(erow)
EI.to_csv(OUT / "e1_induction.csv", index=False)
print("\n== (e) Posiciones de inducción: ¿se concentra ahí la distancia entre arquitecturas? ==")
print(EI.round(3).to_string(index=False))
ce_rows = []
for gname, members in [("Pythia-160m (10 semillas)", [n for n in names if grp[n] == "pythia-160m"]),
                       ("Pythia-410m (3 semillas)", [n for n in names if grp[n] == "pythia-410m"]),
                       ("Mamba-130m", ["mamba-130m"]), ("RWKV-169m", ["rwkv4-169m"])]:
    mi = [names.index(n) for n in members]
    valid = np.ones(N, bool)
    valid[T - 1::T] = False
    ce_rows.append({"modelo": gname, "CE_global": CEm[mi][:, valid].mean(), "CE_induccion": CEm[mi][:, rec & valid].mean(),
                    "CE_copia_ok": CEm[mi][:, rec_ok].mean(), "CE_resto": CEm[mi][:, ~rec & valid].mean()})
print(pd.DataFrame(ce_rows).round(4).to_string(index=False))
