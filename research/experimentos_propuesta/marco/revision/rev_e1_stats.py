"""Revisión de E1 (estadística, sin cómputo nuevo de modelos): sensibilidad del "exceso sobre piso + calidad".

Lee ../e1_pairs.csv (medias por par, idénticas a las del piloto) y $MARCO_DATA/e1_pos.npz (por posición).
  1. ¿En qué rango de |dCE| se ajustó beta? ¿Mamba (0.16) y RWKV (0.08) están dentro?
  2. Dentro de las 45 semillas de 160m (|dCE| de 0 a 0.06): ¿la distancia crece con |dCE|?
  3. Exceso bajo especificaciones alternativas del modelo D = piso + f(|dCE|) y del piso de Mamba/RWKV.
  4. Dispersión residual de los pares de tamaño alrededor del ajuste, en unidades de piso.
  5. Bootstrap jerárquico (semillas y ventanas) del cociente R.
Escribe rev_e1_excess_sens.csv y imprime todo por stdout.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
AG = HERE.parent
DATA = Path(os.environ.get("MARCO_DATA", Path.home() / ".cache" / "gdl_info_marco"))
P = pd.read_csv(AG / "e1_pairs.csv")
ce = pd.read_csv(AG / "e1_model_ce.csv").set_index("model")["ce"]
grp_of = {}
for n in ce.index:
    if n.startswith("pythia-") and "-s" in n:
        grp_of[n] = n.rsplit("-s", 1)[0]
    else:
        grp_of[n] = {"pythia-160m-dedup": "pythia-160m-dedup", "mamba-130m": "mamba-130m",
                     "rwkv4-169m": "rwkv4-169m"}[n]
DL = ["KLsym", "H2", "JS"]
P["ga"] = P.a.map(grp_of)
P["gb"] = P.b.map(grp_of)
floor = {g: P[(P.tipo == f"seed@{g}")][DL].mean() for g in set(grp_of.values()) if (P.tipo == f"seed@{g}").any()}

print("== 1. Pares usados para ajustar beta (tamaño, |dCE| < 0.5) ==")
fit = P[P.tipo.str.startswith("size:") & (P.dce_abs < 0.5)]
print(f"n = {len(fit)}; |dCE| en [{fit.dce_abs.min():.3f}, {fit.dce_abs.max():.3f}], mediana {fit.dce_abs.median():.3f}; "
      f"percentil 5 = {fit.dce_abs.quantile(.05):.3f}")
print(fit.groupby("tipo").dce_abs.agg(["min", "max", "count"]).round(3).to_string())
for t in ["arch:mamba-pythia160m", "arch:rwkv-pythia160m", "data@160m"]:
    d = P[P.tipo == t]
    print(f"  {t}: |dCE| en [{d.dce_abs.min():.3f}, {d.dce_abs.max():.3f}]  ({(d.dce_abs < fit.dce_abs.min()).sum()}"
          f"/{len(d)} por debajo del mínimo del ajuste)")

print("\n== 2. Dentro de las semillas de 160m: distancia contra |dCE| ==")
S = P[P.tipo == "seed@pythia-160m"]
for d in DL:
    r = stats.spearmanr(S.dce_abs, S[d])
    sl = stats.linregress(S.dce_abs, S[d])
    print(f"  {d}: Spearman {r.statistic:+.3f} (p={r.pvalue:.2f}); pendiente {sl.slope:.4f}/nat "
          f"(IC95 ±{1.96 * sl.stderr:.4f}); piso {S[d].mean():.4f}")
S2 = S[~(S.a.eq("pythia-160m-s0") | S.b.eq("pythia-160m-s0"))]
for d in DL:
    sl = stats.linregress(S2.dce_abs, S2[d])
    print(f"  sin s0 {d}: pendiente {sl.slope:.4f}/nat (IC95 ±{1.96 * sl.stderr:.4f}), n={len(S2)}")


# ---------------------------------------------------------------- 3. especificaciones alternativas
def floors(d, mode):
    F = {g: float(v[d]) for g, v in floor.items()}
    if mode == "piso160":  # como el informe
        for g in ("mamba-130m", "rwkv4-169m", "pythia-160m-dedup"):
            F[g] = F["pythia-160m"]
    elif mode == "piso_por_CE":  # interpola log(piso) contra CE entre los tamaños de Pythia
        sizes = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"]
        xs = np.array([ce[[n for n in ce.index if grp_of[n] == g]].mean() for g in sizes])
        ys = np.log([F[g] for g in sizes])
        sl, ic = np.polyfit(xs, ys, 1)
        for g, n in (("mamba-130m", "mamba-130m"), ("rwkv4-169m", "rwkv4-169m"), ("pythia-160m-dedup", "pythia-160m-dedup")):
            F[g] = float(np.exp(ic + sl * ce[n]))
    elif mode == "piso410":
        for g in ("mamba-130m", "rwkv4-169m"):
            F[g] = F["pythia-410m"]
        F["pythia-160m-dedup"] = F["pythia-160m"]
    return F


def excess(d, fmode, model, fitmask):
    F = floors(d, fmode)
    fl = np.array([0.5 * (F[x] + F[y]) for x, y in zip(P.ga, P.gb)])
    y = P[d].values - fl
    x = P.dce_abs.values
    xf, yf = x[fitmask], y[fitmask]
    if model == "lineal_origen":
        b = (xf * yf).sum() / (xf ** 2).sum()
        f = lambda z: b * z
    elif model == "lineal_intercepto":
        b, a = np.polyfit(xf, yf, 1)
        f = lambda z: a + b * z
    elif model == "potencia":
        ok = yf > 0
        b, a = np.polyfit(np.log(xf[ok]), np.log(yf[ok]), 1)
        f = lambda z: np.exp(a) * np.power(z, b)
    elif model == "cuadratico_origen":  # y = b1 x + b2 x^2
        A = np.c_[xf, xf ** 2]
        c = np.linalg.lstsq(A, yf, rcond=None)[0]
        f = lambda z: c[0] * z + c[1] * z ** 2
    pred = fl + f(x)
    r2 = 1 - ((yf - f(xf)) ** 2).sum() / ((yf - yf.mean()) ** 2).sum()
    resid = (y[fitmask] - f(xf)) / fl[fitmask]
    out = {"div": d, "piso": fmode, "modelo": model, "R2": r2, "sd_resid_fit_en_pisos": resid.std(ddof=1)}
    for t, lab in (("arch:mamba-pythia160m", "mamba"), ("arch:rwkv-pythia160m", "rwkv"), ("data@160m", "datos")):
        m = P.tipo.values == t
        out[f"exceso_{lab}"] = (P[d].values[m].mean() - pred[m].mean()) / fl[m].mean()
    return out


rows = []
fm_inf = (P.tipo.str.startswith("size:") & (P.dce_abs < 0.5)).values
fm_all = P.tipo.str.startswith("size:").values
fm_low = (P.tipo.str.startswith("size:") & (P.dce_abs < 0.35)).values
for d in DL:
    for fmode in ["piso160", "piso_por_CE", "piso410"]:
        for model in ["lineal_origen", "lineal_intercepto", "potencia", "cuadratico_origen"]:
            for fl_lab, fmask in (("|dCE|<0.5", fm_inf), ("todos", fm_all), ("|dCE|<0.35", fm_low)):
                r = excess(d, fmode, model, fmask)
                r["ajuste_en"] = fl_lab
                rows.append(r)
E = pd.DataFrame(rows)
E.to_csv(HERE / "rev_e1_excess_sens.csv", index=False)
print("\n== 3. Exceso (fracción del piso) bajo especificaciones alternativas ==")
pd.set_option("display.width", 200)
print(E[(E.ajuste_en == "|dCE|<0.5")].round(3).to_string(index=False))
for d in DL:
    e = E[E["div"] == d]
    print(f"  {d}: exceso Mamba en [{e.exceso_mamba.min():+.3f}, {e.exceso_mamba.max():+.3f}], "
          f"RWKV en [{e.exceso_rwkv.min():+.3f}, {e.exceso_rwkv.max():+.3f}], datos en "
          f"[{e.exceso_datos.min():+.3f}, {e.exceso_datos.max():+.3f}] sobre {len(e)} especificaciones")

# ---------------------------------------------------------------- 5. bootstrap jerárquico de R
z = np.load(DATA / "e1_pos.npz")
names = [str(x) for x in z["names"]]
pairs = [tuple(int(v) for v in p) for p in z["pairs"]]
pidx = {(names[a], names[b]): k for k, (a, b) in enumerate(pairs)}
kp = lambda x, y: pidx.get((x, y), pidx.get((y, x)))
T = 1024
NW = z["js"].shape[0] // T
seeds = [n for n in names if grp_of.get(n) == "pythia-160m"]
rng = np.random.default_rng(11)
print("\n== 5. R con bootstrap jerárquico (semillas de 160m remuestreadas + ventanas) ==")
for d, arr in (("JS", z["js"]), ("H2", z["h2"])):
    WM = arr.reshape(NW, T, -1).mean(1)
    for X in ("mamba-130m", "rwkv4-169m"):
        rs = []
        for _ in range(2000):
            sd = list(rng.choice(seeds, len(seeds), replace=True))
            w = rng.integers(0, NW, NW)
            wm = WM[w].mean(0)
            sp = [wm[kp(a, b)] for i, a in enumerate(sd) for b in sd[i + 1:] if a != b]
            cp = [wm[kp(a, X)] for a in sd]
            rs.append(np.mean(cp) / np.mean(sp))
        print(f"  {d} {X}: R IC95 jerárquico [{np.quantile(rs, .025):.3f}, {np.quantile(rs, .975):.3f}]")
    # una semilla como "otra arquitectura": R de s_k contra las demás
    rk = []
    for sk in seeds:
        others = [s for s in seeds if s != sk]
        cp = [WM[:, kp(sk, o)].mean() for o in others]
        sp = [WM[:, kp(a, b)].mean() for i, a in enumerate(others) for b in others[i + 1:]]
        rk.append(np.mean(cp) / np.mean(sp))
    print(f"  {d}: R de cada semilla contra las otras 9 (como si fuera 'otra arquitectura'): "
          f"[{min(rk):.3f}, {max(rk):.3f}]")
