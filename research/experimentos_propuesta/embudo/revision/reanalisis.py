"""Reanalisis estadistico de results/runs.csv del piloto (solo lectura). Imprime todo a stdout.

R1 IC de Spearman con n = 8: Fisher-z (Bonett-Wright), distribucion nula exacta (8! permutaciones) y potencia.
R2 Pares: resueltos en el objetivo (2 SE como el piloto; t de Student con sus g.l.; Holm sobre 28), resueltos en
   el proxy, resueltos en AMBOS; inversiones en cada caso; test binomial de 14/25.
R3 Bootstrap por semillas con 2-3 semillas: subestima la varianza; IC parametrico alternativo.
R4 Techo test-retest: S->L y mitad->final comparados con la correlacion de una semilla contra otra.
R5 Cruce Mamba-Hyena entre la mitad y el final, por semilla y tamano.
R6 LM: efecto de semilla compartido (diseno pareado) -> SE pareado vs SE independiente.
R7 Sinteticas: saturacion (cuantas celdas arq x tarea siguen lejos del techo) y bimodalidad.
R8 LR: arrepentimiento en sigma con el IC de sigma (8 g.l.); brechas con LR propio son cotas (optimo en el borde).
R9 Sub-conjunto realista: las 4 mejores en LM (brechas 0,3-2,5 %), que es el regimen de arquitecturas modernas.
"""
import itertools, math, os
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(os.path.dirname(HERE), "results", "runs.csv"))
SYN = ["mqar", "selcopy", "parity"]
rng = np.random.default_rng(123)


def mat(cond):
    """matriz arq x semilla, puntaje 'mas alto = mejor'."""
    if cond in SYN or cond.split("@")[0] in SYN:
        t = cond.split("@")[0]
        d = df[(df.kind == "syn") & (df.task == t)]
        col = "metric_mid" if cond.endswith("@mid") else "metric_end"
        return d.pivot_table(index="arch", columns="seed", values=col)
    size = cond[2]
    d = df[(df.kind == "lm") & (df["size"] == size) & np.isclose(df.lr, 2e-3)]
    col = "loss_mid" if cond.endswith("@mid") else "loss_end"
    return -d.pivot_table(index="arch", columns="seed", values=col)


def synmean():
    rows = {}
    for s in range(3):
        parts = []
        for t in SYN:
            x = mat(t)[s]
            parts.append((x - x.mean()) / x.std(ddof=1))
        rows[s] = pd.concat(parts, axis=1).mean(axis=1)
    return pd.DataFrame(rows)


MATS = {c: mat(c) for c in SYN + [t + "@mid" for t in SYN] + ["lmS", "lmL", "lmS@mid", "lmL@mid"]}
MATS["syn_mean"] = synmean()
ARCHS = sorted(MATS["lmS"].index)
for k in MATS:
    MATS[k] = MATS[k].loc[ARCHS]


def sp(a, b):
    return stats.spearmanr(a, b).statistic


print("=" * 100)
print("R1  IC de Spearman con n = 8")
n = 8
perm_rhos = []
base = np.arange(n)
for p in itertools.permutations(range(n)):
    perm_rhos.append(1 - 6 * np.sum((base - np.array(p)) ** 2) / (n * (n * n - 1)))
perm_rhos = np.array(perm_rhos)
crit = np.quantile(np.abs(perm_rhos), 0.95)
print(f"  nula exacta n=8: |rho| critico (dos colas, 5 %) = {crit:.3f};  P(rho >= 0.7 | indep.) = {np.mean(perm_rhos >= 0.7 - 1e-12):.4f}")


def fisher_ci(r, n):
    se = math.sqrt((1 + r * r / 2) / (n - 3))
    z = math.atanh(max(min(r, 0.999), -0.999))
    return math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)


for r in (-0.24, -0.05, 0.21, 0.7, 0.98):
    lo, hi = fisher_ci(r, 8)
    lo20, hi20 = fisher_ci(r, 20)
    print(f"  rho={r:+.2f}: IC95 Fisher-z (Bonett-Wright) n=8 [{lo:+.2f}, {hi:+.2f}]   n=20 [{lo20:+.2f}, {hi20:+.2f}]")


def sim_spearman(r_true_pearson, n, reps=20000):
    C = np.array([[1, r_true_pearson], [r_true_pearson, 1]])
    L = np.linalg.cholesky(C)
    z = rng.standard_normal((reps, n, 2)) @ L.T
    ra = z[..., 0].argsort(1).argsort(1)
    rb = z[..., 1].argsort(1).argsort(1)
    d2 = ((ra - rb) ** 2).sum(1)
    return 1 - 6 * d2 / (n * (n * n - 1))


print("  Potencia / tasa de error (latente normal bivariado; rho_S poblacional = 6/pi*asin(r/2)):")
for r in (0.0, 0.5, 0.7, 0.85):
    rs_pop = 6 / math.pi * math.asin(r / 2)
    s8 = sim_spearman(r, 8)
    s20 = sim_spearman(r, 20)
    print(f"   rho_S pobl={rs_pop:.2f}: n=8  P(obs<=0.21)={np.mean(s8 <= 0.21):.3f}  P(obs>=0.70)={np.mean(s8 >= 0.70):.3f} | "
          f"n=20 P(obs<=0.21)={np.mean(s20 <= 0.21):.3f}  P(obs>=0.70)={np.mean(s20 >= 0.70):.3f}")

print("=" * 100)
print("R2  Pares resueltos e invertidos (proxy -> objetivo)")


def pooled(P):
    P = P.dropna(axis=1)
    k = P.shape[1]
    msw = P.var(axis=1, ddof=1).mean()
    return msw, k, P.shape[0] * (k - 1)


def resolved_pairs(P, mode):
    msw, k, dfw = pooled(P)
    se = math.sqrt(2 * msw / k)
    m = P.mean(axis=1)
    pairs = list(itertools.combinations(P.index, 2))
    tstat = {pr: abs(m[pr[0]] - m[pr[1]]) / se for pr in pairs}
    if mode == "2se":
        return {pr for pr in pairs if tstat[pr] > 2}
    if mode == "t":
        c = stats.t.ppf(0.975, dfw)
        return {pr for pr in pairs if tstat[pr] > c}
    if mode == "holm":
        pv = {pr: 2 * stats.t.sf(tstat[pr], dfw) for pr in pairs}
        order = sorted(pairs, key=lambda x: pv[x])
        res = set()
        for i, pr in enumerate(order):
            if pv[pr] <= 0.05 / (len(pairs) - i):
                res.add(pr)
            else:
                break
        return res


rows = []
for proxy in SYN + ["syn_mean"]:
    for target in ("lmS", "lmL"):
        Pp, Pt = MATS[proxy], MATS[target]
        mp, mt = Pp.mean(axis=1), Pt.mean(axis=1)
        rec = dict(proxy=proxy, target=target)
        for mode in ("2se", "t", "holm"):
            rt = resolved_pairs(Pt, mode)
            rp = resolved_pairs(Pp, mode)
            both = rt & rp
            inv_t = sum(np.sign(mp[a] - mp[b]) * np.sign(mt[a] - mt[b]) < 0 for a, b in rt)
            inv_b = sum(np.sign(mp[a] - mp[b]) * np.sign(mt[a] - mt[b]) < 0 for a, b in both)
            rec[f"inv/res_obj[{mode}]"] = f"{inv_t}/{len(rt)}"
            rec[f"inv/res_ambos[{mode}]"] = f"{inv_b}/{len(both)}"
        rows.append(rec)
print(pd.DataFrame(rows).to_string(index=False))
b = stats.binomtest(14, 25, 0.5, alternative="greater")
print(f"  binomial 14/25 > 0.5: p = {b.pvalue:.3f} (y los 25 pares no son independientes: salen de 8 rangos)")
b2 = stats.binomtest(16, 27, 0.5, alternative="greater")
print(f"  binomial 16/27 > 0.5 (selcopy->lmL): p = {b2.pvalue:.3f}")

print("=" * 100)
print("R3  Bootstrap por semillas con k = 2-3 semillas")
for k in (2, 3):
    # varianza bootstrap de la media de k observaciones, en esperanza: (k-1)/k * s^2/k ; verdadera: s^2/k
    print(f"  k={k}: var_boot/var_verdadera de la media = {(k - 1) / k:.3f}  -> IC por semillas {math.sqrt((k - 1) / k):.2f}x mas angosto")


def param_seed_ci(Pp, Pt, reps=4000):
    msp, kp, _ = pooled(Pp)
    mst, kt, _ = pooled(Pt)
    mp, mt = Pp.mean(axis=1).values, Pt.mean(axis=1).values
    out = []
    for _ in range(reps):
        a = mp + rng.standard_normal(len(mp)) * math.sqrt(msp / kp)
        bb = mt + rng.standard_normal(len(mt)) * math.sqrt(mst / kt)
        out.append(sp(a, bb))
    return np.percentile(out, [2.5, 97.5])


for proxy, target in [("mqar", "lmS"), ("selcopy", "lmS"), ("parity", "lmS"), ("syn_mean", "lmS"), ("lmS", "lmL"), ("lmS@mid", "lmS")]:
    lo, hi = param_seed_ci(MATS[proxy], MATS[target])
    print(f"  {proxy:9s}->{target}: rho={sp(MATS[proxy].mean(1), MATS[target].mean(1)):+.2f}  IC sem. parametrico (normal, sigma pooled) [{lo:+.2f}, {hi:+.2f}]")

print("=" * 100)
print("R4  Techo test-retest (Spearman entre semillas) frente a las concordancias reportadas")
for c in ("lmS", "lmL", "lmS@mid", "lmL@mid", "mqar", "selcopy", "parity"):
    P = MATS[c].dropna(axis=1)
    tr = np.mean([sp(P.iloc[:, i], P.iloc[:, j]) for i, j in itertools.combinations(range(P.shape[1]), 2)])
    print(f"  test-retest {c:8s} = {tr:.3f}")
print(f"  S->L = {sp(MATS['lmS'].mean(1), MATS['lmL'].mean(1)):.3f};  S@mid->S = {sp(MATS['lmS@mid'].mean(1), MATS['lmS'].mean(1)):.3f};  "
      f"L@mid->L = {sp(MATS['lmL@mid'].mean(1), MATS['lmL'].mean(1)):.3f}")
# misma semilla vs distinta semilla para mitad->final
for c in ("lmS", "lmL"):
    Pm, Pe = MATS[c + "@mid"], MATS[c]
    same = np.mean([sp(Pm[s], Pe[s]) for s in Pe.columns])
    cross = np.mean([sp(Pm[s], Pe[t]) for s in Pe.columns for t in Pe.columns if s != t])
    print(f"  {c}: rho(mitad, final) misma corrida = {same:.3f};  semilla distinta = {cross:.3f}")

print("=" * 100)
print("R5  Mamba frente a Hyena: diferencia de perdida (mamba - hyena, nats; negativo = mamba mejor) por semilla")
for c in ("lmS", "lmL"):
    for s in MATS[c].columns:
        dm = -(MATS[c + "@mid"].loc["mamba", s] - MATS[c + "@mid"].loc["hyena", s])
        de = -(MATS[c].loc["mamba", s] - MATS[c].loc["hyena", s])
        print(f"  {c} semilla {s}: mitad {dm:+.4f}   final {de:+.4f}")
d = df[(df.kind == "lm") & np.isclose(df.lr, 2e-3) & df.arch.isin(["mamba", "hyena"])][["size", "arch", "seed", "loss_mid", "loss_end"]]
print(d.sort_values(["size", "seed", "arch"]).to_string(index=False))

print("=" * 100)
print("R6  Diseno pareado en LM: ANOVA de dos factores (arq + semilla) y SE pareado")
for c in ("lmS", "lmL"):
    P = MATS[c].dropna(axis=1)
    a, k = P.shape
    grand = P.values.mean()
    ss_arch = k * ((P.mean(1) - grand) ** 2).sum()
    ss_seed = a * ((P.mean(0) - grand) ** 2).sum()
    ss_tot = ((P.values - grand) ** 2).sum()
    ss_res = ss_tot - ss_arch - ss_seed
    df_res = (a - 1) * (k - 1)
    F_seed = (ss_seed / (k - 1)) / (ss_res / df_res)
    p_seed = stats.f.sf(F_seed, k - 1, df_res)
    se_indep = math.sqrt(2 * P.var(axis=1, ddof=1).mean() / k)
    se_paired = math.sqrt(2 * (ss_res / df_res) / k)
    print(f"  {c}: efecto semilla F={F_seed:.2f} p={p_seed:.3f}; SE dif. independiente={se_indep:.4f}, pareado={se_paired:.4f}; "
          f"medias por semilla={np.round(-P.mean(0).values, 4)}")

print("=" * 100)
print("R7  Sinteticas: saturacion y bimodalidad (exactitud final por semilla)")
for t in SYN:
    P = MATS[t]
    sat = (P.mean(1) >= 0.95).sum()
    rngs = (P.max(1) - P.min(1))
    print(f"  {t:8s}: arq con media >= 0.95: {sat}/8;  rango entre semillas > 0.3 en: {list(rngs[rngs > 0.3].index)};  "
          f"mejora mitad->final media = {(P.mean(1) - MATS[t + '@mid'].mean(1)).mean():+.3f}")
    print("     ", {a: [round(x, 2) for x in P.loc[a].values] for a in ARCHS})
rk_mq = MATS["mqar"].mean(1).rank(ascending=False)
rk_sm = MATS["syn_mean"].mean(1).rank(ascending=False)
print(f"  ranking syn_mean == ranking mqar: {bool((rk_mq == rk_sm).all())}")
# correlacion de las sinteticas entre si
print("  Spearman entre sinteticas:", {f"{a}-{b}": round(sp(MATS[a].mean(1), MATS[b].mean(1)), 2) for a, b in itertools.combinations(SYN, 2)})

print("=" * 100)
print("R8  LR: arrepentimiento en sigma, con IC de sigma (chi2, 8 g.l.)")
msw, k, dfw = pooled(MATS["lmS"])
s = math.sqrt(msw)
lo, hi = s * math.sqrt(dfw / stats.chi2.ppf(0.975, dfw)), s * math.sqrt(dfw / stats.chi2.ppf(0.025, dfw))
print(f"  sigma lmS = {s:.4f} (IC95 [{lo:.4f}, {hi:.4f}], g.l.={dfw})")
lr = df[(df.kind == "lm") & (df["size"] == "S") & (df.seed == 0)]
for a, g in lr.groupby("arch"):
    if g.lr.nunique() < 2:
        continue
    g = g.sort_values("lr")
    best = g.loss_end.min()
    shared = g[np.isclose(g.lr, 2e-3)].loss_end.values[0]
    edge = g.lr.values[g.loss_end.values.argmin()] == g.lr.max()
    print(f"  {a:6s}: LRs={list(g.lr.values)}  perdidas={list(np.round(g.loss_end.values, 4))}  arrepentimiento={shared - best:.3f} "
          f"= {(shared - best) / s:.1f} sigma [{(shared - best) / hi:.1f}, {(shared - best) / lo:.1f}]  optimo en el borde={edge}")

print("=" * 100)
print("R9  Sub-conjunto realista: las 4 mejores en LM (mamba, hyena, gdn, attn)")
top4 = ["mamba", "hyena", "gdn", "attn"]
mS = -MATS["lmS"].mean(1)
print("  perdidas lmS:", mS.loc[top4].round(4).to_dict(), " brecha max rel = %.2f %%" % (100 * (mS.loc[top4].max() - mS.loc[top4].min()) / mS.loc[top4].mean()))
for proxy in SYN + ["syn_mean", "lmS@mid"]:
    print(f"  {proxy:9s}->lmS en top-4: rho={sp(MATS[proxy].mean(1).loc[top4], MATS['lmS'].mean(1).loc[top4]):+.2f}")
print(f"  lmS->lmL en top-4: rho={sp(MATS['lmS'].mean(1).loc[top4], MATS['lmL'].mean(1).loc[top4]):+.2f}")
P4 = MATS["lmS"].loc[top4]
print("  test-retest lmS en top-4:", round(sp(P4[0], P4[1]), 2), "; lmL:", round(sp(MATS["lmL"].loc[top4][0], MATS["lmL"].loc[top4][1]), 2))
# sin linattn (el control que todo el mundo ordena bien)
no_lin = [a for a in ARCHS if a != "linattn"]
for proxy in SYN:
    print(f"  {proxy:8s}->lmS sin linattn (n=7): rho={sp(MATS[proxy].mean(1).loc[no_lin], MATS['lmS'].mean(1).loc[no_lin]):+.2f}")
