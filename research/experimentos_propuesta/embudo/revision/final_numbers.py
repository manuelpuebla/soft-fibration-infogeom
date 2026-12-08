"""Combina results/runs.csv (piloto) con revision/extra_runs.csv y revision/repro_runs.csv. Solo lectura del piloto."""
import itertools, math, os
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__))
P = pd.read_csv(os.path.join(os.path.dirname(HERE), "results", "runs.csv"))
X = pd.read_csv(os.path.join(HERE, "extra_runs.csv"))
print("corridas extra:", len(X), " tiempo total de proceso:", round(X.wall_s.sum() / 60, 1), "min")
print(X[["exp", "task", "arch", "seed", "lr", "metric_mid", "metric_end", "wall_s"]].to_string(index=False))

# --- E1: ruido LM con semillas nuevas
lm = P[(P.kind == "lm") & (P["size"] == "S") & np.isclose(P.lr, 2e-3)][["arch", "seed", "loss_end", "loss_mid"]]
lmx = X[(X.exp == "E1")][["arch", "seed", "loss_end", "loss_mid"]]
allS = pd.concat([lm, lmx])
print("\nE1 perdidas lmS por arquitectura (todas las semillas):")
for a, g in allS.groupby("arch"):
    if len(g) > 2:
        print(f"  {a:6s} n={len(g)} media={g.loss_end.mean():.4f} sd={g.loss_end.std(ddof=1):.4f} valores={list(np.round(g.loss_end.values, 4))}")
piv = allS.pivot_table(index="arch", columns="seed", values="loss_end")
v = piv.var(axis=1, ddof=1)
n = piv.notna().sum(axis=1)
pooled = math.sqrt(((n - 1) * v).sum() / (n - 1).sum())
print(f"  sigma pooled lmS con semillas nuevas = {pooled:.4f} (g.l. {(n - 1).sum()}); informe 0.0116 (8 g.l.)")
for c in (2, 3):
    s = piv.loc[["attn", "hyena"]][[0, 1]].var(axis=1, ddof=1).mean() ** .5
print(f"  sigma solo semillas 0-1 de attn/hyena = {s:.4f}; con 0-3 = {math.sqrt(piv.loc[['attn','hyena']].var(axis=1, ddof=1).mean()):.4f}")
m, h = piv.loc["mamba"].dropna(), piv.loc["hyena"].dropna()
se = math.sqrt(pooled ** 2 * (1 / len(m) + 1 / len(h)))
print(f"  mamba - hyena = {m.mean() - h.mean():+.4f} nats, SE = {se:.4f}, t = {(m.mean() - h.mean()) / se:+.2f} (n_mamba={len(m)}, n_hyena={len(h)})")
common = sorted(set(m.index) & set(h.index))
d = (m[common] - h[common])
print(f"  pareado por semilla: diferencias {list(np.round(d.values, 4))}")
mid = allS.pivot_table(index="arch", columns="seed", values="loss_mid")
dm = mid.loc["mamba"].dropna() - mid.loc["hyena"].dropna()
print(f"  mitad: mamba - hyena por semilla {list(np.round(dm.dropna().values, 4))}")

# --- E4: atencion + conv corta
e4 = X[X.exp == "E4"].loss_end
means = allS.groupby("arch").loss_end.mean().sort_values()
print(f"\nE4 attnconv lmS = {list(np.round(e4.values, 4))} media {e4.mean():.4f}; attn {means['attn']:.4f}; "
      f"diferencia {e4.mean() - means['attn']:+.4f} = {(e4.mean() - means['attn']) / pooled:+.1f} sigma")
mm = means.copy(); mm["attnconv"] = e4.mean()
print("  ranking con attnconv en lugar de attn:", list(mm.drop("attn").sort_values().index))

# --- E2/E3: MQAR de atencion con 9 semillas
mq = P[(P.task == "mqar")].pivot_table(index="arch", columns="seed", values="metric_end")
att9 = np.r_[mq.loc["attn"].values, X[(X.exp == "E2")].metric_end.values]
print(f"\nE2 attn MQAR, 9 semillas: {list(np.round(att9, 3))}; media {att9.mean():.3f}; resuelven (>=0.85) {np.sum(att9 >= 0.85)}/9")
p_fail = np.mean(att9 < 0.85)
print(f"  P(>=2 fallas en 3 | p_falla={p_fail:.2f}) = {3 * p_fail**2 * (1 - p_fail) + p_fail**3:.3f}")
mq_mean = mq.mean(axis=1).copy(); mq_mean["attn"] = att9.mean()
print("  ranking MQAR con 9 semillas de attn:", list(mq_mean.sort_values(ascending=False).round(3).items()))
lmS = -P[(P.kind == "lm") & (P["size"] == "S") & np.isclose(P.lr, 2e-3)].pivot_table(index="arch", columns="seed", values="loss_end").mean(axis=1)
lmL = -P[(P.kind == "lm") & (P["size"] == "L") & np.isclose(P.lr, 2e-3)].pivot_table(index="arch", columns="seed", values="loss_end").mean(axis=1)
for nm, tgt in (("lmS", lmS), ("lmL", lmL)):
    r_old = stats.spearmanr(mq.mean(axis=1).loc[tgt.index], tgt).statistic
    r_new = stats.spearmanr(mq_mean.loc[tgt.index], tgt).statistic
    print(f"  rho MQAR->{nm}: 3 semillas {r_old:+.2f} -> 9 semillas de attn {r_new:+.2f}")
keep = set(mq_mean.sort_values(ascending=False).index[:4])
print("  top-4 de MQAR (9 semillas attn):", sorted(keep), "; mamba/hyena sobreviven:", "mamba" in keep, "hyena" in keep)
e3 = X[(X.exp == "E3")]
for (t, a), g in e3.groupby(["task", "arch"]):
    base = P[(P.task == t) & (P.arch == a)].metric_end.values
    print(f"E3 {t} {a}: LR 1e-2 -> {list(np.round(g.metric_end.values, 3))}; LR 3e-3 (piloto) -> {list(np.round(base, 3))}")

# --- R0: reproduccion de corridas reportadas con el codigo actual
rp = os.path.join(HERE, "repro_runs.csv")
if os.path.exists(rp):
    R = pd.read_csv(rp)
    print("\nR0 re-corridas con el codigo actual:")
    for _, r in R.iterrows():
        orig = P[(P.task == r.task) & (P.arch == r.arch) & (P.seed == r.seed) & np.isclose(P.lr, r.lr) & (P["size"] == r["size"])].iloc[0]
        print(f"  {r.task:11s} {r.arch:6s} s{r.seed} rep{r.rep}: mid {r.metric_mid:.4f} end {r.metric_end:.4f}  | piloto: mid {orig.metric_mid:.4f} end {orig.metric_end:.4f}")
