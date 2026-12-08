"""E1, complemento: Aitchison restringido al soporte vivo, con el peso del modelo de ruido medido.

Motivo (ver INFORME §2 (c)): el Aitchison sobre los 50 277 tokens está dominado por ~1 900 tokens que no
aparecen en el entrenamiento y cuyo logit deriva sin cota (log p ~ -300 en unas semillas, ~ -70 en otras).
Acá, para cada posición:
  S = {v : pbar_v > 1e-6}, con pbar la media de los 25 modelos (soporte vivo, común a todos los pares);
  A2live  = media_{v in S} (clr_S a - clr_S b)_v^2, con clr_S centrado sobre S;
  A2live_w = idem ponderado por w_v ∝ pbar_v^0.107 (inverso de la varianza de semilla de los log-cocientes,
            pendiente -0.107 medida en (c')).
Se compara con KLsym, H2 y JS en las mismas posiciones (las de e1_pos.npz).
Requiere las log-probs del último supertrozo: correr e1_pilot.py con --keep-tmp.
Salida: e1_live_aitchison.csv.
"""
import numpy as np
import pandas as pd

from common import DATA, OUT
from e1_models import E1_MODELS

VV, T, SCN, PB = 50277, 1024, 4096, 32
SLOPE = 0.107
z = np.load(DATA / "e1_pos.npz")
names = [str(x) for x in z["names"]]
pairs = [tuple(int(v) for v in p) for p in z["pairs"]]
M = len(names)
N = z["js"].shape[0]
sc = N // SCN - 1
g0 = sc * SCN
files = [DATA / "e1_tmp" / f"lp_{mi}.bin" for mi in range(M)]
ia = np.array([p[0] for p in pairs])
ib = np.array([p[1] for p in pairs])
A = np.zeros((SCN, len(pairs)), np.float32)
Aw = np.zeros((SCN, len(pairs)), np.float32)
nS = np.zeros(SCN, np.int32)
for p0 in range(0, SCN, PB):
    L = np.stack([np.fromfile(f, dtype=np.float16, count=PB * VV, offset=p0 * VV * 2).reshape(PB, VV)
                  for f in files]).astype(np.float32)  # (M,PB,V)
    L -= np.log(np.exp(L).sum(-1, keepdims=True))
    pbar = np.exp(L).mean(0)  # (PB,V)
    for t in range(PB):
        S = pbar[t] > 1e-6
        nS[p0 + t] = S.sum()
        C = L[:, t, S]
        C = C - C.mean(1, keepdims=True)
        G = C @ C.T
        dg = np.diag(G)
        A[p0 + t] = (dg[ia] + dg[ib] - 2 * G[ia, ib]) / S.sum()
        w = pbar[t, S] ** SLOPE
        w = w / w.sum()
        Cw = C * np.sqrt(w)
        Gw = Cw @ Cw.T
        dgw = np.diag(Gw)
        Aw[p0 + t] = dgw[ia] + dgw[ib] - 2 * Gw[ia, ib]
print(f"soporte vivo |S|: mediana {int(np.median(nS))}, p10 {int(np.quantile(nS, .1))}, p90 {int(np.quantile(nS, .9))}")

grp = {n: g for n, _, g in E1_MODELS}
DIV = {"KLsym": 0.5 * (z["kl_ab"][g0:] + z["kl_ba"][g0:]), "H2": z["h2"][g0:], "JS": z["js"][g0:],
       "A2 (V completo)": z["ait2"][g0:], "A2live": A, "A2live_w": Aw}
seed = np.array([grp[names[a]] == grp[names[b]] == "pythia-160m" for a, b in pairs])
CONTR = {"arch: Mamba-130m vs Pythia-160m": {"mamba-130m", "pythia-160m"},
         "arch: RWKV-169m vs Pythia-160m": {"rwkv4-169m", "pythia-160m"},
         "datos: dedup vs Pythia-160m": {"pythia-160m-dedup", "pythia-160m"}}
s160 = [i for i, n in enumerate(names) if grp[n] == "pythia-160m"]
pk = {p: k for k, p in enumerate(pairs)}


def kp(i, j):
    return pk.get((i, j), pk.get((j, i)))


rng = np.random.default_rng(0)
NBL = SCN // 256
BOOT = rng.integers(0, NBL, size=(1000, NBL))
rows = []
for lab, gs in CONTR.items():
    cm = np.array([{grp[names[a]], grp[names[b]]} == gs for a, b in pairs])
    for d, X in DIV.items():
        blk = X.reshape(NBL, 256, -1).mean(1)
        R = X[:, cm].mean() / X[:, seed].mean()
        rb = blk[BOOT][:, :, cm].mean((1, 2)) / blk[BOOT][:, :, seed].mean((1, 2))
        dps = []
        other = [i for i, n in enumerate(names) if grp[n] in gs and grp[n] != "pythia-160m"][0]
        for si in s160:
            kx = kp(si, other)
            for sj in s160:
                if sj != si:
                    diff = X[:, kx] - X[:, kp(si, sj)]
                    dps.append(diff.mean() / diff.std())
        dp = float(np.median(dps))
        pv = X[:, cm].mean(0)
        sv = X[:, seed].mean(0)
        rows.append({"contraste": lab, "div": d, "R": R, "R_ic95_lo": np.quantile(rb, .025),
                     "R_ic95_hi": np.quantile(rb, .975), "z_par": (pv.mean() - sv.mean()) / sv.std(ddof=1),
                     "d_token_mediana": dp, "n95_tokens": (1.645 / dp) ** 2 if dp > 0 else np.inf})
out = pd.DataFrame(rows)
out.to_csv(OUT / "e1_live_aitchison.csv", index=False)
pd.set_option("display.width", 200)
print(f"posiciones: las {SCN} del supertrozo {sc} (ventanas {sc * 4}-{sc * 4 + 3}); IC por bootstrap de bloques de 256")
print(out.round(3).to_string(index=False))
# piso de semilla: ¿qué semillas son atípicas en cada divergencia?
print("\ndistancia media de cada semilla de 160m a las otras 9 (relativa a la mediana):")
for d in ["JS", "A2 (V completo)", "A2live"]:
    X = DIV[d]
    m = [np.mean([X[:, kp(i, j)].mean() for j in s160 if j != i]) for i in s160]
    print(f"  {d:16s}", " ".join(f"{v / np.median(m):5.2f}" for v in m))
