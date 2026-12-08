"""Valida e1_pos.npz contra un cálculo elemento a elemento en float64 (NumPy, CPU) sobre una muestra de
posiciones del último supertrozo, usando las log-probs fp16 conservadas con --keep-tmp."""
import numpy as np
import pandas as pd

from common import DATA as D, OUT as OUTD

VV, SCN, NBIN = 50277, 4096, 48
z = np.load(D / "e1_pos.npz")
pairs = [tuple(int(v) for v in p) for p in z["pairs"]]
M = int(max(max(p) for p in pairs)) + 1
nsc = z["js"].shape[0] // SCN
sc = nsc - 1
rng = np.random.default_rng(1)
pos = np.sort(rng.choice(SCN, size=12, replace=False))
sig2 = pd.read_csv(OUTD / "e1_noise_ref.csv")["sig2_ref_70m_410m"].values
L = np.stack([np.fromfile(D / "e1_tmp" / f"lp_{mi}.bin", dtype=np.float16).reshape(-1, VV)[pos] for mi in range(M)])
L = L.astype(np.float64)
L -= np.log(np.exp(L).sum(-1, keepdims=True))  # renormaliza (fp16)
P = np.exp(L)
C = L - L.mean(-1, keepdims=True)
pbar = P.mean(0)
b = np.clip(np.floor((np.log10(np.maximum(pbar, 1e-30)) + 12) * 4), 0, NBIN - 1).astype(int)
w = 1.0 / sig2[b]
w /= w.sum(-1, keepdims=True)
aerr = {}
err = {k: [] for k in ["kl_ab", "kl_ba", "h2", "js", "ait2", "ait2w"]}
for k, (a, bb) in enumerate(pairs):
    pa, pb, la, lb = P[a], P[bb], L[a], L[bb]
    lm = np.logaddexp(la, lb) - np.log(2.0)  # log de la mezcla, sin underflow
    ex = {"kl_ab": (pa * (la - lb)).sum(-1), "kl_ba": (pb * (lb - la)).sum(-1),
          "h2": 0.5 * ((np.sqrt(pa) - np.sqrt(pb)) ** 2).sum(-1),
          "js": 0.5 * (pa * (la - lm)).sum(-1) + 0.5 * (pb * (lb - lm)).sum(-1),
          "ait2": ((C[a] - C[bb]) ** 2).mean(-1), "ait2w": (w * (C[a] - C[bb]) ** 2).sum(-1)}
    for key, v in ex.items():
        got = z[key][sc * SCN + pos, k].astype(np.float64)
        err[key].append(np.abs(got - v) / np.maximum(np.abs(v), 1e-6))
        aerr.setdefault(key, []).append((got - v, v))
for key, e in err.items():
    e = np.concatenate(e)
    print(f"{key:6s} error relativo: mediana {np.median(e):.2e}  p99 {np.quantile(e, .99):.2e}  máx {e.max():.2e}")

print("efecto sobre la media de la muestra por par (|media got - media exacta| / media exacta):")
for key, lst in aerr.items():
    rel = [abs(g.sum()) / max(abs(v.sum()), 1e-12) for g, v in lst]
    ab = np.concatenate([g for g, v in lst])
    print(f"{key:6s} sesgo medio {ab.mean():+.2e}  |err| abs p99 {np.quantile(np.abs(ab), .99):.2e}  rel. de la media: mediana {np.median(rel):.2e} máx {max(rel):.2e}")
