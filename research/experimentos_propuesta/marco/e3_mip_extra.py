"""E3-lite, fase extra: reglas de selección que modelan la composición, ajustadas FUERA de la muestra
del MIP (en los 120 pares y 60 tríos al azar de e3_combos.csv), y medición de su costo real.

  dhp    : min sum_i d_H,i^p, con p ajustado en pares+tríos al azar (media de potencias)
  kl_int : min sum_i KL_i + sum_{i<j} gamma(|b_i-b_j|) sqrt(KL_i KL_j) x_i x_j, con gamma(delta) =
           mediana de (KL_ij - KL_i - KL_j)/sqrt(KL_i KL_j) en los pares al azar con esa distancia
           de bloque (delta >= 5 agrupado). El producto x_i x_j se linealiza en el MILP.
Escribe e3_mip_extra.csv (mismas columnas que e3_mip.csv) y e3_interaction_model.csv.
Uso: venv_np2/bin/python e3_mip_extra.py [--nwin 4]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from common import OUT, device, limit_mps
from e3_lite import F_TOTAL, NL, SAVE, TARGETS, GPT2Sub, evaluate, get_windows, ordered, spec_key


def fit_models():
    iso = pd.read_csv(OUT / "e3_isolated.csv")
    isod = {f"{int(r.block)}:{r.type}": r for r in iso.itertuples()}
    cmb = pd.read_csv(OUT / "e3_combos.csv")
    parts = [s.split("|") for s in cmb.spec]
    # p de la media de potencias en d_H
    v = [[isod[p].dh for p in ps] for ps in parts]
    act = cmb.dh.values

    def loss(p):
        return np.mean(np.log(act / np.array([np.sum(np.power(x, p)) ** (1 / p) for x in v])) ** 2)

    p = optimize.minimize_scalar(loss, bounds=(0.3, 6), method="bounded").x
    # gamma(delta) en pares
    rows = []
    for ps, kl in zip(parts, cmb.kl):
        if len(ps) != 2:
            continue
        a, b = isod[ps[0]], isod[ps[1]]
        delta = abs(int(a.block) - int(b.block))
        rows.append({"delta": min(delta, 5), "g": (kl - a.kl - b.kl) / np.sqrt(a.kl * b.kl)})
    g = pd.DataFrame(rows).groupby("delta").g.agg(["median", "count"]).reset_index()
    gam = {int(r.delta): float(r["median"]) for _, r in g.iterrows()}
    for d in range(0, 6):
        gam.setdefault(d, gam[min(gam, key=lambda x: abs(x - d))])
    g.to_csv(OUT / "e3_interaction_model.csv", index=False)
    return iso, isod, p, gam


def solve(isod, target, lin, gam=None):
    keys = sorted(isod, key=lambda k: (int(k.split(":")[0]), k))
    n = len(keys)
    blk = [int(k.split(":")[0]) for k in keys]
    sav = np.array([SAVE[k.split(":")[1]] / F_TOTAL for k in keys])
    pairs = []
    if gam is not None:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if blk[i] != blk[j]]
    nv = n + len(pairs)
    c = np.zeros(nv)
    c[:n] = lin
    for q, (i, j) in enumerate(pairs):
        kli, klj = isod[keys[i]].kl, isod[keys[j]].kl
        c[n + q] = gam[min(abs(blk[i] - blk[j]), 5)] * np.sqrt(kli * klj)
    A = lil_matrix((NL + 1 + 3 * len(pairs), nv))
    lo, hi = [], []
    for l in range(NL):
        for i in range(n):
            if blk[i] == l:
                A[l, i] = 1
        lo.append(0)
        hi.append(1)
    A[NL, :n] = sav
    lo.append(target)
    hi.append(np.inf)
    r = NL + 1
    for q, (i, j) in enumerate(pairs):  # y = x_i x_j
        A[r, n + q], A[r, i], A[r, j] = 1, -1, -1
        lo.append(-1); hi.append(np.inf); r += 1
        A[r, n + q], A[r, i] = 1, -1
        lo.append(-np.inf); hi.append(0); r += 1
        A[r, n + q], A[r, j] = 1, -1
        lo.append(-np.inf); hi.append(0); r += 1
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=np.ones(nv), bounds=Bounds(0, 1),
               options={"time_limit": 60})
    if res.x is None:
        return None
    sel = [keys[i] for i in range(n) if res.x[i] > 0.5]
    return ordered(tuple((int(s.split(":")[0]), s.split(":")[1]) for s in sel))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nwin", type=int, default=4)
    args = ap.parse_args()
    iso, isod, p, gam = fit_models()
    print(f"p ajustado (d_H) = {p:.3f}; gamma(delta) = {json.dumps({k: round(v, 3) for k, v in sorted(gam.items())})}",
          flush=True)
    keys = sorted(isod, key=lambda k: (int(k.split(":")[0]), k))
    sel = {}
    for tg in TARGETS:
        sel[(tg, "dhp")] = solve(isod, tg, np.array([isod[k].dh ** p for k in keys]))
        sel[(tg, "kl_int")] = solve(isod, tg, np.array([isod[k].kl for k in keys]), gam)
    old = pd.read_csv(OUT / "e3_mip.csv").drop_duplicates("spec").set_index("spec")
    new = sorted({s for s in sel.values() if s and spec_key(s) not in old.index}, key=spec_key)
    print(f"{len(sel)} selecciones; {len(new)} nuevas a evaluar", flush=True)
    res = old
    if new:
        dev = device()
        limit_mps(0.30)
        windows, _, _ = get_windows(args.nwin)
        model = GPT2Sub(dev)
        first = {(int(r.block), r.type): [r.kl, r.h2, r.js] for r in iso.itertuples()}
        t0 = time.time()
        df, _ = evaluate(model, windows, new, log_every=0, first=first)
        print(f"evaluación: {time.time() - t0:.0f}s", flush=True)
        res = pd.concat([old, df.set_index("spec")])
    rows = []
    for (tg, rule), s in sel.items():
        if not s:
            continue
        r = res.loc[spec_key(s)].to_dict()
        r = {k: v for k, v in r.items() if k not in ("target", "rule") and not k.startswith("pred_")}
        pred = {f"pred_{m}": sum(getattr(isod[f"{l}:{t}"], m) for l, t in s) for m in ["kl", "dh", "h2", "djs", "dce"]}
        rows.append({"target": tg, "rule": rule, "spec": spec_key(s), **pred, **r})
    pd.DataFrame(rows).to_csv(OUT / "e3_mip_extra.csv", index=False)
    print(pd.DataFrame(rows)[["target", "rule", "k", "kl", "dh", "dce", "spec"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
