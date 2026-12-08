"""Revisión de E3-lite (4): ¿las diferencias entre reglas del MIP son robustas a la ventana y al texto?

Lee rev_e3_windows.csv (costo real por ventana) y las selecciones (target, regla) -> spec de ../e3_mip.csv,
../e3_mip_extra.csv y rev_e3_fisher_sel.csv. Para cada bloque de ventanas:
  libro 0-3 (en muestra del piloto), libro 4-7 (su "fuera de muestra"), libro 8-15 (nuevas), tiny 0-7 (otro texto)
reporta dCE medio por (objetivo, regla), la suma sobre objetivos y, pareado por ventana, la diferencia de cada
regla contra la regla KL (Puzzle) con IC95 por bootstrap de ventanas. Escribe rev_e3_rules_by_text.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AG = HERE.parent
pd.set_option("display.width", 220)
W = pd.read_csv(HERE / "rev_e3_windows.csv")
sel = pd.concat([pd.read_csv(AG / "e3_mip.csv")[["target", "rule", "spec"]],
                 pd.read_csv(AG / "e3_mip_extra.csv")[["target", "rule", "spec"]]])
fs = HERE / "rev_e3_fisher_sel.csv"
if fs.exists():
    sel = pd.concat([sel, pd.read_csv(fs)[["target", "rule", "spec"]]])
RULES = ["kl", "dh", "h2", "dce", "kl_int", "kl_fisher", "kl_fisher_pos"]
sel = sel[sel.rule.isin(RULES)]
BLOCKS = {"libro 0-3 (en muestra)": ("libro", range(0, 4)), "libro 4-7 ('fuera' del piloto)": ("libro", range(4, 8)),
          "libro 8-15 (nuevas)": ("libro", range(8, 16)), "tiny 0-7 (otro texto)": ("tiny", range(0, 8))}
rng = np.random.default_rng(3)
rows, out = [], []
for lab, (tx, ws) in BLOCKS.items():
    w = W[(W.texto == tx) & W.ventana.isin(ws)]
    if w.empty:
        continue
    nw = w.ventana.nunique()
    # matriz (regla, objetivo, ventana) de dCE
    piv = w.pivot_table(index="spec", columns="ventana", values="dce")
    M = {}
    for r in RULES:
        s = sel[sel.rule == r].sort_values("target")
        if s.empty:
            continue
        M[r] = np.stack([piv.loc[sp].values for sp in s.spec])  # (ntarget, nw)
    tg = sorted(sel.target.unique())
    print(f"\n== {lab}: {nw} ventanas; dCE medio por objetivo ==")
    tab = pd.DataFrame({r: M[r].mean(1) for r in M}, index=tg)
    tab.loc["suma"] = tab.sum()
    print(tab.round(3).to_string())
    B = rng.integers(0, nw, size=(4000, nw))
    for r in M:
        if r == "kl":
            continue
        d_sum = (M[r] - M["kl"]).sum(0)  # por ventana, suma sobre objetivos
        bs = d_sum[B].mean(1)
        rel = d_sum.mean() / M["kl"].sum(0).mean()
        wins = float((d_sum < 0).mean())
        row = {"bloque": lab, "regla": r, "dif_suma_vs_kl": d_sum.mean(), "ic95_lo": np.quantile(bs, .025),
               "ic95_hi": np.quantile(bs, .975), "dif_rel": rel, "frac_ventanas_gana": wins}
        for t_i, t in enumerate(tg):
            dt = M[r][t_i] - M["kl"][t_i]
            if np.allclose(dt, 0):
                continue
            row[f"rel_{int(round(t * 100))}%"] = dt.mean() / M["kl"][t_i].mean()
        out.append(row)
    for r in M:
        for t_i, t in enumerate(tg):
            rows.append({"bloque": lab, "regla": r, "target": t, "dce_medio": M[r][t_i].mean()})
O = pd.DataFrame(out)
print("\n== Diferencia de la suma de dCE contra la regla KL (negativo = mejor que Puzzle), IC95 bootstrap de ventanas ==")
print(O.round(3).to_string(index=False))
pd.DataFrame(rows).to_csv(HERE / "rev_e3_rules_by_text.csv", index=False)
O.to_csv(HERE / "rev_e3_rules_vs_kl.csv", index=False)
# dispersión entre ventanas del efecto clave (15 %: kl_int contra kl)
print("\n== Efecto por ventana en los objetivos 10 % y 15 % (dCE regla - dCE KL) ==")
for lab, (tx, ws) in BLOCKS.items():
    w = W[(W.texto == tx) & W.ventana.isin(ws)]
    if w.empty:
        continue
    piv = w.pivot_table(index="spec", columns="ventana", values="dce")
    for t in (0.10, 0.15):
        sk = sel[(sel.rule == "kl") & (sel.target == t)].spec.iloc[0]
        for r in ("dh", "kl_int", "kl_fisher", "kl_fisher_pos"):
            q = sel[(sel.rule == r) & (sel.target == t)]
            if q.empty or q.spec.iloc[0] == sk:
                continue
            d = piv.loc[q.spec.iloc[0]].values - piv.loc[sk].values
            print(f"  {lab} {int(t * 100)}% {r}: media {d.mean():+.3f}, min {d.min():+.3f}, max {d.max():+.3f}, "
                  f"gana en {int((d < 0).sum())}/{len(d)}")
