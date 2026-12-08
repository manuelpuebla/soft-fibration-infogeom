"""run_equiv.py -- equivalencia numerica de la forma por chunks DERIVADA contra la recurrencia densa en fp64.

Criterios PRE-REGISTRADOS (fijados antes de correr; error = max|o - o_ref| / max|o_ref|, o_ref en fp64 denso):
  fp64  <= 1e-12   (equivalencia exacta salvo redondeo)
  fp32  <= 1e-5
  bf16e <= 2e-2    (bf16e = operandos de cada matmul redondeados a bf16, acumulacion fp32: semantica de tensor core)
Ademas se reporta el error de la recurrencia secuencial factorizada en la misma precision (piso de referencia).
d_k = d_v = 64, N = 2 cabezas, L in {256,1024,2048}, C in {16,32,64}, log-decaimiento por paso ~ U(0, 0.2).
"""
import csv
import math
import sys
import time

import torch

torch.set_num_threads(2)
from derivador import NotInClass, canonicalize, derive_and_run, ref_sequential, seq_struct  # noqa: E402
from familias import FAMILIAS, build, make_params  # noqa: E402

TOL = {"fp64": 1e-12, "fp32": 1e-5, "bf16e": 2e-2}
dk = dv = 64
N = 2
Ls = [256, 1024, 2048]
Cs = [16, 32, 64]
out_csv = sys.argv[1] if len(sys.argv) > 1 else "results_equiv.csv"

rows = []
t0 = time.time()
for name in FAMILIAS:
    for L in Ls:
        p = make_params(N, L, dk, dv, seed=L)
        s64, q64 = build(name, p, torch.float64)
        ref = ref_sequential(s64, q64)
        den = ref.abs().max()

        def err(o):
            e = ((o.double() - ref).abs().max() / den).item()
            return e if math.isfinite(e) else float("inf")

        seq = {"fp64": err(seq_struct(s64, q64, "fp64"))}
        s32, q32 = build(name, p, torch.float32)
        for m in ("fp32", "bf16e"):
            seq[m] = err(seq_struct(s32, q32, m))
        try:
            kind = canonicalize(s64, q64).kind
        except NotInClass:
            kind = "-"
        strategies = ["factorized", "pairwise"] if kind == "diagonal" else ["factorized"]
        policies = ["fold", "expand"] if len(s64) > 1 else ["fold"]
        for mode in ("fp64", "fp32", "bf16e"):
            st, q = (s64, q64) if mode == "fp64" else (s32, q32)
            for C in Cs:
                for strat in strategies:
                    for pol in policies:
                        stats = {}
                        try:
                            o, log = derive_and_run(st, q, C, strat, mode, pol, stats=stats)
                            e, route = err(o), stats["route"]
                        except NotInClass as ex:
                            e, route, log = float("nan"), "NO CUBIERTA", [str(ex)]
                        ok = (e <= TOL[mode]) if math.isfinite(e) else False
                        rows.append(dict(familia=name, L=L, C=C, modo=mode, estrategia=strat if kind == "diagonal" else "-",
                                         politica=pol, ruta=route, kind=kind, r=stats.get("r", ""), rw=stats.get("rw", ""),
                                         err=e, err_seq=seq[mode], ratio=(e / seq[mode] if seq[mode] > 0 else float("nan")),
                                         pasa=ok, reglas=" ".join(log)))
    print(f"[{time.time() - t0:6.1f}s] {name}", flush=True)

with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# ---- resumen por familia
lines = ["Resumen de equivalencia (peor caso sobre L in {256,1024,2048} y C in {16,32,64}); error relativo al max|o_ref|",
         f"Tolerancias pre-registradas: {TOL}", ""]
hdr = f"{'familia':40s} {'ruta':14s} {'r':>2s} {'rw':>2s} {'modo':6s} {'estrategia/politica':22s} {'err max':>9s} {'err seq':>9s} {'pasa':>5s}"
lines.append(hdr)
lines.append("-" * len(hdr))
for name in FAMILIAS:
    sub = [r for r in rows if r["familia"] == name]
    for mode in ("fp64", "fp32", "bf16e"):
        combos = sorted({(r["estrategia"], r["politica"]) for r in sub if r["modo"] == mode})
        for es, po in combos:
            rr = [r for r in sub if r["modo"] == mode and r["estrategia"] == es and r["politica"] == po]
            emax = max(r["err"] for r in rr)
            smax = max(r["err_seq"] for r in rr)
            lines.append(f"{name:40s} {rr[0]['ruta']:14s} {str(rr[0]['r']):>2s} {str(rr[0]['rw']):>2s} {mode:6s} "
                         f"{es + '/' + po:22s} {emax:9.2e} {smax:9.2e} {str(all(r['pasa'] for r in rr)):>5s}")
    lines.append(f"    reglas: {sub[0]['reglas']}")
lines.append(f"\ncorridas: {len(rows)}; pasan: {sum(r['pasa'] for r in rows)}; tiempo total {time.time() - t0:.1f}s")
txt = "\n".join(lines)
print(txt)
open(out_csv.replace(".csv", ".txt"), "w").write(txt + "\n")
