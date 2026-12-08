"""run_decay.py -- barrido de intensidad de decaimiento: donde se rompe cada estrategia de bajada del decaimiento.

PREDICCION PRE-REGISTRADA (antes de correr):
  * estrategia 'factorized' (reescala por exp(+-Lambda), matmul): falla (no finito o err > 1e-2) cuando el
    log-decaimiento acumulado dentro de un chunk, Lambda_max, supera log(max finito del dtype de operando):
    ~88.7 en fp32 y bf16 (mismo exponente), ~11.1 en fp16.
  * 'pairwise' (exp(Lambda_t - Lambda_s) materializado, C*C*dk) y la mascara segsum escalar: nunca fallan.
Lambda_max se mide sobre los datos.  L = 512, d_k = d_v = 64, N = 2.
"""
import csv
import math
import sys
import time

import torch

torch.set_num_threads(2)
from derivador import canonicalize, derive_and_run, ref_sequential, seq_struct  # noqa: E402
from familias import build, make_params  # noqa: E402

FAMS = ["escalar (Mamba-2/SSD)", "Gated DeltaNet", "diagonal (GLA)", "KDA (diag*Householder)", "DPLR (RWKV-7)"]
LAMS = [0.05, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0]
Cs = [16, 64]
MODES = ["fp32", "bf16e", "fp16e"]
THR = {"fp32": 88.72, "bf16e": 88.72, "fp16e": 11.09}
dk = dv = 64
N, L = 2, 512
out_csv = sys.argv[1] if len(sys.argv) > 1 else "results_decay.csv"
rows = []
t0 = time.time()
for name in FAMS:
    for lam in LAMS:
        p = make_params(N, L, dk, dv, seed=7, lam=lam)
        s64, q64 = build(name, p, torch.float64)
        ref = ref_sequential(s64, q64)
        den = ref.abs().max()
        can = canonicalize(s64, q64)
        s32, q32 = build(name, p, torch.float32)
        for mode in MODES:
            e_seq = ((seq_struct(s32, q32, mode).double() - ref).abs().max() / den).item()
            for C in Cs:
                lg = torch.log(can.D).expand(N, L, can.D.shape[-1]).reshape(N, L // C, C, -1).cumsum(2)
                lmax = (-lg).max().item()
                strats = ["factorized", "pairwise"] if can.kind == "diagonal" else ["factorized"]
                for strat in strats:
                    o, _ = derive_and_run(s32, q32, C, strat, mode)
                    e = ((o.double() - ref).abs().max() / den).item()
                    fin = math.isfinite(e)
                    fails = (not fin) or e > 1e-2
                    lowering = strat if can.kind == "diagonal" else "segsum"
                    pred = (lmax > THR[mode]) if lowering == "factorized" else False
                    rows.append(dict(familia=name, lam=lam, C=C, modo=mode, bajada=lowering, Lambda_max=round(lmax, 2),
                                     err=e if fin else float("inf"), err_seq=e_seq, falla=fails, predicho_falla=pred,
                                     prediccion_ok=(fails == pred)))
    print(f"[{time.time() - t0:6.1f}s] {name}", flush=True)

with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

lines = ["Barrido de decaimiento: err (relativo a max|o_ref|) por familia, bajada, modo, C y lam (log-decay por paso ~ U(0,lam))",
         "inf = no finito.  Prediccion: 'factorized' falla sii Lambda_max > 88.7 (fp32/bf16) u 11.1 (fp16).", ""]
for name in FAMS:
    for C in Cs:
        for mode in MODES:
            for low in sorted({r["bajada"] for r in rows if r["familia"] == name}):
                rr = [r for r in rows if r["familia"] == name and r["C"] == C and r["modo"] == mode and r["bajada"] == low]
                cells = " ".join(f"{r['err']:8.1e}" for r in rr)
                lm = " ".join(f"{r['Lambda_max']:8.1f}" for r in rr)
                lines.append(f"{name:24s} C={C:2d} {mode:5s} {low:10s} err: {cells}")
            lines.append(f"{'':24s} {'':5s} {'':5s} {'Lambda_max':10s}      {lm}")
    lines.append("")
lines.append("lam = " + " ".join(f"{x:8.2f}" for x in LAMS))
ok = sum(r["prediccion_ok"] for r in rows)
lines.append(f"\nPrediccion pre-registrada acertada en {ok}/{len(rows)} configuraciones.")
bad = [r for r in rows if not r["prediccion_ok"]]
for r in bad:
    lines.append(f"  NO acertada: {r}")
lines.append(f"tiempo total {time.time() - t0:.1f}s")
txt = "\n".join(lines)
print(txt)
open(out_csv.replace(".csv", ".txt"), "w").write(txt + "\n")
