"""run_equiv_mps.py -- equivalencia en MPS (fp32 y bf16 NATIVO: matmuls y salidas en bf16; compuertas, solve y
estado en fp32).  Referencia: recurrencia densa fp64 en CPU.  L = 2048, d_k = d_v = 64, N = 2, C in {32, 64}.
Tolerancias pre-registradas: fp32 <= 1e-5; bf16 <= 2e-2.
"""
import sys

import torch

torch.set_num_threads(2)
from derivador import derive_and_run, ref_sequential  # noqa: E402
from familias import build, make_params  # noqa: E402

FAMS = ["escalar (Mamba-2/SSD)", "diagonal (GLA)", "DeltaNet", "DeltaNet beta en (0,2) (autovalores negativos)",
        "Gated DeltaNet", "KDA (diag*Householder)", "DeltaProduct n_h=2", "DPLR (RWKV-7)", "exp rango 1 (tipo EFLA)",
        "Gated DeltaProduct diag (nueva)"]
TOL = {"fp32": 1e-5, "bf16": 2e-2}
dev = torch.device("mps")
N, L, d = 2, 2048, 64
p = make_params(N, L, d, d, seed=2048)
pm = {k: (v.to(dev) if v.dtype == torch.int64 else v.float().to(dev)) for k, v in p.items()}
lines = ["Equivalencia en MPS; err = max|o - o_ref| / max|o_ref|, peor caso sobre C in {32,64} y estrategias", ""]
allok = True
for name in FAMS:
    s64, q64 = build(name, p, torch.float64)
    ref = ref_sequential(s64, q64)
    sm, qm = build(name, pm, torch.float32)
    res = {}
    for mode in ("fp32", "bf16"):
        worst = 0.0
        for C in (32, 64):
            for strat in ("factorized", "pairwise"):
                for pol in ("fold", "expand"):
                    o, _ = derive_and_run(sm, qm, C, strat, mode, pol)
                    e = ((o.cpu().double() - ref).abs().max() / ref.abs().max()).item()
                    worst = max(worst, e if e == e else float("inf"))
        res[mode] = worst
        allok &= worst <= TOL[mode]
    lines.append(f"{name:48s} fp32={res['fp32']:.2e}  bf16={res['bf16']:.2e}")
lines.append(f"\nTodas dentro de tolerancia: {allok}")
txt = "\n".join(lines)
print(txt)
open(sys.argv[1] if len(sys.argv) > 1 else "results_equiv_mps.txt", "w").write(txt + "\n")
