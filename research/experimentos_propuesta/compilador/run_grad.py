"""run_grad.py -- gradientes: autodiff a traves de la plantilla derivada vs autodiff de la recurrencia secuencial.

Criterio PRE-REGISTRADO: error relativo max de cada gradiente (respecto de max|grad_ref|) <= 1e-10 en fp64.
Solo prueba CORRECCION del gradiente (que la plantilla es diferenciable y equivale); no su eficiencia:
un backward eficiente (como el de FLA) exige derivar su propia forma por chunks.
"""
import sys

import torch

torch.set_num_threads(2)
from derivador import canonicalize, chunk_generic, seq_struct  # noqa: E402
from familias import FAMILIAS, make_params  # noqa: E402

FAMS = ["escalar (Mamba-2/SSD)", "diagonal (GLA)", "DeltaNet", "Gated DeltaNet", "KDA (diag*Householder)",
        "DeltaProduct n_h=2", "DPLR (RWKV-7)", "exp rango 1 (tipo EFLA)", "rotacion+escalar (tipo Mamba-3)",
        "Gated DeltaProduct diag (nueva)"]
N, L, dk, dv, C = 2, 128, 16, 12, 32
chunk = chunk_generic.__wrapped__
seq = seq_struct.__wrapped__
lines = [f"Gradientes en fp64 (N={N}, L={L}, dk={dk}, dv={dv}, C={C}); err = max|g_chunk - g_seq| / max|g_seq|", ""]
allok = True
for name in FAMS:
    p0 = make_params(N, L, dk, dv, seed=11)
    leaves = {k: v.clone().requires_grad_(v.dtype == torch.float64) for k, v in p0.items()}
    w = torch.randn(N, L, dv, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    res = {}
    for path in ("seq", "chunk"):
        for v in leaves.values():
            v.grad = None
        steps = FAMILIAS[name](leaves)
        q = leaves["q"]
        if path == "seq":
            o = seq(steps, q, "fp64")
        else:
            can = canonicalize(steps, q, "fold")
            o = chunk(can, C * can.read_every, "factorized", "fp64", True, None)
        (o * w).sum().backward()
        res[path] = {k: v.grad.clone() for k, v in leaves.items() if v.grad is not None}
    errs = []
    for k in res["seq"]:
        g0, g1 = res["seq"][k], res["chunk"][k]
        e = ((g1 - g0).abs().max() / g0.abs().max().clamp_min(1e-300)).item()
        errs.append((k, e))
    worst = max(e for _, e in errs)
    ok = worst <= 1e-10
    allok &= ok
    lines.append(f"{name:36s} peor={worst:.1e} pasa={ok}   " + " ".join(f"{k}:{e:.0e}" for k, e in errs))
lines.append(f"\nTodas pasan: {allok}")
txt = "\n".join(lines)
print(txt)
open(sys.argv[1] if len(sys.argv) > 1 else "results_grad.txt", "w").write(txt + "\n")
