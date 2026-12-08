"""run_hand.py -- plantilla generica vs kernel escrito a mano, con repeticiones intercaladas (CPU, 2 hilos).

Pregunta: cuanto cuesta no escribir el kernel por familia?  Criterio analogo (en CPU) al de 3 meses:
velocidad generica / a mano >= 0.7 (pre-registrado).  Tambien mide el efecto de las reglas de especializacion
(R9 on/off en DeltaNet; fold vs expand en DeltaProduct).  Mediana y cuartiles de 15 pares intercalados.
"""
import statistics
import sys
import time

import torch

torch.set_num_threads(2)
from derivador import canonicalize, chunk_generic, deltanet_hand, ssd_hand  # noqa: E402
from familias import build, make_params  # noqa: E402

REPS = 15
L, C = 2048, 64
out = []
for N in (2, 8):
    for d in (64, 128):
        p = {k: (v if v.dtype == torch.int64 else v.float()) for k, v in make_params(N, L, d, d, seed=3).items()}
        cases = []
        st, q = build("escalar (Mamba-2/SSD)", p, torch.float32)
        can = canonicalize(st, q)
        cases.append(("escalar: generico / a mano (SSD)", lambda can=can: chunk_generic(can, C),
                      lambda: ssd_hand(q, p["k"], p["v"], p["a"], C)))
        st, q = build("DeltaNet", p, torch.float32)
        can = canonicalize(st, q)
        cases.append(("DeltaNet: generico / a mano (WY/UT)", lambda can=can: chunk_generic(can, C),
                      lambda: deltanet_hand(q, p["k"], p["v"], p["beta"], C)))
        cases.append(("DeltaNet: generico sin R9 / a mano", lambda can=can: chunk_generic(can, C, use_merge=False),
                      lambda: deltanet_hand(q, p["k"], p["v"], p["beta"], C)))
        st, q = build("DeltaProduct n_h=2", p, torch.float32)
        cf, ce = canonicalize(st, q, "fold"), canonicalize(st, q, "expand")
        cases.append(("DeltaProduct: fold / expand", lambda: chunk_generic(cf, C), lambda: chunk_generic(ce, 2 * C)))
        for label, fa, fb in cases:
            fa(), fb()
            ratios, ta, tb = [], [], []
            for _ in range(REPS):
                t = time.perf_counter(); fa(); a = time.perf_counter() - t  # noqa: E702
                t = time.perf_counter(); fb(); b = time.perf_counter() - t  # noqa: E702
                ta.append(a); tb.append(b); ratios.append(b / a)  # noqa: E702
            qs = statistics.quantiles(ratios, n=4)
            out.append(f"N={N} d={d:3d} {label:40s} t_a={1e3 * statistics.median(ta):7.2f}ms t_b={1e3 * statistics.median(tb):7.2f}ms "
                       f"velocidad a relativa a b = {statistics.median(ratios):.2f}x  [IQR {qs[0]:.2f}-{qs[2]:.2f}]")
            print(out[-1], flush=True)
txt = "\n".join(["t_b/t_a por par intercalado (>1: 'a' mas rapido).  CPU 2 hilos, L=2048, C=64, fp32.", ""] + out)
open(sys.argv[1] if len(sys.argv) > 1 else "results_hand_cpu.txt", "w").write(txt + "\n")
