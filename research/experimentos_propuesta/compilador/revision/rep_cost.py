"""rep_cost.py -- replica la medicion de run_cost.py (CPU) para un subconjunto: 3 leyes, d in {64,128}.
Misma logica de FLOPs (FlopCounterMode + solve analitico), memoria de intermedios y mediana de tiempos.
Omite el scan denso de DeltaProduct con d=128 (pico de memoria > 3 GB en esta maquina compartida).
Uso: python rep_cost.py salida.csv"""
import csv
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

torch.set_num_threads(2)
from derivador import canonicalize, chunk_generic, deltanet_hand, scan_dense, seq_struct, ssd_hand  # noqa: E402
from familias import build, make_params  # noqa: E402

N, L, C = 2, 2048, 64
DS = [64, 128]
FAMS = ["escalar (Mamba-2/SSD)", "DeltaNet", "DeltaProduct n_h=2"]


def timeit(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


rows = []
for d in DS:
    p = {k: v if v.dtype == torch.int64 else v.float() for k, v in make_params(N, L, d, d, seed=3).items()}
    for name in FAMS:
        st, q = build(name, p, torch.float32)
        can_f = canonicalize(st, q, "fold")
        meths = [("secuencial", lambda: seq_struct(st, q, "fp32"), None)]
        if not (d == 128 and name.startswith("DeltaProduct")):
            meths.append(("scan denso dxd", None, "scan"))
        meths.append(("chunk generico", None, ("factorized", "fold", True)))
        if name == "DeltaNet":
            meths.append(("chunk generico sin R9", None, ("factorized", "fold", False)))
            meths.append(("a mano (WY/UT)", lambda: deltanet_hand(q, p["k"], p["v"], p["beta"], C), "hand"))
        if name.startswith("escalar"):
            meths.append(("a mano (SSD)", lambda: ssd_hand(q, p["k"], p["v"], p["a"], C), "hand"))
        if name.startswith("DeltaProduct"):
            meths.append(("chunk generico expand", None, ("factorized", "expand", True)))
        for label, fn, kind in meths:
            stats = {}
            extra = 0
            if kind == "scan":
                fn = lambda stats=stats: scan_dense(st, q, torch.float32, stats)  # noqa: E731
            elif isinstance(kind, tuple):
                strat, pol, merge = kind
                can = canonicalize(st, q, pol)
                Cc = C * can.read_every
                fn = lambda can=can, Cc=Cc, strat=strat, merge=merge, stats=stats: chunk_generic(can, Cc, strat, "fp32", merge, stats)  # noqa: E731
                extra = (L * can.read_every // Cc) * (Cc * can.r) ** 2 * (2 * d) * N if can.r else 0
            elif kind == "hand" and "WY" in label:
                extra = (L // C) * C * C * (2 * d) * N
            reps = 2 if label in ("scan denso dxd", "secuencial") else 5
            t = timeit(fn, reps)
            if label == "secuencial":
                r, rw = can_f.r, can_f.rw
                flops = N * L * ((can_f.kind != "identity") * d * d + 4 * r * d * d + 2 * rw * d * d + 2 * d * d)
                mem = N * d * d * 4
            else:
                with FlopCounterMode(display=False) as fc:
                    fn()
                flops = fc.get_total_flops() + extra
                mem = stats.get("inter_bytes", 0) + stats.get("pair_bytes", 0)
            row = dict(d=d, familia=name, metodo=label, t_ms=round(1e3 * t, 1), kflop_tok=round(flops / (N * L) / 1e3),
                       mem_MiB=round(mem / 2**20, 1))
            rows.append(row)
            print(row, flush=True)
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "rep_cost.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
