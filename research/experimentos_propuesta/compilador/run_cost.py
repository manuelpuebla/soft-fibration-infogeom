"""run_cost.py -- costo: tiempo real (CPU 2 hilos o MPS), FLOPs y memoria de intermedios.

Uso:  python run_cost.py cpu results_cost_cpu.csv
      python run_cost.py mps results_cost_mps.csv

Metodos por familia:
  secuencial          recurrencia aplicando cada atomo factorizado (bucle Python por token)
  scan denso dxd      scan asociativo work-efficient sobre (A_t, B_t) densos
  chunk generico      plantilla DLR derivada por reglas (factorizado, politica fold, R9 activa)
  + variantes: pairwise (familias diagonales), sin R9 (DeltaNet), expand (DeltaProduct),
    a mano (SSD para escalar, WY/UT para DeltaNet).
FLOPs (solo CPU): FLOPs de matmul contados con torch FlopCounterMode + solve triangular analitico
(m^2 por columna, m = C*r) para los metodos por chunks; para el secuencial, formula analitica por token.
Memoria: bytes de los tensores intermedios que la implementacion mantiene (contados de sus formas).
"""
import csv
import statistics
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

torch.set_num_threads(2)
from derivador import canonicalize, chunk_generic, deltanet_hand, scan_dense, seq_struct, ssd_hand  # noqa: E402
from familias import build, make_params  # noqa: E402

device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
out_csv = sys.argv[2] if len(sys.argv) > 2 else f"results_cost_{device}.csv"
dev = torch.device(device)
N, L, C = 2, 2048, 64
DS = [16, 32, 64, 128] if device == "cpu" else [32, 64, 128]
FAMS = ["escalar (Mamba-2/SSD)", "diagonal (GLA)", "DeltaNet", "Gated DeltaNet", "KDA (diag*Householder)",
        "DeltaProduct n_h=2", "DPLR (RWKV-7)"]


def sync():
    if device == "mps":
        torch.mps.synchronize()


def timeit(fn, reps):
    fn()
    sync()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def to_dev(p):
    return {k: v.to(dev) if v.dtype == torch.int64 else v.float().to(dev) for k, v in p.items()}


rows = []
t0 = time.time()
for d in DS:
    dk = dv = d
    p = to_dev(make_params(N, L, dk, dv, seed=3))
    for name in FAMS:
        st, q = build(name, p, torch.float32)
        can_f = canonicalize(st, q, "fold")
        meths = []
        modes = ["fp32"] if device == "cpu" else ["fp32", "bf16"]
        meths.append(("secuencial", "fp32", lambda: seq_struct(st, q, "fp32"), None))
        meths.append(("scan denso dxd", "fp32", None, "scan"))
        for m in modes:
            meths.append(("chunk generico", m, None, ("gen", "factorized", "fold", True, m)))
            if can_f.kind == "diagonal":
                meths.append(("chunk generico pairwise", m, None, ("gen", "pairwise", "fold", True, m)))
            if name == "DeltaNet":
                meths.append(("chunk generico sin R9", m, None, ("gen", "factorized", "fold", False, m)))
                meths.append(("a mano (WY/UT)", m, lambda m=m: deltanet_hand(q, p["k"], p["v"], p["beta"], C, m), "hand"))
            if name.startswith("escalar"):
                meths.append(("a mano (SSD)", m, lambda m=m: ssd_hand(q, p["k"], p["v"], p["a"], C, m), "hand"))
            if name.startswith("DeltaProduct"):
                meths.append(("chunk generico expand", m, None, ("gen", "factorized", "expand", True, m)))
        for label, m, fn, kind in meths:
            stats = {}
            extra_solve = 0
            if kind == "scan":
                fn = lambda stats=stats: scan_dense(st, q, torch.float32, stats)  # noqa: E731
            elif isinstance(kind, tuple):
                _, strat, pol, merge, mm = kind
                can = canonicalize(st, q, pol)
                Cc = C * can.read_every
                fn = (lambda can=can, Cc=Cc, strat=strat, merge=merge, mm=mm, stats=stats:  # noqa: E731
                      chunk_generic(can, Cc, strat, mm, merge, stats))
                Lc = L * can.read_every
                extra_solve = (Lc // Cc) * (Cc * can.r) ** 2 * (dk + dv) * N if can.r else 0
            elif kind == "hand":
                extra_solve = (L // C) * C * C * (dk + dv) * N if label.startswith("a mano (WY") else 0
            if d == 128 and label == "scan denso dxd" and name.startswith("DeltaProduct") and device == "mps":
                continue
            reps = 2 if (label == "scan denso dxd" and d >= 128) or label == "secuencial" else 4
            try:
                t = timeit(fn, reps)
            except RuntimeError as e:  # p.ej. memoria
                rows.append(dict(device=device, d=d, familia=name, metodo=label, modo=m, t_ms=float("nan"), error=str(e)[:80]))
                continue
            flops = float("nan")
            if device == "cpu":
                if label == "secuencial":
                    r, rw = can_f.r, can_f.rw
                    flops = N * L * ((can_f.kind != "identity") * dv * dk + 4 * r * dv * dk + 2 * rw * dv * dk + 2 * dv * dk)
                else:
                    with FlopCounterMode(display=False) as fc:
                        fn()
                    flops = fc.get_total_flops() + extra_solve
            mem = stats.get("inter_bytes", 0) + stats.get("pair_bytes", 0)
            if label == "secuencial":
                mem = N * dv * dk * 4
            rows.append(dict(device=device, d=d, familia=name, metodo=label, modo=m, t_ms=round(1e3 * t, 3),
                             us_por_token=round(1e6 * t / (N * L), 3), gflop=round(flops / 1e9, 4) if flops == flops else "",
                             flop_por_token=round(flops / (N * L)) if flops == flops else "",
                             mem_MiB=round(mem / 2**20, 2), r=can_f.r, rw=can_f.rw, error=""))
        print(f"[{time.time() - t0:6.1f}s] d={d} {name}", flush=True)

keys = ["device", "d", "familia", "metodo", "modo", "t_ms", "us_por_token", "gflop", "flop_por_token", "mem_MiB", "r", "rw", "error"]
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in keys})

# ---- resumen: tiempos y cocientes
lines = [f"Costo en {device} (N={N} cabezas, L={L}, C={C}, torch threads=2).  t en ms (mediana).", ""]
for name in FAMS:
    lines.append(name)
    for d in DS:
        rr = [r for r in rows if r["familia"] == name and r["d"] == d]
        base = {(r["metodo"], r["modo"]): r for r in rr}
        g = base.get(("chunk generico", "fp32"))
        parts = []
        for r in rr:
            s = f"{r['metodo']}[{r['modo']}]={r['t_ms']}ms"
            if device == "cpu" and r.get("gflop") != "":
                s += f"/{r['gflop']}GF/{r['mem_MiB']}MiB"
            parts.append(s)
        lines.append(f"  d={d:3d}: " + "; ".join(parts))
        if g:
            sc = base.get(("scan denso dxd", "fp32"))
            sq = base.get(("secuencial", "fp32"))
            hd = [r for r in rr if r["metodo"].startswith("a mano") and r["modo"] == "fp32"]
            msg = []
            if sc and sc["t_ms"] == sc["t_ms"]:
                msg.append(f"scan/gen={sc['t_ms'] / g['t_ms']:.1f}x")
            if sq:
                msg.append(f"seq/gen={sq['t_ms'] / g['t_ms']:.1f}x")
            if hd:
                msg.append(f"vel. gen relativa a mano={hd[0]['t_ms'] / g['t_ms']:.2f}x")
            lines.append("         " + ", ".join(msg))
    lines.append("")
lines.append(f"tiempo total {time.time() - t0:.1f}s")
txt = "\n".join(lines)
print(txt)
open(out_csv.replace(".csv", ".txt"), "w").write(txt + "\n")
