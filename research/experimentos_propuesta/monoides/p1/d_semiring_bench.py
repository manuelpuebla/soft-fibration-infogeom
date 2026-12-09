"""D: costo de 'matmul' en semianillos no estandar en esta Mac (CPU, MPS). NO predice H100.
(a) (+,x) GEMM vs (max,+) por difusion+reduccion (sin tensor cores) en CPU y MPS.
(b) (max,+) aproximado por (LSE_beta,+) via GEMM en carta exponencial con desplazamiento por fila/columna:
    max <= LSE_beta <= max + log(n)/beta ; subdesborde si beta*(m_i + n_j - max_k(a_ik+b_kj)) > ~87 (fp32).
"""
import time
import torch

torch.manual_seed(0)


def bench(fn, sync, reps=5):
    fn(); sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t0)
    ts.sort(); return ts[len(ts) // 2]


def maxplus(A, B, blk=64):
    out = torch.empty(A.shape[0], B.shape[1], device=A.device, dtype=A.dtype)
    for i in range(0, A.shape[0], blk):
        out[i:i+blk] = (A[i:i+blk, :, None] + B[None, :, :]).amax(1)
    return out


def lse_gemm(A, B, beta):
    m = A.amax(1, keepdim=True); n_ = B.amax(0, keepdim=True)
    G = torch.exp(beta * (A - m)) @ torch.exp(beta * (B - n_))
    return torch.log(G) / beta + m + n_


if __name__ == "__main__":
    devs = [("cpu", lambda: None)]
    if torch.backends.mps.is_available():
        devs.append(("mps", torch.mps.synchronize))
    print("(a) tiempo mediano [ms] y throughput efectivo (2n^3 'ops'/t) ")
    for dev, sync in devs:
        for n in [128, 256, 512]:
            A = torch.randn(n, n, device=dev); B = torch.randn(n, n, device=dev)
            tg = bench(lambda: A @ B, sync)
            tm = bench(lambda: maxplus(A, B), sync)
            line = f"  {dev} n={n}: GEMM fp32 {tg*1e3:7.3f} ms ({2*n**3/tg/1e9:6.1f} GF/s) | (max,+) {tm*1e3:8.3f} ms ({2*n**3/tm/1e9:6.1f} G/s) | cociente {tm/tg:6.1f}x"
            if dev == "mps":
                Ah, Bh = A.half(), B.half()
                th = bench(lambda: Ah @ Bh, sync)
                line += f" | GEMM fp16 {th*1e3:.3f} ms"
            print(line)

    print("\n(b) (max,+) via LSE_beta con GEMM fp32 (CPU), n=64, entradas ~ U(0, R)")
    n = 64
    for R in [1.0, 10.0, 100.0]:
        A = torch.rand(n, n) * R; B = torch.rand(n, n) * R
        exact = maxplus(A, B)
        row = []
        for beta in [1.0, 10.0, 100.0, 1000.0]:
            approx = lse_gemm(A, B, beta)
            fin = torch.isfinite(approx)
            err = (approx - exact)[fin].abs().max().item() if fin.any() else float('nan')
            row.append(f"beta={beta:g}: err={err:.2e} no-finitos={int((~fin).sum())}")
        print(f"  R={R:g}: " + " | ".join(row) + f"  (cota log(n)/beta con beta=10: {torch.log(torch.tensor(float(n))).item()/10:.3f})")
