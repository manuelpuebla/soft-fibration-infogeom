"""Re-cuenta del censo de P1 (c_monomial_chunk.py) separando GEMMs por forma.
A3 de P1 exige las tres dimensiones >= m0 (~16) para contar como GEMM de tensor core.
Ademas calcula kappa_o*W_o/W_g con kappa_o en {1, 4, 15} y separa W_o en gather/scatter vs pares diagonales."""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("cm", "/private/tmp/claude-501/s/407049703035/scratchpad/monoides/p1/c_monomial_chunk.py")
cm = importlib.util.module_from_spec(spec); spec.loader.exec_module(cm)
import torch
M0 = 16
SHAPES = {"big": 0, "small": 0}
def mm(A, B):
    m, k, n = A.shape[0], A.shape[1], B.shape[1]
    fl = 2 * m * k * n
    cm.CNT["gemm"] += fl
    SHAPES["big" if min(m, k, n) >= M0 else "small"] += fl
    return A @ B
cm.mm = mm
for (L, d, C, c) in [(512, 32, 64, 4), (512, 32, 64, 8), (512, 32, 64, 16), (512, 32, 64, 32),
                     (256, 64, 32, 4), (256, 64, 64, 8), (256, 64, 128, 8), (256, 64, 128, 16), (256, 128, 128, 16), (256, 128, 128, 32)]:
    for k in SHAPES: SHAPES[k] = 0
    err, errS, cnt, seq, fin = cm.run(L=L, d=d, dv=d, C=C, c=c)
    g, o = cnt["gemm"], cnt["other"]; tot = g + o
    big = SHAPES["big"]; small = SHAPES["small"]
    r = {ko: (ko * (o + small)) / max(big, 1) for ko in (1, 4, 15)}
    print(f"d={d:3d} C={C:3d} c={c:2d} err={err:.0e} | GEMM total {g/tot:.3f} | GEMM con min(m,k,n)>=16: {big/tot:.3f} | "
          f"kappa*(no-TC)/TC: k=1 {r[1]:.2f}, k=4 {r[4]:.2f}, k=15 {r[15]:.2f} | ops/token {tot/L:.0f} vs secuencial {6*d*d}")
