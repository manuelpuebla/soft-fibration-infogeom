"""c2: forma por chunks de PD-SSM (columna-monomial, f no inyectiva).
(a) Re-cuenta el esquema de dos niveles de p1 con la regla de A3 de p1: un GEMM cuenta como W_g
    solo si sus tres dimensiones son >= m0 = 16; si no, va a W_o.
(b) Esquema jerarquico (semiseparable, binario): el bloque fuera de la diagonal entre dos hermanos
    es X_L Y_R sin transformacion intermedia; el re-referenciado cuesta O(n d) por nivel.
    Exactitud contra la recurrencia y censo W_g / W_o con la misma regla.
Convencion de p1: S_t = S_{t-1} A_t + v_t k_t^T, o_t = S_t q_t, A = P_f diag(a).
"""
import importlib.util, sys
import torch
torch.set_default_dtype(torch.float64)
M0 = 16
P1 = '/private/tmp/claude-501/s/407049703035/scratchpad/monoides/p1/c_monomial_chunk.py'
spec = importlib.util.spec_from_file_location('p1c', P1); p1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p1)

SHAPES = []
_orig_mm = p1.mm
def mm_rec(A, B):
    SHAPES.append((A.shape[0], A.shape[1], B.shape[1]))
    return _orig_mm(A, B)
p1.mm = mm_rec

def census(shapes, other):
    wg = sum(2*m*k*n for (m, k, n) in shapes if min(m, k, n) >= M0)
    small = sum(2*m*k*n for (m, k, n) in shapes if min(m, k, n) < M0)
    wo = other + small
    return wg, wo

# ---------------- (a) dos niveles de p1, recontado ----------------
print('(a) esquema de dos niveles de p1, recontado con la regla de A3 (GEMM con alguna dim < 16 -> W_o)')
for (L, d, C, c) in [(512, 32, 64, 4), (512, 32, 64, 8), (512, 32, 64, 16), (512, 32, 64, 32), (256, 64, 128, 16)]:
    SHAPES.clear()
    err, errS, cnt, seq, fin = p1.run(L=L, d=d, dv=d, C=C, c=c)
    wg, wo = census(SHAPES, cnt['other'])
    tot = cnt['gemm'] + cnt['other']
    print(f'  d={d} C={C} c={c:2d}: err={err:.1e} | fraccion no-GEMM segun p1={cnt["other"]/tot:.3f} | con regla m0=16: W_o/(W_g+W_o)={wo/(wg+wo):.3f}, 15*W_o/W_g={15*wo/max(wg,1):.2f}')

# ---------------- (b) jerarquico ----------------
CNT = {'other': 0}
def compose(m1, m2):
    f1, a1 = m1; f2, a2 = m2; CNT['other'] += 2*f1.numel(); return f1[f2], a1[f2]*a2
def ident(d): return torch.arange(d), torch.ones(d)
def row_apply(R, m):
    f, a = m; CNT['other'] += 2*R.numel(); return R[:, f]*a
def col_apply(m, Y):
    f, a = m; CNT['other'] += 2*Y.numel(); out = torch.zeros_like(Y); return out.index_add_(0, f, a[:, None]*Y)
def mm(A, B):
    SHAPES.append((A.shape[0], A.shape[1], B.shape[1])); return A @ B

def rec(A, K, Q, lo, hi, Sc, leaf):
    """devuelve X (rows k_s^T M(s,hi-1]), Y (cols M(lo-1,t] q_t), Mblk; llena Sc[lo:hi, lo:hi]."""
    n = hi - lo; d = K.shape[1]
    if n <= leaf:
        X = torch.zeros(n, d); Y = torch.zeros(d, n)
        suf = ident(d)
        for s in range(hi-1, lo-1, -1):
            X[s-lo] = row_apply(K[s:s+1], suf)[0]; suf = compose(A[s], suf)
        pre = ident(d)
        for t in range(lo, hi):
            pre = compose(pre, A[t]); Y[:, t-lo:t-lo+1] = col_apply(pre, Q[t][:, None])
        for s in range(lo, hi):           # diagonal de la hoja: por pares
            r = K[s:s+1]
            for t in range(s, hi):
                if t > s: r = row_apply(r, A[t])
                CNT['other'] += 2*d; Sc[t, s] = (r[0]*Q[t]).sum()
        return X, Y, suf
    mid = lo + n//2
    XL, YL, ML = rec(A, K, Q, lo, mid, Sc, leaf)
    XR, YR, MR = rec(A, K, Q, mid, hi, Sc, leaf)
    Sc[mid:hi, lo:mid] = mm(XL, YR).T                    # bloque fuera de la diagonal: un GEMM
    X = torch.cat([row_apply(XL, MR), XR], 0)              # re-referenciar filas de L al final del bloque
    Y = torch.cat([YL, col_apply(ML, YR)], 1)              # re-referenciar columnas de R al inicio
    return X, Y, compose(ML, MR)

def chunk_hier(f, a, K, V, Q, S0, leaf):
    C, d = K.shape
    A = [(f[t], a[t]) for t in range(C)]
    Sc = torch.zeros(C, C)
    X, Y, G = rec(A, K, Q, 0, C, Sc, leaf)
    O = mm(Sc, V)
    O = O + mm(S0, Y).T                                    # Y = M(-1,t] q_t: prefijo desde el inicio del chunk
    S_end = row_apply(S0, G) + mm(V.T, X)                  # X = k_s^T M(s, C-1]
    return O, S_end

def run_hier(L, d, C, leaf, zero_frac=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = torch.randint(0, d, (L, d), generator=g)
    a = torch.empty(L, d).uniform_(-1, 1, generator=g)
    if zero_frac: a[torch.rand(L, d, generator=g) < zero_frac] = 0.0
    K = torch.randn(L, d, generator=g)/d**0.5; Q = torch.randn(L, d, generator=g)/d**0.5; V = torch.randn(L, d, generator=g)
    S0 = torch.zeros(d, d)
    o_ref, S_ref = p1.sequential(f, a, K, V, Q, S0)
    SHAPES.clear(); CNT['other'] = 0
    S = S0; outs = []
    for ch in range(L//C):
        sl = slice(ch*C, (ch+1)*C)
        O, S = chunk_hier(f[sl], a[sl], K[sl], V[sl], Q[sl], S, leaf); outs.append(O)
    o = torch.cat(outs)
    err = float((o-o_ref).abs().max()/o_ref.abs().max()); errS = float((S-S_ref).abs().max()/S_ref.abs().max())
    wg, wo = census(SHAPES, CNT['other'])
    return err, errS, wg/L, wo/L

print('\n(b) esquema jerarquico (hojas de tamano leaf por pares; GEMMs de bloques hermanos), d=dv')
print('    secuencial = 6 d dv por token')
for (L, d, C, leaf) in [(512, 32, 64, 32), (512, 64, 128, 32), (512, 64, 256, 32), (1024, 64, 512, 32), (1024, 64, 512, 16), (2048, 64, 1024, 32)]:
    err, errS, wg, wo = run_hier(L, d, C, leaf)
    print(f'  d={d} C={C:4d} hoja={leaf}: err salida={err:.1e} estado={errS:.1e} | W_g={wg:.0f}/tok W_o={wo:.0f}/tok | W_o/(W_g+W_o)={wo/(wg+wo):.3f} | 15*W_o/W_g={15*wo/wg:.2f} | total/secuencial={(wg+wo)/(6*d*d):.1f}')
err, errS, wg, wo = run_hier(512, 32, 128, 32, zero_frac=0.3)
print(f'  con 30% de compuertas en 0 (d=32, C=128): err={err:.1e}')
