"""C: forma por chunks con GEMMs para transiciones 'columna-monomiales' (PD-SSM: P columna one-hot x diag),
SIN pedir invertibilidad, por descomposicion en dos niveles (sub-chunks), como el chunking secundario de GLA.

Convencion fila (la del piloto): S_t = S_{t-1} A_t + v_t k_t^T,  o_t = S_t q_t,  S en R^{dv x d}.
A = P_f diag(a):  A[i,j] = a[j] [i = f(j)].  Producto cerrado: (f1,a1)(f2,a2) = (f1[f2], a1[f2]*a2).
Identidad clave (solo asociatividad): para s en el sub-chunk a < b que contiene a t,
  k_s^T M(s,t] q_t = (k_s^T M(s,e_a]) . M(e_a, e_{b-1}] . (M(e_{b-1}, t] q_t)
  => bloque (a,b) de puntajes = X_a (N_ab Y_b): una aplicacion monomial (O(c d)) + un GEMM c x d x c.
"""
import sys
import torch

torch.set_default_dtype(torch.float64)
CNT = {"gemm": 0, "other": 0}


def mm(A, B):
    CNT["gemm"] += 2 * A.shape[0] * A.shape[1] * B.shape[1]
    return A @ B


def compose(m1, m2):
    f1, a1 = m1; f2, a2 = m2
    CNT["other"] += 2 * f1.numel()
    return f1[f2], a1[f2] * a2


def ident(d):
    return torch.arange(d), torch.ones(d)


def row_apply(R, m):        # R (n x d) -> R M
    f, a = m
    CNT["other"] += 2 * R.numel()
    return R[:, f] * a


def col_apply(m, Y):        # M Y, Y (d x n): scatter-add
    f, a = m
    CNT["other"] += 2 * Y.numel()
    out = torch.zeros_like(Y)
    return out.index_add_(0, f, a[:, None] * Y)


def sequential(f, a, K, V, Q, S0):
    S = S0.clone(); outs = []
    for t in range(K.shape[0]):
        S = row_apply(S, (f[t], a[t])) + torch.outer(V[t], K[t])
        outs.append(S @ Q[t])
    return torch.stack(outs), S


def chunk_two_level(f, a, K, V, Q, S0, c):
    C, d = K.shape; nb = C // c
    A = [(f[t], a[t]) for t in range(C)]
    # prefijos y sufijos dentro de cada sub-chunk, y producto de cada sub-chunk
    X = torch.zeros(C, d); Y = torch.zeros(d, C); Msub = []
    for b in range(nb):
        lo, hi = b * c, (b + 1) * c
        suf = ident(d)
        for s in range(hi - 1, lo - 1, -1):          # suf = M(s, e_b]
            X[s] = row_apply(K[s:s+1], suf)[0]
            suf = compose(A[s], suf)
        Msub.append(suf)                              # = A_lo ... A_{hi-1}
        pre = ident(d)
        for t in range(lo, hi):                       # pre = M(e_{b-1}, t]
            pre = compose(pre, A[t])
            Y[:, t:t+1] = col_apply(pre, Q[t][:, None])
    Sc = torch.zeros(C, C)
    for a_ in range(nb):
        N = ident(d)
        for b in range(a_ + 1, nb):
            if b > a_ + 1:
                N = compose(N, Msub[b - 1])
            Z = col_apply(N, Y[:, b*c:(b+1)*c])
            Sc[b*c:(b+1)*c, a_*c:(a_+1)*c] = mm(X[a_*c:(a_+1)*c], Z).T
    for b in range(nb):                               # bloques diagonales: por pares (no GEMM)
        lo = b * c
        for s in range(lo, lo + c):
            r = K[s:s+1]
            for t in range(s, lo + c):
                if t > s:
                    r = row_apply(r, A[t])
                CNT["other"] += 2 * d
                Sc[t, s] = (r[0] * Q[t]).sum()
    O = mm(Sc, V)                                     # C x dv
    G = ident(d); W = torch.zeros(d, C)
    for t in range(C):
        G = compose(G, A[t]); W[:, t:t+1] = col_apply(G, Q[t][:, None])
    O = O + mm(S0, W).T
    suf = ident(d); Xp = torch.zeros(C, d)
    for s in range(C - 1, -1, -1):
        Xp[s] = row_apply(K[s:s+1], suf)[0]; suf = compose(A[s], suf)
    S_end = row_apply(S0, G) + mm(V.T, Xp)
    return O, S_end


def run(L=512, d=32, dv=32, C=64, c=8, zero_frac=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = torch.randint(0, d, (L, d), generator=g)                     # funciones NO inyectivas
    a = torch.empty(L, d).uniform_(-1, 1, generator=g)
    if zero_frac:
        a[torch.rand(L, d, generator=g) < zero_frac] = 0.0            # compuertas exactamente 0
    K = torch.randn(L, d, generator=g) / d**0.5; Q = torch.randn(L, d, generator=g) / d**0.5
    V = torch.randn(L, dv, generator=g)
    S0 = torch.zeros(dv, d)
    o_ref, S_ref = sequential(f, a, K, V, Q, S0)
    for k in CNT: CNT[k] = 0
    S = S0; outs = []
    for ch in range(L // C):
        sl = slice(ch * C, (ch + 1) * C)
        O, S = chunk_two_level(f[sl], a[sl], K[sl], V[sl], Q[sl], S, c)
        outs.append(O)
    o = torch.cat(outs)
    err = float((o - o_ref).abs().max() / o_ref.abs().max())
    errS = float((S - S_ref).abs().max() / S_ref.abs().max())
    seq_ops = 6 * dv * d * L
    return err, errS, dict(CNT), seq_ops, bool(torch.isfinite(o).all())


if __name__ == "__main__":
    print("PD-SSM columna-monomial (funciones no inyectivas, a in [-1,1]); fp64; L=512, d=dv=32, C=64")
    for c in [4, 8, 16, 32]:
        err, errS, cnt, seq, fin = run(c=c)
        tot = cnt["gemm"] + cnt["other"]
        print(f"  sub-chunk c={c:2d}: err salida={err:.1e}, err estado={errS:.1e}, finito={fin} | "
              f"ops GEMM={cnt['gemm']/512:.0f}/token, otras={cnt['other']/512:.0f}/token, fraccion no-GEMM={cnt['other']/tot:.3f} | secuencial={seq/512:.0f}/token")
    err, errS, cnt, seq, fin = run(c=8, zero_frac=0.3)
    print(f"  con 30% de compuertas exactamente 0 (c=8): err salida={err:.1e}, finito={fin}  (no hay log ni division: no hay NaN)")
    # dependencia de C con d fijo (fraccion no-GEMM ~ 1/(2c) + c/(2C) relativa)
    print("  barrido C (d=dv=64, c=sqrt(C) aprox.):")
    for C, c in [(32, 4), (64, 8), (128, 8), (128, 16)]:
        err, errS, cnt, seq, fin = run(L=2*C if C > 64 else 256, d=64, dv=64, C=C, c=c)
        tot = cnt["gemm"] + cnt["other"]
        print(f"    C={C:3d}, c={c:2d}: err={err:.1e}, fraccion no-GEMM={cnt['other']/tot:.3f}, ops/token GEMM+otras={tot/(2*C if C>64 else 256):.0f} vs secuencial {6*64*64}")
