"""c4: chequeos sobre T1 de p2.
(i) El umbral de frac-lin no es una propiedad del formato: es ln(FLT_MAX) - ln(escala de |v||k| y de la suma).
    Se repite el barrido fino de p2 con K y V escalados por s en {1e-3, 1, 1e3}.
(ii) El NaN de log-sub con mu=30 (sin ceros explicitos) viene de calcular a = exp(-lam) en fp32 (underflow a 0)
    y despues log(a) = -inf. Una implementacion en log-espacio toma log a = -lam directo. Se compara.
(iii) Con ceros exactos (lam = inf), log-sub da NaN tambien con log-compuertas directas: eso si es 'restar el
    elemento sin inverso'.
"""
import importlib.util, numpy as np
P = '/private/tmp/claude-501/s/407049703035/scratchpad/monoides/p2/scripts/e1_scalar_gate.py'
spec = importlib.util.spec_from_file_location('e1', P); e1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1)
F32 = np.float32

def onset(scale, C=64, T=512, dk=16, dv=16, seed=7):
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((T, dk))/4; K = scale*rng.standard_normal((T, dk))/4; V = scale*rng.standard_normal((T, dv))
    first = None
    for Lam in np.arange(70.0, 110.01, 0.25):
        a = np.full(T, np.exp(-Lam/C))
        ref = e1.ref_rec(a, Q, K, V)
        o = e1.chunked(a, Q, K, V, C, 'frac-lin'); err, nf = e1.metrics(o, ref)
        if not np.isfinite(err) or err > 1e-2:
            first = Lam; break
    return first

print('(i) primer Lambda (paso 0.25) donde frac-lin da no finito o err>1e-2, C=64:')
for s in [1e-3, 1e-1, 1.0, 1e1, 1e3]:
    on = onset(s)
    print(f'   escala de K y V = {s:g}: umbral = {on}  (prediccion ~ 88.7 - 2 ln s = {88.72 - 2*np.log(s):.1f})')

def logsub_direct(lam, Q, K, V, C):
    """log-sub con log-compuertas dadas (x = -lam en fp32), sin pasar por a."""
    T, dk = K.shape; dv = V.shape[1]; n = T//C
    x = (-lam).astype(F32).reshape(n, C); Qr = Q.astype(F32).reshape(n, C, dk); Kr = K.astype(F32).reshape(n, C, dk); Vr = V.astype(F32).reshape(n, C, dv)
    tri = np.tril(np.ones((C, C), dtype=bool)); S = np.zeros((dv, dk), F32); out = np.empty((n, C, dv), F32)
    with np.errstate(all='ignore'):
        for j in range(n):
            L = np.cumsum(x[j])
            D = np.where(tri, np.exp(L[:, None] - L[None, :]), F32(0))
            A = D*(Qr[j] @ Kr[j].T)
            out[j] = A @ Vr[j] + (np.exp(L)[:, None]*Qr[j]) @ S.T
            S = np.exp(L[-1])*S + Vr[j].T @ (Kr[j]*np.exp(L[-1]-L)[:, None])
    return out.reshape(T, dv)

print('\n(ii)/(iii) mu=30, T=1024, d=16, 4 semillas: log-sub de p2 (log de a en fp32) vs log-sub con log-compuertas directas')
for zero in [0.0, 0.01]:
    for C in [16, 64, 256]:
        rp, rd, rs = [], [], []
        for seed in range(4):
            a, Q, K, V, lam = e1.make(1000*seed + 30000 + int(zero*1e4), 1024, 16, 16, 30.0, zero)
            ref = e1.ref_rec(a, Q, K, V)
            rp.append(e1.metrics(e1.chunked(a, Q, K, V, C, 'log-sub'), ref))
            rd.append(e1.metrics(logsub_direct(lam, Q, K, V, C), ref))
            rs.append(e1.metrics(e1.chunked(a, Q, K, V, C, 'seg-log'), ref))
        fmt = lambda r: f"err max={max(x[0] for x in r):.1e}, no-finito max={max(x[1] for x in r):.2f}"
        print(f'   ceros={zero}, C={C:3d}: log-sub(p2) {fmt(rp)} | log-sub directo {fmt(rd)} | seg-log {fmt(rs)}')
