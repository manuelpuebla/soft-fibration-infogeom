"""Piloto 3: autómata probabilistico (tipo HMM, n=12 estados, |A|=3) con estructura
agrupable plantada (K=3 bloques, agrupabilidad ordinaria exacta) + ruido logit sigma.
Compara, a la misma dimension:
  (S) fibracion suave: k-means de Bregman-KL sobre firmas (a, clase destino) iterado
      hasta estabilizar (coloreo balanceado suave), cociente con centroide m pesado por
      ocupacion -> PFA de K estados (valido: estocastico).
  (O) la particion plantada (oraculo), mismo cociente.
  (E) coloreo balanceado exacto (Velarde) sobre el modelo ruidoso.
  (T) truncacion espectral del Hankel a rango r (construccion espectral estandar) -> WFA.
Metricas sobre todas las palabras de largo <= LE:
  KLnext = sum_{|w|<LE} f(w) KL(p(.|w) || phat(.|w)) / LE  (phat recortado si hay negativos)
  L2     = sqrt(sum_{|w|<=LE} (f - fhat)^2)
  y chequeo de la cota probada: sum_{u,v en bloque}(f-fhat)^2 >= sum_{k>r} sigma_k(H)^2.
"""
import itertools, numpy as np, sys, time
K_TRUE, N, A = 3, 12, 3
LH, LE = 3, 6
EPS = 1e-12

def words(L):
    out = [()]
    for l in range(1, L + 1):
        out += list(itertools.product(range(A), repeat=l))
    return out
WP = words(LH); WE = words(LE)

def make_model(sigma, seed):
    g = np.random.default_rng(seed)
    c = np.repeat(np.arange(K_TRUE), N // K_TRUE)
    Tbar = g.dirichlet(np.ones(A * K_TRUE) * 0.5, size=K_TRUE).reshape(K_TRUE, A, K_TRUE)  # [b,a,b']
    T = np.zeros((A, N, N))
    for i in range(N):
        for bp in range(K_TRUE):
            idx = np.where(c == bp)[0]
            D = g.dirichlet(np.ones(len(idx)))
            for a in range(A):
                T[a, i, idx] = Tbar[c[i], a, bp] * D
    if sigma > 0:
        T = T * np.exp(sigma * g.standard_normal(T.shape))
        T = T / T.sum(axis=(0, 2))[None, :, None]
    alpha = g.dirichlet(np.ones(N))
    return alpha, T, c

def fval(alpha, T, w, beta=None):
    v = alpha.copy()
    for x in w:
        v = v @ T[x]
    return v.sum() if beta is None else v @ beta

def evaluate(f_true, f_hat):
    """f_true, f_hat: dicts palabra->valor sobre WE (y extensiones de largo LE)."""
    kl = 0.0; neg = 0; tot = 0
    for w in WE:
        if len(w) >= LE: continue
        p = np.array([f_true[w + (a,)] for a in range(A)]); p = p / p.sum()
        q = np.array([f_hat[w + (a,)] for a in range(A)])
        neg += (q <= 0).sum(); tot += A
        q = np.maximum(q, 1e-9); q = q / q.sum()
        kl += f_true[w] * np.sum(p * np.log(p / q))
    l2 = np.sqrt(sum((f_true[w] - f_hat[w]) ** 2 for w in WE))
    return kl / LE, l2, neg / tot

def hankel_block_err(f_true_fn, f_hat_fn):
    return sum((f_true_fn(u + v) - f_hat_fn(u + v)) ** 2 for u in WP for v in WP)

def occupation(alpha, T, L=LE):
    P = T.sum(0); v = alpha.copy(); occ = np.zeros(N)
    for _ in range(L):
        occ += v; v = v @ P
    return occ

def quotient(alpha, T, c, K, w):
    Th = np.zeros((A, K, K)); ah = np.zeros(K)
    for b in range(K):
        idx = np.where(c == b)[0]
        if len(idx) == 0: continue
        ah[b] = alpha[idx].sum()
        ww = w[idx] / w[idx].sum()
        for bp in range(K):
            jdx = np.where(c == bp)[0]
            Th[:, b, bp] = np.einsum('i,aij->a', ww, T[:, idx][:, :, jdx])
    return ah, Th

def kl_rows(S, M):
    S = np.maximum(S, EPS); M = np.maximum(M, EPS)
    return (S[:, None, :] * (np.log(S[:, None, :]) - np.log(M[None, :, :]))).sum(-1)

def soft_fibration(T, K, w, g, restarts=8, iters=30):
    best = None
    for r in range(restarts):
        c = g.integers(0, K, N)
        for it in range(iters):
            # firma respecto de la particion actual: (a, clase destino)
            S = np.stack([np.stack([T[:, i, c == bp].sum(1) for bp in range(K)], 1).ravel() for i in range(N)])
            M = np.stack([(w[c == b, None] * S[c == b]).sum(0) / w[c == b].sum() if (c == b).any() else S[g.integers(N)] for b in range(K)])
            D = kl_rows(S, M)
            cn = D.argmin(1)
            if (cn == c).all(): break
            c = cn
        S = np.stack([np.stack([T[:, i, c == bp].sum(1) for bp in range(K)], 1).ravel() for i in range(N)])
        M = np.stack([(w[c == b, None] * S[c == b]).sum(0) / max(w[c == b].sum(), EPS) for b in range(K)])
        within = sum(w[i] * kl_rows(S[i:i + 1], M[c[i]:c[i] + 1])[0, 0] for i in range(N))
        if best is None or within < best[0]:
            best = (within, c.copy())
    # renumerar clases no vacias
    c = best[1]; u = {x: i for i, x in enumerate(sorted(set(c)))}
    return np.array([u[x] for x in c]), len(u)

def exact_balanced(T, alpha):
    # coloreo balanceado exacto ponderado (sumas por clase iguales, redondeo 1e-12)
    c = np.zeros(N, int)
    while True:
        K = c.max() + 1
        sig = [tuple(np.round(np.stack([T[:, i, c == bp].sum(1) for bp in range(K)], 1).ravel(), 12)) + (c[i],) for i in range(N)]
        m = {}; cn = np.array([m.setdefault(s, len(m)) for s in sig])
        if cn.max() == c.max(): return cn
        c = cn

def spectral(fdict_fn, r):
    H = np.array([[fdict_fn(u + v) for v in WP] for u in WP])
    Ha = [np.array([[fdict_fn(u + (a,) + v) for v in WP] for u in WP]) for a in range(A)]
    U, s, Vt = np.linalg.svd(H); V = Vt[:r].T
    F = H @ V; Fp = np.linalg.pinv(F)
    As = [Fp @ Ha[a] @ V for a in range(A)]
    a0 = H[0] @ V; ainf = Fp @ H[:, 0]
    def fh(w):
        v = a0.copy()
        for x in w: v = v @ As[x]
        return v @ ainf
    return fh, s

def run(sigma, seed, dims=range(1, 9)):
    alpha, T, ctrue = make_model(sigma, seed)
    g = np.random.default_rng(1000 + seed)
    allw = set(WE) | {w + (a,) for w in WE if len(w) < LE for a in range(A)}
    ft = {w: fval(alpha, T, w) for w in allw}
    ftf = lambda w: fval(alpha, T, w)
    occ = occupation(alpha, T)
    H = np.array([[ftf(u + v) for v in WP] for u in WP])
    s = np.linalg.svd(H, compute_uv=False)
    res = {'sv': s[:10] / s[0]}
    ce = exact_balanced(T, alpha); res['exact_K'] = ce.max() + 1
    for r in dims:
        fh, _ = spectral(ftf, r)
        fhd = {w: fh(w) for w in allw}
        kl, l2, neg = evaluate(ft, fhd)
        hb = hankel_block_err(ftf, fh); tail = (s[r:] ** 2).sum()
        res[('T', r)] = (kl, l2, neg, hb, tail)
        c, Kc = soft_fibration(T, r, occ, g)
        ah, Th = quotient(alpha, T, c, Kc, occ)
        fs = lambda w, ah=ah, Th=Th: fval(ah, Th, w)
        fsd = {w: fs(w) for w in allw}
        kl, l2, neg = evaluate(ft, fsd)
        hb = hankel_block_err(ftf, fs)
        res[('S', r)] = (kl, l2, neg, hb, tail, Kc)
    ah, Th = quotient(alpha, T, ctrue, K_TRUE, occ)
    fo = lambda w: fval(ah, Th, w)
    kl, l2, neg = evaluate(ft, {w: fo(w) for w in allw})
    res[('O', K_TRUE)] = (kl, l2, neg, hankel_block_err(ftf, fo), (s[K_TRUE:] ** 2).sum())
    return res

if __name__ == '__main__':
    t0 = time.time()
    seeds = range(5); dims = list(range(1, 9))
    for sigma in (0.0, 0.1, 0.3, 1.0):
        R = [run(sigma, sd, dims) for sd in seeds]
        print(f'\n===== sigma={sigma}  (5 semillas; medias)  t={time.time()-t0:.0f}s')
        print('  sv(H)/sv1 [:8] (semilla 0):', ' '.join(f'{x:.2e}' for x in R[0]['sv'][:8]))
        print('  clases del coloreo exacto (Velarde) sobre el modelo ruidoso:', [r['exact_K'] for r in R])
        print('   r | KLnext espectral  KLnext suave | L2 espectral  L2 suave | frac.neg esp | cota: errHankel >= cola (esp / suave) | K efectivo suave')
        viol = 0
        for r in dims:
            T_ = np.array([x[('T', r)] for x in R]); S_ = np.array([x[('S', r)][:5] for x in R])
            Ke = [x[('S', r)][5] for x in R]
            viol += int((T_[:, 3] < T_[:, 4] * (1 - 1e-9) - 1e-18).sum() + (S_[:, 3] < S_[:, 4] * (1 - 1e-9) - 1e-18).sum())
            print(f'  {r:2d} | {T_[:,0].mean():.3e}  {S_[:,0].mean():.3e} | {T_[:,1].mean():.2e}  {S_[:,1].mean():.2e} | {T_[:,2].mean():.3f} | '
                  f'{T_[:,3].mean():.2e}>={T_[:,4].mean():.2e} / {S_[:,3].mean():.2e}>={S_[:,4].mean():.2e} | {Ke}')
        O_ = np.array([x[('O', K_TRUE)] for x in R])
        print(f'  oraculo K=3: KLnext={O_[:,0].mean():.3e} L2={O_[:,1].mean():.2e}')
        print('  violaciones de la cota (deben ser 0):', viol)
        # misma calidad: menor r espectral con KL <= KL suave en K=3, y viceversa
        for sd, x in enumerate(R):
            ks = x[('S', 3)][0]
            rr = next((r for r in dims if x[('T', r)][0] <= ks), None)
            kt = x[('T', 3)][0]
            kk = next((r for r in dims if x[('S', r)][0] <= kt), None)
            print(f'   semilla {sd}: KL suave(K=3)={ks:.2e} -> r espectral minimo que lo iguala={rr}; KL espectral(r=3)={kt:.2e} -> K suave minimo={kk}')
    print(f'\ntiempo total {time.time()-t0:.0f}s')
