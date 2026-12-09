"""c6: piloto 3 de p3. La fibracion suave usa k-means de Bregman con 8 reinicios (heuristica).
Pregunta: la derrota frente a la truncacion espectral, ¿es de la clase (particiones) o de la heuristica?
Se busca por fuerza bruta la MEJOR particion de los 12 estados en K=2 (2047) y K=3 (86526) bloques,
con el mismo cociente (pesos de ocupacion) y la misma metrica (KLnext de p3), y se compara con la
espectral de rango r=K y con la suave de p3.
"""
import importlib.util, sys, time, numpy as np
P = '/private/tmp/claude-501/s/407049703035/scratchpad/monoides/p3/pilot3_soft_vs_spectral.py'
spec = importlib.util.spec_from_file_location('p3', P); p3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p3)
A, N, LE = p3.A, p3.N, p3.LE

def levels_pfa(alpha, T):
    """f(w) para todas las palabras por nivel, orden itertools.product. Devuelve lista de arrays (A^l,)."""
    V = alpha[None, :]; out = [V.sum(1)]
    for l in range(LE):
        V = np.einsum('wi,aij->waj', V, T).reshape(-1, T.shape[1])
        out.append(V.sum(1))
    return out

def levels_wfa(a0, As, ainf):
    V = a0[None, :]; out = [V @ ainf]
    As = np.stack(As)
    for l in range(LE):
        V = np.einsum('wi,aij->waj', V, As).reshape(-1, As.shape[1])
        out.append(V @ ainf)
    return out

def klnext(ft, fh):
    kl = 0.0
    for l in range(LE):
        p = ft[l + 1].reshape(-1, A); p = p / p.sum(1, keepdims=True)
        q = np.maximum(fh[l + 1].reshape(-1, A), 1e-9); q = q / q.sum(1, keepdims=True)
        kl += np.sum(ft[l] * np.sum(p * np.log(p / q), 1))
    return kl / LE

def quotient_fast(alpha, T, c, K, w):
    X = np.zeros((N, K)); X[np.arange(N), c] = 1.0
    R = T @ X                                   # (A, N, K): masa hacia cada bloque destino
    Wb = X.T @ w
    Th = np.einsum('ib,i,aik->abk', X, w, R) / Wb[None, :, None]
    return alpha @ X, Th

def partitions(n, K):
    """cadenas de crecimiento restringido con exactamente K bloques."""
    a = [0] * n
    def rec(i, m):
        if i == n:
            if m == K: yield list(a)
            return
        for v in range(min(m + 1, K)):
            if n - i - 1 < K - max(m, v + 1): continue
            a[i] = v
            yield from rec(i + 1, max(m, v + 1))
    yield from rec(1, 1)

seeds = [0, 1, 2]
for sigma in [0.0, 0.1, 0.3]:
    for seed in seeds:
        alpha, T, ctrue = p3.make_model(sigma, seed)
        occ = p3.occupation(alpha, T)
        ft = levels_pfa(alpha, T)
        ftf = lambda w: p3.fval(alpha, T, w)
        line = f'sigma={sigma} semilla={seed}:'
        for K in [2, 3]:
            t0 = time.time()
            best = (np.inf, None)
            for c in partitions(N, K):
                c = np.array(c)
                ah, Th = quotient_fast(alpha, T, c, K, occ)
                v = klnext(ft, levels_pfa(ah, Th))
                if v < best[0]: best = (v, c)
            fh, _ = p3.spectral(ftf, K)
            # reconstruir la WFA espectral (mismo codigo que p3.spectral) para evaluarla vectorizada
            H = np.array([[ftf(u + v) for v in p3.WP] for u in p3.WP])
            Ha = [np.array([[ftf(u + (a,) + v) for v in p3.WP] for u in p3.WP]) for a in range(A)]
            Uu, s, Vt = np.linalg.svd(H); Vv = Vt[:K].T; F = H @ Vv; Fp = np.linalg.pinv(F)
            As = [Fp @ Ha[a] @ Vv for a in range(A)]; a0 = H[0] @ Vv; ainf = Fp @ H[:, 0]
            kl_spec = klnext(ft, levels_wfa(a0, As, ainf))
            g = np.random.default_rng(1000 + seed)
            cs, Kc = p3.soft_fibration(T, K, occ, g)
            ah, Th = quotient_fast(alpha, T, cs, Kc, occ)
            kl_soft = klnext(ft, levels_pfa(ah, Th))
            line += f' | K={K}: mejor particion {best[0]:.2e}, suave(p3) {kl_soft:.2e}, espectral r={K} {kl_spec:.2e} ({time.time()-t0:.0f}s)'
        print(line, flush=True)

# chequeo cruzado del evaluador vectorizado contra p3.evaluate (una sola vez)
alpha, T, ctrue = p3.make_model(0.1, 0)
occ = p3.occupation(alpha, T)
ah, Th = p3.quotient(alpha, T, ctrue, 3, occ)
allw = set(p3.WE) | {w + (a,) for w in p3.WE if len(w) < LE for a in range(A)}
ft_d = {w: p3.fval(alpha, T, w) for w in allw}; fs_d = {w: p3.fval(ah, Th, w) for w in allw}
kl_p3, _, _ = p3.evaluate(ft_d, fs_d)
print(f'chequeo evaluador: p3.evaluate={kl_p3:.6e} vectorizado={klnext(levels_pfa(alpha, T), levels_pfa(ah, Th)):.6e}')
