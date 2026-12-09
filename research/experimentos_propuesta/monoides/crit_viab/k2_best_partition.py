"""Control del piloto 3 de P3: la brecha suave-vs-espectral, ¿es del optimizador (k-means KL) o de la clase (particiones)?
Busca la MEJOR particion que encuentre una busqueda codiciosa + movidas locales sobre el OBJETIVO DE EVALUACION
(KLnext del cociente con centroide m pesado por ocupacion: la misma construccion de P3). Es una cota optimista para
cualquier fibracion suave con ese cociente. Compara contra la espectral (r=K) y la suave de P3."""
import importlib.util, numpy as np, time, itertools
spec = importlib.util.spec_from_file_location("p3", "/private/tmp/claude-501/s/407049703035/scratchpad/monoides/p3/pilot3_soft_vs_spectral.py")
p3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p3)
N, A, LE = p3.N, p3.A, p3.LE

def kl_of_partition(alpha, T, c, occ, ft, allw):
    K = c.max() + 1
    ah, Th = p3.quotient(alpha, T, c, K, occ)
    fd = {w: p3.fval(ah, Th, w) for w in allw}
    return p3.evaluate(ft, fd)[0]

def relabel(c):
    u = {x: i for i, x in enumerate(dict.fromkeys(c))}
    return np.array([u[x] for x in c])

def best_partitions(alpha, T, occ, ft, allw, targets):
    c = np.arange(N); best = {}
    cache = {}
    def ev(cc):
        key = tuple(relabel(cc))
        if key not in cache: cache[key] = kl_of_partition(alpha, T, relabel(cc), occ, ft, allw)
        return cache[key]
    for K in range(N, 0, -1):
        if K in targets:
            # pulido con movidas de un nodo (manteniendo K clases)
            cur = ev(c); improved = True
            while improved:
                improved = False
                for i in range(N):
                    for b in range(K):
                        if b == c[i]: continue
                        cn = c.copy(); cn[i] = b
                        if len(set(cn)) < K: continue
                        v = ev(cn)
                        if v < cur - 1e-15: c, cur, improved = relabel(cn), v, True
            best[K] = (cur, c.copy())
        if K == 1: break
        # fusion codiciosa del par que menos KL agrega
        cand = []
        for a, b in itertools.combinations(range(K), 2):
            cn = np.where(c == b, a, c); cand.append((ev(cn), relabel(cn)))
        c = min(cand, key=lambda x: x[0])[1]
    return best

if __name__ == '__main__':
    t0 = time.time(); targets = (1, 2, 3, 5, 8)
    print("sigma | K | KL espectral r=K | KL suave P3 (k-means) | KL mejor particion (codiciosa+local, sobre el objetivo) | cociente mejor/espectral")
    for sigma in (0.0, 0.1, 0.3, 1.0):
        rows = {K: [] for K in targets}
        for seed in range(5):
            alpha, T, ctrue = p3.make_model(sigma, seed)
            g = np.random.default_rng(1000 + seed)
            allw = set(p3.WE) | {w + (a,) for w in p3.WE if len(w) < LE for a in range(A)}
            ft = {w: p3.fval(alpha, T, w) for w in allw}
            ftf = lambda w: p3.fval(alpha, T, w)
            occ = p3.occupation(alpha, T)
            bp = best_partitions(alpha, T, occ, ft, allw, targets)
            for K in targets:
                fh, _ = p3.spectral(ftf, K)
                kls = p3.evaluate(ft, {w: fh(w) for w in allw})[0]
                c, Kc = p3.soft_fibration(T, K, occ, g)
                ah, Th = p3.quotient(alpha, T, c, Kc, occ)
                klsoft = p3.evaluate(ft, {w: p3.fval(ah, Th, w) for w in allw})[0]
                rows[K].append((kls, klsoft, bp[K][0]))
        for K in targets:
            R = np.array(rows[K]); m = R.mean(0)
            ratio = np.median(R[:, 2] / np.maximum(R[:, 0], 1e-300))
            print(f"{sigma:4.1f} | {K} | {m[0]:.2e} | {m[1]:.2e} | {m[2]:.2e} | mediana {ratio:.2g}  (por semilla: {', '.join(f'{x:.2g}' for x in R[:,2]/np.maximum(R[:,0],1e-300))})")
        print(f"  t={time.time()-t0:.0f}s", flush=True)
