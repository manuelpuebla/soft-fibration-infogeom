"""Piloto 1b: cota inferior de destilacion (probada en PROPUESTA §B) para una capa de
atencion softmax causal con pesos aleatorios: energia relativa de la cola del Hankel
sum_{k>d} sigma_k^2 / sum_k sigma_k^2 = piso del error cuadratico relativo, sobre el bloque,
de CUALQUIER recurrencia lineal de dimension d con lectura lineal."""
import itertools, numpy as np
def words(k, L):
    out = [()]
    for l in range(1, L + 1):
        out += list(itertools.product(range(k), repeat=l))
    return out
def make_attn(kv=3, d=8, pe=False, seed=0):
    g = np.random.default_rng(seed)
    E = g.standard_normal((kv, d)); Wq, Wk, Wv = (g.standard_normal((d, d)) / d ** 0.5 for _ in range(3))
    u = g.standard_normal(d)
    def f(w):
        if len(w) == 0: return 0.0
        X = E[list(w)].copy()
        if pe:
            pos = np.arange(len(w))[:, None]; fr = np.arange(d // 2)[None, :]
            X[:, 0::2] += np.sin(pos / 10 ** (fr / (d // 2))); X[:, 1::2] += np.cos(pos / 10 ** (fr / (d // 2)))
        q = X[-1] @ Wq; K = X @ Wk; V = X @ Wv
        a = K @ q; a = np.exp(a - a.max()); a /= a.sum()
        return u @ (a @ V)
    return f
P = words(3, 5)
for pe in (False, True):
    for seed in (0, 1, 2):
        f = make_attn(pe=pe, seed=seed)
        H = np.array([[f(u + v) for v in P] for u in P])
        s = np.linalg.svd(H, compute_uv=False); e = (s ** 2); tot = e.sum()
        tails = {d: e[d:].sum() / tot for d in (1, 2, 4, 8, 16, 32, 64)}
        print(f'{"PE " if pe else "NoPE"} semilla {seed}: ' + '  '.join(f'd={d}:{t:.1e}' for d, t in tails.items()))
