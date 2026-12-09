"""Piloto 1: rango de Hankel y valores singulares de funciones de juguete f: A* -> R (o C),
y comparacion con dimensiones de representaciones de grupos y con estados del DFA minimo.
Rango numerico: numero de valores singulares > tol * sigma_1 (tol=1e-9)."""
import itertools, numpy as np
rng = np.random.default_rng(0)
TOL = 1e-9

def words(k, L):
    out = [()]
    for l in range(1, L + 1):
        out += list(itertools.product(range(k), repeat=l))
    return out

def hankel(f, k, Lp, Ls):
    P = words(k, Lp); S = words(k, Ls)
    return np.array([[f(u + v) for v in S] for u in P])

def nrank(H, tol=TOL):
    s = np.linalg.svd(H, compute_uv=False)
    return int((s > tol * s[0]).sum()) if s[0] > 0 else 0, s

def group_closure(gens, key, mul, ident):
    G = {key(ident): ident}; fr = [ident]
    while fr:
        nf = []
        for g in fr:
            for h in gens:
                x = mul(g, h); kx = key(x)
                if kx not in G:
                    G[kx] = x; nf.append(x)
        fr = nf
    return G

def group_hankel_rank(gens, phi, key, mul, ident, tol=TOL):
    """rango de H(g,h)=phi(g h) sobre todo el grupo (= rango del Hankel infinito sobre A*,
    porque las filas/columnas solo dependen del elemento del grupo)."""
    G = list(group_closure(gens, key, mul, ident).values())
    H = np.array([[phi(mul(g, h)) for h in G] for g in G])
    r, s = nrank(H, tol)
    return len(G), r, s

rows = []
def report(name, r, s, extra=''):
    top = ', '.join(f'{x:.3g}' for x in s[:min(8, len(s))])
    rows.append((name, r, extra))
    print(f'{name:58s} rango={r:4d}  {extra}  sv[:8]=[{top}]')

k = 2
# --- paridad
f = lambda w: (-1.0) ** sum(1 for x in w if x == 0)
r, s = nrank(hankel(f, k, 6, 6)); report('paridad (-1)^{#a}', r, s, 'DFA min=2, d_fiel(Z2)=1')
f = lambda w: 1.0 if sum(1 for x in w if x == 0) % 2 == 0 else 0.0
r, s = nrank(hankel(f, k, 6, 6)); report('paridad indicadora [#a par]', r, s, 'DFA min=2')
# --- conteo mod m
for m in (3, 4, 5):
    f = lambda w, m=m: 1.0 if sum(1 for x in w if x == 0) % m == 0 else 0.0
    r, s = nrank(hankel(f, k, 6, 6)); report(f'conteo mod {m}: [#a = 0 mod {m}]', r, s, f'DFA min={m}')
    c, b = rng.standard_normal(2), rng.standard_normal(2)
    th = 2 * np.pi / m
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    f = lambda w, m=m, c=c, b=b, R=R: c @ np.linalg.matrix_power(R, sum(1 for x in w if x == 0) % m) @ b
    r, s = nrank(hankel(f, k, 6, 6)); report(f'conteo mod {m}: c^T R^(#a) b (inyectiva)', r, s, f'd_fiel_R(Z{m})={1 if m==2 else 2}')
f = lambda w: 1.0 if sum(1 for x in w if x == 0) % 4 in (0, 1) else 0.0
r, s = nrank(hankel(f, k, 7, 7)); report('[#a mod 4 in {0,1}]', r, s, 'DFA min=4 (rango < estados)')

# --- grupos: S3 con generadores (12),(123); A5; 2I
def pmul(p, q):  # primero p, despues q (accion a derecha)
    return tuple(q[p[i]] for i in range(len(p)))
S3g = [(1, 0, 2), (1, 2, 0)]
idp3 = (0, 1, 2)
n, r, s = group_hankel_rank(S3g, lambda g: 1.0 if g == idp3 else 0.0, lambda g: g, pmul, idp3)
report(f'S3 problema de la palabra [pi(w)=e] (|G|={n})', r, s, 'DFA min=6; sum d^2=1+1+4')
def sgn(p):
    s_ = 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]: s_ = -s_
    return s_
n, r, s = group_hankel_rank(S3g, lambda g: float(sgn(g)), lambda g: g, pmul, idp3)
report('S3 signo (no inyectiva)', r, s, '')
# rep estandar de S3 (2-dim): permutacion en R^3 restringida a 1^perp
B = np.linalg.qr(np.array([[1, -1, 0], [1, 1, -2]]).T.astype(float))[0]  # base de 1^perp
def permmat(p):
    M = np.zeros((len(p), len(p)))
    for i, j in enumerate(p): M[j, i] = 1
    return M
c, b = rng.standard_normal(2), rng.standard_normal(2)
std = lambda g: c @ (B.T @ permmat(g) @ B) @ b
G = list(group_closure(S3g, lambda g: g, pmul, idp3).values())
vals = [std(g) for g in G]
n, r, s = group_hankel_rank(S3g, std, lambda g: g, pmul, idp3)
report('S3 c^T rho_std(g) b (inyectiva: %d valores distintos)' % len(set(np.round(vals, 9))), r, s, 'd_fiel_R(S3)=2')
# vectorial one-hot: rango del Hankel apilado
Gidx = {g: i for i, g in enumerate(G)}
Hs = np.array([[1.0 if Gidx[pmul(g, h)] == j else 0.0 for h in G for j in range(len(G))] for g in G])
r, s = nrank(Hs); report('S3 one-hot vectorial e_{pi(w)}', r, s, '|G|=6')

# A5 como grupo de permutaciones de 5 puntos: generadores (12345) y (123)
a5g = [(1, 2, 3, 4, 0), (1, 2, 0, 3, 4)]
id5 = (0, 1, 2, 3, 4)
G5 = list(group_closure(a5g, lambda g: g, pmul, id5).values())
n, r, s = group_hankel_rank(a5g, lambda g: 1.0 if g == id5 else 0.0, lambda g: g, pmul, id5)
report(f'A5 problema de la palabra [pi(w)=e] (|G|={n})', r, s, 'sum d^2 = 1+9+9+16+25=60')
B5 = np.linalg.qr(np.vstack([np.ones(5), rng.standard_normal((4, 5))]).T)[0][:, 1:]
c, b = rng.standard_normal(4), rng.standard_normal(4)
f4 = lambda g: c @ (B5.T @ permmat(g) @ B5) @ b
n, r, s = group_hankel_rank(a5g, f4, lambda g: g, pmul, id5)
report('A5 c^T rho_4(g) b (rep de permutacion menos trivial)', r, s, 'dim 4')
# A5 como grupo de rotaciones del icosaedro (rep real de dim 3)
def rot(axis, ang):
    axis = np.asarray(axis, float); axis /= np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
phi_ = (1 + 5 ** 0.5) / 2
v1 = np.array([0, 1, phi_]); f1 = (np.array([0, 1, phi_]) + np.array([0, -1, phi_]) + np.array([phi_, 0, 1]))
icog = [rot(v1, 2 * np.pi / 5), rot(f1, 2 * np.pi / 3)]
keyR = lambda M: tuple(np.round(M, 6).ravel())
GI = group_closure(icog, keyR, lambda X, Y: Y @ X, np.eye(3))
c, b = rng.standard_normal(3), rng.standard_normal(3)
f3 = lambda M: c @ M @ b
n, r, s = group_hankel_rank(icog, f3, keyR, lambda X, Y: Y @ X, np.eye(3))
vals = [f3(M) for M in GI.values()]
report(f'A5 (icosaedro, |G|={n}) c^T R(g) b (inyectiva: {len(set(np.round(vals,9)))} valores)', r, s, 'd_fiel_R(A5)=3')
# 2I en SU(2): lectura cuadratica (c^T U b)^2, que es funcion de A5 = 2I/{+-1}
def su2(axis, ang):
    axis = np.asarray(axis, float); axis /= np.linalg.norm(axis)
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.array([[1, 0], [0, -1]], complex)
    return np.cos(ang / 2) * np.eye(2) - 1j * np.sin(ang / 2) * (axis[0] * sx + axis[1] * sy + axis[2] * sz)
gens2I = [su2(v1, 2 * np.pi / 5), su2(f1, 2 * np.pi / 3)]
keyU = lambda U: tuple(np.round(U, 6).ravel())
G2I = group_closure(gens2I, keyU, lambda X, Y: Y @ X, np.eye(2, dtype=complex))
c, b = rng.standard_normal(2) + 1j * rng.standard_normal(2), rng.standard_normal(2) + 1j * rng.standard_normal(2)
lin = lambda U: c @ U @ b
quad = lambda U: (c @ U @ b) ** 2
n, r, s = group_hankel_rank(gens2I, lin, keyU, lambda X, Y: Y @ X, np.eye(2, dtype=complex))
report(f'2I (|G|={n}) lectura lineal c^T U b (NO es funcion de A5)', r, s, 'dim 2 sobre C')
n, r, s = group_hankel_rank(gens2I, quad, keyU, lambda X, Y: Y @ X, np.eye(2, dtype=complex))
qv = {}
for U in G2I.values():
    qv.setdefault(keyU(U) if True else None, quad(U))
nvals = len(set(np.round(list(qv.values()), 8)))
report(f'2I lectura cuadratica (c^T U b)^2 ({nvals} valores distintos)', r, s, 'Sym^2 = 3 = d_fiel_C(A5)')

# --- star-free / aperiodicos
f = lambda w: 1.0 if any(w[i] == 0 and w[i + 1] == 1 for i in range(len(w) - 1)) else 0.0
r, s = nrank(hankel(f, k, 7, 7)); report('star-free: A*abA* (contiene ab)', r, s, 'DFA min=3')
def ab_star(w):
    if len(w) % 2: return 0.0
    return 1.0 if all(w[2 * i] == 0 and w[2 * i + 1] == 1 for i in range(len(w) // 2)) else 0.0
r, s = nrank(hankel(ab_star, k, 7, 7)); report('star-free: (ab)*', r, s, 'DFA min=4 (con sumidero)')
# --- no racional
f = lambda w: 1.0 if sum(1 for x in w if x == 0) == sum(1 for x in w if x == 1) else 0.0
for L in (4, 6, 8):
    r, s = nrank(hankel(f, k, L, L)); report(f'no regular [#a=#b], bloque L={L}', r, s, 'crece con L')
# --- WFA aleatorio dim 6
n = 6
Ms = [rng.standard_normal((n, n)) for _ in range(k)]
sc = max(np.abs(np.linalg.eigvals(sum(Ms))).max(), 1e-9)
Ms = [M / (sc * 1.1) for M in Ms]
al, be = rng.standard_normal(n), rng.standard_normal(n)
def wfa(w):
    v = al.copy()
    for x in w: v = v @ Ms[x]
    return v @ be
r, s = nrank(hankel(wfa, k, 6, 6)); report('WFA aleatorio dim 6', r, s, 'esperado 6')
# --- atencion softmax causal de una capa SIN codificacion posicional (pesos aleatorios)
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
for pe in (False, True):
    fa = make_attn(pe=pe)
    for L in (4, 5, 6):
        H = hankel(fa, 3, L, L)
        r9, s = nrank(H, 1e-9); r3, _ = nrank(H, 1e-3)
        report(f'atencion 1 capa {"con PE sinusoidal" if pe else "NoPE"}, |A|=3, L={L} ({H.shape[0]}x{H.shape[1]})', r9, s, f'rango@1e-3={r3}')
