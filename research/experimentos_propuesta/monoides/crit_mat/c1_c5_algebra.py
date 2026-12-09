"""c1: Lindley. (a) su monoide de transiciones sobre N con x en {+1,-1} es el biciclico (q.p = id, p.q != id);
(b) con estado acotado (h <= H, saturado: lo que pasa en precision finita o con horizonte acotado) el rango de
Hankel es finito (<= H+1): 'fuera de lo afin' es una afirmacion de aritmetica exacta con contador no acotado;
(c) la version cuantitativa que sobrevive: con horizonte T hace falta dimension lineal >= ~T/2.
c5: (a) 2I con lectura cuadratica: rango 3 y funcion inyectiva de A5; (b) contraejemplo a
'd_C(f) = rank H_f si C es cerrada por semejanza'.
"""
import itertools, numpy as np

def rank_exact(M):
    import sympy
    return sympy.Matrix(M).rank()

# ---- c1(a)
p = lambda h: h + 1
q = lambda h: max(0, h - 1)
print('c1(a) Lindley: q(p(h)) == h para h=0..50:', all(q(p(h)) == h for h in range(51)),
      '| p(q(0)) =', p(q(0)), '!= 0  => <p,q | qp=1> biciclico (accion sobre N)')

# ---- c1(b) estado acotado
def lind_sat(w, H):
    h = 0
    for x in w:
        h = min(H, max(0, h + x))
    return h
def words(n):
    out = [()]
    for L in range(1, n + 1):
        out += list(itertools.product((1, -1), repeat=L))
    return out
print('c1(b) Lindley saturado en H (rango de Hankel con prefijos y sufijos de largo <= n, psi = id):')
for H in [2, 3, 5]:
    row = []
    for n in [3, 5, 7]:
        W = words(n)
        M = np.array([[lind_sat(u + v, H) for v in W] for u in W], dtype=float)
        row.append(int(np.linalg.matrix_rank(M)))
    print(f'   H={H}: rangos para n=3,5,7: {row}  (cota H+1={H+1})')
print('   sin saturar (p1, b_out.txt): rango n+1 para n=1..6 -> crece con el horizonte, no con la precision.')

# ---- c5(a) 2I
phi = (1 + 5 ** 0.5) / 2
Qs = []
for s in itertools.product([1, -1], repeat=1):
    pass
base = []
for i in range(4):
    for sgn in (1, -1):
        v = [0, 0, 0, 0]; v[i] = sgn; base.append(v)
for sg in itertools.product((1, -1), repeat=4):
    base.append([x / 2 for x in sg])
even = [pm for pm in itertools.permutations(range(4)) if sum(1 for i in range(4) for j in range(i + 1, 4) if pm[i] > pm[j]) % 2 == 0]
for pm in even:
    for sg in itertools.product((1, -1), repeat=3):
        coords = [0, sg[0] * 1, sg[1] / phi, sg[2] * phi]
        v = [0] * 4
        for k in range(4):
            v[pm[k]] = coords[k] / 2
        base.append(v)
U = [np.array([[a + 1j * b, c + 1j * d], [-c + 1j * d, a - 1j * b]]) for a, b, c, d in base]
# deduplicar y chequear cierre
def key(M): return tuple(np.round(M.ravel(), 8))
G = {}
for M in U: G[key(M)] = M
G = list(G.values())
closed = all(key(A @ B) in {key(M) for M in G} for A in G[:30] for B in G)
print(f'\nc5(a) 2I: |G|={len(G)}, cerrado (muestra)={closed}')
rng = np.random.default_rng(3)
c = rng.standard_normal(2) + 1j * rng.standard_normal(2); b = rng.standard_normal(2) + 1j * rng.standard_normal(2)
lin = lambda M: c @ M @ b
quad = lambda M: (c @ M @ b) ** 2
vals_q = np.array([quad(M) for M in G])
print('   (c^T U b)^2 es funcion de A5 (f(-U)=f(U)):', all(abs(quad(-M) - quad(M)) < 1e-9 for M in G),
      '| valores distintos:', len({(round(v.real, 8), round(v.imag, 8)) for v in vals_q}), '(60 = |A5| => inyectiva en A5)')
for name, fn in [('lineal c^T U b', lin), ('cuadratica (c^T U b)^2', quad)]:
    H = np.array([[fn(A @ B) for B in G] for A in G])
    s = np.linalg.svd(H, compute_uv=False)
    print(f'   Hankel de {name} sobre 2I x 2I: rango numerico = {int((s > 1e-9 * s[0]).sum())}')

# ---- c5(b) d_C
print('\nc5(b) contraejemplo a "d_C(f) = rank H_f si C es cerrada por semejanza":')
T = 12
H = np.array([[s + t for t in range(T)] for s in range(T)], dtype=float)
print('   f(a^t) = t: rank H =', int(np.linalg.matrix_rank(H)), '; la realizacion minima es un bloque de Jordan [[1,1],[0,1]].')
print('   C = {diagonalizables} es cerrada por semejanza, pero alpha M^t beta con M diagonalizable es sum c_i lambda_i^t,')
print('   que no puede ser t: d_C = infinito != 2. Otro: f = 2^t (rango 1), C = {radio espectral <= 1}: d_C = infinito.')
H2 = np.array([[2.0 ** (s + t) for t in range(T)] for s in range(T)])
print('   f = 2^t: rank H =', int(np.linalg.matrix_rank(H2)))
