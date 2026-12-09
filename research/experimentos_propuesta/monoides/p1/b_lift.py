"""B: cuando "fuera de lo afin" es distinto de "afin en un levantamiento".

(1) Rango de Hankel (Fliess): la funcion entrada-salida f: A* -> K se realiza con un sistema lineal de
    dimension n y lectura lineal  <=>  rango(H_f) <= n, H_f[u,v] = f(uv). Se calcula rango exacto mod p
    (cota inferior certificada del rango sobre Q).
(2) Monoide bicíclico dentro de matrices tropicales 2x2 (aritmetica entera exacta).
(3) Robustez (modelo eta de 2609.32447): one-hot afin (rho=1) exacto en float, pero deriva con
    perturbacion eta; con paso de restauracion (NFSM: rd = one-hot del argmax) no deriva.
"""
import itertools, math
import numpy as np

P_MOD = 2_147_483_647  # primo


def rank_mod_p(M, p=P_MOD):
    A = [[int(x) % p for x in row] for row in M]
    r = 0; rows = len(A); cols = len(A[0]) if rows else 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(A[r][c], p - 2, p)
        A[r] = [(x * inv) % p for x in A[r]]
        for i in range(rows):
            if i != r and A[i][c]:
                f = A[i][c]; A[i] = [(a - f * b) % p for a, b in zip(A[i], A[r])]
        r += 1
    return r


def words(n, alph=(1, -1)):
    out = [()]
    for L in range(1, n + 1):
        out += list(itertools.product(alph, repeat=L))
    return out


def lindley(w, h0=0):
    h = h0
    for x in w:
        h = max(0, h + x)
    return h


def counter(w):
    return sum(w)


def hankel(f, n):
    W = words(n)
    return [[f(u + v) for v in W] for u in W], len(W)


if __name__ == "__main__":
    print("== (1) Rango de Hankel (cota inferior exacta mod p) sobre palabras de largo <= n en {+1,-1} ==")
    print(" n | #pref | Lindley h=max(0,h+x) | contador h=h+x | Lindley con carta psi(h)=3^h | ReLU-carta psi(h)=h^2")
    for n in range(1, 7):
        H, m = hankel(lindley, n)
        r1 = rank_mod_p(H)
        r2 = rank_mod_p(hankel(counter, n)[0])
        r3 = rank_mod_p([[3 ** x for x in row] for row in H])
        r4 = rank_mod_p([[x * x for x in row] for row in H])
        print(f" {n} | {m:5d} | {r1:20d} | {r2:14d} | {r3:27d} | {r4:20d}")
    print("  Prediccion (prueba en PROPUESTA §B): para psi inyectiva, rango >= n (crece sin cota).")

    print("\n   Suavizado (LSE,+): h=log(1+e^{h+x}); en la carta u=e^h es afin: u=1+e^x u. Rango numerico de H:")
    def softplus_h(w, beta=1.0):
        h = 0.0
        for x in w:
            h = np.logaddexp(0.0, h + x * beta)
        return h
    for n in [3, 5]:
        W = words(n)
        Hh = np.array([[softplus_h(u + v) for v in W] for u in W])
        Hu = np.exp(Hh)
        sh = np.linalg.svd(Hh, compute_uv=False); su = np.linalg.svd(Hu, compute_uv=False)
        print(f"   n={n}: rango(H de h)={int((sh > 1e-10*sh[0]).sum())}, rango(H de e^h)={int((su > 1e-10*su[0]).sum())} (sv3/sv1 en carta e^h = {su[2]/su[0]:.1e})")

    print("\n   Proyectiva (lineal-fraccional) h -> (a h + b)/(c h + e): numerador y denominador son series lineales de dim 2;")
    rng = np.random.default_rng(0)
    gensM = {1: rng.standard_normal((2, 2)), -1: rng.standard_normal((2, 2))}
    def proj_num_den(w):
        z = np.array([0.3, 1.0])
        for x in w:
            z = gensM[x] @ z
        return z
    W = words(5)
    Z = np.array([[proj_num_den(u + v) for v in W] for u in W])
    Hn, Hd, Hr = Z[..., 0], Z[..., 1], Z[..., 0] / Z[..., 1]
    rk = lambda M: int((np.linalg.svd(M, compute_uv=False) > 1e-9 * np.linalg.svd(M, compute_uv=False)[0]).sum())
    print(f"   n=5: rango(H numerador)={rk(Hn)}, rango(H denominador)={rk(Hd)}, rango(H cociente)={rk(Hr)} de {len(W)}")

    print("\n== (2) Monoide biciclico en matrices tropicales (max,+) 2x2 triangulares, enteros exactos ==")
    NEG = None  # -inf
    def tmul(A, B):
        def mx(*xs):
            xs = [x for x in xs if x is not None]; return max(xs) if xs else None
        def ad(a, b):
            return None if a is None or b is None else a + b
        return tuple(tuple(mx(*(ad(A[i][l], B[l][j]) for l in range(2))) for j in range(2)) for i in range(2))
    P = ((0, 1), (NEG, 1)); Q = ((0, 0), (NEG, -1)); E = ((0, 0), (NEG, 0))
    print("   P*Q == E:", tmul(P, Q) == E, "| Q*P == E:", tmul(Q, P) == E, "| Q*P =", tmul(Q, P))
    print("   E neutro sobre P,Q:", all(tmul(E, X) == X and tmul(X, E) == X for X in (P, Q)), "| E idempotente:", tmul(E, E) == E)
    def tpow(X, k):
        R = E
        for _ in range(k):
            R = tmul(R, X)
        return R
    N = 25
    imgs = {(i, j): tmul(tpow(Q, i), tpow(P, j)) for i in range(N) for j in range(N)}
    print(f"   formas normales q^i p^j, 0<=i,j<{N}: {len(imgs)} pares, {len(set(imgs.values()))} imagenes distintas (fiel si son iguales)")
    print("   ejemplo Q^3 P^5 =", imgs[(3, 5)], "(prediccion ((0,j),(-inf,j-i)) = ((0,5),(None,2)))")
    # la accion sobre R^2 determina la matriz: max(a+h1, b+h2) lee a con h2 -> -inf y b con h1 -> -inf
    print("   accion sobre R^2: h -> (max(a+h1,b+h2), c+h2) determina (a,b,c) => el monoide de mapas tambien es biciclico")

    print("\n== (3) Robustez: one-hot afin (PD-SSM con D=I) vs restauracion NFSM, seguimiento de S5 ==")
    S5 = list(itertools.permutations(range(5)))
    def onehot_perm(g):
        M = np.zeros((5, 5), dtype=np.float32); M[list(g), range(5)] = 1.0; return M
    T = 200_000
    toks = rng.integers(0, 120, T)
    mats = [onehot_perm(g) for g in S5]
    for eta in [0.0, 1e-3, 1e-2]:
        h_aff = np.zeros(5, np.float32); h_aff[0] = 1; h_nfsm = h_aff.copy(); state = 0
        first_fail_aff = first_fail_nfsm = None
        prng = np.random.default_rng(1)
        for t in range(T):
            g = S5[toks[t]]; state = g[state]
            noise = (prng.uniform(-eta, eta, 5)).astype(np.float32) if eta > 0 else 0
            h_aff = mats[toks[t]] @ h_aff + noise
            z = mats[toks[t]] @ h_nfsm + noise
            h_nfsm = np.zeros(5, np.float32); h_nfsm[int(np.argmax(z))] = 1.0
            if first_fail_aff is None and int(np.argmax(h_aff)) != state:
                first_fail_aff = t
            if first_fail_nfsm is None and int(np.argmax(h_nfsm)) != state:
                first_fail_nfsm = t
        err = float(np.abs(h_aff - np.eye(5, dtype=np.float32)[state]).max())
        print(f"   eta={eta:.0e}, T={T}: afin one-hot primer error en t={first_fail_aff}, |h_T - e_q|_inf={err:.2e}; NFSM primer error en t={first_fail_nfsm}")
