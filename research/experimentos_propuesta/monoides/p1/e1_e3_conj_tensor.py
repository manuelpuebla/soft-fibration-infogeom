"""E1 (conjugacion) y E3 (producto tensorial): demos chicas.

E1a  Tuplas dadas: existe X invertible con X A_i = B_i X para todo i?  Nucleo lineal + elemento aleatorio
     (Schwartz-Zippel: det no identicamente nulo en el nucleo <=> un elemento aleatorio es invertible c.p.1).
E1b  Familias: muestras de la MISMA familia sin correspondencia -> el test de tuplas falla; hacen falta
     invariantes de familia o un testigo. Invariantes baratos: espectro de un paso, rango(A - I).
E3a  Test de Kronecker en base fija (reordenamiento de Van Loan-Pitsianis): M = A (x) B <=> rango R(M) = 1.
     No es invariante por conjugacion.
E3b  Test invariante y sano para familias conexas: dim del algebra de Lie generada por log(muestras).
     Si dim > max_{mn=d, m,n>=2} (m^2 + n^2 - 1), la familia no es conjugable a GL_m (x) GL_n.
"""
import numpy as np

rng = np.random.default_rng(2024)


def dn(d, beta=(0.05, 0.95)):
    k = rng.standard_normal(d); k /= np.linalg.norm(k); b = rng.uniform(*beta)
    return np.eye(d) - b * np.outer(k, k)


def intertwiners(As, Bs, tol=1e-10):
    n = As[0].shape[0]; I = np.eye(n)
    # vec(X A - B X) = (A^T kron I - I kron B) vec X
    L = np.vstack([np.kron(A.T, I) - np.kron(I, B) for A, B in zip(As, Bs)])
    U, s, Vt = np.linalg.svd(L)
    s = np.concatenate([s, np.zeros(n * n - len(s))])
    idx = np.where(s <= tol * s[0])[0]
    return [Vt[i].reshape(n, n, order="F") for i in idx], s


def conj_test(As, Bs):
    basis, s = intertwiners(As, Bs)
    if not basis:
        return False, 0, None
    X = sum(rng.standard_normal() * B for B in basis)
    return abs(np.linalg.det(X)) > 1e-8 * np.linalg.norm(X) ** X.shape[0], len(basis), X


def rearrange(M, m, n):
    # R(M)[(i,j),(k,l)] = M[i*n+k, j*n+l];  R(A (x) B) = vec(A) vec(B)^T
    return M.reshape(m, n, m, n).transpose(0, 2, 1, 3).reshape(m * m, n * n)


def logm_pos(M):
    lam, V = np.linalg.eigh((M + M.T) / 2)   # muestras simetricas definidas positivas
    return V @ np.diag(np.log(lam)) @ V.T


def lie_dim(gens, tol=1e-8, max_rounds=8):
    n = gens[0].shape[0]
    B = np.zeros((n * n, 0))
    def add(X):
        nonlocal B
        if np.linalg.norm(X) < 1e-9:   # conmutador ~0 (los B_i tienen norma 1): no normalizar ruido
            return False
        x = X.ravel() / np.linalg.norm(X)
        for _ in range(2):
            x = x - B @ (B.T @ x)
        if np.linalg.norm(x) > tol:
            B = np.hstack([B, (x / np.linalg.norm(x))[:, None]]); return True
        return False
    for g in gens:
        add(g)
    for _ in range(max_rounds):
        mats = [B[:, i].reshape(n, n) for i in range(B.shape[1])]
        grew = False
        for i in range(len(mats)):
            for j in range(i + 1, len(mats)):
                grew |= add(mats[i] @ mats[j] - mats[j] @ mats[i])
        if not grew:
            break
    return B.shape[1]


if __name__ == "__main__":
    d, m = 6, 8
    As = [dn(d) for _ in range(m)]
    X0 = rng.standard_normal((d, d)); X0i = np.linalg.inv(X0)
    Bs = [X0 @ A @ X0i for A in As]
    ok, k, X = conj_test(As, Bs)
    ratio = X / X0; print("E1a tuplas conjugadas:", ok, f"| dim nucleo={k} (Schur: 1 si Alg=M_d) | X recuperado prop. a X0: {np.allclose(ratio, ratio[0,0], rtol=1e-6)}")
    Cs = [dn(d) for _ in range(m)]
    ok, k, _ = conj_test(As, Cs)
    print("E1b misma familia DeltaNet, muestras sin correspondencia:", ok, f"(dim nucleo={k}) -> el test de tuplas NO decide igualdad de familias")
    Ds = [X0 @ dn(d) @ X0i for _ in range(m)]
    def sig(Ms):
        return sorted(set(int(np.linalg.matrix_rank(M - np.eye(d), tol=1e-9)) for M in Ms))
    G = [np.diag(rng.uniform(0.05, 0.95, d)) for _ in range(m)]
    print("     invariante rango(A-I): DeltaNet", sig(As), "| X DeltaNet X^-1", sig(Ds), "| GLA diag", sig(G), "-> separa DN de GLA, no distingue DN de su conjugada (correcto)")

    print("\nE3a test de Kronecker en base fija (d=6=2x3): sv de R(M)")
    A2, B3 = dn(2), dn(3)
    M = np.kron(A2, B3)
    s = np.linalg.svd(rearrange(M, 2, 3), compute_uv=False)
    print("   M = A(x)B          : sv =", np.array2string(s, precision=2))
    Mq = X0 @ M @ X0i
    s = np.linalg.svd(rearrange(Mq, 2, 3), compute_uv=False)
    print("   X0 (A(x)B) X0^-1  : sv =", np.array2string(s, precision=2), "-> rango > 1: el test en base fija no ve la estructura conjugada")

    print("\nE3b dim del algebra de Lie generada por log(muestras) (invariante por conjugacion)")
    gens_dn = [logm_pos(dn(d)) for _ in range(12)]
    gens_kr = [logm_pos(np.kron(dn(2), dn(3))) for _ in range(12)]
    gens_krq = [X0 @ g @ X0i for g in gens_kr]
    bound = max(mm * mm + nn * nn - 1 for mm, nn in [(2, 3)])
    print(f"   DeltaNet d=6: {lie_dim(gens_dn)} | DN2 (x) DN3: {lie_dim(gens_kr)} | conjugada: {lie_dim(gens_krq)} | cota GL_2(x)GL_3: {bound} | gl_6: 36")
    print("   -> DeltaNet: dim 36 > 12 => no conjugable a un producto tensorial (prueba sana). El producto da 12 = 4+9-1.")
