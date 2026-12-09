"""E2: indescomponibilidad respecto de (+) via el conmutante del algebra generada.

Criterio (exacto): V es indescomponible como modulo sobre A = Alg(F)  <=>  End_A(V) = conmutante C
es local  <=>  C no tiene idempotentes distintos de 0 e I.
Prueba numerica: C = nucleo de X -> [A_i X - X A_i]_i (SVD, con brecha reportada).
Un elemento generico X de C:
  - sobre C: si tiene >= 2 autovalores distintos, su proyector espectral es un idempotente no trivial de C;
  - sobre R: se agrupan autovalores en orbitas {l, conj(l)}; el proyector de una orbita es real y esta en C.
Direccion de la inferencia con muestras: Alg(muestras) esta contenida en Alg(F), asi que
C(muestras) contiene a C(F). Por lo tanto "indescomponible con las muestras" => indescomponible (sano);
"descomponible con las muestras" puede ser falso positivo si faltan muestras (se muestra abajo).
"""
import numpy as np

rng = np.random.default_rng(12345)


def unit(v):
    return v / np.linalg.norm(v)


def deltanet(d, beta=(0.0, 1.0)):
    k = unit(rng.standard_normal(d)); b = rng.uniform(*beta)
    return np.eye(d) - b * np.outer(k, k)


def pdssm(d, perm_prob=0.5):
    # columna one-hot (funcion f) por diagonal; a veces permutacion, a veces funcion no inyectiva
    f = rng.permutation(d) if rng.random() < perm_prob else rng.integers(0, d, d)
    P = np.zeros((d, d)); P[f, np.arange(d)] = 1.0
    return P @ np.diag(rng.uniform(-1, 1, d))


def scalar(d):
    return rng.uniform(0, 1) * np.eye(d)


def affine_hom(d):
    # x -> diag(g) x + b, en coordenadas homogeneas (dim d+1): reducible (hiperplano x_{d+1}=0 invariante)
    M = np.eye(d + 1); M[:d, :d] = np.diag(rng.uniform(0, 1, d)); M[:d, d] = rng.standard_normal(d)
    return M


def rot_blocks(m, freqs):
    # rotacion+escala por bloques 2x2 con frecuencias fijas por bloque (tipo Mamba-3 / diagonal compleja)
    t = rng.uniform(0, 2 * np.pi); M = np.zeros((2 * m, 2 * m))
    for j in range(m):
        th = freqs[j] * t; r = rng.uniform(0.5, 1)
        M[2*j:2*j+2, 2*j:2*j+2] = r * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return M


def conj_Q(n):
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return Q @ (np.eye(n) + 0.3 * rng.standard_normal((n, n)) / np.sqrt(n))


def commutant(gens, rel_tol=1e-9):
    n = gens[0].shape[0]; I = np.eye(n)
    # vec columna: vec(AX - XA) = (I kron A - A^T kron I) vec(X)
    L = np.vstack([(np.kron(I, A) - np.kron(A.T, I)) / max(np.linalg.norm(A), 1e-300) for A in gens])
    U, s, Vt = np.linalg.svd(L)
    s_full = np.concatenate([s, np.zeros(n * n - len(s))]) if len(s) < n * n else s
    null = s_full <= rel_tol * s_full[0]
    dim = int(null.sum())
    basis = [Vt[i].reshape(n, n, order="F") for i in np.where(null)[0]]
    # brecha: menor singular "no nulo" / mayor singular "nulo"
    nz = s_full[~null]; zz = s_full[null]
    gap = (nz.min() / max(zz.max(), 1e-300)) if (len(nz) and len(zz)) else np.inf
    return dim, basis, s_full, gap


def idempotent_test(gens, basis, field="R", eig_tol=1e-6):
    """Devuelve (veredicto, detalles). Usa un elemento aleatorio del conmutante."""
    n = gens[0].shape[0]
    if len(basis) == 1:
        return "INDESCOMPONIBLE (conmutante = escalares)", {}
    X = sum(rng.standard_normal() * B for B in basis)
    X = X / np.linalg.norm(X)
    lam, V = np.linalg.eig(X)
    # agrupar autovalores; sobre R, juntar l con conj(l)
    keys = []
    for l in lam:
        key = complex(l.real, abs(l.imag)) if field == "R" else complex(l)
        keys.append(key)
    clusters = []
    for i, key in enumerate(keys):
        for c in clusters:
            if abs(keys[c[0]] - key) < eig_tol:
                c.append(i); break
        else:
            clusters.append([i])
    if len(clusters) == 1:
        return "INDESCOMPONIBLE (conmutante local: un solo autovalor" + (" / orbita conjugada" if field == "R" else "") + ")", {"n_clusters": 1}
    Winv = np.linalg.inv(V)
    idx = clusters[0]
    E = V[:, idx] @ Winv[idx, :]
    if field == "R":
        im = np.abs(E.imag).max(); E = E.real
    else:
        im = 0.0
    cen = [np.array(c) for c in clusters]
    gaps = min(abs(keys[a[0]] - keys[b[0]]) for i, a in enumerate(clusters) for b in clusters[i+1:])
    det = {
        "n_clusters": len(clusters), "min_gap_autoval": gaps, "rank_E": round(float(np.trace(E).real), 6),
        "||E^2-E||": float(np.linalg.norm(E @ E - E)), "max||[A,E]||/||A||": float(max(np.linalg.norm(A @ E - E @ A) / np.linalg.norm(A) for A in gens)),
        "imag_resid": float(im), "cond(V)": float(np.linalg.cond(V)),
    }
    return "DESCOMPONIBLE (idempotente no trivial)", det


def run(name, gens, field="R"):
    dim, basis, s, gap = commutant(gens)
    verdict, det = idempotent_test(gens, basis, field)
    smallest = np.sort(s)[:min(4, len(s))]
    print(f"- {name}: n={gens[0].shape[0]}, m={len(gens)} muestras | dim conmutante={dim} | brecha SV={gap:.2e} | 4 SV menores={np.array2string(smallest, precision=2)}")
    print(f"    -> {verdict} {det if det else ''}")
    return dim, verdict


if __name__ == "__main__":
    d1, d2, m = 6, 5, 40
    print("== Casos base (muestras aleatorias de los generadores) ==")
    run("DeltaNet d=6, beta in (0,1)", [deltanet(d1) for _ in range(m)])
    run("DeltaNet d=6, beta in (0,2)", [deltanet(d1, (0, 2)) for _ in range(m)])
    run("PD-SSM d=5 (columna one-hot x diag)", [pdssm(d2) for _ in range(m)])
    Q = conj_Q(d1 + d2); Qi = np.linalg.inv(Q)
    print(f"  (Q aleatoria no ortogonal, cond(Q)={np.linalg.cond(Q):.1f})")
    gens = []
    for _ in range(m):
        B = np.zeros((d1 + d2, d1 + d2)); B[:d1, :d1] = deltanet(d1); B[d1:, d1:] = pdssm(d2)
        gens.append(Q @ B @ Qi)
    run("Q diag(DeltaNet, PD-SSM) Q^-1, mismo token conduce ambos bloques", gens)
    run("Mamba-2/SSD escalar a*I, d=6", [scalar(d1) for _ in range(m)])
    run("Afin diagonal en coord. homogeneas, d=5 (+1)", [affine_hom(5) for _ in range(m)])
    print("== Cuerpo: rotacion 2x2 (una frecuencia) sobre R y sobre C ==")
    g = [rot_blocks(1, [1.0]) for _ in range(m)]
    run("rotacion 2x2, campo R", g, field="R")
    run("rotacion 2x2, campo C", g, field="C")
    g = [rot_blocks(3, [1.0, 2.0, 3.0]) for _ in range(m)]
    run("3 bloques de rotacion con frecuencias 1,2,3, campo R", g, field="R")

    print("== Falso positivo por pocas muestras (DeltaNet d=6): dim conmutante vs m ==")
    for mm in [1, 2, 3, 4, 5, 6, 7, 10]:
        dim, _, _, gap = commutant([deltanet(d1) for _ in range(mm)])
        print(f"  m={mm:2d}: dim conmutante={dim:2d} (prediccion 1+(d-m)^2 para m<d: {1+(d1-mm)**2 if mm<d1 else 1}) brecha={gap:.1e}")

    print("== Sensibilidad a la tolerancia: acople epsilon entre bloques ==")
    C = rng.standard_normal((d1, d2))
    for eps in [0.0, 1e-12, 1e-9, 1e-6, 1e-3]:
        gens = []
        for _ in range(m):
            B = np.zeros((d1 + d2, d1 + d2)); B[:d1, :d1] = deltanet(d1); B[d1:, d1:] = pdssm(d2); B[:d1, d1:] = eps * C
            gens.append(Q @ B @ Qi)
        out = []
        for tol in [1e-13, 1e-10, 1e-7]:
            dim, basis, s, gap = commutant(gens, rel_tol=tol)
            out.append(f"tol={tol:.0e}: dim={dim}")
        ss = np.sort(commutant(gens)[2])[:3]
        print(f"  eps={eps:.0e}: " + "; ".join(out) + f" | 3 SV menores={np.array2string(ss, precision=1)}")


# ---------- Mas fino que indescomponible: algebra generada, radical (criterio de Dickson) y factores ----------
def algebra_basis(gens, tol=1e-8, max_iter=60):
    """Base ortonormal (Frobenius) del algebra unital generada; productos normalizados."""
    n = gens[0].shape[0]
    Qb = (np.eye(n).ravel() / np.sqrt(n))[:, None]
    frontier = [np.eye(n) / np.sqrt(n)]
    G = [A / np.linalg.norm(A) for A in gens]
    for _ in range(max_iter):
        new = []
        for X in frontier:
            for A in G:
                y = (X @ A).ravel()
                for _ in range(2):  # doble Gram-Schmidt
                    y = y - Qb @ (Qb.T @ y)
                nr = np.linalg.norm(y)
                if nr > tol:
                    y = y / nr; Qb = np.hstack([Qb, y[:, None]]); new.append(y.reshape(n, n))
        if not new:
            break
        frontier = new
    return Qb.T


def radical_dim(Bm, tol=1e-7):
    n = int(round(np.sqrt(Bm.shape[1])))
    Ms = [b.reshape(n, n) for b in Bm]
    G = np.array([[np.trace(X @ Y) for Y in Ms] for X in Ms])
    s = np.linalg.svd(G, compute_uv=False)
    k = int((s <= tol * s[0]).sum())
    return k, s


if __name__ == "__main__":
    print("== Algebra generada y radical de Jacobson (Dickson: rad = nucleo de la forma traza, car. 0) ==")
    print("   Burnside (sobre C): irreducible <=> dim Alg = n^2.  dim Alg - dim rad = suma de dim(factor)^2 si los factores son no isomorfos.")
    def sig(name, gens):
        Bm = algebra_basis(gens); da = Bm.shape[0]; dr, s = radical_dim(Bm); n = gens[0].shape[0]
        ss = np.sort(s)
        brecha = ss[dr] / max(ss[dr-1], 1e-300) if dr > 0 else float('nan')
        print(f"  {name}: n={n}, dim Alg={da} (n^2={n*n}), dim rad={dr}, dim semisimple={da-dr} | SV forma traza: menor no nulo={ss[dr]:.1e}, brecha={brecha:.1e}")
    m = 30
    sig("DeltaNet d=6", [deltanet(6) for _ in range(m)])
    sig("PD-SSM d=5", [pdssm(5) for _ in range(m)])
    g = []
    for _ in range(m):
        B = np.zeros((11, 11)); B[:6, :6] = deltanet(6); B[6:, 6:] = pdssm(5); g.append(Q @ B @ Qi)
    sig("Q diag(DN6,PD5) Q^-1", g)
    g = []
    for _ in range(m):
        B = np.zeros((11, 11)); B[:6, :6] = deltanet(6); B[6:, 6:] = pdssm(5); B[:6, 6:] = 1e-3 * C; g.append(Q @ B @ Qi)
    sig("Q [[DN6, 1e-3 C],[0, PD5]] Q^-1 (indescomponible pero con los mismos factores)", g)
    sig("afin homogenea d=5+1", [affine_hom(5) for _ in range(m)])
