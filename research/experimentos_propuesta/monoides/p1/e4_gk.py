"""E4: puntaje graduado g(k) para 6 leyes conocidas.

Tres variantes, todas calculadas:
  g_dim(k)  = rango del jacobiano de (theta_1..theta_k) -> A(theta_1)...A(theta_k) en un punto aleatorio
              = dimension del conjunto de productos de k pasos. Invariante por conjugacion y por
              reparametrizacion difeomorfa. Cota trivial: k * (#parametros por token) y n^2.
  g_wy(k)   = rango de P_k - c_k I (c_k = producto de las compuertas escalares conocidas): el r del forma WY/DLR.
  g_grow(k) = log2 del numero de productos distintos de longitud <= k sobre un alfabeto FINITO de 3 transiciones
              (funcion de crecimiento del monoide; separa conmutativo/finito/libre).
"""
import itertools
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
gen = torch.Generator().manual_seed(7)
d = 6


def householder_like(u, b):
    k = u / torch.linalg.norm(u)
    return torch.eye(d) - b * torch.outer(k, k)


# cada ley: (num_params_por_token, funcion params->matriz de transicion del token)
def law_scalar(p):        # Mamba-2/SSD: a*I, a = sigmoid
    return torch.sigmoid(p[0]) * torch.eye(d)


def law_diag(p):          # GLA: diag(sigmoid)
    return torch.diag(torch.sigmoid(p[:d]))


def law_deltanet(p):      # I - beta k k^T, beta = sigmoid (0,1)
    return householder_like(p[:d], torch.sigmoid(p[d]))


def law_deltanet2(p):     # beta in (0,2)
    return householder_like(p[:d], 2 * torch.sigmoid(p[d]))


def law_gdn(p):           # alpha (I - beta k k^T)
    return torch.sigmoid(p[d + 1]) * householder_like(p[:d], torch.sigmoid(p[d]))


def law_dprod2(p):        # DeltaProduct n_h = 2 (dos reflexiones generalizadas por token)
    return householder_like(p[:d], torch.sigmoid(p[d])) @ householder_like(p[d+1:2*d+1], torch.sigmoid(p[2*d+1]))


PERM = None
def law_pdssm(p):         # P_sigma diag(tanh): la parte discreta (sigma) no es diferenciable; se fija por token
    return PERM @ torch.diag(torch.tanh(p[:d]))


LAWS = {
    "Mamba-2/SSD (escalar)": (1, law_scalar),
    "GLA (diagonal)": (d, law_diag),
    "DeltaNet b in (0,1)": (d + 1, law_deltanet),
    "DeltaNet b in (0,2)": (d + 1, law_deltanet2),
    "Gated DeltaNet": (d + 2, law_gdn),
    "DeltaProduct n_h=2": (2 * d + 2, law_dprod2),
    "PD-SSM (sigma fija por token)": (d, law_pdssm),
}


def g_dim(npar, f, k):
    global PERM
    perms = [torch.eye(d)[torch.randperm(d, generator=gen)] for _ in range(k)]
    theta = torch.randn(k * npar, generator=gen)

    def prod(th):
        P = torch.eye(d)
        for i in range(k):
            global PERM
            PERM = perms[i]
            P = P @ f(th[i*npar:(i+1)*npar])
        return P.reshape(-1)
    J = torch.autograd.functional.jacobian(prod, theta)
    s = torch.linalg.svdvals(J)
    r = int((s > 1e-9 * s[0]).sum())
    gap = float(s[r - 1] / s[r]) if r < len(s) and s[r] > 0 else float('inf')
    return r, gap


def g_wy(f, npar, k, scalar_gate=None):
    global PERM
    P = torch.eye(d); c = 1.0
    for _ in range(k):
        p = torch.randn(npar, generator=gen)
        PERM = torch.eye(d)[torch.randperm(d, generator=gen)]
        A = f(p)
        if scalar_gate is not None:
            c = c * float(torch.sigmoid(p[scalar_gate]))
        P = P @ A
    return int(torch.linalg.matrix_rank(P - c * torch.eye(d), rtol=1e-10))


def growth(mats, K):
    """numero de productos distintos de longitud <= K (redondeo a 1e-9)."""
    seen = {tuple(np.round(np.eye(d).ravel(), 9))}
    frontier = [np.eye(d)]
    counts = []
    for _ in range(K):
        nf = []
        for X in frontier:
            for A in mats:
                Y = X @ A
                key = tuple(np.round(Y.ravel(), 9))
                if key not in seen:
                    seen.add(key); nf.append(Y)
        frontier = nf
        counts.append(len(seen))
    return counts


if __name__ == "__main__":
    ks = [1, 2, 3, 4, 6, 8]
    print(f"d={d}. g_dim(k) = dimension del conjunto de productos de k tokens (cota n^2={d*d}).")
    print("ley".ljust(32) + "".join(f"k={k:<6d}" for k in ks) + "  (brecha SV en k=8)")
    for name, (npar, f) in LAWS.items():
        row = []; gap = None
        for k in ks:
            r, gap = g_dim(npar, f, k); row.append(r)
        print(name.ljust(32) + "".join(f"{r:<8d}" for r in row) + f"  {gap:.1e}")

    print("\ng_wy(k) = rango(P_k - c_k I)  (r del forma WY/DLR; 'escalar' y 'diagonal' tienen r=0 respecto de su propia D)")
    for name, f, npar, sg in [("DeltaNet", law_deltanet, d + 1, None), ("Gated DeltaNet", law_gdn, d + 2, d + 1),
                              ("DeltaProduct n_h=2", law_dprod2, 2 * d + 2, None), ("PD-SSM (vs I)", law_pdssm, d, None)]:
        print(f"  {name:22s}: " + ", ".join(f"k={k}:{g_wy(f, npar, k, sg)}" for k in ks))

    print("\ng_grow(k): log2(#productos distintos de long. <= k) con alfabeto de 3 transiciones fijas")
    rng = np.random.default_rng(3)
    def hh(beta):
        k = rng.standard_normal(d); k /= np.linalg.norm(k); return np.eye(d) - beta * np.outer(k, k)
    alph = {
        "diagonal (3 diag. al azar)": [np.diag(rng.uniform(0.2, 1, d)) for _ in range(3)],
        "PD-SSM: S5 via perms + diag=1": [np.eye(d)[[1, 2, 3, 4, 0, 5]], np.eye(d)[[1, 0, 2, 3, 4, 5]], np.eye(d)],
        "DeltaNet b in (0,1) al azar": [hh(rng.uniform(0, 1)) for _ in range(3)],
        "DeltaNet b=2 (reflexiones), 3 al azar": [hh(2.0) for _ in range(3)],
    }
    K = 8
    for name, mats in alph.items():
        c = growth(mats, K)
        print(f"  {name:38s}: " + " ".join(f"{np.log2(x):.1f}" for x in c))
    print("  (extension a K=16 para los dos casos no libres)")
    for name in ["diagonal (3 diag. al azar)", "PD-SSM: S5 via perms + diag=1"]:
        c = growth(alph[name], 16)
        print(f"  {name:38s}: K=8:{np.log2(c[7]):.2f} K=12:{np.log2(c[11]):.2f} K=16:{np.log2(c[15]):.2f}  (#={c[15]}; |S5|=120, multiconjuntos C(19,3)={len(list(itertools.combinations_with_replacement(range(4),16)))})")
