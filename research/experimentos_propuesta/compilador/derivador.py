"""derivador.py -- piloto de un derivador generico de formas por chunks.

Convencion (estado fila):  S in R^{dv x dk};   S_t = S_{t-1} A_t + B_t;   o_t = S_t q_t.

Una LEY es una lista de sub-pasos Step(trans=[atomos...], write=Write(v, k)).  En cada token se aplican
los sub-pasos en orden (S <- S A_j + v_j k_j^T) y la lectura o_t = S_t q_t se hace tras el ultimo.
La transicion de un sub-paso es el producto (izquierda a derecha) de sus atomos.

Atomos (algebra de transiciones):
    Scal(a)        A = a I
    Diag(g)        A = Diag(g)
    ILR(u, w)      A = I - u w^T                      (Householder generalizada si u = beta w)
    DLR(d, U, W)   A = Diag(d) - U W^T                (forma canonica; RWKV-7 es un caso)
    ExpR1(c, k)    A = exp(-c k k^T)                  (exponencial de rango 1)
    Rot(theta)     rotaciones 2x2 sobre pares de canales (2i, 2i+1)
    Perm(idx)      (S P)[:, j] = S[:, idx[j]]          (monomial con Diag)

El derivador NO tiene codigo por familia.  Tiene:
  * reglas de reescritura sobre el IR (R1..R9, ver REGLAS) que llevan cada paso a la forma canonica
    DLR  A_t = Diag(D_t) - U_t W_t^T  y la escritura a  B_t = V_t K_t^T;
  * UNA plantilla por chunks para la clase DLR (chunk_generic), cuyos sub-terminos se bajan segun
    propiedades simbolicas de la forma canonica (r = 0, D identidad/escalar/diagonal, W == K);
  * un segundo lowering generico (scan sobre una representacion compacta cerrada) para lo que no es DLR.

La referencia (ref_sequential) interpreta el IR como matrices densas: no comparte codigo con las reglas.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

# ============================================================================ IR


@dataclass(eq=False)
class Scal:
    a: torch.Tensor  # [N,L]


@dataclass(eq=False)
class Diag:
    g: torch.Tensor  # [N,L,dk]


@dataclass(eq=False)
class ILR:
    u: torch.Tensor  # [N,L,dk]
    w: torch.Tensor  # [N,L,dk]


@dataclass(eq=False)
class DLR:
    d: torch.Tensor  # [N,L,dk]
    U: torch.Tensor  # [N,L,dk,r]
    W: torch.Tensor  # [N,L,dk,r]


@dataclass(eq=False)
class ExpR1:
    c: torch.Tensor  # [N,L]
    k: torch.Tensor  # [N,L,dk]


@dataclass(eq=False)
class Rot:
    theta: torch.Tensor  # [N,L,dk//2]


@dataclass(eq=False)
class Perm:
    idx: torch.Tensor  # [N,L,dk] long


@dataclass(eq=False)
class Write:
    v: torch.Tensor  # [N,L,dv]
    k: torch.Tensor  # [N,L,dk]


@dataclass(eq=False)
class Step:
    trans: list
    write: Write | None = None


REGLAS = {
    "R1": "Scal(a) -> DLR(a*1, -, -)  [D escalar]",
    "R2": "Diag(g) -> DLR(g, -, -)  [D diagonal]",
    "R3": "ILR(u,w) -> DLR(1, u, w)  [D identidad, rango 1]",
    "R4": "cierre WY: (D1-U1W1^T)(D2-U2W2^T) = D1D2 - [U1, D1U2-U1(W1^T U2)] [D2W1, W2]^T",
    "R5": "plegado de escritura: (V K^T)(D-UW^T) = V (D K - W (U^T K))^T",
    "R6": "realificacion: Rot/Scal/Diag-por-pares sobre R^{2m} == Diag compleja sobre C^m",
    "R7": "cierre monomial: (P1 D1)(P2 D2) = (P1P2)(P2^T D1 P2 D2) -> scan compacto",
    "R8": "exp(-c k k^T) = I - ((1-e^{-c|k|^2})/|k|^2) k k^T",
    "R9": "fusion W==K: (I+M)^{-1} M = I - (I+M)^{-1}  -> pseudo-valores V-Z, una sola forma bilineal",
    "L-lift": "levantamiento: S(D-UW^T)+VK^T = S D + [V, -SU][K, W]^T; Z=SU por sistema triangular (UT)",
    "L-dec": "decaimiento: identidad -> nada; escalar -> mascara segsum CxC; diagonal -> factorizado o por pares",
}


class NotInClass(Exception):
    pass


# ============================================================================ precision

# modo -> (dtype de almacenamiento/matmul, redondeo de operandos de matmul, dtype de compuertas/solve/estado)
MODES = {
    "fp64": (torch.float64, None, torch.float64),
    "fp32": (torch.float32, None, torch.float32),
    "bf16e": (torch.float32, torch.bfloat16, torch.float32),  # emula tensor core: operandos bf16, acumula fp32
    "fp16e": (torch.float32, torch.float16, torch.float32),
    "bf16": (torch.bfloat16, None, torch.float32),  # bf16 nativo (MPS): matmuls y salidas en bf16
}


def _cplx(dt):
    return {torch.float64: torch.complex128, torch.float32: torch.complex64}.get(dt, dt)


class Prec:
    def __init__(self, mode, is_complex=False):
        sd, emul, hd = MODES[mode]
        if is_complex:
            if sd == torch.bfloat16:
                raise NotInClass("complejo en bf16 nativo no soportado")
            sd, hd = _cplx(sd), _cplx(hd)
        self.sd, self.emul, self.hd = sd, emul, hd

    def rnd(self, x):
        if self.emul is None:
            return x
        if x.is_complex():
            return torch.complex(x.real.to(self.emul).to(x.real.dtype), x.imag.to(self.emul).to(x.imag.dtype))
        return x.to(self.emul).to(x.dtype)

    def mm(self, a, b):
        return self.rnd(a) @ self.rnd(b)


# ============================================================================ especificacion densa (referencia)


def dense_atom(at, dk, dtype):
    if isinstance(at, Scal):
        return at.a.to(dtype)[..., None, None] * torch.eye(dk, dtype=dtype, device=at.a.device)
    if isinstance(at, Diag):
        return torch.diag_embed(at.g.to(dtype))
    if isinstance(at, ILR):
        return torch.eye(dk, dtype=dtype, device=at.u.device) - at.u.to(dtype)[..., :, None] * at.w.to(dtype)[..., None, :]
    if isinstance(at, DLR):
        return torch.diag_embed(at.d.to(dtype)) - at.U.to(dtype) @ at.W.to(dtype).transpose(-1, -2)
    if isinstance(at, ExpR1):
        k = at.k.to(dtype)
        return torch.linalg.matrix_exp(-at.c.to(dtype)[..., None, None] * k[..., :, None] * k[..., None, :])
    if isinstance(at, Rot):
        c, s = torch.cos(at.theta).to(dtype), torch.sin(at.theta).to(dtype)
        R = torch.zeros(*at.theta.shape[:2], dk, dk, dtype=dtype, device=at.theta.device)
        i = torch.arange(dk // 2, device=at.theta.device)
        R[..., 2 * i, 2 * i] = c
        R[..., 2 * i, 2 * i + 1] = -s
        R[..., 2 * i + 1, 2 * i] = s
        R[..., 2 * i + 1, 2 * i + 1] = c
        return R
    if isinstance(at, Perm):
        P = torch.zeros(*at.idx.shape[:2], dk, dk, dtype=dtype, device=at.idx.device)
        P.scatter_(-2, at.idx[..., None, :], 1.0)  # P[idx[j], j] = 1
        return P
    raise TypeError(at)


def dense_step(st, dk, dtype):
    A = None
    for at in st.trans:
        M = dense_atom(at, dk, dtype)
        A = M if A is None else A @ M
    return A


@torch.no_grad()
def ref_sequential(steps, q, dtype=torch.float64):
    """Recurrencia secuencial ingenua con matrices densas d x d (la especificacion)."""
    N, L, dk = q.shape
    dv = next(st.write.v.shape[-1] for st in steps if st.write is not None)
    mats = [(dense_step(st, dk, dtype), st.write) for st in steps]
    S = torch.zeros(N, dv, dk, dtype=dtype, device=q.device)
    out = torch.empty(N, L, dv, dtype=dtype, device=q.device)
    qd = q.to(dtype)
    for t in range(L):
        for A, wr in mats:
            S = S @ A[:, t]
            if wr is not None:
                S = S + wr.v[:, t].to(dtype)[:, :, None] * wr.k[:, t].to(dtype)[:, None, :]
        out[:, t] = (S @ qd[:, t, :, None])[..., 0]
    return out


# ============================================================================ baseline: secuencial estructurado


@torch.no_grad()
def seq_struct(steps, q, mode="fp32"):
    """Recurrencia secuencial aplicando cada atomo en su forma factorizada (O(dv*dk*r) por paso)."""
    P = Prec(mode)
    dt = P.hd  # estado en fp32/fp64
    N, L, dk = q.shape
    dv = next(st.write.v.shape[-1] for st in steps if st.write is not None)
    S = torch.zeros(N, dv, dk, dtype=dt, device=q.device)
    out = torch.empty(N, L, dv, dtype=dt, device=q.device)
    r = P.rnd
    for t in range(L):
        for st in steps:
            for at in st.trans:
                if isinstance(at, Scal):
                    S = S * at.a[:, t, None, None]
                elif isinstance(at, Diag):
                    S = S * at.g[:, t, None, :]
                elif isinstance(at, ILR):
                    S = S - (r(S) @ r(at.u[:, t, :, None])) * at.w[:, t, None, :]
                elif isinstance(at, DLR):
                    S = S * at.d[:, t, None, :] - (r(S) @ r(at.U[:, t])) @ r(at.W[:, t].transpose(-1, -2))
                elif isinstance(at, ExpR1):
                    k = at.k[:, t]
                    lam = (k * k).sum(-1)
                    coef = -torch.expm1(-at.c[:, t] * lam) / lam
                    S = S - (r(S) @ r((coef[:, None] * k)[:, :, None])) * k[:, None, :]
                elif isinstance(at, Rot):
                    c, s = torch.cos(at.theta[:, t]), torch.sin(at.theta[:, t])
                    x, y = S[..., 0::2], S[..., 1::2]
                    S = torch.stack([x * c[:, None] + y * s[:, None], -x * s[:, None] + y * c[:, None]], -1).reshape(N, dv, dk)
                elif isinstance(at, Perm):
                    S = torch.gather(S, -1, at.idx[:, t, None, :].expand(N, dv, dk))
            if st.write is not None:
                S = S + r(st.write.v[:, t, :, None]) * r(st.write.k[:, t, None, :])
        out[:, t] = (r(S) @ r(q[:, t, :, None]))[..., 0]
    return out


# ============================================================================ canonicalizador (reglas)

_KIND = {"identity": 0, "scalar": 1, "diagonal": 2}


def _join(a, b):
    return a if _KIND[a] >= _KIND[b] else b


def _dmul(D1, D2):
    if D1 is None:
        return D2
    if D2 is None:
        return D1
    return D1 * D2


def _dscale(X, D):  # X [N,L,dk,r] escalado por filas con Diag(D)
    return X if D is None else X * D[..., :, None]


@dataclass
class DLRForm:
    D: torch.Tensor | None  # None (identidad), [N,L,1] (escalar) o [N,L,dk]
    kind: str
    U: torch.Tensor | None = None  # [N,L,dk,r]
    W: torch.Tensor | None = None
    Wtag: tuple = ()  # procedencia simbolica de cada columna de W (para R9)


def _atom_to_dlr(at, log):
    if isinstance(at, Scal):
        log.add("R1")
        return DLRForm(at.a[..., None], "scalar")
    if isinstance(at, Diag):
        log.add("R2")
        return DLRForm(at.g, "diagonal")
    if isinstance(at, ILR):
        log.add("R3")
        return DLRForm(None, "identity", at.u[..., None], at.w[..., None], (id(at.w),))
    if isinstance(at, DLR):
        return DLRForm(at.d, "diagonal", at.U, at.W, (None,) * at.U.shape[-1])
    if isinstance(at, ExpR1):
        log.add("R8")
        k = at.k
        lam = (k * k).sum(-1)
        coef = -torch.expm1(-at.c * lam) / lam
        log.add("R3")
        return DLRForm(None, "identity", (coef[..., None] * k)[..., None], k[..., None], (id(k),))
    if isinstance(at, Rot):
        raise NotInClass("Rot: I - R tiene rango 2 por bloque (rango dk en total); requiere R6 (cambio de anillo)")
    if isinstance(at, Perm):
        raise NotInClass("Perm: I - P tiene rango hasta dk; no hay forma DLR compacta (requiere R7 y otro lowering)")
    raise TypeError(at)


def _dlr_mul(A, B, log):
    """R4 (cierre WY). A*B con A = D1 - U1 W1^T, B = D2 - U2 W2^T."""
    D = _dmul(A.D, B.D)
    kind = _join(A.kind, B.kind)
    Us, Ws, tags = [], [], []
    if A.U is not None:
        Us.append(A.U)
        Ws.append(_dscale(A.W, B.D))
        tags += list(A.Wtag) if B.D is None else [None] * A.U.shape[-1]
    if B.U is not None:
        U2 = _dscale(B.U, A.D)
        if A.U is not None:
            U2 = U2 - A.U @ (A.W.transpose(-1, -2) @ B.U)
        Us.append(U2)
        Ws.append(B.W)
        tags += list(B.Wtag)
    log.add("R4")
    U = torch.cat(Us, -1) if Us else None
    W = torch.cat(Ws, -1) if Ws else None
    return DLRForm(D, kind, U, W, tuple(tags))


@dataclass
class Canon:
    q: torch.Tensor
    D: torch.Tensor | None
    kind: str
    U: torch.Tensor | None
    W: torch.Tensor | None
    V: torch.Tensor  # [N,L,dv,rw]
    K: torch.Tensor  # [N,L,dk,rw]
    merge: bool
    real_out: bool = False
    read_every: int = 1  # politica "expand": se leen las posiciones read_every-1 :: read_every
    log: list = field(default_factory=list)

    @property
    def r(self):
        return 0 if self.U is None else self.U.shape[-1]

    @property
    def rw(self):
        return self.V.shape[-1]


def _complexify(steps, q, log):
    """R6: realificacion R^{2m} = C^m.  Solo si todos los atomos son C-lineales."""
    new = []
    for st in steps:
        trans = []
        for at in st.trans:
            if isinstance(at, Rot):
                trans.append(Diag(torch.exp(-1j * at.theta.to(torch.float64)).to(_cplx(at.theta.dtype))))
            elif isinstance(at, Scal):
                trans.append(Scal(at.a.to(_cplx(at.a.dtype))))
            elif isinstance(at, Diag):
                if not torch.allclose(at.g[..., 0::2], at.g[..., 1::2]):
                    raise NotInClass("R6: Diag no constante por pares -> no es C-lineal")
                trans.append(Diag(at.g[..., 0::2].to(_cplx(at.g.dtype))))
            else:
                raise NotInClass(f"R6: {type(at).__name__} no es C-lineal; no se puede realificar")
        wr = st.write
        if wr is not None:
            wr = Write(wr.v.to(_cplx(wr.v.dtype)), torch.complex(wr.k[..., 0::2], wr.k[..., 1::2]))
        new.append(Step(trans, wr))
    log.append("R6")
    return new, torch.conj(torch.complex(q[..., 0::2], q[..., 1::2]))


def canonicalize(steps, q, policy="fold"):
    """Lleva la ley a forma canonica DLR por reglas.  policy: 'fold' (sub-pasos -> un paso de rango n)
    o 'expand' (sub-pasos -> pasos de tiempo, lectura cada n)."""
    log = []
    real_out = False
    if any(isinstance(at, Rot) for st in steps for at in st.trans):
        steps, q = _complexify(steps, q, log)
        real_out = True
    logset = set()
    forms = []
    for st in steps:
        A = None
        for at in st.trans:
            F = _atom_to_dlr(at, logset)
            A = F if A is None else _dlr_mul(A, F, logset)
        forms.append((A, st.write))

    def wr_parts(wr):
        return wr.v[..., None], wr.k[..., None], (id(wr.k),)

    if policy == "expand" and len(forms) > 1:
        logset.add("expand")
        n = len(forms)
        parts = [(A, *wr_parts(wr)) for A, wr in forms]
        kinds = [A.kind for A, *_ in parts]
        kind = max(kinds, key=lambda k: _KIND[k])
        ranks = {0 if A.U is None else A.U.shape[-1] for A, *_ in parts}
        if len(ranks) != 1:
            raise NotInClass("expand: rangos distintos por sub-paso")
        N, L, dk = q.shape

        def il(xs):  # intercalar en el tiempo [N,L,...] x n -> [N,L*n,...]
            return torch.stack(xs, 2).reshape(N, L * n, *xs[0].shape[2:])

        def fullD(A):
            if A.D is None:
                return torch.ones(N, L, 1 if kind != "diagonal" else dk, dtype=q.real.dtype, device=q.device)
            return A.D if A.D.shape[-1] == (1 if kind != "diagonal" else dk) else A.D.expand(N, L, dk)

        D = None if kind == "identity" else il([fullD(A) for A, *_ in parts])
        U = None if ranks == {0} else il([A.U for A, *_ in parts])
        W = None if ranks == {0} else il([A.W for A, *_ in parts])
        V = il([p[1] for p in parts])
        K = il([p[2] for p in parts])
        merge = U is not None and all(A.Wtag == tg for A, _, _, tg in parts)
        qz = [torch.zeros_like(q)] * (n - 1) + [q]
        c = Canon(il(qz), D, kind, U, W, V, K, merge, real_out, n)
    else:
        A, wr = forms[0]
        V, K, Ktag = wr_parts(wr) if wr is not None else (None, None, ())
        for A2, wr2 in forms[1:]:
            if K is not None:  # R5: (V K^T) A2
                K2 = _dscale(K, A2.D)
                if A2.U is not None:
                    K2 = K2 - A2.W @ (A2.U.transpose(-1, -2) @ K)
                if A2.D is not None or A2.U is not None:
                    logset.add("R5")
                    Ktag = (None,) * K.shape[-1]
                K = K2
            A = _dlr_mul(A, A2, logset)
            if wr2 is not None:
                v2, k2, t2 = wr_parts(wr2)
                V = v2 if V is None else torch.cat([V, v2], -1)
                K = k2 if K is None else torch.cat([K, k2], -1)
                Ktag = tuple(Ktag) + t2
        merge = A.U is not None and A.Wtag == Ktag and None not in Ktag
        c = Canon(q, A.D, A.kind, A.U, A.W, V, K, merge, real_out, 1)
    if c.U is not None:
        logset.add("L-lift")
    if c.merge:
        logset.add("R9")
    logset.add(f"L-dec:{c.kind}")
    c.log = log + sorted(logset)
    return c


# ============================================================================ plantilla generica por chunks

NEG = -1e30


def _bil(P, Y, X, LY, LX, strict, strategy, stats):
    """Forma bilineal con decaimiento:  G[(t,j),(s,l)] = sum_i Y[t,j,i] X[s,l,i] exp(LY[t,i]-LX[s,i]),
    enmascarada a s<t (strict) o s<=t.   Y [N,n,C,ry,dk], X [N,n,C,rx,dk], LY/LX [N,n,C,dk|1] o None."""
    N, n, C, ry, dk = Y.shape
    rx = X.shape[3]
    mask = torch.tril(torch.ones(C, C, dtype=torch.bool, device=Y.device), -1 if strict else 0)
    m6 = mask[:, None, :, None]
    if LY is None:  # identidad
        G = P.mm(Y.reshape(N, n, C * ry, dk), X.reshape(N, n, C * rx, dk).transpose(-1, -2))
        G = G.view(N, n, C, ry, C, rx) * m6
    elif LY.shape[-1] == 1:  # escalar: mascara segsum (estable)
        seg = LY[..., :, None, 0] - LX[..., None, :, 0]
        E = torch.exp(torch.where(mask, seg, NEG)).to(P.sd)
        G = P.mm(Y.reshape(N, n, C * ry, dk), X.reshape(N, n, C * rx, dk).transpose(-1, -2))
        G = G.view(N, n, C, ry, C, rx) * E[:, :, :, None, :, None]
    elif strategy == "factorized":  # diagonal, reescalado (matmul; riesgo de overflow)
        Yd = Y * torch.exp(LY).to(P.sd)[:, :, :, None, :]
        Xd = X * torch.exp(-LX).to(P.sd)[:, :, :, None, :]
        G = P.mm(Yd.reshape(N, n, C * ry, dk), Xd.reshape(N, n, C * rx, dk).transpose(-1, -2))
        G = G.view(N, n, C, ry, C, rx) * m6
    elif strategy == "pairwise":  # diagonal, decaimiento por pares materializado (estable, C*C*dk)
        seg = LY[:, :, :, None, :] - LX[:, :, None, :, :]
        E = torch.exp(torch.where(mask[:, :, None], seg, NEG)).to(P.sd)
        if stats is not None:
            stats["pair_bytes"] = max(stats.get("pair_bytes", 0), E.numel() * E.element_size())
        G = torch.einsum("abtid,absjd,abtsd->abtisj", P.rnd(Y), P.rnd(X), P.rnd(E))
    else:
        raise ValueError(strategy)
    return G.reshape(N, n, C * ry, C * rx)


@torch.no_grad()
def chunk_generic(can: Canon, C, strategy="factorized", mode="fp32", use_merge=True, stats=None):
    """UNA plantilla para toda la clase DLR.  Por chunk (S0 = estado entrante):
         Z = S_{t-1} U_t  resuelto por  (I + M) Z = Ut S0^T + Nm V            (UT, sistema triangular)
         o_t = S0 (gamma_t q_t) + sum_{s<=t} (V_s K_s^T - Z_s W_s^T) Diag(gamma_t/gamma_s) q_t
         S_C = S0 Diag(gamma_C) + sum_s (V_s K_s^T - Z_s W_s^T) Diag(gamma_C/gamma_s)
    Los casos r=0, D identidad/escalar y W==K son simplificaciones simbolicas de esta misma formula."""
    is_c = can.q.is_complex()
    P = Prec(mode, is_c)
    sd, hd = P.sd, P.hd
    q = can.q.to(sd)
    N, L, dk = q.shape
    assert L % C == 0, (L, C)
    n = L // C
    rw, r = can.rw, can.r
    dv = can.V.shape[2]
    merged = use_merge and can.merge and r == rw
    if can.kind == "identity":
        Lam = Lex = LamC = None
    else:
        lg = torch.log(can.D.to(hd))
        lg = lg.expand(N, L, lg.shape[-1]).reshape(N, n, C, -1)
        Lam = lg.cumsum(2)
        Lex = Lam - lg
        LamC = Lam[:, :, -1:, :]
    ex = lambda X: torch.exp(X).to(sd)  # noqa: E731
    qc = q.view(N, n, C, dk)
    Kc = can.K.to(sd).view(N, n, C, dk, rw).transpose(-1, -2)
    Vf = can.V.to(sd).view(N, n, C, dv, rw).transpose(-1, -2).reshape(N, n, C * rw, dv)
    Qt = qc if Lam is None else qc * ex(Lam)
    Kh = (Kc if Lam is None else Kc * ex(LamC - Lam)[:, :, :, None, :]).reshape(N, n, C * rw, dk)
    PK = _bil(P, qc[:, :, :, None, :], Kc, Lam, Lam, False, strategy, stats)  # [N,n,C,C*rw]
    keep = [Qt, Kh, PK]
    if r:
        Uc = can.U.to(sd).view(N, n, C, dk, r).transpose(-1, -2)
        Wc = can.W.to(sd).view(N, n, C, dk, r).transpose(-1, -2)
        Ut = (Uc if Lex is None else Uc * ex(Lex)[:, :, :, None, :]).reshape(N, n, C * r, dk)
        M = _bil(P, Uc, Wc, Lex, Lam, True, strategy, stats)
        IM = (torch.eye(C * r, dtype=hd, device=q.device) + M.to(hd))
        solve = lambda B: torch.linalg.solve_triangular(IM, B.to(hd), upper=False, unitriangular=True).to(sd)  # noqa: E731
        Wt = solve(Ut)
        if merged:
            Vt = solve(Vf)
            keep += [Wt, Vt]
        else:
            Nm = _bil(P, Uc, Kc, Lex, Lam, True, strategy, stats)
            Uv = solve(P.mm(Nm, Vf))
            PW = _bil(P, qc[:, :, :, None, :], Wc, Lam, Lam, False, strategy, stats)
            Wh = (Wc if Lam is None else Wc * ex(LamC - Lam)[:, :, :, None, :]).reshape(N, n, C * r, dk)
            keep += [Wt, Uv, PW, Wh]
    gC = None if Lam is None else torch.exp(LamC[:, :, 0, :]).to(hd)  # [N,n,dk|1]
    S = torch.zeros(N, dv, dk, dtype=hd, device=q.device)
    O = torch.empty(N, n, C, dv, dtype=sd, device=q.device)
    for c in range(n):
        St = S.to(sd).transpose(-1, -2)  # [N,dk,dv]
        if r and merged:
            Vv = Vt[:, c] - P.mm(Wt[:, c], St)  # pseudo-valores V - Z
            O[:, c] = P.mm(Qt[:, c], St) + P.mm(PK[:, c], Vv)
            upd = P.mm(Vv.transpose(-1, -2), Kh[:, c])
        else:
            o = P.mm(Qt[:, c], St) + P.mm(PK[:, c], Vf[:, c])
            upd = P.mm(Vf[:, c].transpose(-1, -2), Kh[:, c])
            if r:
                Z = P.mm(Wt[:, c], St) + Uv[:, c]
                o = o - P.mm(PW[:, c], Z)
                upd = upd - P.mm(Z.transpose(-1, -2), Wh[:, c])
            O[:, c] = o
        S = (S if gC is None else S * gC[:, c][:, None, :]) + upd.to(hd)
    out = O.reshape(N, L, dv)
    if can.read_every > 1:
        out = out[:, can.read_every - 1 :: can.read_every]
    if can.real_out:
        out = out.real
    if stats is not None:
        stats["inter_bytes"] = sum(t.numel() * t.element_size() for t in keep)
        stats["merged"] = merged
    return out


# ============================================================================ baseline: scan asociativo ingenuo (d x d)


def _dense_affine(steps, dk, dtype):
    """(A_t, B_t) densos de cada token (sub-pasos plegados por composicion)."""
    A = B = None
    for st in steps:
        M = dense_step(st, dk, dtype)
        Bj = None if st.write is None else st.write.v.to(dtype)[..., :, None] * st.write.k.to(dtype)[..., None, :]
        if A is None:
            A, B = M, Bj
        else:
            A, B = A @ M, (B @ M if B is not None else None)
            if Bj is not None:
                B = Bj if B is None else B + Bj
    return A, B


def _scan(A, B, comb):
    """Scan inclusivo work-efficient (par/impar recursivo).  comb(x, y) = 'primero x, despues y'."""
    L = A.shape[1]
    if L == 1:
        return A, B
    A2, B2 = comb(A[:, 0::2], B[:, 0::2], A[:, 1::2], B[:, 1::2])
    Ap, Bp = _scan(A2, B2, comb)
    oA, oB = torch.empty_like(A), torch.empty_like(B)
    oA[:, 1::2], oB[:, 1::2] = Ap, Bp
    oA[:, 0], oB[:, 0] = A[:, 0], B[:, 0]
    if L > 2:
        eA, eB = comb(Ap[:, :-1], Bp[:, :-1], A[:, 2::2], B[:, 2::2])
        oA[:, 2::2], oB[:, 2::2] = eA, eB
    return oA, oB


def _comb_dense(A1, B1, A2, B2):
    return A1 @ A2, B1 @ A2 + B2


@torch.no_grad()
def scan_dense(steps, q, dtype=torch.float32, stats=None):
    N, L, dk = q.shape
    A, B = _dense_affine(steps, dk, dtype)
    if stats is not None:
        stats["inter_bytes"] = 2 * (A.numel() + B.numel()) * A.element_size()
    _, Bh = _scan(A, B, _comb_dense)
    return (Bh @ q.to(dtype)[..., None])[..., 0]


# ============================================================================ lowering 2: scan sobre representacion compacta (R7)


def _monomial_rep(steps, dtype):
    """Pliega cada paso Perm/Diag/Scal a (idx, s) con (S A)[:, j] = S[:, idx[j]] s[j]."""
    idx = s = None
    for st in steps:
        for at in st.trans:
            if isinstance(at, Perm):
                i2, s2 = at.idx, torch.ones(at.idx.shape, dtype=dtype, device=at.idx.device)
            elif isinstance(at, Diag):
                s2 = at.g.to(dtype)
                i2 = torch.arange(s2.shape[-1], device=s2.device).expand(s2.shape)
            elif isinstance(at, Scal):
                i2, s2 = None, at.a.to(dtype)[..., None]
            else:
                raise NotInClass(f"R7: {type(at).__name__} no es monomial")
            if i2 is None:
                s = s2 if s is None else s * s2
                continue
            if idx is None:
                idx, s = i2, (s2 if s is None else s * s2)
            else:  # (P1 D1)(P2 D2): idx = idx1[idx2], s = s1[idx2] * s2
                idx, s = torch.gather(idx, -1, i2), torch.gather(s, -1, i2) * s2
    return idx, s


def _comb_mono(A1, B1, A2, B2):
    i1, s1 = A1[..., 0, :].long(), A1[..., 1, :]
    i2, s2 = A2[..., 0, :].long(), A2[..., 1, :]
    i = torch.gather(i1, -1, i2)
    s = torch.gather(s1, -1, i2) * s2
    dv = B1.shape[-2]
    Bn = torch.gather(B1, -1, i2[..., None, :].expand(*i2.shape[:-1], dv, i2.shape[-1])) * s2[..., None, :] + B2
    return torch.stack([i.to(s.dtype), s], -2), Bn


@torch.no_grad()
def scan_compact(steps, q, dtype=torch.float32, stats=None):
    if len(steps) != 1 or steps[0].write is None:
        raise NotInClass("scan compacto: un solo sub-paso con escritura")
    idx, s = _monomial_rep(steps, dtype)
    wr = steps[0].write
    B = wr.v.to(dtype)[..., :, None] * wr.k.to(dtype)[..., None, :]
    A = torch.stack([idx.to(dtype), s], -2)  # [N,L,2,dk] (indices guardados como float exactos)
    if stats is not None:
        stats["inter_bytes"] = 2 * (A.numel() + B.numel()) * A.element_size()
    _, Bh = _scan(A, B, _comb_mono)
    return (Bh @ q.to(dtype)[..., None])[..., 0]


# ============================================================================ kernels "a mano" (para comparar)


@torch.no_grad()
def ssd_hand(q, k, v, a, C, mode="fp32"):
    """SSD / Mamba-2 por chunks, escrito a mano para decaimiento escalar."""
    P = Prec(mode)
    sd, hd = P.sd, P.hd
    N, L, dk = q.shape
    dv = v.shape[-1]
    n = L // C
    la = torch.log(a.to(hd)).view(N, n, C).cumsum(-1)
    mask = torch.tril(torch.ones(C, C, dtype=torch.bool, device=q.device))
    E = torch.exp(torch.where(mask, la[..., :, None] - la[..., None, :], NEG)).to(sd)
    qc, kc, vc = q.to(sd).view(N, n, C, dk), k.to(sd).view(N, n, C, dk), v.to(sd).view(N, n, C, dv)
    att = P.mm(qc, kc.transpose(-1, -2)) * E
    O = P.mm(att, vc)
    qd = qc * torch.exp(la).to(sd)[..., None]
    kd = kc * torch.exp(la[..., -1:] - la).to(sd)[..., None]
    dS = P.mm(vc.transpose(-1, -2), kd)
    g = torch.exp(la[..., -1]).to(hd)
    S = torch.zeros(N, dv, dk, dtype=hd, device=q.device)
    for c in range(n):
        O[:, c] = O[:, c] + P.mm(qd[:, c], S.to(sd).transpose(-1, -2))
        S = S * g[:, c, None, None] + dS[:, c].to(hd)
    return O.reshape(N, L, dv)


@torch.no_grad()
def deltanet_hand(q, k, v, beta, C, mode="fp32"):
    """DeltaNet por chunks (WY/UT), escrito a mano siguiendo Yang et al. 2024."""
    P = Prec(mode)
    sd, hd = P.sd, P.hd
    N, L, dk = q.shape
    dv = v.shape[-1]
    n = L // C
    qc, kc = q.to(sd).view(N, n, C, dk), k.to(sd).view(N, n, C, dk)
    b = beta.to(sd).view(N, n, C, 1)
    kb, vb = kc * b, v.to(sd).view(N, n, C, dv) * b
    A = torch.tril(P.mm(kb, kc.transpose(-1, -2)), -1)
    IA = torch.eye(C, dtype=hd, device=q.device) + A.to(hd)
    sol = lambda X: torch.linalg.solve_triangular(IA, X.to(hd), upper=False, unitriangular=True).to(sd)  # noqa: E731
    Wm, Um = sol(kb), sol(vb)
    att = torch.tril(P.mm(qc, kc.transpose(-1, -2)))
    S = torch.zeros(N, dv, dk, dtype=hd, device=q.device)
    O = torch.empty(N, n, C, dv, dtype=sd, device=q.device)
    for c in range(n):
        St = S.to(sd).transpose(-1, -2)
        u = Um[:, c] - P.mm(Wm[:, c], St)
        O[:, c] = P.mm(qc[:, c], St) + P.mm(att[:, c], u)
        S = S + P.mm(u.transpose(-1, -2), kc[:, c]).to(hd)
    return O.reshape(N, L, dv)


# ============================================================================ punto de entrada


def derive_and_run(steps, q, C, strategy="factorized", mode="fp32", policy="fold", use_merge=True, stats=None):
    """Intenta la plantilla DLR; si la ley no esta en la clase, cae al scan compacto (R7)."""
    try:
        can = canonicalize(steps, q, policy)
    except NotInClass as e:
        if stats is not None:
            stats["route"] = "scan-compacto"
            stats["why"] = str(e)
        P = Prec(mode)
        return scan_compact(steps, q, dtype=P.hd, stats=stats).to(P.sd), ["R7", "scan-compacto"]
    if stats is not None:
        stats["route"] = "chunk-DLR"
        stats["r"], stats["rw"], stats["kind"] = can.r, can.rw, can.kind
    return chunk_generic(can, C * can.read_every, strategy, mode, use_merge, stats), can.log
