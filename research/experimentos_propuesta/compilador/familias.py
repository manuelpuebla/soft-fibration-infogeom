"""familias.py -- especificacion algebraica de cada ley (lo UNICO que se escribe por familia).

Cada entrada de FAMILIAS es una funcion p -> lista de Step.  No hay codigo de kernel por familia.
Convencion: S_t = S_{t-1} A_t + B_t, o_t = S_t q_t (estado fila, S in R^{dv x dk}).
"""
from __future__ import annotations

import torch

from derivador import DLR, ILR, Diag, ExpR1, Perm, Rot, Scal, Step, Write


def make_params(N, L, dk, dv, seed=0, lam=0.2, dtype=torch.float64):
    """Entradas sinteticas con la forma de las reales: claves y consultas normalizadas en L2, beta en (0,1),
    compuertas con log-decaimiento por paso ~ U(0, lam)."""
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s: torch.randn(*s, generator=g, dtype=dtype)  # noqa: E731
    ru = lambda *s: torch.rand(*s, generator=g, dtype=dtype)  # noqa: E731
    nz = lambda x: x / x.norm(dim=-1, keepdim=True)  # noqa: E731
    p = {
        "q": nz(rn(N, L, dk)),
        "k": nz(rn(N, L, dk)), "k2": nz(rn(N, L, dk)),
        "v": rn(N, L, dv), "v2": rn(N, L, dv),
        "beta": torch.sigmoid(rn(N, L)), "beta2": torch.sigmoid(rn(N, L)),
        "a": torch.exp(-lam * ru(N, L)),  # escalar
        "alpha": torch.exp(-lam * ru(N, L, dk)),  # diagonal
        "kappa": nz(rn(N, L, dk)), "aa": torch.sigmoid(rn(N, L, dk)),  # RWKV-7
        "theta": (torch.pi / 4) * ru(N, L, dk // 2),  # rotaciones
        "perm": torch.argsort(torch.rand(N, L, dk, generator=g), dim=-1),
    }
    return p


def _efla_coef(beta, k):
    lam = (k * k).sum(-1)
    return -torch.expm1(-beta * lam) / lam


FAMILIAS = {
    # --- leyes conocidas (FLA y afines) ---
    "escalar (Mamba-2/SSD)": lambda p: [Step([Scal(p["a"])], Write(p["v"], p["k"]))],
    "diagonal (GLA)": lambda p: [Step([Diag(p["alpha"])], Write(p["v"], p["k"]))],
    "DeltaNet": lambda p: [Step([ILR(p["beta"][..., None] * p["k"], p["k"])], Write(p["beta"][..., None] * p["v"], p["k"]))],
    "DeltaNet beta en (0,2) (autovalores negativos)": lambda p: [Step([ILR(2 * p["beta"][..., None] * p["k"], p["k"])],
                                                               Write(2 * p["beta"][..., None] * p["v"], p["k"]))],
    "Gated DeltaNet": lambda p: [Step([Scal(p["a"]), ILR(p["beta"][..., None] * p["k"], p["k"])],
                                      Write(p["beta"][..., None] * p["v"], p["k"]))],
    "KDA (diag*Householder)": lambda p: [Step([Diag(p["alpha"]), ILR(p["beta"][..., None] * p["k"], p["k"])],
                                              Write(p["beta"][..., None] * p["v"], p["k"]))],
    "DeltaProduct n_h=2": lambda p: [
        Step([ILR(p["beta"][..., None] * p["k"], p["k"])], Write(p["beta"][..., None] * p["v"], p["k"])),
        Step([ILR(p["beta2"][..., None] * p["k2"], p["k2"])], Write(p["beta2"][..., None] * p["v2"], p["k2"]))],
    "DPLR (RWKV-7)": lambda p: [Step([DLR(p["alpha"], p["kappa"][..., None], (p["aa"] * p["kappa"])[..., None])],
                                     Write(p["v"], p["k"]))],
    # --- leyes con atomos que piden una regla extra ---
    "exp rango 1 (tipo EFLA)": lambda p: [Step([ExpR1(p["beta"], p["k"])],
                                               Write(_efla_coef(p["beta"], p["k"])[..., None] * p["v"], p["k"]))],
    "rotacion+escalar (tipo Mamba-3)": lambda p: [Step([Scal(p["a"]), Rot(p["theta"])], Write(p["v"], p["k"]))],
    "monomial (PD-SSM)": lambda p: [Step([Perm(p["perm"]), Diag(p["alpha"])], Write(p["v"], p["k"]))],
    # --- combinacion nueva (no esta en FLA) ---
    "Gated DeltaProduct diag (nueva)": lambda p: [
        Step([Diag(p["alpha"]), ILR(p["beta"][..., None] * p["k"], p["k"])], Write(p["beta"][..., None] * p["v"], p["k"])),
        Step([ILR(p["beta2"][..., None] * p["k2"], p["k2"])], Write(p["beta2"][..., None] * p["v2"], p["k2"]))],
    "rotacion+Householder (no C-lineal)": lambda p: [Step([Rot(p["theta"]), ILR(p["beta"][..., None] * p["k"], p["k"])],
                                                          Write(p["beta"][..., None] * p["v"], p["k"]))],
}


def build(name, p, dtype):
    """Instancia la ley con los parametros casteados a dtype, preservando la identidad de objetos
    (dos usos del mismo tensor siguen siendo el mismo objeto: lo necesita la regla R9)."""
    memo = {}

    def c(x):
        if x.dtype in (torch.int64,):
            return x
        if id(x) not in memo:
            memo[id(x)] = x.to(dtype)
        return memo[id(x)]

    pc = {k: c(v) for k, v in p.items()}
    return FAMILIAS[name](pc), pc["q"]
