"""adversarial.py -- casos adversos que el piloto no probo.  Reutiliza derivador.py/familias.py sin modificarlos.
A1 longitud no multiplo del chunk; A2 compuerta exactamente 0 (reset); A3 underflow de la compuerta en fp32;
A4 autovalores negativos en compuerta escalar/diagonal; A5 condicionamiento del sistema UT (beta ~ 2, claves
correlacionadas, C >= dk); A6 barrido denso del umbral de la bajada factorizada; A7 fragilidad de R9;
A8 traza de operaciones generico-con-R9 vs 'a mano'; A9 metrica global vs por posicion.
Uso: python adversarial.py [A1 A2 ...]  (sin argumentos: todos)"""
import collections
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch  # noqa: E402

torch.set_num_threads(2)
from derivador import (ILR, Diag, Scal, Step, Write, canonicalize, chunk_generic, deltanet_hand,  # noqa: E402
                       derive_and_run, ref_sequential, seq_struct)
from familias import build, make_params  # noqa: E402

SEL = set(sys.argv[1:]) or {f"A{i}" for i in range(1, 10)}


def gerr(o, ref):
    e = ((o.double() - ref).abs().max() / ref.abs().max()).item()
    return e if math.isfinite(e) else float("inf")


def rowerr(o, ref):
    num = (o.double() - ref).norm(dim=-1)
    den = ref.norm(dim=-1)
    m = den > 1e-12 * den.max()
    e = (num[m] / den[m]).max().item()
    return e if math.isfinite(e) else float("inf")


def nanfrac(o):
    return (~torch.isfinite(o)).double().mean().item()


# ---------------------------------------------------------------- A1
if "A1" in SEL:
    p = make_params(2, 1000, 64, 64, seed=1)
    st, q = build("DeltaNet", p, torch.float64)
    try:
        o, _ = derive_and_run(st, q, 64, mode="fp64")
        print("A1 L=1000,C=64: corrio, err", gerr(o, ref_sequential(st, q)))
    except AssertionError as e:
        print(f"A1 L=1000, C=64 (no multiplo): AssertionError {e}")

# ---------------------------------------------------------------- A2 / A3 / A4
def gate_case(tag, name, mutate, modes=("fp64", "fp32")):
    p = make_params(2, 512, 64, 64, seed=2)
    mutate(p)
    s64, q64 = build(name, p, torch.float64)
    ref = ref_sequential(s64, q64)
    for mode in modes:
        st, q = (s64, q64) if mode == "fp64" else build(name, p, torch.float32)
        e_seq = gerr(seq_struct(st, q, mode), ref)
        res = []
        for strat in (["factorized", "pairwise"] if canonicalize(s64, q64).kind == "diagonal" else ["factorized"]):
            o, _ = derive_and_run(st, q, 64, strat, mode)
            res.append(f"{strat}: err={gerr(o, ref):.1e} no-finitos={nanfrac(o):.0%}")
        print(f"{tag} {name:24s} {mode}: seq err={e_seq:.1e} | " + " | ".join(res))


if "A2" in SEL:
    def reset_scal(p):
        p["a"][:, 200] = 0.0

    def reset_diag(p):
        p["alpha"][:, 200, :8] = 0.0
    gate_case("A2 a_t=0 (reset)", "escalar (Mamba-2/SSD)", reset_scal)
    gate_case("A2 a_t=0 (reset)", "Gated DeltaNet", reset_scal)
    gate_case("A2 alpha_t=0 (reset)", "diagonal (GLA)", reset_diag)

if "A3" in SEL:
    def under_scal(p):
        p["a"][:, 200] = math.exp(-120.0)  # representable en fp64; 0 en fp32
    gate_case("A3 a_t=e^-120", "escalar (Mamba-2/SSD)", under_scal)
    gate_case("A3 a_t=e^-120", "Gated DeltaNet", under_scal)

if "A4" in SEL:
    def neg_scal(p):
        g = torch.Generator().manual_seed(9)
        sgn = torch.where(torch.rand(p["a"].shape, generator=g) < 0.3, -1.0, 1.0).to(p["a"].dtype)
        p["a"] = p["a"] * sgn  # a en (-1,1): autovalores negativos en la compuerta

    def neg_diag(p):
        g = torch.Generator().manual_seed(9)
        sgn = torch.where(torch.rand(p["alpha"].shape, generator=g) < 0.3, -1.0, 1.0).to(p["alpha"].dtype)
        p["alpha"] = p["alpha"] * sgn
    gate_case("A4 a in (-1,1)", "escalar (Mamba-2/SSD)", neg_scal)
    gate_case("A4 a in (-1,1)", "Gated DeltaNet", neg_scal)
    gate_case("A4 alpha in (-1,1)", "diagonal (GLA)", neg_diag)
    gate_case("A4 alpha in (-1,1)", "KDA (diag*Householder)", neg_diag)

# ---------------------------------------------------------------- A5
if "A5" in SEL:
    print("A5 DeltaNet: condicionamiento del sistema UT.  err = error global vs ref fp64; seq = recurrencia en la misma precision")
    N, L = 2, 1024
    for dk in (16, 64):
        for keys in ("aleatorias", "correlacionadas"):
            for breg in ("U(0,1)", "U(1.9,2)", "=2"):
                g = torch.Generator().manual_seed(dk + len(keys) + len(breg))
                nz = lambda x: x / x.norm(dim=-1, keepdim=True)  # noqa: E731
                if keys == "aleatorias":
                    k = nz(torch.randn(N, L, dk, generator=g, dtype=torch.float64))
                else:
                    k0 = torch.randn(N, 1, dk, generator=g, dtype=torch.float64)
                    k = nz(k0 + 0.05 * torch.randn(N, L, dk, generator=g, dtype=torch.float64))
                q = nz(torch.randn(N, L, dk, generator=g, dtype=torch.float64))
                v = torch.randn(N, L, dk, generator=g, dtype=torch.float64)
                u = torch.rand(N, L, generator=g, dtype=torch.float64)
                beta = {"U(0,1)": u, "U(1.9,2)": 1.9 + 0.1 * u, "=2": torch.full_like(u, 2.0)}[breg]
                p = {"k": k, "q": q, "v": v, "beta": beta}

                def law(pp):
                    return [Step([ILR(pp["beta"][..., None] * pp["k"], pp["k"])], Write(pp["beta"][..., None] * pp["v"], pp["k"]))]
                s64 = law(p)
                ref = ref_sequential(s64, q)
                p32 = {kk: vv.float() for kk, vv in p.items()}
                s32 = law(p32)
                line = []
                for C in (64, 128):
                    kc = k.view(N, L // C, C, dk)
                    M = torch.tril((beta.view(N, L // C, C, 1) * kc) @ kc.transpose(-1, -2), -1)
                    IM = torch.eye(C, dtype=torch.float64) + M
                    inv = torch.linalg.solve_triangular(IM, torch.eye(C, dtype=torch.float64).expand_as(IM), upper=False, unitriangular=True)
                    ninv = inv.abs().amax(dim=(-1, -2)).max().item()
                    for mode in ("fp32", "bf16e"):
                        e_seq = gerr(seq_struct(s32, p32["q"], mode), ref)
                        o, _ = derive_and_run(s32, p32["q"], C, "factorized", mode)
                        e = gerr(o, ref)
                        line.append(f"C={C} {mode}: {e:.1e}/{e_seq:.1e} (x{e / e_seq:.1f})")
                    line.append(f"C={C} max|(I+M)^-1|={ninv:.1e}")
                print(f"A5 dk={dk:2d} claves {keys:15s} beta {breg:8s} " + " ; ".join(line), flush=True)

# ---------------------------------------------------------------- A6
if "A6" in SEL:
    print("A6 umbral de la bajada factorizada (ley diagonal tipo GLA).  Canal 0 con log-decaimiento constante Lambda/C;")
    print("   k[...,0] = c (resto aleatorio, ||k||=1).  Prediccion del piloto: falla sii Lambda > 88.72 (fp32/bf16e) u 11.09 (fp16e).")
    N, L, C, dk = 1, 256, 64, 64

    def glaw(lam, c, mode):
        g = torch.Generator().manual_seed(4)
        nz = lambda x: x / x.norm(dim=-1, keepdim=True)  # noqa: E731
        rest = nz(torch.randn(N, L, dk - 1, generator=g, dtype=torch.float64)) * math.sqrt(1 - c * c)
        k = torch.cat([torch.full((N, L, 1), c, dtype=torch.float64), rest], -1)
        q = nz(torch.randn(N, L, dk, generator=g, dtype=torch.float64))
        v = torch.randn(N, L, dk, generator=g, dtype=torch.float64)
        lg = 0.05 * torch.rand(N, L, dk, generator=g, dtype=torch.float64)
        lg[..., 0] = lam / C
        alpha = torch.exp(-lg)
        s64 = [Step([Diag(alpha)], Write(v, k))]
        ref = ref_sequential(s64, q)
        s32 = [Step([Diag(alpha.float())], Write(v.float(), k.float()))]
        o, _ = derive_and_run(s32, q.float(), C, "factorized", mode)
        return gerr(o, ref)
    for mode, grid, thr in (("fp32", [86, 88, 88.6, 88.8, 89, 90, 91, 92], 88.72),
                            ("fp16e", [7, 8, 9, 10, 10.5, 11, 11.5, 12, 13, 14, 15, 16, 17, 18], 11.09)):
        for c in (1.0, 0.125, 0.01):
            cells, ok = [], 0
            for lam in grid:
                e = gerr_v = glaw(lam, c, mode)
                fails = (not math.isfinite(e)) or e > 1e-2
                pred = lam > thr
                ok += (fails == pred)
                cells.append(f"{lam:g}:{'X' if fails else '.'}{'' if fails == pred else '!'}({e:.0e})")
            print(f"A6 {mode:5s} c={c:<5g} acierto {ok}/{len(grid)}  " + " ".join(cells), flush=True)

# ---------------------------------------------------------------- A7
if "A7" in SEL:
    p = make_params(2, 256, 64, 64, seed=3)
    k, b, v, q = p["k"], p["beta"][..., None], p["v"], p["q"]
    variantes = {
        "W y K el mismo objeto (familias.py)": [Step([ILR(b * k, k)], Write(b * v, k))],
        "K = k.clone() (mismo valor)": [Step([ILR(b * k, k)], Write(b * v, k.clone()))],
        "W = k * 1.0 (mismo valor)": [Step([ILR(b * k, k * 1.0)], Write(b * v, k))],
        "K = k / ||k|| (k ya normalizada)": [Step([ILR(b * k, k)], Write(b * v, k / k.norm(dim=-1, keepdim=True)))],
    }
    ref = None
    for lab, law in variantes.items():
        c = canonicalize(law, q)
        o = chunk_generic(c, 64, mode="fp64")
        ref = ref_sequential(law, q) if ref is None else ref
        print(f"A7 {lab:38s} R9 (merge)={c.merge!s:5s} err fp64={gerr(o, ref):.1e} reglas={' '.join(c.log)}")

# ---------------------------------------------------------------- A8
if "A8" in SEL:
    from torch.utils._python_dispatch import TorchDispatchMode

    class Rec(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.ops = collections.Counter()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            name = func.overloadpacket.__name__
            if name in ("mm", "bmm", "matmul", "linalg_solve_triangular", "addmm", "baddbmm"):
                shp = tuple(tuple(a.shape) for a in args if isinstance(a, torch.Tensor))
                self.ops[(name, shp)] += 1
            return out
    p = {kk: (vv if vv.dtype == torch.int64 else vv.float()) for kk, vv in make_params(2, 512, 64, 64, seed=3).items()}
    st, q = build("DeltaNet", p, torch.float32)
    can = canonicalize(st, q)
    r1, r2 = Rec(), Rec()
    with r1:
        og = chunk_generic(can, 64)
    with r2:
        oh = deltanet_hand(q, p["k"], p["v"], p["beta"], 64)
    print(f"A8 DeltaNet generico(R9) vs a mano: |o_g - o_h|max = {(og - oh).abs().max().item():.1e}")
    print(f"A8 multiconjunto de (op, formas) de matmul/solve: generico {sum(r1.ops.values())} llamadas, a mano {sum(r2.ops.values())}")
    print(f"A8 solo en generico: {dict(r1.ops - r2.ops)}")
    print(f"A8 solo a mano:      {dict(r2.ops - r1.ops)}")

# ---------------------------------------------------------------- A9
if "A9" in SEL:
    for name in ("DeltaNet beta en (0,2) (autovalores negativos)", "diagonal (GLA)", "escalar (Mamba-2/SSD)"):
        for lam in (0.2, 3.0):
            p = make_params(2, 1024, 64, 64, seed=5, lam=lam)
            s64, q64 = build(name, p, torch.float64)
            ref = ref_sequential(s64, q64)
            s32, q32 = build(name, p, torch.float32)
            strat = "pairwise" if canonicalize(s64, q64).kind == "diagonal" else "factorized"
            for mode in ("fp32", "bf16e"):
                o, _ = derive_and_run(s32, q32, 64, strat, mode)
                so = seq_struct(s32, q32, mode)
                print(f"A9 {name[:22]:22s} lam={lam:<4g} {mode:5s} global: chunk {gerr(o, ref):.1e} seq {gerr(so, ref):.1e} | "
                      f"por posicion (max_t ||e_t||/||o_t||): chunk {rowerr(o, ref):.1e} seq {rowerr(so, ref):.1e}")
