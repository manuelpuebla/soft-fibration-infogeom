"""segsum_estable.py -- ley escalar (SSD) en fp32: plantilla del piloto (segsum por resta de cumsums, derivador.py:458)
contra la misma forma por chunks con segsum 'estable' (cumsum de log-decaimientos enmascarados, como segsum() de la
referencia minima de SSD) y factor de borde por cumsum inverso.  Error relativo al max|o_ref| (ref densa fp64)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch  # noqa: E402

torch.set_num_threads(2)
from derivador import derive_and_run, ref_sequential, seq_struct  # noqa: E402
from familias import build, make_params  # noqa: E402


@torch.no_grad()
def ssd_stable(q, k, v, a, C):
    N, L, dk = q.shape
    dv = v.shape[-1]
    n = L // C
    lg = torch.log(a).view(N, n, C)                      # fp32
    x = lg[..., None, :].expand(N, n, C, C)              # x[t, s'] = lg[s']
    m_strict = torch.tril(torch.ones(C, C, dtype=torch.bool), -1)
    # seg[t,s] = sum_{s<i<=t} lg_i  =  cumsum sobre t de lg_t enmascarado (sin restar cumsums grandes)
    xs = lg[..., :, None].expand(N, n, C, C).masked_fill(~m_strict, 0.0)
    seg = xs.cumsum(-2)
    m = torch.tril(torch.ones(C, C, dtype=torch.bool))
    E = torch.exp(seg.masked_fill(~m, float("-inf")))
    qc, kc, vc = q.view(N, n, C, dk), k.view(N, n, C, dk), v.view(N, n, C, dv)
    O = ((qc @ kc.transpose(-1, -2)) * E) @ vc
    lam = lg.cumsum(-1)                                   # prefijo (sin resta)
    tail = lg.flip(-1).cumsum(-1).flip(-1) - lg           # sum_{i>s} lg_i por cumsum inverso
    qd = qc * torch.exp(lam)[..., None]
    kd = kc * torch.exp(tail)[..., None]
    dS = vc.transpose(-1, -2) @ kd
    g = torch.exp(lam[..., -1])
    S = torch.zeros(N, dv, dk)
    for c in range(n):
        O[:, c] = O[:, c] + qd[:, c] @ S.transpose(-1, -2)
        S = S * g[:, c, None, None] + dS[:, c]
    return O.reshape(N, L, dv)


for lam in (0.2, 1.0, 3.0, 8.0):
    p = make_params(2, 1024, 64, 64, seed=5, lam=lam)
    s64, q64 = build("escalar (Mamba-2/SSD)", p, torch.float64)
    ref = ref_sequential(s64, q64)
    den = ref.abs().max()
    s32, q32 = build("escalar (Mamba-2/SSD)", p, torch.float32)
    e = lambda o: ((o.double() - ref).abs().max() / den).item()  # noqa: E731
    o_pil, _ = derive_and_run(s32, q32, 64, "factorized", "fp32")
    o_st = ssd_stable(q32, s32[0].write.k, s32[0].write.v, s32[0].trans[0].a, 64)
    o_seq = seq_struct(s32, q32, "fp32")
    print(f"lam={lam:<4g} C=64 fp32: piloto (segsum por resta) {e(o_pil):.1e} | segsum estable {e(o_st):.1e} | secuencial {e(o_seq):.1e}")
