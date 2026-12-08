"""Chequeos adicionales de los mezcladores (CPU, segundos). No modifica nada del piloto.

K1 formas por chunks contra recurrencia secuencial a T = 256 (el largo del LM) y en float32, con compuertas
   extremas (decaimiento casi nulo y casi total, beta cerca de 1).
K2 Hyena: convolucion por FFT contra convolucion causal directa.
K3 RetNet: forma paralela contra recurrencia S_t = gamma S_{t-1} + k_t v_t^T.
K4 RoPE: <rope(q)_m, rope(k)_n> depende solo de m - n.
K5 Mamba: el selftest compara la forma por chunks contra una referencia que TAMBIEN recorta el log-decaimiento
   en -4; medimos cuanto difiere del Mamba sin recorte cuando delta*A < -4.
K6 init: desvio real de nn.Linear por defecto (el INFORME dice "1/sqrt(fan_in)").
"""
import math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch
torch.set_num_threads(2)
import torch.nn.functional as F
import mixers as M

torch.manual_seed(1)
out = {}
for dt in (torch.float64, torch.float32):
    B, H, T, dk, dv = 2, 2, 256, 16, 32
    q, k, v = (torch.randn(B, H, T, d, dtype=dt) for d in (dk, dk, dv))
    # GLA: compuertas en el borde del recorte (-1) y casi 0
    g = torch.where(torch.rand(B, H, T, dk) < 0.5, torch.full((B, H, T, dk), -1.0), torch.full((B, H, T, dk), -1e-4)).to(dt)
    ref = M._ref_gla(q.double(), k.double(), v.double(), g.double())
    e = (M.gla_chunked(q, k, v, g, C=32).double() - ref).abs().max() / ref.abs().max()
    out[f"K1 gla T=256 {dt}"] = e.item()
    kn = F.normalize(k, dim=-1)
    beta = torch.where(torch.rand(B, H, T) < 0.5, 0.999, 0.01).to(dt)
    gs = torch.where(torch.rand(B, H, T) < 0.5, -8.0, -1e-4).to(dt)
    for name, gg in (("delta", None), ("gdelta", gs)):
        ref = M._ref_delta(q.double(), kn.double(), v.double(), beta.double(), None if gg is None else gg.double())
        e = (M.delta_chunked(q, kn, v, beta, gg, C=32).double() - ref).abs().max() / ref.abs().max()
        out[f"K1 {name} T=256 {dt}"] = e.item()
    D, N = 32, 8
    u = torch.randn(B, T, D, dtype=dt)
    delta = F.softplus(torch.randn(B, T, D, dtype=dt) * 3)
    A = -torch.arange(1, N + 1, dtype=dt).repeat(D, 1)
    Bm, Cm = torch.randn(B, T, N, dtype=dt), torch.randn(B, T, N, dtype=dt)
    ref = M._ref_scan(u.double(), delta.double(), A.double(), Bm.double(), Cm.double())
    e = (M.selective_scan_chunked(u, delta, A, Bm, Cm, C=16).double() - ref).abs().max() / ref.abs().max()
    out[f"K1 scan T=256 {dt}"] = e.item()

# K2 Hyena FFT vs directa
torch.manual_seed(2)
hy = M.Hyena(32).double()
x = torch.randn(2, 64, 32, dtype=torch.float64)
B_, T_, D_ = x.shape
vv, x1, x2 = hy.conv(hy.inp(x)).chunk(3, -1)
u = (x1 * vv)  # (B,T,D)
h = hy.filt(T_, x.device, x.dtype)  # (T,D)
y_dir = torch.zeros_like(u)
for t in range(T_):
    y_dir[:, t] = (u[:, : t + 1].flip(1) * h[: t + 1][None]).sum(1)
y_dir = y_dir + u * hy.bias[None, None, :]
y_ref = hy.o(x2 * y_dir)
out["K2 hyena fft vs directa"] = (hy(x) - y_ref).abs().max().item()

# K3 RetNet paralela vs recurrente
rn = M.RetNet(64, 2).double()
x = torch.randn(2, 48, 64, dtype=torch.float64)
q, k, vv = (M.heads(t, 2) for t in rn.qkv(x).chunk(3, -1))
q, k = M.rope(q) * (q.shape[-1] ** -0.5), M.rope(k)
gam = rn.lg.exp().double()
S = torch.zeros(2, 2, 32, 32, dtype=torch.float64)
ys = []
for t in range(48):
    S = gam[None, :, None, None] * S + k[:, :, t, :, None] * vv[:, :, t, None, :]
    ys.append((q[:, :, t, :, None] * S).sum(-2))
y = torch.stack(ys, 2)
y = M.unheads(rn.norm(y)) * F.silu(rn.gate(x))
out["K3 retnet paralela vs recurrente"] = (rn(x) - rn.o(y)).abs().max().item()

# K4 RoPE relativa
qv = torch.randn(1, 1, 1, 32, dtype=torch.float64).repeat(1, 1, 64, 1)
kv = torch.randn(1, 1, 1, 32, dtype=torch.float64).repeat(1, 1, 64, 1)
G = M.rope(qv)[0, 0] @ M.rope(kv)[0, 0].T
dev = max((torch.diagonal(G, o) - torch.diagonal(G, o).mean()).abs().max().item() for o in range(-63, 64))
out["K4 rope: max desvio de <q_m,k_n> a m-n fijo"] = dev

# K5 recorte de Mamba
D, N, T = 16, 8, 64
u = torch.randn(1, T, D, dtype=torch.float64)
delta = torch.full((1, T, D), 1.0, dtype=torch.float64)  # delta = 1, A hasta -8: delta*A < -4 en la mitad de los estados
A = -torch.arange(1, N + 1, dtype=torch.float64).repeat(D, 1)
Bm, Cm = torch.randn(1, T, N, dtype=torch.float64), torch.randn(1, T, N, dtype=torch.float64)
y_clip = M._ref_scan(u, delta, A, Bm, Cm, min_log=-4.0)
y_true = M._ref_scan(u, delta, A, Bm, Cm, min_log=-1e9)
out["K5 mamba recorte -4 vs sin recorte (rel, delta=1)"] = ((y_clip - y_true).abs().max() / y_true.abs().max()).item()
# a init real (delta en [1e-3, 1e-1] tras softplus, A en [-8,-1]) el recorte no actua:
m = M.Mamba(128)
dt0 = F.softplus(m.dtproj.bias)
out["K5 mamba init: max |delta*A| (sin entrada)"] = (dt0[:, None] * m.A_log.exp()).max().item()

# K6 init de nn.Linear
lin = torch.nn.Linear(1024, 1024)
out["K6 std(nn.Linear(1024)) * sqrt(fan_in)"] = (lin.weight.std() * math.sqrt(1024)).item()

for kk, vv in out.items():
    print(f"{kk:55s} {vv:.3e}")
