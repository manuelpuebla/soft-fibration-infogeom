"""Mezcladores de secuencia conocidos con un esqueleto comun (piloto del embudo).

Ocho mezcladores, todos (B, T, D) -> (B, T, D), causales:
  attn      atencion softmax causal con RoPE
  linattn   atencion lineal (Katharopoulos 2020), phi = elu + 1, normalizada
  gla       atencion lineal con compuerta diagonal por canal de clave (GLA-like, tau = 16)
  deltanet  DeltaNet (regla delta, conv corta, q/k L2, beta sigmoide)
  gdn       Gated DeltaNet (regla delta + decaimiento escalar por cabeza dependiente del dato)
  mamba     SSM diagonal selectivo (Mamba-1 simplificado: expansion 1, N = 8)
  hyena     Hyena-lite de orden 2 (filtro largo implicito por FFT + compuertas)
  retnet    RetNet-like (retencion multiescala con decaimiento fijo por cabeza, RoPE, compuerta swish)

Formas usadas: paralela cuadratica (attn, linattn, retnet), por chunks exacta (gla, deltanet, gdn, mamba)
y FFT (hyena). `selftest()` compara cada forma por chunks con su recurrencia secuencial en float64.

El esqueleto (bloque pre-norm, SwiGLU, embeddings atados) iguala los parametros no-embedding por capa a
12 D^2 ajustando el ancho del MLP a lo que no usa el mezclador.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHS = ["attn", "linattn", "gla", "deltanet", "gdn", "mamba", "hyena", "retnet"]


# ----------------------------------------------------------------------------- utilidades
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6, affine=True):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(d)) if affine else None

    def forward(self, x):
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return y * self.w if self.w is not None else y


def rope(x, base=10000.0):
    """x: (B, H, T, dh)."""
    T, dh = x.shape[-2], x.shape[-1]
    half = dh // 2
    freqs = base ** (-torch.arange(half, device=x.device, dtype=x.dtype) / half)
    ang = torch.arange(T, device=x.device, dtype=x.dtype)[:, None] * freqs[None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class ShortConv(nn.Module):
    """Convolucion causal depthwise corta sobre (B, T, D)."""

    def __init__(self, d, k=4, act=True):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, groups=d, padding=k - 1, bias=False)
        self.act = act

    def forward(self, x):
        T = x.shape[1]
        y = self.conv(x.transpose(1, 2))[..., :T].transpose(1, 2)
        return F.silu(y) if self.act else y


def heads(x, H):
    B, T, D = x.shape
    return x.view(B, T, H, D // H).transpose(1, 2)  # (B, H, T, dh)


def unheads(x):
    B, H, T, dh = x.shape
    return x.transpose(1, 2).reshape(B, T, H * dh)


def _chunk(x, C):
    """(B, H, T, ...) -> (B, H, n, C, ...)."""
    s = x.shape
    return x.reshape(s[0], s[1], s[2] // C, C, *s[3:])


def _tri(C, device, diag):
    return torch.tril(torch.ones(C, C, dtype=torch.bool, device=device), diagonal=-1 if not diag else 0)


# ----------------------------------------------------------------------------- nucleos por chunks
def gla_chunked(q, k, v, g, C=32):
    """S_t = diag(exp g_t) S_{t-1} + k_t v_t^T ;  o_t = S_t^T q_t.
    q, k, g: (B, H, T, dk) con g <= 0 (log-decaimiento por canal de clave); v: (B, H, T, dv).
    Intra-chunk por factorizacion (q e^{b}) (k e^{-b})^T: exige |sum de g en un chunk| < ~80 en fp32;
    el modulo GLA recorta g >= -1 por paso y usa C = 32 (rango <= 32)."""
    B, H, T, dk = q.shape
    dv = v.shape[-1]
    n = T // C
    q, k, v, g = (_chunk(x, C) for x in (q, k, v, g))
    b = g.cumsum(3)  # inclusivo, relativo al inicio del chunk
    eb = b.exp()
    qe = q * eb
    A = (qe @ (k * (-b).exp()).transpose(-1, -2)).masked_fill(~_tri(C, q.device, True), 0.0)
    o = A @ v
    bl = b[..., -1, :]  # (B,H,n,dk)
    ke = k * (bl[..., None, :] - b).exp()
    S = q.new_zeros(B, H, dk, dv)
    outs = []
    for c in range(n):
        outs.append(qe[:, :, c] @ S)
        S = bl[:, :, c, :, None].exp() * S + ke[:, :, c].transpose(-1, -2) @ v[:, :, c]
    return (o + torch.stack(outs, 2)).reshape(B, H, T, dv)


def delta_chunked(q, k, v, beta, g=None, C=32):
    """Regla delta (con compuerta escalar opcional, Gated DeltaNet):
    S_t = a_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T ;  o_t = S_t^T q_t ;  a_t = exp(g_t).
    q, k: (B, H, T, dk) (k normalizada); v: (B, H, T, dv); beta, g: (B, H, T).
    Forma WY/UT por chunks: U = (I + A)^{-1} diag(beta) (V - diag(e^b) K S0), con
    A[t,s] = beta_t e^{b_t - b_s} <k_t, k_s> (s < t), resuelta con solve_triangular."""
    B, H, T, dk = q.shape
    dv = v.shape[-1]
    n = T // C
    q, k, v = (_chunk(x, C) for x in (q, k, v))
    beta = beta.reshape(B, H, n, C)
    b = torch.zeros_like(beta) if g is None else g.reshape(B, H, n, C).cumsum(-1)
    gam = b[..., :, None] - b[..., None, :]
    ms, mi = _tri(C, q.device, False), _tri(C, q.device, True)
    A = beta[..., :, None] * (k @ k.transpose(-1, -2)) * gam.masked_fill(~ms, float("-inf")).exp()
    eye = torch.eye(C, dtype=q.dtype, device=q.device)
    eb = b.exp()[..., None]
    rhs = beta[..., None] * torch.cat([v, k * eb], -1)
    X = torch.linalg.solve_triangular(eye + A, rhs, upper=False, unitriangular=True)
    U, W = X[..., :dv], X[..., dv:]
    QK = (q @ k.transpose(-1, -2)) * gam.masked_fill(~mi, float("-inf")).exp()
    qe = q * eb
    ke = k * (b[..., -1:] - b).exp()[..., None]
    bl = b[..., -1].exp()
    S = q.new_zeros(B, H, dk, dv)
    outs = []
    for c in range(n):
        Uc = U[:, :, c] - W[:, :, c] @ S
        outs.append(qe[:, :, c] @ S + QK[:, :, c] @ Uc)
        S = bl[:, :, c, None, None] * S + ke[:, :, c].transpose(-1, -2) @ Uc
    return torch.stack(outs, 2).reshape(B, H, T, dv)


def selective_scan_chunked(u, delta, A, Bm, Cm, C=16, min_log=-4.0):
    """Mamba-1: h_t = exp(delta_t A) h_{t-1} + delta_t u_t B_t ; y_t = <h_t, C_t>.
    u, delta: (B, T, D); A: (D, N) < 0; Bm, Cm: (B, T, N).
    Dentro del chunk: h_t = e^{b_t} cumsum_s(e^{-b_s} x_s); log-decaimiento por paso recortado a >= min_log
    (exp(-4) = 0.018: rango por chunk <= 64, sin desborde en fp32)."""
    Bs, T, D = u.shape
    N = A.shape[1]
    n = T // C
    la = (delta[..., None] * A).clamp(min=min_log).reshape(Bs, n, C, D, N)
    x = ((delta * u)[..., None] * Bm[:, :, None, :]).reshape(Bs, n, C, D, N)
    b = la.cumsum(2)
    eb = b.exp()
    local = eb * torch.cumsum(x * (-b).exp(), 2)
    h = u.new_zeros(Bs, D, N)
    carries = []
    for c in range(n):
        carries.append(h)
        h = eb[:, c, -1] * h + local[:, c, -1]
    hs = local + eb * torch.stack(carries, 1)[:, :, None]
    return (hs * Cm.reshape(Bs, n, C, 1, N)).sum(-1).reshape(Bs, T, D)


# ----------------------------------------------------------------------------- mezcladores
class Attn(nn.Module):
    def __init__(self, D, H, **_):
        super().__init__()
        self.H = H
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.o = nn.Linear(D, D, bias=False)

    def forward(self, x):
        q, k, v = (heads(t, self.H) for t in self.qkv(x).chunk(3, -1))
        y = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        return self.o(unheads(y))


class LinAttn(nn.Module):
    def __init__(self, D, H, **_):
        super().__init__()
        self.H = H
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.o = nn.Linear(D, D, bias=False)

    def forward(self, x):
        q, k, v = (heads(t, self.H) for t in self.qkv(x).chunk(3, -1))
        q, k = F.elu(q) + 1, F.elu(k) + 1
        T = q.shape[2]
        A = (q @ k.transpose(-1, -2)).masked_fill(~_tri(T, x.device, True), 0.0)
        y = (A @ v) / (A.sum(-1, keepdim=True) + 1e-6)
        return self.o(unheads(y))


class GLA(nn.Module):
    """GLA: dk total = D/2, dv = D, compuerta de bajo rango 16, tau = 16, norma + compuerta swish de salida."""

    def __init__(self, D, H, chunk=32, **_):
        super().__init__()
        self.H, self.chunk, self.dk = H, chunk, D // 2
        self.q = nn.Linear(D, self.dk, bias=False)
        self.k = nn.Linear(D, self.dk, bias=False)
        self.v = nn.Linear(D, D, bias=False)
        self.g1 = nn.Linear(D, 16, bias=False)
        self.g2 = nn.Linear(16, self.dk, bias=True)
        self.gate = nn.Linear(D, D, bias=False)
        self.norm = RMSNorm(D // H)
        self.o = nn.Linear(D, D, bias=False)

    def forward(self, x):
        H = self.H
        q, k, v = heads(self.q(x), H), heads(self.k(x), H), heads(self.v(x), H)
        g = heads((F.logsigmoid(self.g2(self.g1(x))) / 16.0).clamp(min=-1.0), H)
        y = gla_chunked(q * (q.shape[-1] ** -0.5), k, v, g, C=self.chunk)
        y = unheads(self.norm(y)) * F.silu(self.gate(x))
        return self.o(y)


class DeltaNet(nn.Module):
    def __init__(self, D, H, chunk=32, gated=False, **_):
        super().__init__()
        self.H, self.chunk, self.gated = H, chunk, gated
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.conv = ShortConv(3 * D, 4, act=True)
        self.beta = nn.Linear(D, H, bias=True)
        if gated:
            self.a = nn.Linear(D, H, bias=False)
            # A_log y dt_bias como en Mamba-2 / GDN
            self.A_log = nn.Parameter(torch.log(torch.empty(H).uniform_(1, 16)))
            dt = torch.exp(torch.rand(H) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
            self.gate = nn.Linear(D, D, bias=False)
        self.norm = RMSNorm(D // H)
        self.o = nn.Linear(D, D, bias=False)

    def forward(self, x):
        H = self.H
        q, k, v = (heads(t, H) for t in self.conv(self.qkv(x)).chunk(3, -1))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        beta = torch.sigmoid(self.beta(x)).transpose(1, 2)  # (B,H,T)
        g = None
        if self.gated:
            g = (-self.A_log.exp() * F.softplus(self.a(x) + self.dt_bias)).transpose(1, 2)
        y = delta_chunked(q, k, v, beta, g, C=self.chunk)
        y = unheads(self.norm(y))
        if self.gated:
            y = y * F.silu(self.gate(x))
        return self.o(y)


class Mamba(nn.Module):
    """Mamba-1 simplificado: expansion 1, N = 8, dt_rank = ceil(D/16), conv corta k = 4, salida * silu(z)."""

    def __init__(self, D, H=None, N=8, **_):
        super().__init__()
        self.N, self.R = N, math.ceil(D / 16)
        self.inp = nn.Linear(D, 2 * D, bias=False)
        self.conv = ShortConv(D, 4, act=True)
        self.xproj = nn.Linear(D, self.R + 2 * N, bias=False)
        self.dtproj = nn.Linear(self.R, D, bias=True)
        dt = torch.exp(torch.rand(D) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        with torch.no_grad():
            self.dtproj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, N + 1, dtype=torch.float32)).repeat(D, 1))
        self.Dskip = nn.Parameter(torch.ones(D))
        self.o = nn.Linear(D, D, bias=False)

    def forward(self, x):
        u, z = self.inp(x).chunk(2, -1)
        u = self.conv(u)
        dt, Bm, Cm = self.xproj(u).split([self.R, self.N, self.N], -1)
        delta = F.softplus(self.dtproj(dt))
        y = selective_scan_chunked(u, delta, -self.A_log.exp(), Bm, Cm)
        y = (y + u * self.Dskip) * F.silu(z)
        return self.o(y)


class Hyena(nn.Module):
    """Hyena-lite de orden 2: y = x2 * (h * (x1 * v)), filtro h implicito (MLP sinusoidal x ventana exponencial)."""

    def __init__(self, D, H=None, n_freq=8, hid=64, **_):
        super().__init__()
        self.D, self.n_freq = D, n_freq
        self.inp = nn.Linear(D, 3 * D, bias=False)
        self.conv = ShortConv(3 * D, 3, act=False)
        self.f1 = nn.Linear(2 * n_freq + 1, hid)
        self.f2 = nn.Linear(hid, hid)
        self.f3 = nn.Linear(hid, D)
        self.freq = nn.Parameter(torch.ones(hid))
        self.register_buffer("alpha", torch.linspace(0.3, 6.0, D))  # ritmos de decaimiento por canal
        self.bias = nn.Parameter(torch.randn(D) * 0.02)
        self.o = nn.Linear(D, D, bias=False)

    def filt(self, T, device, dtype):
        t = torch.linspace(0, 1, T, device=device, dtype=dtype)[:, None]
        f = torch.arange(1, self.n_freq + 1, device=device, dtype=dtype)[None, :]
        z = torch.cat([t, torch.cos(2 * math.pi * f * t), torch.sin(2 * math.pi * f * t)], -1)
        h = torch.sin(self.freq * self.f1(z))
        h = torch.sin(self.freq * self.f2(h))
        h = self.f3(h)  # (T, D)
        return h * torch.exp(-self.alpha[None, :] * t * 4.0)

    def forward(self, x):
        B, T, D = x.shape
        v, x1, x2 = self.conv(self.inp(x)).chunk(3, -1)
        u = (x1 * v).transpose(1, 2)  # (B, D, T)
        h = self.filt(T, x.device, x.dtype).transpose(0, 1)  # (D, T)
        L = 2 * T
        y = torch.fft.irfft(torch.fft.rfft(u, n=L) * torch.fft.rfft(h, n=L), n=L)[..., :T]
        y = y + u * self.bias[:, None]
        return self.o(x2 * y.transpose(1, 2))


class RetNet(nn.Module):
    def __init__(self, D, H, **_):
        super().__init__()
        self.H = H
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.gate = nn.Linear(D, D, bias=False)
        self.norm = RMSNorm(D // H)
        self.o = nn.Linear(D, D, bias=False)
        self.register_buffer("lg", torch.log(1 - 2.0 ** (-5.0 - torch.arange(H, dtype=torch.float32))))

    def forward(self, x):
        q, k, v = (heads(t, self.H) for t in self.qkv(x).chunk(3, -1))
        q, k = rope(q) * (q.shape[-1] ** -0.5), rope(k)
        T = x.shape[1]
        t = torch.arange(T, device=x.device, dtype=x.dtype)
        dlt = (t[:, None] - t[None, :])
        Dm = (self.lg[:, None, None] * dlt).masked_fill(~_tri(T, x.device, True), float("-inf")).exp()
        y = ((q @ k.transpose(-1, -2)) * Dm) @ v
        y = unheads(self.norm(y)) * F.silu(self.gate(x))
        return self.o(y)


def make_mixer(arch, D, H):
    if arch == "attn":
        return Attn(D, H)
    if arch == "linattn":
        return LinAttn(D, H)
    if arch == "gla":
        return GLA(D, H)
    if arch == "deltanet":
        return DeltaNet(D, H, gated=False)
    if arch == "gdn":
        return DeltaNet(D, H, gated=True)
    if arch == "mamba":
        return Mamba(D)
    if arch == "hyena":
        return Hyena(D)
    if arch == "retnet":
        return RetNet(D, H)
    raise ValueError(arch)


# ----------------------------------------------------------------------------- esqueleto
class SwiGLU(nn.Module):
    def __init__(self, D, h):
        super().__init__()
        self.wi = nn.Linear(D, 2 * h, bias=False)
        self.wo = nn.Linear(h, D, bias=False)

    def forward(self, x):
        a, b = self.wi(x).chunk(2, -1)
        return self.wo(F.silu(a) * b)


class Block(nn.Module):
    def __init__(self, arch, D, H, budget):
        super().__init__()
        self.n1, self.n2 = RMSNorm(D), RMSNorm(D)
        self.mix = make_mixer(arch, D, H)
        pm = sum(p.numel() for p in self.mix.parameters())
        h = max(8, int(round((budget - pm) / (3 * D) / 8)) * 8)
        self.mlp = SwiGLU(D, h)

    def forward(self, x):
        x = x + self.mix(self.n1(x))
        return x + self.mlp(self.n2(x))


class LM(nn.Module):
    def __init__(self, arch, vocab, D, L, H=None):
        super().__init__()
        H = H or max(1, D // 32)
        self.arch = arch
        self.emb = nn.Embedding(vocab, D)
        self.blocks = nn.ModuleList([Block(arch, D, H, 12 * D * D) for _ in range(L)])
        self.nf = RMSNorm(D)
        self._init(L)

    def _init(self, L):
        """Receta comun: Linear con el init por defecto de PyTorch (escala 1/sqrt(fan_in)), salvo las
        proyecciones de salida al residuo (mezclador y MLP), divididas por sqrt(2L); embedding N(0, 1/D)."""
        nn.init.normal_(self.emb.weight, 0.0, self.emb.weight.shape[1] ** -0.5)
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name.endswith("mix.o.weight") or name.endswith("mlp.wo.weight"):
                    p.mul_(1.0 / math.sqrt(2 * L))

    def n_params(self, non_emb=True):
        n = sum(p.numel() for p in self.parameters())
        return n - self.emb.weight.numel() if non_emb else n

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return self.nf(x) @ self.emb.weight.t()


# ----------------------------------------------------------------------------- pruebas
def _ref_gla(q, k, v, g):
    B, H, T, dk = q.shape
    S = q.new_zeros(B, H, dk, v.shape[-1])
    out = []
    for t in range(T):
        S = g[:, :, t, :, None].exp() * S + k[:, :, t, :, None] * v[:, :, t, None, :]
        out.append((q[:, :, t, :, None] * S).sum(-2))
    return torch.stack(out, 2)


def _ref_delta(q, k, v, beta, g):
    B, H, T, dk = q.shape
    S = q.new_zeros(B, H, dk, v.shape[-1])
    out = []
    for t in range(T):
        a = g[:, :, t].exp()[..., None, None] if g is not None else 1.0
        kt, vt, bt = k[:, :, t], v[:, :, t], beta[:, :, t][..., None]
        S = a * S
        pred = (kt[..., :, None] * S).sum(-2)
        S = S + kt[..., :, None] * (bt * (vt - pred))[..., None, :]
        out.append((q[:, :, t, :, None] * S).sum(-2))
    return torch.stack(out, 2)


def _ref_scan(u, delta, A, Bm, Cm, min_log=-4.0):
    Bs, T, D = u.shape
    h = u.new_zeros(Bs, D, A.shape[1])
    out = []
    for t in range(T):
        la = (delta[:, t, :, None] * A).clamp(min=min_log)
        h = la.exp() * h + (delta[:, t] * u[:, t])[..., None] * Bm[:, t, None, :]
        out.append((h * Cm[:, t, None, :]).sum(-1))
    return torch.stack(out, 1)


def selftest():
    torch.manual_seed(0)
    dt = torch.float64
    B, H, T, dk, dv = 2, 3, 64, 8, 5
    q, k, v = torch.randn(B, H, T, dk, dtype=dt), torch.randn(B, H, T, dk, dtype=dt), torch.randn(B, H, T, dv, dtype=dt)
    g = (F.logsigmoid(torch.randn(B, H, T, dk, dtype=dt) * 4) / 2).clamp(min=-1.0)
    e1 = (gla_chunked(q, k, v, g, C=32) - _ref_gla(q, k, v, g)).abs().max().item()
    kn = F.normalize(k, dim=-1)
    beta = torch.sigmoid(torch.randn(B, H, T, dtype=dt))
    gs = F.logsigmoid(torch.randn(B, H, T, dtype=dt) + 2)
    e2 = (delta_chunked(q, kn, v, beta, None, C=32) - _ref_delta(q, kn, v, beta, None)).abs().max().item()
    e3 = (delta_chunked(q, kn, v, beta, gs, C=32) - _ref_delta(q, kn, v, beta, gs)).abs().max().item()
    D, N = 6, 4
    u, delta = torch.randn(B, T, D, dtype=dt), F.softplus(torch.randn(B, T, D, dtype=dt))
    A = -torch.rand(D, N, dtype=dt) * 8
    Bm, Cm = torch.randn(B, T, N, dtype=dt), torch.randn(B, T, N, dtype=dt)
    e4 = (selective_scan_chunked(u, delta, A, Bm, Cm, C=16) - _ref_scan(u, delta, A, Bm, Cm)).abs().max().item()
    # causalidad de cada mezclador completo: perturbar t0 no cambia salidas en t < t0
    errs = {}
    for a in ARCHS:
        m = LM(a, 50, 64, 2).double()
        idx = torch.randint(0, 50, (2, 64))
        idx2 = idx.clone()
        idx2[:, 40] = (idx2[:, 40] + 1) % 50
        y1, y2 = m(idx), m(idx2)
        errs[a] = ((y1[:, :40] - y2[:, :40]).abs().max().item(), (y1[:, 40:] - y2[:, 40:]).abs().max().item())
    return dict(gla=e1, delta=e2, gdelta=e3, scan=e4, causal=errs)


if __name__ == "__main__":
    r = selftest()
    for kk, vv in r.items():
        print(kk, vv)
    for a in ARCHS:
        for D, L in [(64, 2), (128, 2), (128, 4)]:
            m = LM(a, 2048, D, L)
            print(f"{a:9s} D={D:3d} L={L} non-emb={m.n_params():8d} total={m.n_params(False):8d}")
