"""E1: chunked forms of a scalar-gated linear recurrence as monoid homomorphisms.

S_t = a_t S_{t-1} + v_t k_t^T,  o_t = S_t q_t,  a_t in [0,1].
Reference: sequential recurrence in float64.
Chunked algorithms in float32 (2x2 design):
  frac-lin : uses inverses (divides by cumulative products)      [linear space]
  log-sub  : uses inverses (subtracts cumulative log sums)        [log space]
  seg-lin  : monoid only (direct segment products, masked cumprod)[linear space]
  seg-log  : monoid only (direct segment sums, masked cumsum)     [log space]
  rec32    : sequential recurrence in float32 (control)
"""
import json
import sys
import time

import numpy as np

F32 = np.float32


def ref_rec(a, Q, K, V, dtype=np.float64):
    T, dk = K.shape
    dv = V.shape[1]
    S = np.zeros((dv, dk), dtype=dtype)
    a = a.astype(dtype); Q = Q.astype(dtype); K = K.astype(dtype); V = V.astype(dtype)
    out = np.empty((T, dv), dtype=dtype)
    for t in range(T):
        S = a[t] * S + np.outer(V[t], K[t])
        out[t] = S @ Q[t]
    return out


def chunked(a, Q, K, V, C, mode):
    """All arithmetic in float32. Returns (T, dv)."""
    T, dk = K.shape
    dv = V.shape[1]
    n = T // C
    a = a.astype(F32).reshape(n, C)
    Q = Q.astype(F32).reshape(n, C, dk)
    K = K.astype(F32).reshape(n, C, dk)
    V = V.astype(F32).reshape(n, C, dv)
    tri = np.tril(np.ones((C, C), dtype=bool))          # tau >= sigma
    strict = np.tril(np.ones((C, C), dtype=bool), -1)   # tau' > sigma (rows tau', cols sigma)
    S = np.zeros((dv, dk), dtype=F32)
    out = np.empty((n, C, dv), dtype=F32)
    with np.errstate(all="ignore"):
        for j in range(n):
            aj, Qj, Kj, Vj = a[j], Q[j], K[j], V[j]
            if mode == "frac-lin":
                G = np.cumprod(aj)                       # Gamma_tau
                Qt = Qj * G[:, None]
                Kt = Kj / G[:, None]                     # inverse of monoid element
                A = np.where(tri, Qt @ Kt.T, F32(0))
                out[j] = A @ Vj + Qt @ S.T
                S = G[-1] * (S + Vj.T @ Kt)
            elif mode == "log-sub":
                L = np.cumsum(np.log(aj))
                D = np.where(tri, np.exp(L[:, None] - L[None, :]), F32(0))   # subtraction = inverse
                A = D * (Qj @ Kj.T)
                out[j] = A @ Vj + (np.exp(L)[:, None] * Qj) @ S.T
                S = np.exp(L[-1]) * S + Vj.T @ (Kj * np.exp(L[-1] - L)[:, None])
            elif mode == "seg-log":
                x = np.log(aj)
                X = np.where(strict, x[:, None], F32(0))   # X[tau', sigma] = x_tau' if tau' > sigma
                X = np.cumsum(X, axis=0)                     # sum_{i=sigma+1}^{tau} x_i
                D = np.where(tri, np.exp(X), F32(0))
                A = D * (Qj @ Kj.T)
                pre = np.exp(np.cumsum(x))                   # prefix product from chunk start
                out[j] = A @ Vj + (pre[:, None] * Qj) @ S.T
                S = pre[-1] * S + Vj.T @ (Kj * D[-1][:, None])
            elif mode == "seg-lin":
                X = np.where(strict, aj[:, None], F32(1))
                X = np.cumprod(X, axis=0)                    # prod_{i=sigma+1}^{tau} a_i
                D = np.where(tri, X, F32(0))
                A = D * (Qj @ Kj.T)
                pre = np.cumprod(aj)
                out[j] = A @ Vj + (pre[:, None] * Qj) @ S.T
                S = pre[-1] * S + Vj.T @ (Kj * D[-1][:, None])
            else:
                raise ValueError(mode)
    return out.reshape(T, dv)


def make(seed, T, dk, dv, mu, zero_frac):
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((T, dk)) / np.sqrt(dk)
    K = rng.standard_normal((T, dk)) / np.sqrt(dk)
    V = rng.standard_normal((T, dv))
    lam = rng.exponential(mu, size=T)
    a = np.exp(-lam)
    if zero_frac > 0:
        idx = rng.random(T) < zero_frac
        a[idx] = 0.0
        lam[idx] = np.inf
    return a, Q, K, V, lam


def metrics(o, ref):
    scale = np.sqrt(np.mean(ref ** 2))
    fin = np.isfinite(o)
    nonfin = float(1.0 - fin.mean())
    if fin.all():
        err = float(np.max(np.abs(o - ref)) / scale)
    else:
        err = float("inf")
    return err, nonfin


def main():
    T, dk, dv = 1024, 16, 16
    mus = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
    Cs = [16, 64, 256]
    seeds = range(4)
    modes = ["frac-lin", "log-sub", "seg-lin", "seg-log"]
    rows = []
    t0 = time.time()
    for zero_frac in [0.0, 0.01]:
        for mu in mus:
            for seed in seeds:
                a, Q, K, V, lam = make(1000 * seed + int(mu * 1000) + int(zero_frac * 1e4), T, dk, dv, mu, zero_frac)
                ref = ref_rec(a, Q, K, V, np.float64)
                o32 = ref_rec(a, Q, K, V, np.float32)
                e, nf = metrics(o32, ref)
                rows.append(dict(zero=zero_frac, mu=mu, seed=seed, C=0, mode="rec32", Lmax=None, err=e, nonfin=nf))
                outs = {}
                for C in Cs:
                    lamc = np.where(np.isinf(lam), 1e300, lam).reshape(T // C, C).sum(1)
                    Lmax = float(lamc.max())
                    for m in modes:
                        o = chunked(a, Q, K, V, C, m)
                        outs[(m, C)] = o
                        e, nf = metrics(o, ref)
                        rows.append(dict(zero=zero_frac, mu=mu, seed=seed, C=C, mode=m, Lmax=Lmax, err=e, nonfin=nf))
                # chunk-size invariance (homomorphism check) per mode
                for m in modes:
                    scale = np.sqrt(np.mean(ref ** 2))
                    dev = 0.0
                    for i, C1 in enumerate(Cs):
                        for C2 in Cs[i + 1:]:
                            d = np.abs(outs[(m, C1)] - outs[(m, C2)])
                            d = np.where(np.isfinite(d), d, np.inf)
                            dev = max(dev, float(np.max(d) / scale))
                    rows.append(dict(zero=zero_frac, mu=mu, seed=seed, C=-1, mode=m + "|invC", Lmax=None, err=dev, nonfin=None))
    json.dump(rows, open(sys.argv[1], "w"))
    print("rows", len(rows), "time %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
