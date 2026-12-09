"""E1b: DeltaNet transitions H = I - b k k^T (||k||=1). Group element iff b != 1; orthogonal iff b in {0,2}.
Compare chunk forms in float32 against a float64 sequential reference:
  frac : S_t = (S_0 + sum_s b v_s k_s^T Pi_s^{-1}) Pi_t      (inverts products of transitions)
  seg  : direct segment products H_{s+1}...H_t               (monoid only)
  ut   : UT/WY form, unit lower-triangular solve             (monoid only; no transition inverted)
"""
import json
import sys

import numpy as np
from scipy.linalg import solve_triangular

F32 = np.float32


def ref(beta, Q, K, V, dtype=np.float64):
    T, dk = K.shape
    S = np.zeros((V.shape[1], dk), dtype=dtype)
    out = np.empty((T, V.shape[1]), dtype=dtype)
    Q, K, V = Q.astype(dtype), K.astype(dtype), V.astype(dtype)
    b = dtype(beta)
    for t in range(T):
        S = S - b * np.outer(S @ K[t], K[t]) + b * np.outer(V[t], K[t])
        out[t] = S @ Q[t]
    return out


def chunked(beta, Q, K, V, C, mode):
    T, dk = K.shape
    dv = V.shape[1]
    Q, K, V = Q.astype(F32), K.astype(F32), V.astype(F32)
    b = F32(beta)
    I = np.eye(dk, dtype=F32)
    S0 = np.zeros((dv, dk), dtype=F32)
    out = np.empty((T, dv), dtype=F32)
    with np.errstate(all="ignore"):
        for j in range(T // C):
            sl = slice(j * C, (j + 1) * C)
            Qj, Kj, Vj = Q[sl], K[sl], V[sl]
            H = [I - b * np.outer(k, k) for k in Kj]
            if mode == "frac":
                Pi = []
                P = I.copy()
                for h in H:
                    P = P @ h
                    Pi.append(P)
                acc = S0.copy()
                for tau in range(C):
                    try:
                        Pinv = np.linalg.inv(Pi[tau])
                    except np.linalg.LinAlgError:
                        Pinv = np.full((dk, dk), np.nan, dtype=F32)
                    acc = acc + b * np.outer(Vj[tau], Kj[tau]) @ Pinv
                    St = acc @ Pi[tau]
                    out[j * C + tau] = St @ Qj[tau]
                S0 = St
            elif mode == "seg":
                # R[s] holds H_{s+1}...H_tau for the current tau (s = -1 means chunk start)
                Rs = {-1: I.copy()}
                for tau in range(C):
                    for s in list(Rs.keys()):
                        Rs[s] = Rs[s] @ H[tau]
                    Rs[tau] = I.copy()
                    St = S0 @ Rs[-1]
                    for s in range(tau + 1):
                        St = St + b * np.outer(Vj[s], Kj[s]) @ Rs[s]
                    out[j * C + tau] = St @ Qj[tau]
                S0 = St
            elif mode == "ut":
                A = b * np.tril(Kj @ Kj.T, -1)
                M = I_C = np.eye(C, dtype=F32) + A
                rhs = b * (Vj - Kj @ S0.T)
                U = solve_triangular(M, rhs, lower=True).astype(F32)
                scores = np.tril(Qj @ Kj.T).astype(F32)       # scores[tau, i] = q_tau . k_i, i <= tau
                out[sl] = Qj @ S0.T + scores @ U
                S0 = S0 + U.T @ Kj
            else:
                raise ValueError(mode)
    return out


def make(seed, T, d, corr):
    rng = np.random.default_rng(seed)
    if corr:
        base = rng.standard_normal(d)
        K = base[None, :] + 0.3 * rng.standard_normal((T, d))
    else:
        K = rng.standard_normal((T, d))
    K /= np.linalg.norm(K, axis=1, keepdims=True)
    Q = rng.standard_normal((T, d)) / np.sqrt(d)
    V = rng.standard_normal((T, d))
    return Q, K, V


def metric(o, r):
    scale = np.sqrt(np.mean(r ** 2))
    if not np.all(np.isfinite(o)):
        return float("inf"), float(1 - np.isfinite(o).mean())
    return float(np.max(np.abs(o - r)) / scale), 0.0


def main():
    T, d = 256, 16
    betas = [0.1, 0.5, 0.9, 0.99, 0.999, 1.0, 1.5, 1.9, 1.99, 2.0]
    rows = []
    for corr in [False, True]:
        for C in [16, 64]:
            for beta in betas:
                for seed in range(3):
                    Q, K, V = make(seed, T, d, corr)
                    r = ref(beta, Q, K, V)
                    row = dict(corr=corr, C=C, beta=beta, seed=seed)
                    for m in ["frac", "seg", "ut"]:
                        row[m] = metric(chunked(beta, Q, K, V, C, m), r)
                    rows.append(row)
                errs = {m: max(x[m][0] for x in rows[-3:]) for m in ["frac", "seg", "ut"]}
                print("corr=%d C=%3d beta=%-6g frac %-9s seg %-9s ut %-9s" % (
                    corr, C, beta, "%.1e" % errs["frac"], "%.1e" % errs["seg"], "%.1e" % errs["ut"]), flush=True)
    json.dump(rows, open(sys.argv[1], "w"))


if __name__ == "__main__":
    main()
