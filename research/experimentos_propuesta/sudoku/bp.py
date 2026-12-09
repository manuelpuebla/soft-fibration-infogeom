"""Belief propagation for proper q-colouring with clamped (revealed) vertices.

Synchronous, undamped, uniform initial messages. After k iterations the marginal of v is the exact
marginal of the root of the depth-k computation tree (universal cover) of v, under the uniform measure
on proper colourings of that tree consistent with the clamped labels. Exact zeros are tracked by
counting, so "v is forced in its depth-k computation tree" is decided exactly (no float threshold).
"""
import numpy as np


def reverse_index(A):
    N, d = A.shape
    src = np.repeat(np.arange(N), d)
    dst = A.ravel()
    key_fwd = src * N + dst
    key_rev = dst * N + src
    order = np.argsort(key_fwd)
    pos = np.searchsorted(key_fwd[order], key_rev)
    return order[pos]                      # rev[e] = index of the edge dst->src


def bp(A, col, clamp, q, iters, rev=None):
    """Returns (marginals [N,q], forced [N] bool, argmax colour [N]) after `iters` iterations.
    Messages on directed edge e = u*d + j (u -> A[u, j]). Hard (exact) deltas are tracked separately
    from soft probabilities: a colour is excluded only by an incoming exact delta, never by a soft
    message that is numerically close to 1."""
    N, d = A.shape
    if rev is None:
        rev = reverse_index(A)
    src = np.repeat(np.arange(N), d)
    clamp = clamp.astype(bool)
    soft = np.full((N * d, q), 1.0 / q)
    hard = np.zeros(N * d, dtype=bool)
    hcol = np.zeros(N * d, dtype=np.int64)
    hard[clamp[src]] = True
    hcol[clamp[src]] = col[src[clamp[src]]]
    soft[hard] = np.eye(q)[hcol[hard]]

    def aggregate(soft, hard, hcol):
        ih, ic, isoft = hard[rev], hcol[rev], soft[rev]          # incoming to u, aligned with e
        z = np.zeros((N * d, q), dtype=np.int64)
        z[np.flatnonzero(ih), ic[ih]] = 1
        lf = np.where(ih[:, None], 0.0, np.log(np.maximum(1.0 - isoft, 1e-300)))
        Z = z.reshape(N, d, q).sum(1)
        LS = lf.reshape(N, d, q).sum(1)
        return z, lf, Z, LS

    def normalise(Zx, Lx):
        sup = Zx == 0
        if np.any(sup.sum(1) == 0):
            raise RuntimeError("BP contradiction: a vertex sees all colours")
        Lx = np.where(sup, Lx, -np.inf)
        Lx = Lx - Lx.max(1, keepdims=True)
        p = np.where(sup, np.exp(Lx), 0.0)
        p /= p.sum(1, keepdims=True)
        return p, sup.sum(1) == 1, sup.argmax(1)

    for _ in range(iters):
        z, lf, Z, LS = aggregate(soft, hard, hcol)
        p, h1, c1 = normalise(Z[src] - z, LS[src] - lf)
        h1 = h1 | clamp[src]
        c1 = np.where(clamp[src], col[src], c1)
        p[h1] = np.eye(q)[c1[h1]]
        soft, hard, hcol = p, h1, c1
    z, lf, Z, LS = aggregate(soft, hard, hcol)
    marg, forced, fcol = normalise(Z, LS)
    forced = forced | clamp
    marg[clamp] = np.eye(q)[col[clamp]]
    return marg, forced, marg.argmax(1)


def entropy_bits(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)
