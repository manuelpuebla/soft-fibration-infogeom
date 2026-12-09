"""E2: single-query softmax attention as a homomorphism from the free commutative monoid on
(score, value) pairs into the 'online softmax' monoid (m, l, o) (max-stabilized, i.e. with a
tropical component) versus the naive monoid (sum e^s, sum e^s v) (no max).
Checks: chunk-size and order invariance; overflow thresholds; fp32 and fp16 (fp16 accumulation
everywhere, on purpose, to expose non-associativity of rounding)."""
import json
import sys

import numpy as np


def summary_stab(s, v, dt):
    m = s.max()
    w = np.exp(s - m).astype(dt)
    l = w.sum(dtype=dt)
    o = (w[:, None] * v).sum(0, dtype=dt) / l
    return m, l, o


def merge_stab(x, y, dt):
    m1, l1, o1 = x
    m2, l2, o2 = y
    m = max(m1, m2)
    a1 = dt(np.exp(dt(m1 - m)) * l1)
    a2 = dt(np.exp(dt(m2 - m)) * l2)
    l = dt(a1 + a2)
    o = ((a1 * o1 + a2 * o2) / l).astype(dt)
    return m, l, o


def summary_naive(s, v, dt):
    w = np.exp(s).astype(dt)
    return w.sum(dtype=dt), (w[:, None] * v).sum(0, dtype=dt)


def run(s, v, C, dt, mode, order):
    s = s.astype(dt)
    v = v.astype(dt)
    n = len(s)
    idx = np.arange(0, n, C)
    if order is not None:
        idx = idx[order(len(idx))]
    with np.errstate(all="ignore"):
        if mode == "stab":
            acc = None
            for i in idx:
                x = summary_stab(s[i:i + C], v[i:i + C], dt)
                acc = x if acc is None else merge_stab(acc, x, dt)
            return acc[2]
        else:
            L = dt(0)
            O = np.zeros(v.shape[1], dtype=dt)
            for i in idx:
                l, o = summary_naive(s[i:i + C], v[i:i + C], dt)
                L = dt(L + l)
                O = (O + o).astype(dt)
            return (O / L).astype(dt)


def main():
    n, dv = 4096, 16
    rng = np.random.default_rng(0)
    v = rng.standard_normal((n, dv))
    rows = []
    for dt, name in [(np.float32, "fp32"), (np.float16, "fp16")]:
        for smax in [5, 8, 10, 11, 12, 20, 50, 88, 89, 100]:
            u = rng.uniform(-1, 1, n)
            u[rng.integers(n)] = 1.0
            s = smax * u
            # reference in float64 (stable)
            w = np.exp(s - s.max())
            ref = (w[:, None] * v).sum(0) / w.sum()
            scale = np.sqrt(np.mean(ref ** 2))
            for mode in ["stab", "naive"]:
                outs = {}
                for C in [1, 16, 128, 4096]:
                    for oname, order in [("fwd", None), ("perm", lambda k: np.random.default_rng(1).permutation(k))]:
                        o = run(s, v, C, dt, mode, order).astype(np.float64)
                        outs[(C, oname)] = o
                        fin = bool(np.all(np.isfinite(o)))
                        err = float(np.max(np.abs(o - ref)) / scale) if fin else float("inf")
                        rows.append(dict(dt=name, smax=smax, mode=mode, C=C, order=oname, err=err, finite=fin))
                vals = list(outs.values())
                dev = 0.0
                for a in vals:
                    for b in vals:
                        d = np.abs(a - b)
                        dev = max(dev, float(np.max(d) / scale) if np.all(np.isfinite(d)) else float("inf"))
                errs = [r["err"] for r in rows[-8:]]
                print("%s smax=%-4g %-5s  err vs ref: min %.1e max %.1e | max deviation across chunkings/orders %.1e | finite %d/8" % (
                    name, smax, mode, min(errs), max(errs), dev, sum(r["finite"] for r in rows[-8:])), flush=True)
    json.dump(rows, open(sys.argv[1], "w"))


if __name__ == "__main__":
    main()
