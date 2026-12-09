"""S5 -- NAS and Lean asks: what can a local architecture know, and what does verification cost?

S5a  Locality theorem, checked exactly: for an anonymous message-passing model with r layers, the input
     at v is (at most) the depth-r computation tree with hint labels. On that tree, v's colour is
     logically forced iff t_v <= r (DD time). Checked with exact BP forcing for every v and r.
S5b  Sequential depth is not spatial: graph diameter / mean distance to the nearest hint vs T.
S5c  Statistical signal a local reasoner could exploit for vertices with t_v > r: accuracy of the
     argmax of the depth-r tree marginal (uniform measure on tree colourings) vs the chance level of a
     uniform guess among the colours still allowed.
S5d  Certificate check: given the full colouring and the DD times, soundness of every deduction is
     checked in ONE parallel pass (constant depth), while producing them took T rounds; corrupted
     certificates are rejected.
Writes results/s5.json.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from collections import deque
import core, bp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
res = {"S5a": [], "S5b": [], "S5c": [], "S5d": []}


def bfs(A, srcs):
    N = A.shape[0]
    dist = np.full(N, -1)
    dq = deque(srcs)
    dist[srcs] = 0
    while dq:
        u = dq.popleft()
        for w in A[u]:
            if dist[w] < 0:
                dist[w] = dist[u] + 1
                dq.append(w)
    return dist


def check_certificate(I, h, col, t):
    """One pass, every vertex independently (constant depth): hints keep their colour, the colouring
    is proper, every non-hint v has t_v >= 1 and its neighbours with t < t_v show the q-1 colours
    other than col_v. Returns True iff all checks pass."""
    A, q = I.A, I.q
    ok = np.all(col[h == 1] == I.col[h == 1]) and np.all(col[A] != col[:, None])
    earlier = t[A] < t[:, None]
    seen = np.zeros((I.N, q), dtype=bool)
    rows = np.repeat(np.arange(I.N), I.d)
    m = earlier.ravel()
    seen[rows[m], col[A].ravel()[m]] = True
    seen[np.arange(I.N), col] = False
    just = (seen.sum(1) == q - 1) | (h == 1)
    return bool(ok and np.all(just) and np.all(t[h == 0] >= 1) and np.all(t[h == 1] == 0))


for N in [2000, 8000]:
    for rho_name, rho in [("min", None), ("0.22", 0.22)]:
        for seed in range(2):
            I = core.Instance(N, 7, 4, seed=7000 + N + seed)
            seq = I.greedy(np.random.default_rng(seed))
            h = I.hint_after(seq, len(seq)) if rho is None else I.hint_at_density(seq, rho)
            T, t = I.dd(h)
            rev = bp.reverse_index(I.A)
            # S5a: exact equivalence on a grid of radii
            radii = sorted(set(list(range(1, 25)) + list(np.linspace(25, T, 12).astype(int))))
            mism = 0
            S5c_rows = []
            for r in radii:
                marg, forced, fc = bp.bp(I.A, I.col, h, I.q, r - 1, rev)
                mism += int(np.sum(forced != (t <= r)))
                assert not np.any(forced & (fc != I.col))
                unf = ~forced
                if r in (1, 2, 4, 8, 16) and unf.any():
                    support = (marg[unf] > 0).sum(1)
                    S5c_rows.append(dict(r=int(r), n_unforced=int(unf.sum()),
                                         acc_argmax=float(np.mean(fc[unf] == I.col[unf])),
                                         chance_uniform_on_support=float(np.mean(1.0 / support)),
                                         mean_p_true=float(np.mean(marg[unf, I.col[unf]]))))
            res["S5a"].append(dict(N=N, rho=rho_name, seed=seed, T=int(T), radii_checked=len(radii),
                                   vertex_radius_pairs=len(radii) * N, mismatches=mism))
            res["S5c"].append(dict(N=N, rho=rho_name, seed=seed, rows=S5c_rows))
            # S5b
            ecc = [int(bfs(I.A, [v]).max()) for v in np.random.default_rng(seed).choice(N, 5, replace=False)]
            dh = bfs(I.A, list(np.flatnonzero(h == 1)))
            res["S5b"].append(dict(N=N, rho=rho_name, seed=seed, T=int(T), eccentricity_sample=ecc,
                                   max_dist_to_hint=int(dh.max()), mean_dist_to_hint=float(dh.mean())))
            # S5d
            good = check_certificate(I, h, I.col.copy(), t)
            bad_col = I.col.copy(); v = int(np.argmax(t)); bad_col[v] = (bad_col[v] + 1) % I.q
            bad_t = t.copy(); u = int(np.flatnonzero(t == 1)[0]); bad_t[u] = 0  # claims a non-hint is given
            bad_t2 = t.copy(); bad_t2[np.argmax(t)] = 1                          # claims a deep vertex is immediate
            res["S5d"].append(dict(N=N, rho=rho_name, seed=seed, T=int(T), valid_accepted=good,
                                   wrong_colour_rejected=not check_certificate(I, h, bad_col, t),
                                   fake_hint_rejected=not check_certificate(I, h, I.col.copy(), bad_t),
                                   fake_early_time_rejected=not check_certificate(I, h, I.col.copy(), bad_t2)))
            print(N, rho_name, seed, "T", T, "mismatch", mism, "diam~", max(ecc),
                  "S5c", [(x["r"], round(x["acc_argmax"], 3), round(x["chance_uniform_on_support"], 3)) for x in S5c_rows],
                  "cert", res["S5d"][-1], flush=True)

json.dump(res, open(os.path.join(OUT, "s5.json"), "w"), indent=1)
print("done")
