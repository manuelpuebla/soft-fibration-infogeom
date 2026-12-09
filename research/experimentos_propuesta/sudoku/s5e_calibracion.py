"""S5e -- a 'local Bayes proposer' baseline (no learning): for vertices NOT forced within radius r,
how accurate are the most confident guesses of the depth-r tree marginal (BP with r-1 iterations)?
And what happens to T if the top-k guesses are revealed (correct ones help; one wrong one breaks
soundness: we record whether DD then hits a contradiction, stalls, or completes to a wrong colouring).
Writes results/s5e.json.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import core, bp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
res = []


def dd_with_guesses(I, h, guess_nodes, guess_cols):
    """DD from hints + guessed colours (possibly wrong). Pure Python mirror of dd_run that uses the
    displayed colours, so wrong guesses propagate. Every round it checks (one parallel pass) for a
    monochromatic edge among known vertices and for a hidden vertex that sees all q colours.
    Returns (status, rounds, n_wrong_final)."""
    N, A, q = I.N, I.A, I.q
    shown = np.full(N, -1)
    shown[h == 1] = I.col[h == 1]
    shown[guess_nodes] = guess_cols
    t = np.where(shown >= 0, 0, -1)
    r = 0
    while True:
        known = shown >= 0
        # conflict among known vertices (hints, guesses, or two vertices coloured in the same round)
        both = known[:, None] & known[A]
        if np.any(both & (shown[A] == shown[:, None])):
            return "contradiction", r, None
        cols = np.where(known[A], shown[A], -1)
        seen = np.zeros((N, q), dtype=bool)
        rows = np.repeat(np.arange(N), I.d)
        m = cols.ravel() >= 0
        seen[rows[m], cols.ravel()[m]] = True
        nseen = seen.sum(1)
        if np.any(nseen[~known] == q):
            return "contradiction", r, None
        newly = (~known) & (nseen == q - 1)
        if not newly.any():
            break
        shown[newly] = np.argmin(seen[newly], axis=1)
        r += 1
    if np.any(shown < 0):
        return "stalled", r, None
    proper = np.all(shown[A] != shown[:, None])
    wrong = int(np.sum(shown != I.col))
    return ("complete_proper" if proper else "complete_improper"), r, wrong


for seed in range(3):
    I = core.Instance(4000, 7, 4, seed=8100 + seed)
    seq = I.greedy(np.random.default_rng(seed))
    h = I.hint_after(seq, len(seq))
    T, t = I.dd(h)
    rev = bp.reverse_index(I.A)
    for r in [4, 16]:
        marg, forced, fc = bp.bp(I.A, I.col, h, I.q, r - 1, rev)
        unf = np.flatnonzero(~forced)
        conf = marg[unf].max(1)
        order = unf[np.argsort(-conf, kind="stable")]
        row = dict(seed=seed, T=int(T), r=r, n_unforced=int(len(unf)), top={})
        for frac in [0.001, 0.005, 0.01, 0.05]:
            k = max(1, int(frac * I.N))
            sel = order[:k]
            acc = float(np.mean(fc[sel] == I.col[sel]))
            status, Tg, wrong = dd_with_guesses(I, h, sel, fc[sel])
            row["top"][frac] = dict(k=k, acc=acc, min_conf=float(marg[sel].max(1).min()),
                                    dd_status=status, dd_rounds=int(Tg), wrong_final=wrong)
        res.append(row)
        print(seed, "T", T, "r", r, {f: (v["k"], round(v["acc"], 3), v["dd_status"], v["dd_rounds"]) for f, v in row["top"].items()}, flush=True)

json.dump(res, open(os.path.join(OUT, "s5e.json"), "w"), indent=1)
print("done")
