"""S3b -- 'where' vs 'what': in S3 the Min-T state ranked first (lowest residual AC entropy) among 35
states in every case. Can a cheap selector based on that measure replace the exhaustive Min-T search?
Same three instances as S3 (N=4000, (4,7), greedy minimum). Add m hidden vertices, revealing their TRUE
colours (all selectors use the oracle for the colour; they differ in how they pick the position):
  random      uniform hidden vertex;
  ac_greedy   reveal the vertex whose (true) colour lowers the AC entropy sum_v log2|D_v| the most;
  pos_only    no colour information: largest current domain |D_u|, then most hidden neighbours with
              |D_w| >= 3 (ties at random);
  minT        exhaustive Min-T (one DD run per candidate), as in the paper.
Records T after m in {40, 120} additions and the work (DD runs or local evaluations). Writes s3b.json."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import core

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
N, d, q = 4000, 7, 4
LEVELS = [40, 120]


def domains(I, s):
    seen = np.zeros((I.N, q), dtype=bool)
    rows = np.repeat(np.arange(I.N), d)
    m = (s[I.A] == 1).ravel()
    seen[rows[m], I.col[I.A].ravel()[m]] = True
    return seen


def run_selector(I, h0, name, rng):
    s = h0.copy()
    out = {}
    t0 = time.time()
    for step in range(1, max(LEVELS) + 1):
        hidden = np.flatnonzero(s == 0)
        if name == "random":
            u = rng.choice(hidden)
        elif name == "minT":
            u, _ = I.mint_step(s, rng)
        else:
            seen = domains(I, s)
            D = q - seen.sum(1)
            if name == "ac_greedy":
                # gain(u) = log2 D_u + sum over hidden nbrs w lacking col(u): log2 D_w - log2(D_w - 1)
                cu = I.col[hidden]
                nb = I.A[hidden]
                lack = (s[nb] == 0) & (~seen[nb, cu[:, None]])
                Dw = D[nb]
                g = np.log2(D[hidden]) + np.where(lack, np.log2(Dw) - np.log2(np.maximum(Dw - 1, 1)), 0).sum(1)
                g = g + 1e-9 * rng.random(len(hidden))
                u = hidden[np.argmax(g)]
            elif name == "pos_only":
                nb = I.A[hidden]
                score = D[hidden] * 100 + ((s[nb] == 0) & (D[nb] >= 3)).sum(1) + rng.random(len(hidden))
                u = hidden[np.argmax(score)]
        s[u] = 1
        if step in LEVELS:
            out[step] = int(I.dd(s)[0])
    out["seconds"] = time.time() - t0
    return out


res = []
for seed in range(3):
    I = core.Instance(N, d, q, seed=900 + seed)                       # same instances as S3
    rng = np.random.default_rng(seed)
    seq = I.greedy(rng)
    h0 = I.hint_after(seq, len(seq))
    T0 = int(I.dd(h0)[0])
    row = dict(seed=seed, T0=T0)
    for name in ["random", "ac_greedy", "pos_only", "minT"]:
        reps = 5 if name in ("random", "pos_only") else 1
        runs = [run_selector(I, h0, name, np.random.default_rng(100 + r)) for r in range(reps)]
        row[name] = {str(m): float(np.mean([x[m] for x in runs])) for m in LEVELS}
        row[name]["seconds"] = float(np.mean([x["seconds"] for x in runs]))
    res.append(row)
    print(row, flush=True)
json.dump(res, open(os.path.join(OUT, "s3b.json"), "w"), indent=1)
print("done")
