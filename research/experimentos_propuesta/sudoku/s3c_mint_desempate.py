"""S3c -- S3b's Min-T reference used tie-break 0 (first minimiser in random order). Rerun it on the same
three instances with tie-break 1 (smallest sum of DD times), the stronger variant found in S1g.
Writes results/s3c.json."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import core
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
N, d, q = 4000, 7, 4
res = []
for seed in range(3):
    I = core.Instance(N, d, q, seed=900 + seed)                       # same instances as S3/S3b
    rng = np.random.default_rng(seed)
    seq = I.greedy(rng)
    h = I.hint_after(seq, len(seq))
    t0 = time.time()
    row = dict(seed=seed, T0=int(I.dd(h)[0]))
    r2 = np.random.default_rng(100)
    for step in range(1, 121):
        v, T, nt = core.mint_step2(I, h, r2, 1)
        h[v] = 1
        if step in (40, 120):
            row[str(step)] = int(T)
    row["seconds"] = time.time() - t0
    res.append(row); print(row, flush=True)
json.dump(res, open(os.path.join(OUT, "s3c.json"), "w"), indent=1)
print("done")
