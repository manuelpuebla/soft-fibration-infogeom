"""S1f -- Min-T hint addition over the density range the paper plots (Fig. 5 bottom: rho 0.21-0.30),
to test 'T = O(1)'. (4,7), exhaustive Min-T from the greedy minimum. Usage: s1f_mint.py N n_instances [first_index]
Writes results/s1f_<N>.json."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import core
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
N, reps = int(sys.argv[1]), int(sys.argv[2])
first = int(sys.argv[3]) if len(sys.argv) > 3 else 0      # instance index offset (to split runs)
TARGETS = [0.19, 0.20, 0.21, 0.22, 0.23, 0.24, 0.26]
res = {str(r): [] for r in TARGETS}
for s in range(first, first + reps):
    t0 = time.time()
    I = core.Instance(N, 7, 4, seed=55 * N + s)
    rng = np.random.default_rng(s)
    seq = I.greedy(rng)
    h = I.hint_after(seq, len(seq))
    marks = {int(round(r * N)): r for r in TARGETS}
    while h.sum() < max(marks):
        v, T = I.mint_step(h, rng)
        h[v] = 1
        if int(h.sum()) in marks:
            res[str(marks[int(h.sum())])].append(T)
    print(N, s, f"{time.time() - t0:.0f}s", {k: v[-1] for k, v in res.items() if v}, flush=True)
json.dump(res, open(os.path.join(OUT, f"s1f_{N}" + (f"_{first}" if first else "") + ".json"), "w"), indent=1)
print("done")
