"""S1g -- does Min-T's growth with N come from tie-breaking? Exhaustive Min-T from the greedy minimum,
(4,7), with tie-break 0 (first minimiser in random order, as s1f) or 1 (smallest sum of DD times).
Also records, per step, how many candidates tie at the minimum and whether any candidate lowers T.
Usage: s1g_desempate.py N n_instances tiebreak [first_index]. Writes results/s1g_<N>_<tb>[_first].json."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import core
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
N, reps, tb = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
TARGETS = [0.20, 0.22, 0.24, 0.26]
res = {"T": {str(r): [] for r in TARGETS}, "plateau_frac": [], "mean_ties": []}
for s in range(first, first + reps):
    t0 = time.time()
    I = core.Instance(N, 7, 4, seed=55 * N + s)          # same instances as s1f
    rng = np.random.default_rng(s)
    seq = I.greedy(rng)
    h = I.hint_after(seq, len(seq))
    Tcur = int(I.dd(h)[0])
    marks = {int(round(r * N)): r for r in TARGETS}
    plateau, ties, steps = 0, [], 0
    while h.sum() < max(marks):
        v, T, nt = core.mint_step2(I, h, rng, tb)
        h[v] = 1
        steps += 1
        plateau += (T >= Tcur)
        ties.append(nt)
        Tcur = T
        if int(h.sum()) in marks:
            res["T"][str(marks[int(h.sum())])].append(T)
    res["plateau_frac"].append(plateau / steps)
    res["mean_ties"].append(float(np.mean(ties)))
    print(N, tb, s, f"{time.time() - t0:.0f}s", {k: v[-1] for k, v in res["T"].items() if v},
          "plateau", round(plateau / steps, 3), "ties", round(float(np.mean(ties)), 1), flush=True)
json.dump(res, open(os.path.join(OUT, f"s1g_{N}_{tb}" + (f"_{first}" if first else "") + ".json"), "w"), indent=1)
print("done")
