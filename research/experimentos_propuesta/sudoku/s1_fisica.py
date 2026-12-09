"""S1 -- statistical physics: reproduce the depth phase transition of arXiv:2612.12049.

S1a  rho_c and rho_min recomputed with the authors' cavity code (repo path given as argv[1]).
S1b  greedy minimum densities vs Table II (N = 10^4).
S1c  T / log N vs rho for greedily designed Sudokus (greedy stopped at the target density),
     several N: flat above rho_c (T ~ log N), growing below it.
S1d  scaling exponent of T(N) at fixed rho and at the greedy minimum.
S1e  Random and Min-T hint addition from the greedy minimum (paper Sec. IV, Fig. 5).
Writes results/s1.json. Usage: python -I s1_fisica.py <authors_repo_dir>
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import core

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
res = {}

# ---------- S1a: cavity thresholds with the authors' code ----------
repo = sys.argv[1]
sys.path.append(repo)                     # appended: stdlib and site-packages keep precedence
from infinite_H import InfinityTheory     # noqa: E402
res["S1a"] = {}
for q, d in [(4, 5), (4, 7)]:
    th = InfinityTheory(q, d)
    mu_c, rm, rs = th.transition
    res["S1a"][f"{q},{d}"] = dict(rho_c=th.fast(rs)["rho"], rho_min=th.minimum()["rho"], mu_c=mu_c)
print("S1a", res["S1a"], flush=True)
RHO_C = {(4, 5): res["S1a"]["4,5"]["rho_c"], (4, 7): res["S1a"]["4,7"]["rho_c"]}

# ---------- S1b: greedy minima at N = 10^4 ----------
res["S1b"] = {}
for q, d in [(4, 5), (4, 7)]:
    for colouring in ["fall", "random"]:
        vals = []
        for s in range(8):
            I = core.Instance(10000, d, q, seed=1000 + s, coloring=colouring)
            seq = I.greedy(np.random.default_rng(s))
            vals.append(1 - len(seq) / I.N)
        res["S1b"][f"{q},{d},{colouring}"] = dict(mean=float(np.mean(vals)), sd=float(np.std(vals)), n=len(vals))
        print("S1b", q, d, colouring, res["S1b"][f"{q},{d},{colouring}"], flush=True)

# ---------- S1c/S1d: T vs rho and N ----------
SIZES = [1000, 2000, 4000, 8000, 16000, 32000]
REPS = {1000: 16, 2000: 16, 4000: 12, 8000: 8, 16000: 6, 32000: 4}
GRID = {(4, 7): [0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.33, 0.36, 0.40],
        (4, 5): [0.32, 0.35, 0.38, 0.41, 0.44, 0.47, 0.50, 0.55, 0.60]}
res["S1c"] = {}
for (q, d), grid in GRID.items():
    for N in SIZES:
        rows = {r: [] for r in grid}
        rows["min"] = []
        t0 = time.time()
        for s in range(REPS[N]):
            I = core.Instance(N, d, q, seed=10 * N + s)
            seq = I.greedy(np.random.default_rng(N + s))
            for r in grid:
                h = I.hint_at_density(seq, r)
                if h is not None:
                    T, t = I.dd(h)
                    assert T >= 0
                    rows[r].append((T, core.seriality(t)))
            h = I.hint_after(seq, len(seq))
            T, t = I.dd(h)
            rows["min"].append((T, core.seriality(t), float(h.mean())))
        out = {}
        for k, v in rows.items():
            if v:
                a = np.array(v, dtype=float)
                out[str(k)] = dict(T_mean=float(a[:, 0].mean()), T_sd=float(a[:, 0].std()),
                                   T_over_logN=float(a[:, 0].mean() / np.log(N)),
                                   seriality=float(a[:, 1].mean()), n=len(v),
                                   **({"rho_mean": float(a[:, 2].mean())} if k == "min" else {}))
        res["S1c"][f"{q},{d},{N}"] = out
        print("S1c", q, d, N, f"{time.time() - t0:.0f}s",
              {k: round(v["T_over_logN"], 2) for k, v in out.items()}, flush=True)

res["S1d"] = {}
for (q, d), grid in GRID.items():
    for k in [str(r) for r in grid] + ["min"]:
        Ns, Ts = [], []
        for N in SIZES:
            o = res["S1c"][f"{q},{d},{N}"].get(k)
            if o and o["n"] == REPS[N]:
                Ns.append(N); Ts.append(o["T_mean"])
        if len(Ns) >= 4:
            slope = float(np.polyfit(np.log(Ns), np.log(Ts), 1)[0])        # T ~ N^slope
            slope_log = float(np.polyfit(np.log(Ns), Ts, 1)[0])            # T ~ a log N
            ratio = [t / np.log(n) for n, t in zip(Ns, Ts)]
            res["S1d"][f"{q},{d},{k}"] = dict(power_exponent=slope, log_coeff=slope_log,
                                              T_over_logN=ratio, Ns=Ns)
print("S1d", {k: round(v["power_exponent"], 3) for k, v in res["S1d"].items()}, flush=True)

# ---------- S1e: hint addition from the greedy minimum, (4,7) ----------
q, d = 4, 7
res["S1e"] = {"random": {}, "minT": {}, "ddfirst": {}}
for N in [1000, 2000, 4000, 8000, 16000]:
    for s in range(6 if N <= 4000 else 3):
        I = core.Instance(N, d, q, seed=77 * N + s)
        rng = np.random.default_rng(s)
        seq = I.greedy(rng)
        h0 = I.hint_after(seq, len(seq))
        T0, t0 = I.dd(h0)
        for target in [0.20, 0.22, 0.25]:
            n_add = int(round(target * N)) - int(h0.sum())
            if n_add <= 0:
                continue
            T, _ = I.dd(I.add_random(h0, n_add, rng))
            res["S1e"]["random"].setdefault(f"{N},{target}", []).append(T)
            # DD-first: reveal in DD order (paper App. A.3 c)
            order = np.argsort(np.where(h0 == 1, -1, t0), kind="stable")
            hidden_sorted = [v for v in order if h0[v] == 0][:n_add]
            hd = h0.copy(); hd[hidden_sorted] = 1
            T, _ = I.dd(hd)
            res["S1e"]["ddfirst"].setdefault(f"{N},{target}", []).append(T)
        if N <= 4000:                                   # exhaustive Min-T, as in the paper
            h = h0.copy()
            targets = {int(round(r * N)): r for r in [0.18, 0.19, 0.20]}
            while h.sum() < max(targets):
                v, T = I.mint_step(h, rng)
                h[v] = 1
                if int(h.sum()) in targets:
                    res["S1e"]["minT"].setdefault(f"{N},{targets[int(h.sum())]}", []).append(T)
        res["S1e"].setdefault("start", {}).setdefault(str(N), []).append((float(h0.mean()), T0))
    print("S1e", N, {k: {kk: float(np.mean(vv)) for kk, vv in v.items() if kk.startswith(f"{N},") or kk == str(N)}
                    for k, v in res["S1e"].items()}, flush=True)

json.dump(res, open(os.path.join(OUT, "s1.json"), "w"), indent=1)
print("done")
