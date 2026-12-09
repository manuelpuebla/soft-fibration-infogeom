"""Print the markdown tables used in experimentos_sudoku.md from results/*.json."""
import json, os
import numpy as np

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
s1 = json.load(open(os.path.join(R, "s1.json")))

for qd, grid in [("4,7", ["0.18", "0.2", "0.22", "0.24", "0.26", "0.28", "0.3", "0.33", "0.4"]),
                 ("4,5", ["0.32", "0.35", "0.38", "0.41", "0.44", "0.47", "0.5", "0.55", "0.6"])]:
    print(f"\nT / log N, ({qd})")
    print("| N | " + " | ".join(["ρ_min"] + grid) + " |")
    print("|---" * (len(grid) + 2) + "|")
    for N in [1000, 2000, 4000, 8000, 16000, 32000]:
        o = s1["S1c"][f"{qd},{N}"]
        cells = [f"{o['min']['T_over_logN']:.1f} ({o['min']['rho_mean']:.3f})"]
        cells += [f"{o[g]['T_over_logN']:.1f}" if g in o else "–" for g in grid]
        print(f"| {N} | " + " | ".join(cells) + " |")
    print("exponent T ~ N^a:", {k.split(",")[2]: round(v["power_exponent"], 2) for k, v in s1["S1d"].items() if k.startswith(qd)})
    print("seriality at min:", [round(s1["S1c"][f"{qd},{N}"]["min"]["seriality"], 3) for N in [1000, 2000, 4000, 8000, 16000, 32000]])

print("\nS1e hint addition, (4,7), T (mean)")
e = s1["S1e"]
for name in ["random", "ddfirst", "minT"]:
    for k in sorted(e[name], key=lambda s: (float(s.split(",")[1]), int(s.split(",")[0]))):
        v = e[name][k]
        N = int(k.split(",")[0])
        print(name, k, f"T={np.mean(v):.1f} sd={np.std(v):.1f} n={len(v)} T/logN={np.mean(v)/np.log(N):.2f}")
for N, v in e["start"].items():
    a = np.array(v)
    print("start", N, "rho", a[:, 0].mean().round(4), "T0", a[:, 1].mean().round(1))
