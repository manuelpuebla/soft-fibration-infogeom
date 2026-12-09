"""Markdown table for S1e/S1f: T after hint addition from the greedy minimum, (4,7)."""
import json, os, glob
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
mint = {}
for f in glob.glob(os.path.join(R, "s1f_*.json")):
    N = int(os.path.basename(f).split("_")[1].split(".")[0])
    for k, v in json.load(open(f)).items():
        mint.setdefault(N, {}).setdefault(k, []).extend(v)
s1 = json.load(open(os.path.join(R, "s1.json")))["S1e"]
rhos = ["0.19", "0.2", "0.21", "0.22", "0.23", "0.24", "0.26"]
print("| N | " + " | ".join(f"Min-T ρ={r}" for r in rhos) + " |")
for N in sorted(mint):
    cells = []
    for r in rhos:
        v = mint[N].get(r, [])
        cells.append(f"{np.mean(v):.1f} ± {np.std(v):.1f} (n={len(v)})" if v else "–")
    print(f"| {N} | " + " | ".join(cells) + " |")
print()
for N in sorted(mint):
    print(N, {r: round(np.mean(mint[N][r]) / np.log(N), 2) for r in rhos if mint[N].get(r)})
print("\nrandom / ddfirst from S1e")
for name in ["random", "ddfirst"]:
    for r in ["0.2", "0.22", "0.25"]:
        row = []
        for N in [1000, 2000, 4000, 8000, 16000]:
            v = s1[name].get(f"{N},{r}")
            row.append(f"{np.mean(v):.0f}" if v else "–")
        print(name, r, row)
start = {N: np.array(v) for N, v in s1["start"].items()}
print("start", {N: (round(a[:, 0].mean(), 4), round(a[:, 1].mean(), 1)) for N, a in start.items()})
