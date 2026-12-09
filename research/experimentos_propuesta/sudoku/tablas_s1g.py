"""Table for S1g: Min-T with tie-break 0 (random order) vs 1 (smallest sum of DD times)."""
import json, os, glob
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
agg = {}
for f in glob.glob(os.path.join(R, "s1g_*.json")):
    parts = os.path.basename(f)[:-5].split("_")
    N, tb = int(parts[1]), int(parts[2])
    d = json.load(open(f))
    a = agg.setdefault((N, tb), {"T": {}, "plateau": [], "ties": []})
    for k, v in d["T"].items():
        a["T"].setdefault(k, []).extend(v)
    a["plateau"] += d["plateau_frac"]; a["ties"] += d["mean_ties"]
for key in sorted(agg):
    a = agg[key]
    print(key, {k: f"{np.mean(v):.1f}±{np.std(v):.1f}(n={len(v)})" for k, v in sorted(a["T"].items())},
          "plateau", f"{min(a['plateau']):.2f}-{max(a['plateau']):.2f}", "ties", f"{np.mean(a['ties']):.0f}")
