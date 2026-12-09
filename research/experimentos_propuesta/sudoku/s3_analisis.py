"""S3 analysis: is the correlation between bounded-observer measures and remaining depth T_S real
within comparable states, or only between procedures? Spearman restricted to (a) random states only,
(b) random + mixtures, (c) all; and the rank of the Min-T state under each measure (does any cheap
measure single out the state that is actually shallow?). Reads results/s3.json, writes s3_analysis.json."""
import json, os
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(HERE, "results", "s3.json")))
out = []
for inst in r["instances"]:
    for m, lev in inst["levels"].items():
        rows = lev["states"]
        keys = [k for k in rows[0] if k not in ("name", "T")]
        fam = {"random": [x for x in rows if x["name"] == "random"],
               "random+mix": [x for x in rows if x["name"] == "random" or x["name"].startswith("mix")],
               "windows": [x for x in rows if x["name"].startswith("window") or x["name"] in ("ddfirst", "latest")],
               "all": rows}
        res = dict(seed=inst["seed"], m=int(m), T0=inst["T0"], spearman={}, minT_rank={})
        for fname, rs in fam.items():
            Ts = np.array([x["T"] for x in rs])
            res["spearman"][fname] = {k: float(spearmanr([x[k] for x in rs], Ts)[0]) for k in keys}
        mt = [x for x in rows if x["name"] == "minT"][0]
        for k in keys:
            vals = np.array([x[k] for x in rows])
            # rank 1 = smallest value (lowest residual entropy / cross-entropy); for accuracy, largest
            if "acc" in k:
                res["minT_rank"][k] = int(1 + np.sum(vals > mt[k]))
            else:
                res["minT_rank"][k] = int(1 + np.sum(vals < mt[k]))
        res["n_states"] = len(rows)
        res["T"] = {nm: float(np.mean([x["T"] for x in rows if x["name"] == nm])) for nm in ("ddfirst", "latest", "random", "minT")}
        out.append(res)
        print(inst["seed"], m, "T", res["T"])
        for fname in fam:
            print("   ", fname, {k: round(v, 2) for k, v in res["spearman"][fname].items()})
        print("    minT rank (of", len(rows), ")", res["minT_rank"])
json.dump(out, open(os.path.join(HERE, "results", "s3_analysis.json"), "w"), indent=1)
