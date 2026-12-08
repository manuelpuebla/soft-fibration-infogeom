"""R0: re-correr con el codigo ACTUAL corridas ya reportadas, para separar 'suerte de semilla' de 'cambio de codigo'
(mixers.py tiene fecha 09:56:11, posterior a las sinteticas 09:07-09:24 y a lmS 09:24-09:41) y de no determinismo de MPS.
  attn MQAR semillas 0 y 2 (reportadas 0.224 y 0.20): dos veces cada una.
  hyena lmS semilla 0 (reportada 2.9886).
Escribe revision/repro_runs.csv."""
import csv, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import train
OUT = os.path.join(HERE, "repro_runs.csv")
jobs = [dict(plan="rep", kind="syn", task="mqar", arch="attn", size="syn", seed=s, lr=3e-3, rep=r) for s in (0, 2) for r in (0, 1)]
jobs += [dict(plan="rep", kind="lm", task="tinystories", arch="hyena", size="S", seed=0, lr=2e-3, rep=0)]
rows = []
for j in jobs:
    row = train.run({k: v for k, v in j.items() if k != "rep"})
    row["rep"] = j["rep"]
    rows.append(row)
    print(j["task"], j["arch"], "s", j["seed"], "rep", j["rep"], "mid", round(row["metric_mid"], 4), "end", round(row["metric_end"], 4), row["wall_s"], flush=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["rep"] + train.FIELDS)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k) for k in ["rep"] + train.FIELDS})
