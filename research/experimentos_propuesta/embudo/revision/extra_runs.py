"""Corridas cortas de la revision (no tocan results/runs.csv del piloto).

Usa train.run() del piloto tal cual (misma receta, mismo pipeline) y agrega una fila por corrida a
revision/extra_runs.csv. Tope de tiempo total: --max-minutes (no lanza corridas nuevas despues).

Experimentos:
  E1 ruido LM: semillas nuevas (2, 3) de lmS para attn y hyena; semilla 2 para mamba.
  E2 bimodalidad: attn en MQAR con semillas 3..8 (LR comun 3e-3).
  E3 artefacto de LR en sinteticas: attn en MQAR y mamba en selcopy con LR 1e-2, semillas 0..2.
  E4 detalle de implementacion: atencion + conv corta (k=4, silu) sobre q,k,v ("attnconv") en lmS, semillas 0, 1.
Uso: OMP_NUM_THREADS=2 TORCH_THREADS=2 $PY revision/extra_runs.py --max-minutes 22
"""
import argparse, csv, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import torch  # noqa
import mixers  # noqa
import train  # noqa
import torch.nn as nn
import torch.nn.functional as F

OUT = os.path.join(HERE, "extra_runs.csv")


class AttnConv(nn.Module):
    """Atencion softmax con RoPE + conv corta causal (k = 4, silu) sobre q, k, v, como DeltaNet/Mamba del piloto."""
    def __init__(self, D, H, **_):
        super().__init__()
        self.H = H
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.conv = mixers.ShortConv(3 * D, 4, act=True)
        self.o = nn.Linear(D, D, bias=False)

    def forward(self, x):
        q, k, v = (mixers.heads(t, self.H) for t in self.conv(self.qkv(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(mixers.rope(q), mixers.rope(k), v, is_causal=True)
        return self.o(mixers.unheads(y))


_orig = mixers.make_mixer
def make_mixer(arch, D, H):
    if arch == "attnconv":
        return AttnConv(D, H)
    return _orig(arch, D, H)
mixers.make_mixer = make_mixer


def J(exp, kind, task, arch, size, seed, lr):
    return dict(exp=exp, plan="rev", kind=kind, task=task, arch=arch, size=size, seed=seed, lr=lr)


JOBS = []
JOBS += [J("E2", "syn", "mqar", "attn", "syn", s, 3e-3) for s in range(3, 9)]
JOBS += [J("E3", "syn", "mqar", "attn", "syn", s, 1e-2) for s in range(3)]
JOBS += [J("E1", "lm", "tinystories", a, "S", s, 2e-3) for a in ("hyena", "attn") for s in (2, 3)]
JOBS += [J("E4", "lm", "tinystories", "attnconv", "S", s, 2e-3) for s in (0, 1)]
JOBS += [J("E3", "syn", "selcopy", "mamba", "syn", s, 1e-2) for s in range(3)]
JOBS += [J("E1", "lm", "tinystories", "mamba", "S", 2, 2e-3)]

FIELDS = ["exp"] + train.FIELDS


def done():
    if not os.path.exists(OUT):
        return set()
    with open(OUT) as f:
        return {(r["exp"], r["task"], r["arch"], r["size"], r["seed"], f"{float(r['lr']):.6g}") for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=22)
    a = ap.parse_args()
    t0 = time.time()
    dn = done()
    for j in JOBS:
        k = (j["exp"], j["task"], j["arch"], j["size"], str(j["seed"]), f"{float(j['lr']):.6g}")
        if k in dn:
            continue
        if (time.time() - t0) / 60 > a.max_minutes:
            print("tope de tiempo: no se lanzan mas corridas", flush=True)
            break
        row = train.run(j)
        row["exp"] = j["exp"]
        new = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow({c: row.get(c) for c in FIELDS})
        print(f"{j['exp']} {j['kind']} {j['task']:11s} {j['arch']:9s} s{j['seed']} lr={j['lr']:.0e} "
              f"mid={row['metric_mid']:.4f} end={row['metric_end']:.4f} {row['wall_s']:.0f}s "
              f"[{(time.time()-t0)/60:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
