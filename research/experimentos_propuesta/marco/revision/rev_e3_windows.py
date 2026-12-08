"""Revisión de E3-lite (3): costo real de cada selección del MIP, ventana por ventana, en CPU.

Specs: todas las selecciones distintas de ../e3_mip.csv, ../e3_mip_extra.csv y rev_e3_fisher_sel.csv;
además 24 pares y 8 tríos al azar de ../e3_combos.csv sólo en las ventanas 0-3 (reproducción).
Textos:
  libro  : ventanas 0-15 de Gutenberg #72766 (0-3 = "en muestra" del piloto; 4-7 = su "fuera de muestra";
           8-15 = ventanas que el piloto no usó);
  tiny   : 8 ventanas de 1024 tokens de TinyStoriesV2-GPT4-valid (otro dominio; generado en 2023, posterior
           a WebText), concatenando historias con "\n\n".
Por ventana y spec: KL(p0||p) medio y dCE (CE de la variante menos CE del padre en esa ventana).
Escribe rev_e3_windows.csv. Uso: python rev_e3_windows.py [--book 16] [--tiny 8]
"""
import argparse
import glob
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
AG = HERE.parent
sys.path.insert(0, str(AG))
torch.set_num_threads(2)
from common import sum_divs  # noqa: E402
from e3_lite import GPT2Sub, T, get_windows  # noqa: E402


def parse(s):
    return tuple((int(p.split(":")[0]), p.split(":")[1]) for p in s.split("|"))


def tiny_windows(n):
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    f = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--roneneldan--TinyStories/snapshots/*/TinyStoriesV2-GPT4-valid.txt"))[0]
    raw = open(f, encoding="utf-8").read(2_000_000)
    stories = [s.strip() for s in raw.split("<|endoftext|>") if s.strip()]
    ids = tok("\n\n".join(stories))["input_ids"]
    assert len(ids) >= n * T
    return list(torch.tensor(ids[: n * T]).view(n, T))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", type=int, default=16)
    ap.add_argument("--tiny", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    specs = list(pd.read_csv(AG / "e3_mip.csv").spec.unique()) + list(pd.read_csv(AG / "e3_mip_extra.csv").spec.unique())
    fs = HERE / "rev_e3_fisher_sel.csv"
    if fs.exists():
        specs += list(pd.read_csv(fs).spec.unique())
    specs = list(dict.fromkeys(specs))
    # reproducción: 24 pares y 8 tríos al azar de ../e3_combos.csv, sólo en las ventanas 0-3 del libro
    cmb = pd.read_csv(AG / "e3_combos.csv")
    rng = np.random.default_rng(7)
    extra = list(rng.choice(cmb[cmb.k == 2].spec.values, 24, replace=False)) + \
        list(rng.choice(cmb[cmb.k == 3].spec.values, 8, replace=False))
    extra = [x for x in extra if x not in specs]
    print(f"{len(specs)} specs distintas + {len(extra)} combinaciones de reproducción", flush=True)
    model = GPT2Sub(torch.device("cpu"))
    book, _, _ = get_windows(args.book)
    texts = [("libro", i, w) for i, w in enumerate(book)] + [("tiny", i, w) for i, w in enumerate(tiny_windows(args.tiny))]
    rows = []
    for name, wi, ids in texts:
        tw = time.time()
        tgt = ids[1:]
        res, lp0 = model.parent(ids)
        ce0 = float(-lp0[:-1].gather(1, tgt[:, None]).mean())
        todo = specs + (extra if (name == "libro" and wi < 4) else [])
        for s in todo:
            sp = parse(s)
            subs = {}
            for l, t in sp:
                subs.setdefault(l, set()).add(t)
            lp = model.run_from(res, subs)
            d = sum_divs(lp0, lp)
            ce = float(-lp[:-1].gather(1, tgt[:, None]).mean())
            rows.append({"texto": name, "ventana": wi, "spec": s, "kl": d[0] / T, "dce": ce - ce0, "ce0": ce0})
            del lp
        print(f"  {name} {wi}: {time.time() - tw:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(HERE / "rev_e3_windows.csv", index=False)
    print(f"listo en {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
