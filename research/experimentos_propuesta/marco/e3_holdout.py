"""E3-lite: costo real de las selecciones del MIP en texto FUERA de muestra.

Los costos aislados, los pares/tríos (de donde salen p y gamma) y la primera medición de las
selecciones usan las ventanas 0-3. Acá se re-mide cada selección distinta en las ventanas 4-7
(tokens 4096-8191 del mismo libro), que ninguna regla vio.
Escribe e3_holdout.csv. Uso: venv_np2/bin/python e3_holdout.py
"""
import time

import pandas as pd

from common import OUT, device, limit_mps
from e3_lite import GPT2Sub, evaluate, get_windows


def main():
    sel = pd.concat([pd.read_csv(OUT / "e3_mip.csv"), pd.read_csv(OUT / "e3_mip_extra.csv")], ignore_index=True)
    iso = pd.read_csv(OUT / "e3_isolated.csv")
    specs = []
    for s in sel.spec.unique():
        specs.append(tuple((int(p.split(":")[0]), p.split(":")[1]) for p in s.split("|")))
    dev = device()
    limit_mps(0.30)
    windows, _, _ = get_windows(8)
    model = GPT2Sub(dev)
    first = {(int(r.block), r.type): [float("nan")] * 3 for r in iso.itertuples()}
    t0 = time.time()
    df, ce0 = evaluate(model, windows[4:], specs, log_every=0, first=first)
    print(f"{len(specs)} selecciones en ventanas 4-7: {time.time() - t0:.0f}s; CE padre={ce0:.4f}", flush=True)
    df = df[["spec", "k", "kl", "dh", "dce"]].rename(columns={"kl": "kl_out", "dh": "dh_out", "dce": "dce_out"})
    out = sel[["target", "rule", "spec", "kl", "dh", "dce"]].merge(df, on="spec")
    out.to_csv(OUT / "e3_holdout.csv", index=False)
    piv = out.pivot_table(index="target", columns="rule", values="dce_out")
    print(piv.round(3).to_string())
    print("suma sobre objetivos de dCE fuera de muestra:", piv.sum().round(3).to_dict())


if __name__ == "__main__":
    main()
