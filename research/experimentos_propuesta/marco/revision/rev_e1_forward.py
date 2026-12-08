"""Revisión de E1 (cómputo): verificación independiente de e1_pos.npz en la ventana 0 (posiciones 0-1023).

Camino distinto del piloto: forward COMPLETO de HF (model(input_ids).logits, no base_model + cabeza por
trozos), en CPU fp32, sin pasar por fp16 ni por MPS; divergencias en float64 elemento a elemento.
Modelos: pythia-160m (s0), pythia-160m-seed1, mamba-130m, rwkv-4-169m. Compara por posición KL(a||b), KL(b||a),
H^2, JS y CE con los valores guardados del piloto. Escribe rev_e1_forward.csv.
"""
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MARCO_DATA", Path.home() / ".cache" / "gdl_info_marco"))
VV, T = 50277, 1024
MODELS = [("pythia-160m-s0", "EleutherAI/pythia-160m"), ("pythia-160m-s1", "EleutherAI/pythia-160m-seed1"),
          ("mamba-130m", "state-spaces/mamba-130m-hf"), ("rwkv4-169m", "RWKV/rwkv-4-169m-pile")]


@torch.no_grad()
def main():
    from transformers import AutoModelForCausalLM
    z = np.load(DATA / "e1_pos.npz")
    names = [str(x) for x in z["names"]]
    pairs = [tuple(int(v) for v in p) for p in z["pairs"]]
    pidx = {(names[a], names[b]): k for k, (a, b) in enumerate(pairs)}
    ids = torch.tensor(z["ids"][:T])
    LP, rows = {}, []
    for name, repo in MODELS:
        t0 = time.time()
        m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32).eval()
        lg = m(input_ids=ids[None], use_cache=False).logits[0, :, :VV].double()
        LP[name] = (lg - torch.logsumexp(lg, -1, keepdim=True)).float().numpy()
        del m, lg
        ce = -LP[name][np.arange(T - 1), ids[1:].numpy()].astype(np.float64)
        mi = names.index(name)
        got = z["CE"][mi, : T - 1].astype(np.float64)
        rows.append({"que": f"CE {name}", "max_abs": np.abs(got - ce).max(), "media_mia": ce.mean(), "media_piloto": got.mean()})
        print(f"{name}: {time.time() - t0:.0f}s; CE media {ce.mean():.5f} (piloto {got.mean():.5f}), "
              f"|dif| máx por posición {np.abs(got - ce).max():.2e}", flush=True)
    nm = [n for n, _ in MODELS]
    for i, a in enumerate(nm):
        for b in nm[i + 1:]:
            k = pidx.get((a, b))
            sw = False
            if k is None:
                k, sw = pidx[(b, a)], True
            ex = {kk: np.zeros(T) for kk in ("kl_ab", "kl_ba", "h2", "js")}
            for c0 in range(0, T, 128):
                la, lb = LP[a][c0:c0 + 128].astype(np.float64), LP[b][c0:c0 + 128].astype(np.float64)
                la -= np.logaddexp.reduce(la, -1, keepdims=True)  # renormaliza en float64
                lb -= np.logaddexp.reduce(lb, -1, keepdims=True)
                pa, pb = np.exp(la), np.exp(lb)
                lm = np.logaddexp(la, lb) - np.log(2.0)
                ex["kl_ab"][c0:c0 + 128] = (pa * (la - lb)).sum(-1)
                ex["kl_ba"][c0:c0 + 128] = (pb * (lb - la)).sum(-1)
                ex["h2"][c0:c0 + 128] = 0.5 * ((np.sqrt(pa) - np.sqrt(pb)) ** 2).sum(-1)
                ex["js"][c0:c0 + 128] = 0.5 * (pa * (la - lm)).sum(-1) + 0.5 * (pb * (lb - lm)).sum(-1)
            if sw:
                ex["kl_ab"], ex["kl_ba"] = ex["kl_ba"], ex["kl_ab"]
            for key, v in ex.items():
                got = z[key][:T, k].astype(np.float64)
                rows.append({"que": f"{key} {a}~{b}", "max_abs": np.abs(got - v).max(),
                             "media_mia": v.mean(), "media_piloto": got.mean(),
                             "rel_media": abs(got.mean() - v.mean()) / v.mean(),
                             "corr_por_posicion": np.corrcoef(got, v)[0, 1]})
    R = pd.DataFrame(rows)
    R.to_csv(HERE / "rev_e1_forward.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
