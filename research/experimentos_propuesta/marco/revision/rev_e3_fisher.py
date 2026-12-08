"""Revisión de E3-lite (1): reproducción en CPU y predicción de la interacción por el término cruzado de Fisher.

Todo en CPU (fp32, con las sumas sobre posiciones acumuladas en float64), para no depender del camino MPS
que usó el piloto. (Una primera versión en float64 tardaba 277 s por ventana; se pasó a fp32.) Importa el forward de ../e3_lite.py sin modificarlo.

Para cada ventana 0-3 (las mismas del piloto):
  * reproduce KL(p0||p), H^2 y dCE de las 60 sustituciones aisladas (comparar con e3_isolated.csv);
    las combinaciones se re-miden en rev_e3_windows.py;
  * con SÓLO las 60 corridas aisladas, calcula por posición
        l_c = log p_c - log p0                      (perturbación en log-probabilidad)
        G_cd = Cov_{p0}(l_c, l_d)                   (producto interno de Fisher de las perturbaciones)
        logZ_S = log E_{p0}[ prod_{c in S} p_c/p0 ] (composición e-afín: q_S ∝ p0 * prod p_c/p0)
    de modo que, si la red compusiera aditivamente en log-probabilidad,
        KL(p0||p_S) ≈ sum_c KL_c + sum_{c<d} G_cd          (segundo orden)
        KL(p0||q_S) = sum_c KL_c + logZ_S                  (exacto para el compuesto e-afín)
    Ninguna de las dos predicciones usa pares medidos.
Salidas en revision/: rev_e3_iso_cpu.csv, rev_e3_gram.npz (G por ventana),
rev_e3_logz.csv (logZ por spec y ventana).
"""
import json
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
from e3_lite import GPT2Sub, NL, T, TYPES, get_windows, spec_key  # noqa: E402

P = 16  # posiciones por trozo


def parse(s):
    return tuple((int(p.split(":")[0]), p.split(":")[1]) for p in s.split("|"))


def final_hidden(model, res, spec):
    subs = {}
    for l, t in spec:
        subs.setdefault(l, set()).add(t)
    s = min(subs) if subs else NL - 1
    h = res[s] if subs else res[NL - 1]
    start = s if subs else NL - 1
    for l in range(start, NL):
        h = model.block(h, l, subs.get(l, ()))
    return h


@torch.no_grad()
def main():
    t_start = time.time()
    dev = torch.device("cpu")
    windows, sha, _ = get_windows(4)
    model = GPT2Sub(dev)
    cand = [(l, t) for l in range(NL) for t in TYPES]
    ci = {c: i for i, c in enumerate(cand)}
    cmb = pd.read_csv(AG / "e3_combos.csv")
    mip = pd.concat([pd.read_csv(AG / "e3_mip.csv"), pd.read_csv(AG / "e3_mip_extra.csv")])
    # specs para logZ (composición e-afín): los 120 pares al azar y todas las selecciones del MIP
    lz = list(dict.fromkeys(list(cmb[cmb.k == 2].spec.values) + list(mip.spec.unique())))
    lz = [s for s in lz if s.count("|") >= 1]
    lz_idx = [[ci[c] for c in parse(s)] for s in lz]
    print(f"{len(lz)} specs para logZ", flush=True)

    nW = len(windows)
    iso = {k: np.zeros((nW, len(cand))) for k in ["kl", "h2", "ce"]}
    G = np.zeros((nW, len(cand), len(cand)))
    LZ = np.zeros((nW, len(lz)))
    ce0 = np.zeros(nW)
    for wi, ids in enumerate(windows):
        tw = time.time()
        tgt = ids[1:]
        res, _ = model.parent(ids)
        h0 = final_hidden(model, res, ())
        Hc = torch.stack([final_hidden(model, res, (c,)) for c in cand])  # (60,T,D)
        print(f"  ventana {wi}: forwards {time.time() - tw:.0f}s", flush=True)
        for p0 in range(0, T, P):
            sl = slice(p0, min(p0 + P, T))
            n = sl.stop - sl.start
            l0 = model.logp(h0[sl])  # (n,V) fp32
            q0 = l0.exp()
            Lc = model.logp(Hc[:, sl].reshape(-1, Hc.shape[-1])).view(len(cand), n, -1)  # (C,n,V)
            # objetivo (el último token de la ventana no tiene)
            tg = torch.full((n,), -1, dtype=torch.long)
            tt = torch.arange(sl.start, sl.stop)
            ok = tt < T - 1
            tg[ok] = tgt[tt[ok]]
            idx = tg.clamp_min(0)
            okf = ok.float()
            ce0[wi] += float((-(l0.gather(1, idx[:, None])[:, 0]) * okf).double().sum())
            ell = Lc - l0[None]  # (C,n,V)
            m = (q0[None] * ell).sum(-1, keepdim=True)  # = -KL por posición
            iso["kl"][wi] += (-m[..., 0]).double().sum(-1).numpy()
            iso["h2"][wi] += (0.5 * ((q0.sqrt()[None] - Lc.exp().sqrt()) ** 2).sum(-1)).double().sum(-1).numpy()
            iso["ce"][wi] += ((-Lc.gather(2, idx[None, :, None].expand(len(cand), n, 1))[..., 0]) * okf).double().sum(-1).numpy()
            ell -= m
            G[wi] += torch.einsum("cnv,dnv->cd", ell * q0[None], ell).double().numpy()
            ell += m  # vuelve a l_c = log p_c - log p0
            for j, ix in enumerate(lz_idx):
                s = l0 + ell[ix].sum(0)
                LZ[wi, j] += float(torch.logsumexp(s, -1).double().sum())
            del Lc, ell
        print(f"  ventana {wi}: total {time.time() - tw:.0f}s", flush=True)
    npos = T * nW
    nce = (T - 1) * nW
    ce_parent = ce0.sum() / nce
    print(f"CE padre (CPU) = {ce_parent:.5f}", flush=True)
    io = pd.DataFrame({"spec": [spec_key((c,)) for c in cand], "kl_cpu": iso["kl"].sum(0) / npos,
                       "h2_cpu": iso["h2"].sum(0) / npos, "dce_cpu": iso["ce"].sum(0) / nce - ce_parent})
    io.to_csv(HERE / "rev_e3_iso_cpu.csv", index=False)
    np.savez(HERE / "rev_e3_gram.npz", G=G, cand=np.array([spec_key((c,)) for c in cand]),
             kl_w=iso["kl"], ce_w=iso["ce"], ce0_w=ce0, T=T)
    pd.DataFrame({"spec": lz, **{f"logz_w{w}": LZ[w] for w in range(nW)}}).to_csv(HERE / "rev_e3_logz.csv",
                                                                                  index=False)
    (HERE / "rev_e3_meta.json").write_text(json.dumps({"sha": sha, "ce_parent_cpu": ce_parent,
                                                       "secs": time.time() - t_start}))
    print(f"listo en {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
