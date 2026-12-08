"""Piloto E1: distancia funcional entre arquitecturas frente a distancia entre semillas, sin entrenar.

Modelos (e1_models.py): Pythia 14m/31m/70m/410m con 3 semillas cada uno, Pythia 160m con 10 semillas
(PolyPythias), Pythia-160m-deduped, Mamba-130m y RWKV-4-169m (Pile). Todos con el tokenizador de
GPT-NeoX-20B: se verifica que tokenicen el texto igual.

Texto: los primeros NWIN*1024 tokens de Gutenberg #72766 (ver common.py), en ventanas independientes
de 1024 tokens. Distribuciones de siguiente token restringidas a los primeros 50277 ids (el
vocabulario real del tokenizador; Pythia rellena hasta 50304 y Mamba hasta 50280) y renormalizadas.

Para cada par de modelos y cada posición: KL(a||b), KL(b||a), H^2 (Hellinger^2 en [0,1]), JS,
Aitchison^2/V y Aitchison ponderado por el modelo de ruido (ait2w, ver abajo). Además, para las 10
semillas de pythia-160m, estadísticas del ruido de semilla en logits centrados (clr) por bin de
probabilidad, y una muestra de celdas para tests de normalidad.

ait2w: sum_v w_v (clr_a - clr_b)_v^2 / sum_v w_v, con w_v = 1/sigma^2(pbar_v), donde sigma^2(.) es la
varianza de semilla del clr en función de la probabilidad, estimada en el supertrozo 0 con las
semillas de pythia-70m y pythia-410m (modelos que no entran en las comparaciones a 160m), y pbar_v es
la probabilidad media de todos los modelos en esa posición (un mismo peso para todos los pares, así
se calcula con un Gram). Es la geometría "apareada" a un ruido gaussiano en clr heteroscedástico
(Mahalanobis diagonal).

Salidas: $MARCO_DATA/e1_pos.npz (por posición; no va al repo) y e1_noise_bins.csv,
e1_model_ce.csv en este directorio. El análisis está en e1_analysis.py.
Uso: venv_np2/bin/python e1_pilot.py [--nsc 5] [--wpsc 4] [--models all|small]
"""
import argparse
import gc
import json
import time

import numpy as np
import pandas as pd
import torch

from common import DATA, OUT, device, limit_mps, load_text
from e1_models import E1_MODELS

VV = 50277
T = 1024
NBIN = 48  # cuartos de década de pbar entre 1e-12 y 1


def bin_of(p):
    return ((torch.log10(p.clamp_min(1e-30)) + 12.0) * 4.0).floor().clamp(0, NBIN - 1).long()


def load_model(repo, dev):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32)
    return m.eval().to(dev)


@torch.no_grad()
def model_logprobs(m, ids, dev):
    """Log-probs (T, VV) en fp32. Corre el backbone y aplica la cabeza por trozos para no tener
    nunca los logits completos de más (ahorra ~0.5 GB de pico en Pythia-410m)."""
    h = m.base_model(input_ids=ids[None].to(dev), use_cache=False).last_hidden_state[0]
    head = m.get_output_embeddings()
    out = torch.empty(h.shape[0], VV, device=dev)
    for i in range(0, h.shape[0], 256):
        lg = head(h[i:i + 256])[:, :VV].float()
        out[i:i + 256] = lg - torch.logsumexp(lg, -1, keepdim=True)
        del lg
    del h
    return out


@torch.no_grad()
def entropy(lp, chunk=256):
    return torch.cat([-(lp[i:i + chunk].exp() * lp[i:i + chunk]).sum(-1) for i in range(0, lp.shape[0], chunk)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsc", type=int, default=5, help="supertrozos")
    ap.add_argument("--wpsc", type=int, default=4, help="ventanas de 1024 por supertrozo")
    ap.add_argument("--models", default="all")
    ap.add_argument("--pblock", type=int, default=32)
    ap.add_argument("--keep-tmp", action="store_true", help="no borrar las log-probs temporales")
    args = ap.parse_args()
    dev = device()
    limit_mps(0.30)
    models = E1_MODELS if args.models == "all" else [x for x in E1_MODELS if x[0] in args.models.split(",")]
    names = [x[0] for x in models]
    M = len(models)
    seeds160 = [i for i, n in enumerate(names) if n.startswith("pythia-160m-s")]
    noise_ref = [[i for i, n in enumerate(names) if n.startswith(f"pythia-{s}-s")] for s in ("70m", "410m")]
    noise_ref = [g for g in noise_ref if len(g) >= 2]

    from transformers import AutoTokenizer
    text, sha = load_text()
    tok = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    ids_all = tok(text)["input_ids"]
    N = args.nsc * args.wpsc * T
    assert len(ids_all) >= N
    ids = torch.tensor(ids_all[:N])
    for name, repo, _ in models:
        if not name.startswith("pythia"):
            t2 = AutoTokenizer.from_pretrained(repo)
            same = t2(text)["input_ids"][:N] == ids_all[:N]
            print(f"tokenizador de {name} idéntico en los {N} tokens: {same}", flush=True)
            assert same
    assert int(ids.max()) < VV
    print(f"texto sha256={sha}; tokens NeoX totales={len(ids_all)}; uso N={N}; M={M} modelos; device={dev}",
          flush=True)

    pairs = [(a, b) for a in range(M) for b in range(a + 1, M)]
    pidx = {p: k for k, p in enumerate(pairs)}
    MET = ["kl_ab", "kl_ba", "h2", "js", "ait2", "ait2w"]
    R = {k: np.zeros((N, len(pairs)), np.float32) for k in MET}
    CE = np.zeros((M, N), np.float32)
    ENT = np.zeros((M, N), np.float32)
    nb_cnt = np.zeros(NBIN)
    nb_var = np.zeros(NBIN)
    nb_m3 = np.zeros(NBIN)
    nb_m4 = np.zeros(NBIN)
    nb_mass = np.zeros(NBIN)
    cells, cells_p = [], []
    wtab = None
    rng = np.random.default_rng(20261208)
    tmpdir = DATA / "e1_tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    SCN = args.wpsc * T
    t_start = time.time()
    timing = {}
    for sc in range(args.nsc):
        files = [tmpdir / f"lp_{mi}.bin" for mi in range(M)]

        def read_block(p0, P):
            # archivos crudos fp16 (P x VV por modelo); la caché de páginas queda en el sistema, no en el proceso
            return np.stack([np.fromfile(f, dtype=np.float16, count=P * VV, offset=p0 * VV * 2).reshape(P, VV)
                             for f in files])
        for mi, (name, repo, _) in enumerate(models):
            t0 = time.time()
            m = load_model(repo, dev)
            tl = time.time() - t0
            fh = open(files[mi], "wb")
            for w in range(args.wpsc):
                g0 = sc * SCN + w * T
                x = ids[g0:g0 + T]
                lp = model_logprobs(m, x, dev)
                CE[mi, g0:g0 + T - 1] = (-lp[:-1].gather(1, x[1:, None].to(dev))[:, 0]).cpu().numpy()
                ENT[mi, g0:g0 + T] = entropy(lp).cpu().numpy()
                lp.cpu().half().numpy().tofile(fh)
                del lp
                if dev.type == "mps":
                    torch.mps.empty_cache()
            fh.close()
            del m
            gc.collect()
            if dev.type == "mps":
                torch.mps.empty_cache()
            timing.setdefault(name, []).append((tl, time.time() - t0))
            print(f"[sc {sc}] {name}: carga {tl:.1f}s, total {time.time() - t0:.1f}s", flush=True)
        # ---- curva de ruido sigma^2(pbar) para ait2w, desde 70m y 410m en el supertrozo 0
        if wtab is None:
            vs, cs = np.zeros(NBIN), np.zeros(NBIN)
            for p0 in range(0, SCN, args.pblock):
                L = torch.from_numpy(read_block(p0, args.pblock)).to(dev).float()
                L = L - torch.logsumexp(L, -1, keepdim=True)
                for g in noise_ref:
                    Lg = L[g]
                    C = Lg - Lg.mean(-1, keepdim=True)
                    var = C.var(0)
                    b = bin_of(Lg.exp().mean(0)).flatten()
                    vs += torch.zeros(NBIN, device=dev).scatter_add_(0, b, var.flatten()).cpu().numpy()
                    cs += torch.bincount(b, minlength=NBIN).float().cpu().numpy()
                del L
            sig2 = vs / np.maximum(cs, 1)
            # bins vacíos: se rellenan con el vecino más cercano no vacío
            ok = np.where(cs > 0)[0]
            for i in range(NBIN):
                if cs[i] == 0:
                    sig2[i] = sig2[ok[np.argmin(np.abs(ok - i))]]
            wtab = torch.tensor(1.0 / sig2, dtype=torch.float32, device=dev)
            wtab_cpu = wtab.cpu()
            pd.DataFrame({"bin_lo_log10p": -12 + np.arange(NBIN) / 4, "sig2_ref_70m_410m": sig2,
                          "count": cs}).to_csv(OUT / "e1_noise_ref.csv", index=False)
        # ---- pares
        t0 = time.time()
        stage = {}
        for p0 in range(0, SCN, args.pblock):
            _t = time.time()
            P = min(args.pblock, SCN - p0)
            g0 = sc * SCN + p0
            # Álgebra lineal en CPU (fp32): el bmm de MPS con K=50277 pierde precisión y la resta
            # negH - cruzado la amplifica (KL y H^2 salían mal en todas las posiciones; ver INFORME).
            L = torch.from_numpy(read_block(p0, P)).float()  # (M,P,V) en CPU
            L -= torch.logsumexp(L, -1, keepdim=True)
            L = L.permute(1, 0, 2).contiguous()  # (P,M,V)
            Pc = L.exp()
            negH = (Pc * L).sum(-1)  # (P,M)
            cross = torch.bmm(Pc, L.transpose(1, 2))  # (P,M,M): sum_v pa lb
            L -= L.mean(-1, keepdim=True)  # desde acá L es el clr
            C = L
            G = torch.bmm(C, C.transpose(1, 2))
            dG = torch.diagonal(G, dim1=1, dim2=2)
            wv = wtab_cpu[bin_of(Pc.mean(1))]  # (P,V)
            wv = wv / wv.sum(-1, keepdim=True)
            Cw = C * wv.sqrt()[:, None, :]
            Gw = torch.bmm(Cw, Cw.transpose(1, 2))
            del Cw, wv
            dGw = torch.diagonal(Gw, dim1=1, dim2=2)
            S = Pc.sqrt()
            BC = torch.bmm(S, S.transpose(1, 2))
            del S
            ia = torch.tensor([p[0] for p in pairs])
            ib = torch.tensor([p[1] for p in pairs])
            kl_ab = negH[:, ia] - cross[:, ia, ib]
            kl_ba = negH[:, ib] - cross[:, ib, ia]
            h2 = (1.0 - BC[:, ia, ib]).clamp_min(0)
            ait2 = (dG[:, ia] + dG[:, ib] - 2 * G[:, ia, ib]).clamp_min(0) / VV
            ait2w = (dGw[:, ia] + dGw[:, ib] - 2 * Gw[:, ia, ib]).clamp_min(0)
            for k, v in (("kl_ab", kl_ab), ("kl_ba", kl_ba), ("h2", h2), ("ait2", ait2), ("ait2w", ait2w)):
                R[k][g0:g0 + P] = v.numpy()
            del cross, BC, G, Gw
            # ruido de semilla a 160m (en CPU: bincount; el scatter_add a 48 bins en MPS es lentísimo)
            if len(seeds160) >= 3:
                Cs = C[:, seeds160]  # (P,K,V)
                mu = Cs.mean(1, keepdim=True)
                var = Cs.var(1)  # insesgada
                pbar = Pc[:, seeds160].mean(1)
                b = bin_of(pbar).flatten().numpy()
                z = (Cs - mu) / var.sqrt().clamp_min(1e-12)[:, None]
                acc = lambda vals: np.bincount(b, weights=vals.flatten().double().numpy(), minlength=NBIN)
                nb_cnt += np.bincount(b, minlength=NBIN)
                nb_var += acc(var)
                nb_m3 += acc((z ** 3).mean(1))
                nb_m4 += acc((z ** 4).mean(1))
                nb_mass += acc(pbar)
                # muestra de celdas: 2 posiciones al azar, top-20 tokens + 200 al azar
                for t in rng.choice(P, size=2, replace=False):
                    top = torch.topk(pbar[t], 20).indices.numpy()
                    rnd = rng.choice(VV, size=200, replace=False)
                    v = np.concatenate([top, rnd])
                    cells.append(Cs[t][:, v].T.numpy())
                    cells_p.append(pbar[t][v].numpy())
                del Cs, mu, var, pbar, z, b
            stage['ruido'] = stage.get('ruido', 0) + time.time() - _t; _t = time.time()
            Pm = Pc.to(dev)
            negH = negH.to(dev)
            del Pc, L, C
            stage['cpu'] = stage.get('cpu', 0) + time.time() - _t; _t = time.time()
            # JS: por modelo a, contra todos los b > a, en grupos de 12
            js_out = torch.zeros(P, len(pairs), device=dev)
            for a in range(M - 1):
                for b0 in range(a + 1, M, 12):
                    bs = list(range(b0, min(b0 + 12, M)))
                    mix = Pm[:, a:a + 1] + Pm[:, bs]
                    xl = torch.special.xlogy(mix, mix).sum(-1)
                    js = 0.5 * (negH[:, a:a + 1] + negH[:, bs] - xl) + 0.6931471805599453
                    js_out[:, [pidx[(a, b)] for b in bs]] = js.clamp_min(0)
                    del mix, xl
            R["js"][g0:g0 + P] = js_out.cpu().numpy()
            if dev.type == "mps":
                torch.mps.empty_cache()
            stage['js'] = stage.get('js', 0) + time.time() - _t
            del Pm, negH, js_out
            if dev.type == "mps":
                torch.mps.empty_cache()
        gc.collect()
        if dev.type == "mps":
            torch.mps.empty_cache()
        print(f"[sc {sc}] pares: {time.time() - t0:.0f}s ({ {k: round(v) for k, v in stage.items()} }); "
              f"acumulado {time.time() - t_start:.0f}s", flush=True)
    if not args.keep_tmp:
        for f in tmpdir.glob("lp_*.bin"):
            f.unlink()
    (tmpdir / "lp.npy").unlink(missing_ok=True)
    np.savez_compressed(DATA / "e1_pos.npz", names=np.array(names), pairs=np.array(pairs), ids=ids.numpy(),
                        CE=CE, ENT=ENT, **R)
    if cells:
        np.savez_compressed(DATA / "e1_cells.npz", cells=np.concatenate(cells), p=np.concatenate(cells_p))
    pd.DataFrame({"bin_lo_log10p": -12 + np.arange(NBIN) / 4, "count": nb_cnt,
                  "mean_var_clr": nb_var / np.maximum(nb_cnt, 1), "mean_z3": nb_m3 / np.maximum(nb_cnt, 1),
                  "mean_z4": nb_m4 / np.maximum(nb_cnt, 1), "mass": nb_mass}).to_csv(OUT / "e1_noise_bins.csv",
                                                                                     index=False)
    rows = []
    for mi, (name, repo, grp) in enumerate(models):
        ce = CE[mi][np.r_[[np.arange(w * T, w * T + T - 1) for w in range(N // T)]].ravel()]
        rows.append({"model": name, "repo": repo, "group": grp, "ce": float(ce.mean()),
                     "entropy": float(ENT[mi].mean()),
                     "load_s": float(np.mean([x[0] for x in timing[name]])),
                     "total_s": float(np.sum([x[1] for x in timing[name]]))})
    pd.DataFrame(rows).to_csv(OUT / "e1_model_ce.csv", index=False)
    (DATA / "e1_meta.json").write_text(json.dumps({"sha": sha, "N": N, "names": names,
                                                   "secs": time.time() - t_start}))
    print(f"E1 listo en {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
