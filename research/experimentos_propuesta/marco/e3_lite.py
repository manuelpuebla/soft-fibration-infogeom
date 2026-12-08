"""Piloto E3-lite: mini-Puzzle sin entrenamiento sobre GPT-2 small.

Sustituciones por bloque i (12 bloques x 5 tipos = 60 candidatas):
  attn_svd : W_Q, W_K, W_V, W_O del bloque truncadas por SVD a rango R_ATTN
  mlp_svd  : W_fc y W_proj del MLP truncadas a rango R_MLP
  skip     : se elimina el bloque (identidad residual)
  local    : atención causal restringida a una ventana de WIN tokens
  mean     : atención reemplazada por la media causal uniforme de los valores

Fases (cada una recorre las ventanas del texto con el padre recomputado):
  iso   : costo aislado de las 60 sustituciones contra el padre
  combo : pares y tríos al azar (semilla fija) entre candidatas no catastróficas, con la
          cadena telescópica en orden de bloque ascendente
  mip   : selección tipo Puzzle (una opción por bloque, ahorro de FLOPs >= objetivo) con
          costos aislados sumados en KL, Hellinger, Hellinger^2, sqrt(JS) y dCE; se mide el
          costo real de cada selección.

Uso:  venv_np2/bin/python e3_lite.py [--phase iso|combo|mip|all] [--nwin 4]
Salidas: e3_isolated.csv, e3_combos.csv, e3_telescope.csv, e3_mip.csv (en este directorio).
"""
import argparse
import itertools
import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import DATA, OUT, device, limit_mps, load_text, pair_divs

R_ATTN, R_MLP, WIN = 64, 128, 32
TYPES = ["attn_svd", "mlp_svd", "skip", "local", "mean"]
ATTN_T = {"attn_svd", "local", "mean"}
D, NL, V, T = 768, 12, 50257, 1024
CAT_KL = 1.0          # umbral pre-registrado: candidatas con KL aislada > 1 nat no entran a pares/tríos
N_PAIRS, N_TRIOS = 120, 60
TARGETS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
RULES = ["kl", "dh", "h2", "djs", "dce"]


# ---------------------------------------------------------------- FLOPs (por token, contexto 1024)
NBAR = (T + 1) / 2
F_BLOCK = 8 * D * D + 4 * NBAR * D + 16 * D * D
F_TOTAL = NL * F_BLOCK + 2 * D * V
SAVE = {
    "attn_svd": 8 * D * D - 16 * R_ATTN * D,
    "mlp_svd": 16 * D * D - 20 * R_MLP * D,
    "skip": F_BLOCK,
    "local": 4 * (NBAR - WIN) * D,
    "mean": 4 * D * D + 4 * NBAR * D,
}


def gelu_new(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))


def lr(x, AB):
    return (x @ AB[0]) @ AB[1]


def trunc(W, r):
    """Factores (A, B) con A @ B = mejor aproximación de rango r de W (x @ W ~ (x @ A) @ B)."""
    U, S, Vh = torch.linalg.svd(W.double(), full_matrices=False)
    return (U[:, :r] * S[:r]).float(), Vh[:r].float()


class GPT2Sub:
    def __init__(self, dev):
        from transformers import GPT2LMHeadModel
        m = GPT2LMHeadModel.from_pretrained("gpt2")
        sd = {k: v.detach().float() for k, v in m.state_dict().items()}
        del m
        g = lambda k: sd[k].to(dev)
        self.dev = dev
        self.wte, self.wpe = g("transformer.wte.weight"), g("transformer.wpe.weight")
        self.lnf = (g("transformer.ln_f.weight"), g("transformer.ln_f.bias"))
        self.B = []
        for l in range(NL):
            p = f"transformer.h.{l}."
            b = {k: g(p + k) for k in ["ln_1.weight", "ln_1.bias", "attn.c_attn.weight", "attn.c_attn.bias",
                                       "attn.c_proj.weight", "attn.c_proj.bias", "ln_2.weight", "ln_2.bias",
                                       "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias"]}
            Wqkv = sd[p + "attn.c_attn.weight"]
            b["qkv_svd"] = [tuple(x.to(dev) for x in trunc(w, R_ATTN)) for w in Wqkv.split(D, dim=1)]
            b["o_svd"] = tuple(x.to(dev) for x in trunc(sd[p + "attn.c_proj.weight"], R_ATTN))
            b["fc_svd"] = tuple(x.to(dev) for x in trunc(sd[p + "mlp.c_fc.weight"], R_MLP))
            b["pr_svd"] = tuple(x.to(dev) for x in trunc(sd[p + "mlp.c_proj.weight"], R_MLP))
            self.B.append(b)
        i = torch.arange(T, device=dev)
        self.local_mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < WIN)
        self.counts = torch.arange(1, T + 1, device=dev, dtype=torch.float32)[:, None]

    def block(self, h, l, sub):
        if "skip" in sub:
            return h
        b = self.B[l]
        a = F.layer_norm(h, (D,), b["ln_1.weight"], b["ln_1.bias"], 1e-5)
        sv = "attn_svd" in sub
        if sv:
            qkv = torch.cat([(a @ A) @ Bm for A, Bm in b["qkv_svd"]], -1) + b["attn.c_attn.bias"]
        else:
            qkv = a @ b["attn.c_attn.weight"] + b["attn.c_attn.bias"]
        q, k, v = qkv.split(D, dim=-1)
        n = h.shape[0]
        q, k, v = (x.view(n, 12, 64).transpose(0, 1) for x in (q, k, v))
        if "mean" in sub:
            o = v.cumsum(1) / self.counts[:n]
        elif "local" in sub:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=self.local_mask[:n, :n])
        else:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(0, 1).reshape(n, D)
        h = h + (lr(o, b["o_svd"]) if sv else o @ b["attn.c_proj.weight"]) + b["attn.c_proj.bias"]
        m = F.layer_norm(h, (D,), b["ln_2.weight"], b["ln_2.bias"], 1e-5)
        ms = "mlp_svd" in sub
        m = gelu_new((lr(m, b["fc_svd"]) if ms else m @ b["mlp.c_fc.weight"]) + b["mlp.c_fc.bias"])
        return h + (lr(m, b["pr_svd"]) if ms else m @ b["mlp.c_proj.weight"]) + b["mlp.c_proj.bias"]

    def logp(self, h):
        x = F.layer_norm(h, (D,), self.lnf[0], self.lnf[1], 1e-5)
        lg = x @ self.wte.T
        lg -= torch.logsumexp(lg, -1, keepdim=True)
        return lg

    @torch.no_grad()
    def parent(self, ids):
        h = self.wte[ids] + self.wpe[: ids.shape[0]]
        res = []
        for l in range(NL):
            res.append(h)
            h = self.block(h, l, ())
        return res, self.logp(h)

    @torch.no_grad()
    def run_from(self, res, subs):
        """subs: dict bloque -> conjunto de tipos."""
        s = min(subs)
        h = res[s]
        for l in range(s, NL):
            h = self.block(h, l, subs.get(l, ()))
        return self.logp(h)


def spec_key(spec):
    return "|".join(f"{l}:{t}" for l, t in spec)


def compatible(spec):
    by = {}
    for l, t in spec:
        by.setdefault(l, set()).add(t)
    for s in by.values():
        if "skip" in s and len(s) > 1:
            return False
        if len(s & ATTN_T) > 1:
            return False
    return len(set(spec)) == len(spec)


def ordered(spec):
    return tuple(sorted(spec, key=lambda x: (x[0], 0 if x[1] in ATTN_T else 1)))


def evaluate(model, windows, specs, log_every=50, first=None):
    """Para cada spec (tupla ordenada de (bloque, tipo)) acumula, sumando sobre posiciones:
    joint: KL(p0||pk), KL(pk||p0), H2, JS contra el padre y CE sobre el token real;
    tele[j]: KL(p_{j-1}||p_j), H2, JS entre prefijos consecutivos (cadena telescópica).
    El primer término telescópico es el costo aislado de la primera sustitución: si k > 1 no se
    recalcula y se toma de `first` (dict (bloque, tipo) -> [kl, h2, js] medios, de la fase iso)."""
    from common import sum_divs
    acc = {spec_key(s): {"joint": np.zeros(5), "tele": np.zeros((len(s), 3)), "npos": 0, "nce": 0}
           for s in specs}
    ce0, n0, nflush = 0.0, 0, 0
    t0 = time.time()
    for wi, ids in enumerate(windows):
        ids = ids.to(model.dev)
        tgt = ids[1:]
        res, lp0 = model.parent(ids)
        ce0 += float(-lp0[:-1].gather(1, tgt[:, None]).sum())
        n0 += tgt.numel()
        for si, spec in enumerate(specs):
            a = acc[spec_key(spec)]
            prev = lp0
            subs = {}
            for j, (l, t) in enumerate(spec):
                subs.setdefault(l, set()).add(t)
                lp = model.run_from(res, subs)
                if j > 0:
                    s = sum_divs(prev, lp)
                    a["tele"][j] += [s[0], s[2], s[3]]
                if prev is not lp0:
                    del prev
                prev = lp
            s = sum_divs(lp0, prev)
            if len(spec) == 1:
                a["tele"][0] += [s[0], s[2], s[3]]
            ce = float(-prev[:-1].gather(1, tgt[:, None]).sum())
            a["joint"] += [s[0], s[1], s[2], s[3], ce]
            a["npos"] += ids.numel()
            a["nce"] += tgt.numel()
            del prev, lp
            nflush += 1
            if model.dev.type == "mps":
                torch.mps.empty_cache()
            if log_every and (si + 1) % log_every == 0:
                print(f"  ventana {wi + 1}/{len(windows)} spec {si + 1}/{len(specs)}  {time.time() - t0:.0f}s",
                      flush=True)
        del res, lp0
        if model.dev.type == "mps":
            torch.mps.empty_cache()
    ce0 /= n0
    rows = []
    for spec in specs:
        a = acc[spec_key(spec)]
        n, nce = a["npos"], a["nce"]
        kl, klr, h2, js, ce = a["joint"]
        row = {"spec": spec_key(spec), "k": len(spec), "kl": kl / n, "kl_rev": klr / n, "h2": h2 / n,
               "dh": math.sqrt(h2 / n), "js": js / n, "djs": math.sqrt(max(js / n, 0)), "dce": ce / nce - ce0,
               "save": sum(SAVE[t] for _, t in spec) / F_TOTAL}
        tele = a["tele"] / n
        if len(spec) > 1:
            tele[0] = first[spec[0]]
        row["tele_kl"] = json.dumps([float(x) for x in tele[:, 0]])
        row["tele_dh"] = json.dumps([math.sqrt(max(x, 0)) for x in tele[:, 1]])
        row["tele_djs"] = json.dumps([math.sqrt(max(x, 0)) for x in tele[:, 2]])
        rows.append(row)
    return pd.DataFrame(rows), ce0


def get_windows(nwin):
    from transformers import GPT2TokenizerFast
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    text, sha = load_text()
    ids = tok(text)["input_ids"]
    assert len(ids) >= nwin * T, len(ids)
    ids = torch.tensor(ids[: nwin * T])
    return list(ids.view(nwin, T)), sha, len(tok(text)["input_ids"])


def solve_mip(costs, target):
    """costs: dict (l,t) -> costo >= 0. Una opción por bloque como máximo; ahorro >= target."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    keys = sorted(costs)
    c = np.array([max(costs[k], 0.0) for k in keys])
    A1 = np.zeros((NL, len(keys)))
    for j, (l, _) in enumerate(keys):
        A1[l, j] = 1
    s = np.array([SAVE[t] / F_TOTAL for _, t in keys])
    cons = [LinearConstraint(A1, 0, 1), LinearConstraint(s[None, :], target, np.inf)]
    r = milp(c, constraints=cons, integrality=np.ones(len(keys)), bounds=Bounds(0, 1))
    if not r.success:
        return None
    return ordered(tuple(k for k, x in zip(keys, r.x) if x > 0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all")
    ap.add_argument("--nwin", type=int, default=4)
    ap.add_argument("--check", action="store_true", help="compara el forward propio con el de HF")
    args = ap.parse_args()
    dev = device()
    limit_mps(0.30)
    windows, sha, ntok = get_windows(args.nwin)
    print(f"texto sha256={sha} tokens GPT-2 totales={ntok}; uso {args.nwin}x{T}; device={dev}", flush=True)
    model = GPT2Sub(dev)
    if args.check:
        from transformers import GPT2LMHeadModel
        hf = GPT2LMHeadModel.from_pretrained("gpt2").to(dev).eval()
        with torch.no_grad():
            ref = torch.log_softmax(hf(windows[0][None, :256].to(dev)).logits[0].float(), -1)
        _, mine = model.parent(windows[0][:256].to(dev))
        print("max |logp propio - logp HF| =", float((ref - mine).abs().max()))
        return
    cand = [(l, t) for l in range(NL) for t in TYPES]
    f_iso = OUT / "e3_isolated.csv"
    if args.phase in ("iso", "all"):
        t0 = time.time()
        df, ce0 = evaluate(model, windows, [(c,) for c in cand], log_every=0)
        df.insert(1, "block", [c[0] for c in cand])
        df.insert(2, "type", [c[1] for c in cand])
        df.to_csv(f_iso, index=False)
        (DATA / "e3_meta.json").write_text(json.dumps({"ce_parent": ce0, "sha": sha, "nwin": args.nwin}))
        print(f"iso: {len(df)} sustituciones en {time.time() - t0:.0f}s; CE padre={ce0:.4f}", flush=True)
    iso = pd.read_csv(f_iso)
    if args.phase in ("combo", "all"):
        elig = [(int(r.block), r.type) for r in iso.itertuples() if r.kl <= CAT_KL]
        rng = random.Random(20261208)
        pairs = [ordered(p) for p in itertools.combinations(elig, 2) if compatible(p)]
        trios = [ordered(p) for p in itertools.combinations(elig, 3) if compatible(p)]
        specs = rng.sample(pairs, min(N_PAIRS, len(pairs))) + rng.sample(trios, min(N_TRIOS, len(trios)))
        print(f"combo: {len(elig)} elegibles; {len(pairs)} pares y {len(trios)} tríos posibles; "
              f"evalúo {len(specs)}", flush=True)
        t0 = time.time()
        first = {(int(r.block), r.type): [r.kl, r.h2, r.js] for r in iso.itertuples()}
        df, _ = evaluate(model, windows, specs, log_every=100, first=first)
        df.to_csv(OUT / "e3_combos.csv", index=False)
        print(f"combo: {time.time() - t0:.0f}s", flush=True)
    if args.phase in ("mip", "all"):
        isod = {(int(r.block), r.type): r for r in iso.itertuples()}
        sel = {}
        for tg in TARGETS:
            for rule in RULES:
                s = solve_mip({k: getattr(v, rule) for k, v in isod.items()}, tg)
                if s:
                    sel[(tg, rule)] = s
        uniq = sorted(set(sel.values()), key=spec_key)
        print(f"mip: {len(sel)} selecciones, {len(uniq)} distintas", flush=True)
        t0 = time.time()
        first = {(int(r.block), r.type): [r.kl, r.h2, r.js] for r in iso.itertuples()}
        df, _ = evaluate(model, windows, uniq, log_every=0, first=first)
        df = df.set_index("spec")
        rows = []
        for (tg, rule), s in sel.items():
            r = df.loc[spec_key(s)].to_dict()
            pred = {f"pred_{m}": sum(getattr(isod[k], m) for k in s) for m in ["kl", "dh", "h2", "djs", "dce"]}
            rows.append({"target": tg, "rule": rule, "spec": spec_key(s), **pred, **r})
        pd.DataFrame(rows).to_csv(OUT / "e3_mip.csv", index=False)
        print(f"mip: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
