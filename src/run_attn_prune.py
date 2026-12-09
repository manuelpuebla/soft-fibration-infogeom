"""H7.8 aplicado: head-pruning vía FIBRAS. Si las cabezas redundantes forman clusters
de perfiles ("fibras suaves" en sentido operativo; no fibraciones de grafo: el Thm 3 de Velarde
va de fibra a sincronía, no al revés), conservar UNA por cluster debería preservar la
salida mejor que podar al azar la misma cantidad. Métrica: KL(MLM_full || MLM_podado) en
la posición [MASK]; menor = mejor preservado.

    python src/run_attn_prune.py
"""
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from scipy.stats import binomtest

from run_attn_down import TEXTS          # corpus más grande (30 textos) -> más poder estadístico
from run_attn2 import head_profiles
from structural import cluster

N_RANDOM = 20                            # sorteos al azar por texto (antes 10)


def _kl(p, q):
    p, q = np.clip(p, 1e-12, None), np.clip(q, 1e-12, None)
    return float(np.sum(p * np.log(p / q)))


def _ablate(mdl, prune):
    """Zero the VALUE of pruned heads via a forward hook on v_lin (its context -> 0).
    Robust to the transformers version (head_mask is ignored in 5.x)."""
    dph = mdl.config.dim // mdl.config.n_heads
    by_layer = defaultdict(list)
    for (ll, hh) in prune:
        by_layer[ll].append(hh)
    hooks = []
    for ll, hs in by_layer.items():
        def hook(mod, inp, out, hs=hs):
            out = out.clone()
            for hh in hs:
                out[..., hh * dph:(hh + 1) * dph] = 0.0
            return out
        hooks.append(mdl.distilbert.transformer.layer[ll].attention.v_lin
                     .register_forward_hook(hook))
    return hooks


def _mlm_dist(mdl, tok, text, prune=()):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=64)
    ids = enc["input_ids"].clone()
    pos = ids.shape[1] // 2                          # mask a middle (content) token
    ids[0, pos] = tok.mask_token_id
    hooks = _ablate(mdl, prune) if prune else []
    with torch.no_grad():
        out = mdl(input_ids=ids, attention_mask=enc["attention_mask"])
    for h in hooks:
        h.remove()
    return torch.softmax(out.logits[0, pos], -1).numpy()


def main():
    name = "distilbert-base-uncased"
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForMaskedLM.from_pretrained(name)
    mdl.eval()
    L, H = mdl.config.num_hidden_layers, mdl.config.num_attention_heads
    G = 18                                            # keep ~25% of heads

    profs = head_profiles(TEXTS)
    nodes = list(range(L * H))
    col = cluster({i: profs[i] for i in nodes}, nodes, cluster_div="l2", n_clusters=G)
    reps, seen = [], set()
    for i in nodes:                                  # one representative head per fiber
        if col[i] not in seen:
            seen.add(col[i])
            reps.append(i)
    nkeep = len(reps)

    def prune_of(keep):                              # heads to ablate = all but `keep`
        keep = set(keep)
        return [(i // H, i % H) for i in nodes if i not in keep]

    fiber_prune = prune_of(reps)
    print(f"== H7.8 head-pruning vía fibras (distilbert, {L*H} cabezas, conservar {nkeep}, "
          f"ablación por value) ==")

    rng = np.random.default_rng(0)
    kl_fib, kl_rand, wins = [], [], 0
    for text in TEXTS:
        p_full = _mlm_dist(mdl, tok, text)
        kf = _kl(p_full, _mlm_dist(mdl, tok, text, fiber_prune))
        rs = [_kl(p_full, _mlm_dist(mdl, tok, text,
                                    prune_of(rng.choice(L * H, nkeep, replace=False))))
              for _ in range(N_RANDOM)]
        kl_fib.append(kf)
        kl_rand.extend(rs)
        wins += kf < np.mean(rs)
    n = len(TEXTS)
    pval = binomtest(wins, n, 0.5, alternative="greater").pvalue
    sig = "SIGNIFICATIVO" if pval < 0.05 else "direccional (no significativo)"
    print(f"  KL(full || podado)  —  FIBRAS: {np.mean(kl_fib):.3f}   "
          f"AZAR: {np.mean(kl_rand):.3f} ± {np.std(kl_rand):.3f}  ({N_RANDOM} sorteos/texto)")
    print(f"  fibras gana al azar en {wins}/{n} textos  ->  binomial p={pval:.3f}  [{sig}]")
    print(f"  {'fibras = redundancia (preserva mejor)' if np.mean(kl_fib) < np.mean(kl_rand) else 'sin ventaja'}")


if __name__ == "__main__":
    main()
