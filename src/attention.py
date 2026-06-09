"""Extract attention from a real transformer (HuggingFace) and characterize the GEOMETRY of
its 'noise' (H7.8). Each attention row is a softmax -> a distribution on the simplex.

Noise-geometry diagnostic (H7.8b): under input perturbation, regress log(std_k) on log(mean_k)
across key coordinates. slope β ≈ 0 -> homoscedastic in probability space (ADDITIVE/Euclidean
noise -> L2 matched); β ≈ 1 -> std ∝ mean (MULTIPLICATIVE/logit, e-flat -> KL/info-geom matched).
"""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

_CACHE = {}


def get_model(name="distilbert-base-uncased"):
    if name not in _CACHE:
        tok = AutoTokenizer.from_pretrained(name)
        mdl = AutoModel.from_pretrained(name, attn_implementation="eager")
        mdl.eval()
        _CACHE[name] = (tok, mdl)
    return _CACHE[name]


def attentions(text, name="distilbert-base-uncased", emb_noise=0.0, seed=0):
    """Return (att [layers, heads, q, k], n_tokens). emb_noise>0 adds Gaussian noise to the
    input (word) embeddings, scaled by their per-coordinate std, to probe attention's response."""
    tok, mdl = get_model(name)
    enc = tok(text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        if emb_noise > 0:
            we = mdl.get_input_embeddings()(enc["input_ids"])
            g = torch.Generator().manual_seed(seed)
            scale = emb_noise * float(mdl.get_input_embeddings().weight.std())
            we = we + scale * torch.randn(we.shape, generator=g)
            out = mdl(inputs_embeds=we, attention_mask=enc["attention_mask"],
                      output_attentions=True)
        else:
            out = mdl(**enc, output_attentions=True)
    att = torch.stack(out.attentions).squeeze(1).numpy()        # [L, H, q, k]
    return att, int(enc["attention_mask"].sum())


def noise_geometry_beta(rows, floor=1e-3):
    """rows: [T, k] = one attention row under T perturbations. Returns slope β of
    log(std_k) vs log(mean_k). β≈0 additive/Euclidean; β≈1 multiplicative/logit (info-geom)."""
    rows = np.asarray(rows, float)
    mu, sd = rows.mean(0), rows.std(0)
    m = mu > floor
    if m.sum() < 5:
        return np.nan
    b, _ = np.polyfit(np.log(mu[m]), np.log(sd[m] + 1e-12), 1)
    return float(b)
