"""Baja a la caché de Hugging Face (fuera del repo) los modelos del piloto E1.

Uso:  venv_np2/bin/python download_models.py
Sólo baja config, tokenizer y pesos (safetensors si existe, si no pytorch_model.bin).
"""
import sys
from huggingface_hub import HfApi, snapshot_download

from e1_models import E1_MODELS

api = HfApi()
for name, repo, _ in E1_MODELS:
    files = [s.rfilename for s in api.model_info(repo).siblings]
    w = ["model.safetensors"] if "model.safetensors" in files else ["pytorch_model.bin"]
    pats = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"] + w
    p = snapshot_download(repo, allow_patterns=pats)
    print(name, repo, w[0], p, flush=True)
print("OK", file=sys.stderr)
