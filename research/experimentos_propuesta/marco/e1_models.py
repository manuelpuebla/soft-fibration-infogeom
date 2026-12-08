"""Lista de modelos del piloto E1. Todos usan el tokenizador de GPT-NeoX-20B y fueron
entrenados sobre el Pile (~300B tokens), salvo pythia-160m-deduped (Pile deduplicado).

Columnas: (nombre corto, repo del hub, grupo)
  grupo = familia/tamaño; las semillas de PolyPythias son 'seedK' (seed0 = la Pythia original).
"""

E1_MODELS = []
for size in ["14m", "31m", "70m", "410m"]:
    E1_MODELS.append((f"pythia-{size}-s0", f"EleutherAI/pythia-{size}", f"pythia-{size}"))
    for k in (1, 2):
        E1_MODELS.append((f"pythia-{size}-s{k}", f"EleutherAI/pythia-{size}-seed{k}", f"pythia-{size}"))
E1_MODELS.append(("pythia-160m-s0", "EleutherAI/pythia-160m", "pythia-160m"))
for k in range(1, 10):
    E1_MODELS.append((f"pythia-160m-s{k}", f"EleutherAI/pythia-160m-seed{k}", "pythia-160m"))
E1_MODELS += [
    ("pythia-160m-dedup", "EleutherAI/pythia-160m-deduped", "pythia-160m-dedup"),
    ("mamba-130m", "state-spaces/mamba-130m-hf", "mamba-130m"),
    ("rwkv4-169m", "RWKV/rwkv-4-169m-pile", "rwkv4-169m"),
]
