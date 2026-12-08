"""Datos del piloto: tres tareas sinteticas generadas al vuelo y un corpus chico de LM (TinyStories).

Tareas sinteticas (perdida y exactitud solo en las posiciones objetivo):
  mqar    (T = 32) multi-query associative recall (Zoology): 8 pares clave-valor (32 claves, 32 valores) y
          luego las 8 claves permutadas, cada una seguida de su valor; se puntua la prediccion del valor.
  selcopy (T = 64) copia selectiva (Mamba): 8 tokens de datos (16 colores) dispersos entre 56 posiciones de
          ruido, luego 8 marcadores; en cada marcador hay que emitir el i-esimo dato, en orden.
  parity  (T = 32) state tracking: bits al azar; en cada posicion, la paridad del prefijo.

LM: TinyStoriesV2-GPT4-valid.txt (22.5 MB, del hub de Hugging Face, en la cache de HF). Se separa por
historias: 90 % entrenamiento, 10 % validacion. Tokenizador BPE byte-level de 2048 entradas entrenado sobre
la parte de entrenamiento. Los arrays tokenizados se guardan en el scratchpad, no en el repo.
"""
import os

import numpy as np
import torch

SCRATCH = os.environ.get("EMBUDO_SCRATCH", "/private/tmp/claude-501/s/407049703035/scratchpad/embudo")
TS_REPO, TS_FILE = "roneneldan/TinyStories", "TinyStoriesV2-GPT4-valid.txt"
LM_VOCAB = 2048
EOT = "<|endoftext|>"

TASKS = {
    # nombre: (vocab, T)
    "mqar": (66, 32),
    "selcopy": (18, 64),
    "parity": (2, 32),
}


def synth_batch(task, B, g):
    """Devuelve (x, y) LongTensor (B, T); y = -100 fuera de las posiciones objetivo. g: torch.Generator (CPU)."""
    V, T = TASKS[task]
    if task == "mqar":
        npairs, nk, nv = 8, 32, 32
        keys = torch.argsort(torch.rand(B, nk, generator=g), dim=1)[:, :npairs] + 2  # sin repeticion
        vals = torch.randint(0, nv, (B, npairs), generator=g) + 2 + nk
        ctx = torch.stack([keys, vals], -1).reshape(B, 2 * npairs)
        perm = torch.argsort(torch.rand(B, npairs, generator=g), dim=1)
        qk, qv = keys.gather(1, perm), vals.gather(1, perm)
        qry = torch.stack([qk, qv], -1).reshape(B, 2 * npairs)
        x = torch.cat([ctx, qry], 1)
        y = torch.full_like(x, -100)
        y[:, 2 * npairs::2] = qv  # en la posicion de la clave consultada se predice su valor
        return x, y
    if task == "selcopy":
        nd, nctx = 8, 56
        pos = torch.sort(torch.argsort(torch.rand(B, nctx, generator=g), dim=1)[:, :nd], dim=1).values
        dat = torch.randint(2, 18, (B, nd), generator=g)
        ctx = torch.zeros(B, nctx, dtype=torch.long)
        ctx.scatter_(1, pos, dat)
        x = torch.cat([ctx, torch.ones(B, nd, dtype=torch.long)], 1)
        y = torch.full_like(x, -100)
        y[:, nctx:] = dat
        return x, y
    if task == "parity":
        x = torch.randint(0, 2, (B, T), generator=g)
        return x, x.cumsum(1) % 2
    raise ValueError(task)


# ----------------------------------------------------------------------------- LM
def _paths():
    os.makedirs(SCRATCH, exist_ok=True)
    return (os.path.join(SCRATCH, "ts_bpe2048.json"), os.path.join(SCRATCH, "ts_train.npy"),
            os.path.join(SCRATCH, "ts_val.npy"), os.path.join(SCRATCH, "ts_meta.npy"))


def prepare_lm():
    """Baja (o usa la cache de HF) y tokeniza. Idempotente."""
    tok_p, tr_p, va_p, meta_p = _paths()
    if all(os.path.exists(p) for p in (tok_p, tr_p, va_p, meta_p)):
        return
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    path = hf_hub_download(TS_REPO, TS_FILE, repo_type="dataset")
    text = open(path, encoding="utf-8").read()
    stories = [s.strip() for s in text.split(EOT) if s.strip()]
    ntr = int(0.9 * len(stories))
    tr_s, va_s = stories[:ntr], stories[ntr:]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=LM_VOCAB, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(tr_s, trainer)
    tok.save(tok_p)
    eot = tok.token_to_id(EOT)

    def encode(ss):
        out = []
        for enc in tok.encode_batch(ss):
            out.extend(enc.ids)
            out.append(eot)
        return np.array(out, dtype=np.uint16)

    tr, va = encode(tr_s), encode(va_s)
    np.save(tr_p, tr)
    np.save(va_p, va)
    va_bytes = sum(len(s.encode("utf-8")) for s in va_s) + len(va_s)  # +1 por separador
    np.save(meta_p, np.array([len(tr_s), len(va_s), len(tr), len(va), va_bytes], dtype=np.int64))


class LMData:
    def __init__(self, T=256, n_val_windows=512):
        prepare_lm()
        _, tr_p, va_p, meta_p = _paths()
        self.T = T
        self.train = torch.from_numpy(np.load(tr_p).astype(np.int64))
        va = torch.from_numpy(np.load(va_p).astype(np.int64))
        meta = np.load(meta_p)
        need = n_val_windows * T + 1
        assert len(va) >= need, (len(va), need)
        self.val = va[:need]
        # bytes por token en validacion (para bits por byte)
        self.bytes_per_token = meta[4] / meta[3]
        self.meta = meta

    def batch(self, B, g):
        ix = torch.randint(0, len(self.train) - self.T - 1, (B,), generator=g)
        x = torch.stack([self.train[i:i + self.T] for i in ix.tolist()])
        y = torch.stack([self.train[i + 1:i + self.T + 1] for i in ix.tolist()])
        return x, y

    def val_windows(self):
        n = (len(self.val) - 1) // self.T
        x = self.val[:n * self.T].view(n, self.T)
        y = self.val[1:n * self.T + 1].view(n, self.T)
        return x, y


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    for t in TASKS:
        x, y = synth_batch(t, 2, g)
        print(t, x.shape, x[0].tolist())
        print("   y", y[0].tolist())
    d = LMData()
    print("meta [n_train_stories, n_val_stories, n_train_tok, n_val_tok, val_bytes]:", d.meta.tolist())
    print("bytes/token val:", d.bytes_per_token)
