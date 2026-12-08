"""Utilidades comunes de los pilotos E1 y E3-lite.

- Texto fijo de dominio público: Project Gutenberg #72766 ("The Rambler Club's House-boat",
  W. Crispin Sheppard, 1912), publicado en Gutenberg el 20-ene-2024: posterior al Pile (2020),
  a PG-19 (2019) y a WebText (2019). Se baja a $MARCO_DATA (por defecto ~/.cache/gdl_info_marco),
  nunca al repo.
- Divergencias entre distribuciones de siguiente token, a partir de log-probabilidades.
"""
import hashlib
import math
import os
import re
import urllib.request
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import torch  # noqa: E402

torch.set_num_threads(2)

DATA = Path(os.environ.get("MARCO_DATA", Path.home() / ".cache" / "gdl_info_marco"))
OUT = Path(__file__).resolve().parent
TEXT_URL = "https://www.gutenberg.org/cache/epub/72766/pg72766.txt"
LOG2 = math.log(2.0)


def device():
    if os.environ.get("MARCO_DEVICE"):
        return torch.device(os.environ["MARCO_DEVICE"])
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def limit_mps(frac=0.30):
    """Tope de memoria de MPS (fracción del máximo recomendado; ~3 GB en una M1 de 16 GB)."""
    if torch.backends.mps.is_available():
        try:
            torch.mps.set_per_process_memory_fraction(frac)
        except Exception as e:  # pragma: no cover
            print("aviso: no pude fijar el tope de MPS:", e)


def load_text():
    DATA.mkdir(parents=True, exist_ok=True)
    p = DATA / "pg72766.txt"
    if not p.exists():
        urllib.request.urlretrieve(TEXT_URL, p)
    raw_bytes = p.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    raw = raw_bytes.decode("utf-8")
    start = raw.index("*** START OF")
    start = raw.index("\n", start) + 1
    end = raw.index("*** END OF")
    body = raw[start:end].replace("\r\n", "\n")
    body = re.sub(r"\[Illustration:[^\]]*\]", " ", body)
    paras = [" ".join(x.split()) for x in re.split(r"\n\s*\n", body)]
    paras = [x for x in paras if x]
    return "\n\n".join(paras), sha


@torch.no_grad()
def pair_divs(la, lb, chunk=256):
    """la, lb: log-probabilidades (T, V) en fp32. Devuelve dict de tensores (T,):
    kl_ab = KL(a||b), kl_ba = KL(b||a), h2 = Hellinger^2 = 1/2 sum (sqrt p - sqrt q)^2 en [0,1],
    js = Jensen-Shannon (nats), ait2 = Aitchison^2 / V = media sobre el vocabulario de (clr a - clr b)^2.
    Procesa las filas por trozos para acotar la memoria.
    """
    if la.shape[0] > chunk:
        parts = [_pair_divs(la[i:i + chunk], lb[i:i + chunk]) for i in range(0, la.shape[0], chunk)]
        return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    return _pair_divs(la, lb)


@torch.no_grad()
def sum_divs(la, lb, chunk=256):
    """Sumas sobre posiciones de KL(a||b), KL(b||a), H^2 y JS (nats); versión liviana para E3.
    JS = 1/2 [sum pa la + sum pb lb - sum xlogy(m, m)] + log 2, con m = pa + pb."""
    out = []
    for i in range(0, la.shape[0], chunk):
        a, b = la[i:i + chunk], lb[i:i + chunk]
        pa, pb = a.exp(), b.exp()
        d = a - b
        kab = (pa * d).sum(-1)
        kba = -(pb * d).sum(-1)
        s = pa.sqrt() - pb.sqrt()
        h2 = 0.5 * (s * s).sum(-1)
        m = pa + pb
        js = 0.5 * ((pa * a).sum(-1) + (pb * b).sum(-1) - torch.special.xlogy(m, m).sum(-1)) + LOG2
        out.append(torch.stack([kab.sum(), kba.sum(), h2.sum(), js.clamp_min(0).sum()]))
    return torch.stack(out).cpu().double().numpy().sum(0)


def _pair_divs(la, lb):
    pa, pb = la.exp(), lb.exp()
    d = la - lb
    kl_ab = (pa * d).sum(-1)
    kl_ba = -(pb * d).sum(-1)
    h2 = 0.5 * ((pa.sqrt() - pb.sqrt()) ** 2).sum(-1)
    lm = torch.logaddexp(la, lb) - LOG2
    js = 0.5 * (pa * (la - lm)).sum(-1) + 0.5 * (pb * (lb - lm)).sum(-1)
    dc = d - d.mean(-1, keepdim=True)
    ait2 = (dc * dc).mean(-1)
    return {"kl_ab": kl_ab, "kl_ba": kl_ba, "h2": h2, "js": js.clamp_min(0), "ait2": ait2}
