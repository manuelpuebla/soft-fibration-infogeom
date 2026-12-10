"""Verificación independiente (sin torch) de la codificación y del experimento de Pixel.

Reimplementa desde cero: el empaquetado UTF-8 -> tripletas, el corpus y su partición,
los pisos de Bayes de la tarea para tres factorizaciones, la línea de base por posición,
la alineación de las copias, el conteo de parámetros y el costo por oración.
Correr con: python3 -I pixel_verif.py
"""
import itertools
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict

# ---------------------------------------------------------------- 1. codec
def encode(text):
    raw = text.encode("utf-8")
    n = len(raw)
    raw += b"\x00" * (-n % 3)
    return [tuple(raw[i:i + 3]) for i in range(0, len(raw), 3)], n


def decode(pixels, length=None, trim=False):
    flat = bytes(b for p in pixels for b in p)
    if length is not None:
        flat = flat[:length]
    elif trim:
        flat = flat.rstrip(b"\x00")
    return flat.decode("utf-8", errors="replace")


print("== 1. codec")
for s in ["", "a", "ab", "abc", "A\0", "ñandú", "€", "🙂x", "the blue wolf"]:
    px, n = encode(s)
    assert decode(px, n) == s, s
    print(f"  {s!r:16} bytes={n:2d} pixels={len(px)} roundtrip_con_longitud=OK "
          f"sin_longitud={decode(px)!r} trim={decode(px, trim=True)!r}")
# Ambigüedad sin longitud: "A" y "A\0" dan los mismos píxeles.
assert encode("A")[0] == encode("A\0")[0]
print("  'A' y 'A\\0' -> mismos píxeles:", encode("A")[0] == encode("A\0")[0])

# ---------------------------------------------------------------- 2. corpus
colors = "blue pink gray gold jade teal navy ruby".split()
animals = "wolf bear lion seal hare crab mole lynx".split()
items = "coin ring book lamp bell card rope drum".split()
triples = list(itertools.product(colors, animals, items))
rows = [(f"the {c} {a} saw a {i}. the {a} hid the {i}.", (c, a, i)) for c, a, i in triples]
random.Random(7).shuffle(rows)
assert len({r for r, _ in rows}) == 512 and all(len(r.encode()) == 48 for r, _ in rows)
train, test = rows[64:], rows[:64]
print("\n== 2. corpus: train", len(train), "test", len(test))
seen = {k: set() for k in ("ca", "ai", "ci")}
for _, (c, a, i) in train:
    seen["ca"].add((c, a)); seen["ai"].add((a, i)); seen["ci"].add((c, i))
for k, idx in (("ca", (0, 1)), ("ai", (1, 2)), ("ci", (0, 2))):
    hit = sum(tuple(t[j] for j in idx) in seen[k] for _, t in test)
    print(f"  pares {k} del test vistos en train: {hit}/64")

# ---------------------------------------------------------------- 3. pisos de Bayes
def H(counter):
    tot = sum(counter.values())
    return -sum(v / tot * math.log2(v / tot) for v in counter.values() if v)


allpx = [encode(r)[0] for r, _ in rows]  # 512 oraciones, 16 píxeles c/u, uniforme
T = 16
joint = par = 0.0
per_pixel = []
for t in range(1, T):
    groups = defaultdict(list)
    for px in allpx:
        groups[tuple(px[:t])].append(px[t])
    hj = hp = 0.0
    for nxt in groups.values():
        w = len(nxt) / 512
        hj += w * H(Counter(nxt))
        hp += w * sum(H(Counter(p[c] for p in nxt)) for c in range(3))
    joint += hj; par += hp
    per_pixel.append((t + 1, round(hj, 3), round(hp, 3), round(hp - hj, 3)))
print("\n== 3. pisos de Bayes (modelo que generaliza = uniforme sobre las 512)")
print(f"  cadena (byte, BPE o RGB condicional exacto): {joint:.3f} bits/oración = {joint/45:.4f} bits/byte")
print(f"  RGB con tres cabezas independientes:       {par:.3f} bits/oración = {par/45:.4f} bits/byte")
print(f"  penalidad = correlación total: {par-joint:.3f} bits/oración = {(par-joint)/45:.4f} bits/byte")
print("  por píxel (píxel 1-indexado, H conjunta, suma H marginales, TC):")
for row in per_pixel:
    if row[1] or row[2]:
        print("   ", row)

# Pisos realizados sobre las 64 oraciones de evaluación (lo que mide el repo).
def realized(set_rows):
    tj = tp = 0.0
    for r, _ in set_rows:
        px = encode(r)[0]
        for t in range(1, T):
            cand = [q for q in allpx if q[:t] == px[:t]]
            tj -= math.log2(sum(q[t] == px[t] for q in cand) / len(cand))
            for c in range(3):
                tp -= math.log2(sum(q[t][c] == px[t][c] for q in cand) / len(cand))
    return tj / (len(set_rows) * 45), tp / (len(set_rows) * 45)
rj, rp = realized(test)
print(f"  realizados en el test: cadena {rj:.4f} bpb, cabezas independientes {rp:.4f} bpb")

# ---------------------------------------------------------------- 4. línea de base por posición
counts = [[0.01] * 256 for _ in range(45)]
for r, _ in train:
    b = r.encode()
    for j in range(45):
        counts[j][b[3 + j]] += 1
bits = 0.0
for r, _ in test:
    b = r.encode()
    for j in range(45):
        bits -= math.log2(counts[j][b[3 + j]] / sum(counts[j]))
print(f"\n== 4. línea de base por posición: {bits/(64*45):.4f} bpb (heldout_metrics.json: 1.1537)")

# ---------------------------------------------------------------- 5. alineación de copias
s, _ = rows[0]
c, a, i = rows[0][1]
def slots(word, start=0):
    k = s.index(" " + word, start) + 1
    return k, [(p // 3 + 1, "RGB"[p % 3]) for p in range(k, k + len(word))]
a1, sa1 = slots(a); a2, sa2 = slots(a, a1 + 1)
i1, si1 = slots(i); i2, si2 = slots(i, i1 + 1)
print("\n== 5. alineación (oración:", s, ")")
print(f"  animal 1ª: bytes {a1+1}-{a1+4} -> {sa1}")
print(f"  animal 2ª: bytes {a2+1}-{a2+4} -> {sa2}  desplazamiento {a2-a1} (mod 3 = {(a2-a1)%3})")
print(f"  objeto 1ª: bytes {i1+1}-{i1+4} -> {si1}")
print(f"  objeto 2ª: bytes {i2+1}-{i2+4} -> {si2}  desplazamiento {i2-i1} (mod 3 = {(i2-i1)%3})")

# ---------------------------------------------------------------- 6. BPE: piezas del pre-tokenizador
pieces = re.findall(r"[A-Za-z]+|[^A-Za-z]", s)
print(f"\n== 6. piezas del pre-tokenizador BPE: {len(pieces)} -> {pieces}")

# ---------------------------------------------------------------- 7. parámetros y costo
def params(mode, w, h=64, L=2, bias=False, V=None):
    blk = 2 * h + 3 * h * h + h * h + 2 * h + (h * w + w) + (w * h + h)
    if bias:
        blk += 3 * h + h
    core = L * blk + 2 * h
    if mode == "RGB":
        return 3 * h + h + 16 * h + core + 3 * (h * 256 + 256), core
    V = 256 if mode == "Byte" else V
    return V * h + 48 * h + core + h * V + V, core

cond = 2 * 256 * 64
print("\n== 7. parámetros (h=64, 2 capas)")
print("  10/12 (SDPA sin sesgo): RGB", params("RGB", 128)[0] + cond, "Byte", params("Byte", 314)[0],
      "BPE", params("BPE", 280, V=323)[0], "| README: 150528 150644 150515")
print("  08/12 (MHA con sesgo):  RGB", params("RGB", 128, bias=True)[0], "Byte", params("Byte", 186, bias=True)[0],
      "BPE", params("BPE", 153, bias=True, V=323)[0], "| paper: 118272 118132 118261")

def macs(npos, w, V, heads, h=64, L=2):
    per_layer = 3 * h * h + h * h + 2 * h * w
    attn = 2 * h * (npos + 1) / 2          # QK^T y AV, promedio causal
    return npos * (L * (per_layer + attn) + heads * h * V)

m = {"RGB": macs(16, 128, 256, 3), "Byte": macs(48, 314, 256, 1), "BPE": macs(23, 280, 323, 1)}
print("  MACs de forward por oración (aprox.):", {k: f"{v/1e6:.2f}M" for k, v in m.items()},
      " Byte/RGB = %.1f×, BPE/RGB = %.1f×" % (m["Byte"] / m["RGB"], m["BPE"] / m["RGB"]))
print("  pases secuenciales del transformer para generar los 45 bytes puntuados: RGB 15, Byte 45, BPE 22;"
      " para el sufijo de 6 bytes: RGB 2, Byte 6, BPE 3")

# ---------------------------------------------------------------- 8. números del repo
print("\n== 8. JSON del repo")
root = sys.argv[1] if len(sys.argv) > 1 else None
if root:
    for name in ("conditional_rgb_comparison.json", "training_comparison.json"):
        d = json.load(open(f"{root}/experiments/{name}"))
        agg = defaultdict(list)
        for r in d["runs"]:
            agg[r["mode"]].append((r["history"][-1]["bpb"], r["history"][-1]["correct"]))
        print(" ", name, {k: (round(sum(b for b, _ in v) / 3, 4), f"{sum(c for _, c in v)/192:.1%}",
                              [c for _, c in v]) for k, v in agg.items()})
