"""Costo estimado [E] del programa de validacion del embudo a escala real, en H100-h.

Supuestos (los mismos que ../../eval_propuesta/scripts/embudo_calc.py):
  - FLOP de entrenamiento = 6 N D (N parametros, D tokens); pico H100 SXM BF16 denso = 989 TFLOP/s.
  - MFU 40 % (kernels maduros: Transformer++, GLA/DeltaNet/GDN de flash-linear-attention) y 25 % (kernels
    menos maduros o arquitecturas nuevas). Se reporta el rango.
  - Excepcion: los modelos sinteticos (~10M parametros) no llenan una H100; para esa etapa se usa
    MFU 2 % y 0,5 % (dominan el overhead y el lanzamiento de kernels).
  - No incluye evaluacion (<2 %), ni fallas, ni reintentos (sumar 15-25 % de margen operativo).
Uso: $PY program_costs.py  -> imprime la tabla y escribe results/program_costs.csv
"""
import csv
import os

PEAK = 989e12


def gpuh(N, D, mfu):
    return 6 * N * D / (PEAK * mfu) / 3600


# (fase, etapa, descripcion, lista de (N, D, n_corridas))
A = 20  # arquitecturas conocidas
STAGES = [
    ("3m", "A1 ruido", "2 arq x 5 semillas a 125M/2.5B y 350M/7B", [(125e6, 2.5e9, 10), (350e6, 7e9, 10)]),
    ("3m", "A2 sinteticas", "20 arq x 10 tareas x 3 semillas x 3 LR, modelos de 2-4 capas (~10M, 100M tokens)",
     [(10e6, 1e8, A * 10 * 3 * 3)]),
    ("3m", "A3 escalera chica", "20 arq: 60M/1.2B y 125M/2.5B con 4 LR; 350M/7B con LR transferido y 2 semillas",
     [(60e6, 1.2e9, A * 4), (125e6, 2.5e9, A * 4), (350e6, 7e9, A * 2)]),
    ("3m", "A4 referencia 1.3B", "20 arq a 1.3B/100B, 1 semilla", [(1.3e9, 100e9, A)]),
    ("3m", "A4b semillas extra", "2a semilla a 1.3B/100B para las 6 mejores", [(1.3e9, 100e9, 6)]),
    ("6m", "B1 referencia 7B", "4 arq a 7B/150B (top-2 a 1.3B + 2 elegidas para probar inversiones)",
     [(7e9, 150e9, 4)]),
    ("6m", "B2 curvas", "2 tamanos intermedios (180M/3.6B, 760M/15B) x 20 arq para ajustar y extrapolar",
     [(180e6, 3.6e9, A), (760e6, 15e9, A)]),
    ("6m", "B3 prueba ciega", "embudo validado sobre 6 variantes nuevas: escalera chica; 1.3B/100B para las 6 "
     "(1 semilla) y 2 semillas mas para las 2 que elige el embudo", [(125e6, 2.5e9, 6 * 4), (350e6, 7e9, 6 * 2),
                                                                      (1.3e9, 100e9, 6 + 2 * 2)]),
]


def main():
    rows = []
    tot = {"3m": [0, 0], "6m": [0, 0]}
    for fase, name, desc, runs in STAGES:
        m_lo, m_hi = (0.02, 0.005) if name.startswith("A2") else (0.40, 0.25)
        lo = sum(gpuh(N, D, m_lo) * n for N, D, n in runs)
        hi = sum(gpuh(N, D, m_hi) * n for N, D, n in runs)
        rows.append(dict(fase=fase, etapa=name, descripcion=desc, h100h_bajo=round(lo), h100h_alto=round(hi)))
        tot[fase][0] += lo
        tot[fase][1] += hi
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "program_costs.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['fase']} {r['etapa']:22s} {r['h100h_bajo']:>8,d} - {r['h100h_alto']:>8,d} H100-h  {r['descripcion']}")
    c3 = tot["3m"]
    c6 = [tot["3m"][0] + tot["6m"][0], tot["3m"][1] + tot["6m"][1]]
    print(f"Total 3 meses: {c3[0]:,.0f} - {c3[1]:,.0f} H100-h")
    print(f"Total acumulado 6 meses: {c6[0]:,.0f} - {c6[1]:,.0f} H100-h")
    print("Una corrida 1.3B/100B:", round(gpuh(1.3e9, 100e9, .4)), "-", round(gpuh(1.3e9, 100e9, .25)), "H100-h")
    print("Una corrida 7B/150B:", round(gpuh(7e9, 150e9, .4)), "-", round(gpuh(7e9, 150e9, .25)), "H100-h")


if __name__ == "__main__":
    main()
