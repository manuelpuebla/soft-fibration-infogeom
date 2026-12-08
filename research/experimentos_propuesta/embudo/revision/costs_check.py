"""Revision de program_costs.py: (a) reproduce sus totales; (b) agrega lo que sus propias reglas (§1.1-§1.2 del
INFORME) exigen y el script no costea; (c) costea la alternativa con checkpoints publicos. Todo [E]."""
import os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("pc", os.path.join(os.path.dirname(HERE), "program_costs.py"))
pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)
gpuh, A = pc.gpuh, 20

def stage(runs, mlo=0.40, mhi=0.25, attn_frac=0.0, attn_over=0.0):
    lo = sum(gpuh(N, D, mlo) * n for N, D, n in runs)
    hi = sum(gpuh(N, D, mhi) * n for N, D, n in runs)
    f = 1 + attn_frac * attn_over
    return lo * f, hi * f

# (a) reproduccion
tot = {"3m": [0, 0], "6m": [0, 0]}
for fase, name, desc, runs in pc.STAGES:
    m = (0.02, 0.005) if name.startswith("A2") else (0.40, 0.25)
    lo, hi = stage(runs, *m)
    tot[fase][0] += lo; tot[fase][1] += hi
print(f"(a) reproduccion: 3m {tot['3m'][0]:,.0f}-{tot['3m'][1]:,.0f}; 6m acumulado "
      f"{tot['3m'][0]+tot['6m'][0]:,.0f}-{tot['3m'][1]+tot['6m'][1]:,.0f} H100-h")

# FLOPs de atencion a contexto 4k que 6ND omite (Kaplan: ~6*n_layer*n_ctx*d por token con mascara causal)
for nm, N, L, d in (("1.3B", 1.3e9, 24, 2048), ("7B", 7e9, 32, 4096), ("350M", 350e6, 24, 1024)):
    print(f"    atencion 4k sobre 6N, {nm}: +{6*L*4096*d/(6*N)*100:.0f} % (solo arquitecturas con atencion: ~1/3 del conjunto)")

# (b) lo que las reglas del propio programa piden
B = {}
B["A1"] = stage([(125e6, 2.5e9, 10), (350e6, 7e9, 10)])
# A2: >=5 semillas en tareas con transicion de fase (supongo 5 de 10), 2 presupuestos, 2.5 niveles de dificultad
B["A2"] = stage([(10e6, 1e8, A * (5 * 3 + 5 * 5) * 3 * 2 * 2.5 // 1)], 0.02, 0.005)
# A3: 350M con n = 4 semillas (brecha 0.5 %, sigma rel 0.3 %: n = ceil(2*(2*0.3/0.5)^2) = 3; pareado ~ 2-3)
B["A3"] = stage([(60e6, 1.2e9, A * 4), (125e6, 2.5e9, A * 4), (350e6, 7e9, A * 4)])
# A4: 20 x 1 semilla + 6 mejores hasta 3 semillas (regla "una 3.a antes de evaluar") + chequeo de LR a 1.3B para
#     las 6 mejores (x0.5 y x2) a 1/4 de los tokens; +5 % por atencion 4k (1/3 de las arq con +15 %)
B["A4"] = stage([(1.3e9, 100e9, A + 6 * 2), (1.3e9, 25e9, 6 * 2)], attn_frac=1 / 3, attn_over=0.15)
B["B1"] = stage([(7e9, 150e9, 4)], attn_frac=0.5, attn_over=0.08)
B["B2"] = stage([(180e6, 3.6e9, A), (760e6, 15e9, A)])
B["B3"] = stage([(125e6, 2.5e9, 6 * 4), (350e6, 7e9, 6 * 4), (1.3e9, 100e9, 6 + 2 * 2)])
for k, (lo, hi) in B.items():
    print(f"(b) {k}: {lo:,.0f}-{hi:,.0f}")
m3 = [sum(B[k][i] for k in ("A1", "A2", "A3", "A4")) for i in (0, 1)]
m6 = [m3[i] + sum(B[k][i] for k in ("B1", "B2", "B3")) for i in (0, 1)]
print(f"(b) reglas aplicadas: 3m {m3[0]:,.0f}-{m3[1]:,.0f}; con margen operativo 15-25 %: {m3[0]*1.15:,.0f}-{m3[1]*1.25:,.0f}")
print(f"    6m acumulado {m6[0]:,.0f}-{m6[1]:,.0f}; con margen: {m6[0]*1.15:,.0f}-{m6[1]*1.25:,.0f}")
# MFU mas bajo para arquitecturas sin kernel maduro (Mamba-1, Hyena, RWKV-7, vecinos nuevos): 15 % para 1/3 del conjunto
lo4 = gpuh(1.3e9, 100e9, 0.40); hi4 = gpuh(1.3e9, 100e9, 0.15)
print(f"    una corrida 1.3B/100B: {lo4:,.0f} (40 %) a {hi4:,.0f} (15 % de MFU)")

# (c) alternativa: checkpoints publicos con mismos datos (fla-hub SlimPajama 100B: 8 arq x {1.3B, 2.7B};
#     Pile 300B: Pythia, Mamba, Mamba-2, RWKV-7, Transformer++/Mamba2attn 2.7B). Solo evaluacion + lo barato.
ev = 2 * 2.7e9 * 2e8 / (989e12 * 0.3) / 3600  # 200M tokens de evaluacion por modelo, solo forward
print(f"(c) evaluar un checkpoint 2.7B sobre 2e8 tokens: {ev:.2f} H100-h; 30 checkpoints: {30*ev:.0f}")
C3 = stage([(60e6, 1.2e9, 8 * 4 * 2), (125e6, 2.5e9, 8 * 4 * 2), (350e6, 7e9, 8 * 3)])  # escalera chica de las 8, receta comun
C2 = stage([(10e6, 1e8, 8 * 10 * 5 * 3 * 2)], 0.02, 0.005)
print(f"(c) escalera chica 8 arq (2 semillas, 4 LR; 350M x 3 semillas): {C3[0]:,.0f}-{C3[1]:,.0f}; sinteticas 8 arq: {C2[0]:,.0f}-{C2[1]:,.0f}")
print(f"(c) total fase 0 con checkpoints publicos: {C3[0]+C2[0]+30*ev:,.0f}-{C3[1]+C2[1]+30*ev:,.0f} H100-h")
# replica de 1 arquitectura publica en el pipeline propio (para medir el efecto 'receta/codebase'): 2 corridas 1.3B/100B
rep = stage([(1.3e9, 100e9, 2)])
print(f"(c) + replicar 2 checkpoints publicos en el pipeline propio: {rep[0]:,.0f}-{rep[1]:,.0f}")
