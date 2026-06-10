# Resultados — salto a datos reales (transferencia semi-sintética)

**Fecha:** 2026-06-08 (⚠️ **CORREGIDO 2026-06-09**, ver caja abajo). Topología **real** + fibración exacta (ground truth) + features plantadas (per-fibra + ruido).

> **Revisión 2026-06-09.** Sincronizado con la auditoría externa (`research/auditoria-externa-2026-06-09.md`).

> ## ⚠️ CORRECCIÓN (Fase 7, H7.7) — la conclusión de abajo estaba CONFUNDIDA por el modelo de ruido
> El veredicto original ("H2 NO transfiere — L2 gana") usó ruido **`additive`**. **El ganador depende del MODELO de ruido, no de K ni del sesgo de fibras.** En *les_miserables* (K=52, el mismo grafo) con **σ EXPLÍCITO por columna** (cada familia de ruido vive en otro sistema de coordenadas → σ distinto): `additive` σ=0.05 →L2 (L2 0.40 / KL 0.23), pero **`logit` σ=0.3 →KL gana** (L2 0.94 / KL 1.00) y **`dirichlet` σ=0.3 →KL** (L2 0.14 / KL 0.46). El *flip cualitativo* (additive→L2, logit/dirichlet→KL) es **robusto a σ** (verificado a 2 σ por modelo, en *les_miserables* y *karate*). → **H2 SÍ transfiere** a grafos reales con ruido *apareado* (logit/dirichlet); el "L2 gana" era un **artefacto del ruido additive** (que es euclídeo-natural → favorece L2). El eje real de la frontera de fase es **¿la divergencia de clustering matchea la geometría del ruido?** — la *dualidad del lado clustering*, análoga a la del centroide (H6.2). *(Antes esta tabla solo existía como corrida ad-hoc — `run_real.py` hardcodea `additive`; ahora es **reproducible**: `src/run_real_multinoise.py` → `results/real_multinoise.csv`.)* Ver `bitacora.md` (2026-06-09) y `interpretaciones.md`.

**Veredicto ORIGINAL (parcialmente incorrecto, ver corrección):** "H2 no transfiere — L2 gana, regime-específico". Cierto solo bajo ruido additive.

> **Caveat de circularidad (dualidad).** En lo *sintético* la dualidad es en gran parte un **diccionario de consistencia, no un descubrimiento**: el ruido `logit` se inyecta en coordenadas log (e-flat) y luego gana KL, que es la divergencia de *esa misma* estructura → recuperás mejor en la geometría en que inyectaste el ruido (Gauss/MLE re-enunciado). Lo **no-circular** es la fila `dirichlet` (que gana KL por efecto de *borde/picudez*, no por matchear la familia — dirichlet es m-flat en masa) y la **medición de la geometría del ruido en datos reales**.

---

## Setup
La **fibración exacta** (coloreo balanceado) es el ground truth legítimo de un grafo real (propiedad determinista de la topología). Plantamos distribuciones per-fibra + ruido encima y testeamos recuperación. `src/realdata.py`, `src/run_real.py`, `results/real.csv`.

Estructura de fibración (coloreo exacto):
- **les_miserables:** n=77, K=52, **10 fibras no triviales** (tamaños 7,6,5,5,2,2,2,2,2,2).
- **karate:** n=34, K=27, 4 no triviales (5,2,2,2).
- (florentine: fibración-mínimo, sin simetría.)

## Resultado: L2 gana en datos reales (ARI, additive)

| grafo | σ | K-oráculo: L2 / KL / FR | ε (mejor): L2 / KL / FR |
|---|---|---|---|
| les_miserables | 0.05 | **0.396** / 0.234 / 0.277 | **0.489** / 0.363 / 0.358 |
| karate | 0.05 | **0.330** / 0.238 / 0.235 | **0.413** / 0.313 / 0.292 |

**L2 gana en los dos modos** (oráculo *y* ε) y en los dos grafos — lo **opuesto** a H2 en los lifts random.

Barrido de $d$ (les_mis, σ=0.05, oráculo) — en el régimen recuperable L2 domina:

| d | d/K | L2 | KL | FR |
|---|---|---|---|---|
| 10 | 0.2 | **0.583** | 0.380 | 0.431 |
| 20 | 0.4 | **0.388** | 0.238 | 0.286 |
| 40 | 0.8 | **0.105** | 0.060 | 0.076 |
| 80 | 1.5 | 0.015 | 0.026 | 0.029 (todo ≈0) |

(A $d$ alto todos colapsan: el ruido aditivo escala con $\sqrt d$. En el régimen recuperable, L2 domina.)

## Por qué (mecanismo)
Los grafos reales tienen **muchas fibras** (K=52/27), mayoría **singletons** + unas pocas grandes (típicamente *pendant twins*: nodos colgando del mismo hub). → muchas distribuciones **apiñadas** en el símplex. Misma mecánica que **H6.6**: KL/Fisher son **heteroscedásticas** (escala no uniforme, sobre todo cerca del borde) → con muchas fibras apiñadas la estructura global de distancias es menos uniforme → daña el clustering. L2 (homoscedástica) gana cuando hay que separar **muchos grupos a la vez**.

En los lifts random, en cambio, había **pocas fibras balanceadas y bien separadas** → ahí la mejor separación de KL ayudaba (H2). **El régimen importa.**

## Lectura (deflacionaria pero importante)
- **La ventaja info-geométrica (H2) es estrecha y regime-específica:** pocas fibras, balanceadas, bien separadas, **+ K oráculo**. Fuera de eso (muchas fibras apiñadas — H6.6, datos reales) **se invierte**: L2 gana.
- El salto a datos reales **hizo su trabajo**: evitó que sobre-vendiéramos H2. La info-geometría ayuda en un nicho, no en general.

## Caveats sobre el caveat (qué falta)
- **Solo grafos sociales** (les_mis, karate), donde las fibras son sobre todo *pendant-twins* (simetría "fácil"). Las redes **biológicas** (dominio de Makse/Morone: regulación génica, conectomas) tienen fibración **rica y no-pendant** (feedback loops) → **test natural siguiente**, podría comportarse distinto.
- **Features sintéticas** (plantadas per-fibra). Features reales (filas softmax de una GNN entrenada, expresión génica normalizada) = el test fully-real, con ground truth más difuso.
- **Sin message-passing** (nr=0): testea la geometría de clustering sobre la distribución real de tamaños de fibra, no el denoising estructural. nr≥1 en topología real = follow-up.

## Próximo
- Red **biológica** con fibración rica (Makse) — el caso emblemático.
- Features reales (softmax de GNN / datos -ómicos).
- Recuperación con message-passing en topología real (nr≥1) — ¿el pooling intra-fibra natural denoisa?
