# Resultados — Fase 4 (toy puro)

**Fecha:** 2026-06-08. **Estado:** Fase 4 cerrada (toy puro) + dualidad e/m del centroide confirmada. Detalle cronológico en `bitacora.md`.

> **Revisión 2026-06-09:** caveats de auditoría externa incorporados in situ (dualidad e/m = diccionario de consistencia; Fisher-Rao ≡ Hellinger en ranking). Ver `research/auditoria-externa-2026-06-09.md`.

**Veredicto en una línea:** **H1 ✅** (consistencia), **H2 ✅** (la divergencia info-geométrica recupera mejor — H2₀ rechazada), **H3 → dualidad e/m** (el centroide óptimo *es* la MLE del ruido; resuelto, no negativo).

## Pregunta y setup

¿Cuando los features de los nodos son distribuciones (símplex), la geometría info-geométrica (KL/Bregman, Fisher-Rao) detecta la fibración *aproximada* mejor que la euclídea $L_2$?

Setup: bases dirigidas **fibración-mínimas aleatorias** (n_base=6, p=0.35), fibras de tamaño 2–6, features en $\Delta^4$ ($d=5$), **25 semillas**, dos modelos de ruido (`logit`, `dirichlet`), $K$ oráculo. `n_rounds=0` = clusterizar las distribuciones per-fibra (el caso más limpio para la geometría; el grafo entra en Fase 5). Datos: `results/recovery.csv`, `results/compression.csv`. Figuras: `results/fig_*.png`.

## H1 — Consistencia ✅
A $\sigma=0$, **ARI = 1.000** para los cuatro métodos. La fibración suave recupera la exacta en el límite limpio.

## H2 — Geometría de clustering: la pregunta central ✅ (H2₀ rechazada)
Las divergencias info-geométricas (**KL, Fisher-Rao**) superan a $L_2$, la ventaja **crece con el ruido**, y a ruido alto ganan en **todas** las semillas. Ver `fig_recovery.png`. Ventaja pareada `kl_e − euclidean` (n=25):

| ruido | σ | mean_diff | ±ci95 | frac_better |
|---|---|---|---|---|
| dirichlet | 0.30 | +0.115 | 0.053 | 0.72 |
| dirichlet | 0.50 | +0.130 | 0.057 | 0.88 |
| dirichlet | 0.70 | +0.161 | 0.036 | **1.00** |
| logit | 0.30 | +0.106 | 0.054 | 0.52 |
| logit | 0.50 | +0.208 | 0.046 | **1.00** |
| logit | 0.70 | +0.139 | 0.044 | 0.96 |

Los CI excluyen 0 para $\sigma\ge 0.3$ en ambos modelos → **significativo**. (Nota: a `n_rounds=0`, `kl_m = kl_e` exactamente —sin agregación el centroide no interviene—, así que lo que mueve H2 es la **divergencia de clustering**, aislada.)

> **Nota (auditoría 2026-06-09).** En contexto de **ranking/kNN**, Fisher-Rao ≡ Bhattacharyya/Hellinger (las tres son monótonas en el coeficiente de Bhattacharyya $\Sigma\sqrt{p_iq_i}$), así que **producen el mismo orden** y "Fisher-Rao" no aporta sobre la Hellinger barata; acreditar Hellinger/Bhattacharyya en lo que sea ranking.

## H3 — Geometría del centroide (compresión): el centroide óptimo depende del ruido
Error de reconstrucción de la fibra (menor = conserva más). Ver `fig_compression.png`. A $\sigma=0.3$:

| ruido | arithmetic (m) | geometric (e) | fisher_rao |
|---|---|---|---|
| dirichlet | **0.042** | 0.071 | 0.046 |
| logit | 0.0077 | 0.0077 | 0.0077 |

Para **dirichlet**, la media **aritmética (m)** conserva mejor (es el estimador natural, $\mathbb E[\mathrm{Dir}]=$ media) y el **e-centroide es el peor**; para **logit**, los tres empatan (a estas fibras chicas, tamaño 2–6). O sea: el centroide óptimo **depende de la geometría del ruido** — y el centroide de Bregman (e) **no** gana siempre. Esto **no es una anomalía**: el experimento de dualidad (siguiente sección) lo explica como la **dualidad e/m** de la geometría de la información.

## H3 resuelto — la dualidad e/m del centroide
Test aislado (sin grafo): para una $p$ verdadera, generar $n$ muestras ruidosas, agregar por cada centroide, medir error a $p$ (300 trials, $\sigma=0.5$, $n$ hasta 256). Ver `fig_duality.png` (eje-y log). Predicción (MLE/Pitágoras): **el centroide apareado a la geometría del ruido es insesgado** (error→0 con $n$); el desapareado tiene **piso de sesgo**. Error a $n=256$:

| ruido | apareado | desapareado |
|---|---|---|
| **logit** (θ / e-flat) | **geometric (e)** → 0.0003, baja recta | arithmetic (m) → 0.0010 (**piso**) |
| **dirichlet** (η / m-flat) | **arithmetic (m)** → 0.0016, baja recta | geometric (e) → 0.143 (**piso**) |

Ratio error(m)/error(e) a $n=256$: logit **3.1** (gana e), dirichlet **0.011** (gana m). El "empate" de H3 era artefacto de fibras chicas; con fibras grandes la dualidad es cristalina. **Interpretación:** el centroide insesgado es la **MLE del modelo de ruido**; la asimetría de KL (datos↔modelo / alternativa↔nula) elige el lado (m = MLE/proyección derecha, e = proyección dual izquierda). Por eso H3 "depende del ruido": *debe* hacerlo, según la teoría.

> **Caveat (auditoría 2026-06-09).** En sintético esto es un **diccionario de consistencia**, no un descubrimiento: el ruido se inyecta en una coordenada (p.ej. `logit` = Gaussiano en log-espacio e-flat) y el centroide "apareado" es justamente la media en *esa* coordenada — i.e. el estimador insesgado = MLE en la coordenada donde se inyectó el ruido es el resultado clásico de **Gauss/MLE** (centroide derecho de Bregman = media; Banerjee–Merugu–Dhillon–Ghosh 2005, Nielsen). El contenido **no-circular** es el caso `dirichlet` (KL gana por **efecto de borde**, no por matchear la familia generadora) y la medición de la geometría del ruido en datos reales.

## Lectura
- **Dos geometrías, dos roles.** La geometría de la **divergencia** (clustering) decide la recuperación → **H2 sólido** (info-geometría > $L_2$). La geometría del **centroide** (agregación) decide la conservación → **dualidad e/m**: el centroide insesgado es la **MLE del ruido** (m-flat→aritmético, e-flat→geométrico).
- H3 deja de ser un resultado "negativo" y pasa a ser **predicho por la teoría**: el centroide óptimo *debe* depender del modelo de ruido, vía la dualidad de Legendre de la variedad Hessiana.
- A `n_rounds=0` no hay agregación, así que la dualidad del centroide recién se vuelve **operativa** en el **setup estructural** (Fase 5), donde el message-passing sí agrega ronda a ronda.

## Amenazas a la validez / limitaciones
1. **`n_rounds=0` ⇒ el grafo no se usa.** El toy puro testea la geometría de clusterizar distribuciones per-fibra, no la fibración estructural. Que KL/Bregman > $L_2$ clusterizando distribuciones es, además, algo ya conocido (Banerjee et al. 2005). → la **novedad** (info-geometría mejora la fibración vía message-passing) requiere **Fase 5**.
2. **K oráculo.** Usamos el número verdadero de fibras al clusterizar. La robustez al **umbral $\varepsilon$** (modo sin K) queda pendiente — es parte de H2 (≤sensibilidad a $\varepsilon$).
3. **Over-smoothing.** Con grafo (`n_rounds≥1`) el rendimiento cae en este lift (in-vecinos cross-fibra). Ver `fig_oversmoothing.png`.
4. **Features per-fibra.** Por construcción la señal está en el feature; un setup estructural debería hacer que la fibra emerja del grafo.

## Próximos pasos
- **Fase 5 (estructural):** grafo donde nodos de la misma fibra comparten in-vecindario / aristas intra-fibra ⇒ el message-passing **denoisa dentro de la fibra** y la dualidad del **centroide (e/m/Fréchet)** se vuelve operativa. Test apareado a nivel **recuperación** (no solo estimación): aparear el centroide al ruido recupera la fibración mejor que desaparearlo. Ahí vive la contribución.
- **Robustez a $\varepsilon$** (modo sin K): curvas ARI vs $\varepsilon$, L2 vs info-geom.
- Eventual validación en datos reales (QM9/BRCA con fibraciones de Velarde).

## Reproducibilidad
```bash
cd gdl_info && source .venv/bin/activate
python src/run_main.py     # barridos H1/H2/H3 -> results/recovery.csv, compression.csv
python src/run_duality.py  # dualidad e/m -> results/duality.csv + fig_duality.png
python src/plots.py        # genera results/fig_recovery|compression|oversmoothing.png
pytest tests/              # 57/57
```
