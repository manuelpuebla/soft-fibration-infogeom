# Resultados — Fase 5 (estructural): fidelidad vs separabilidad

**Fecha:** 2026-06-08. **Estado:** Fase 5 consolidada. Plan en `plan-fase5.md`, detalle cronológico en `bitacora.md`.

> **Revisión 2026-06-09:** caveats de auditoría externa incorporados in situ (dualidad e/m = diccionario de consistencia; Fisher-Rao ≡ Hellinger en ranking). Ver `research/auditoria-externa-2026-06-09.md`.

**Veredicto en una línea:** el pooling intra-fibra hace al grafo **esencial** (rescata la recuperación), pero la **dualidad del centroide NO se traduce a recuperación — la anti-traduce**: el centroide menos sesgado (fiel a la verdad, óptimo para *compresión*) recupera *peor*; el que *afila* las distribuciones (e-proyección) separa mejor las fibras y recupera mejor. Hay una **tensión fidelidad (compresión) ↔ separabilidad (recuperación)** en la geometría de la agregación.

---

## Setup

Cambio quirúrgico de Fase 4→5: in-vecinos cross-fibra → **intra-fibra** (self-loops de multiplicidad $m$, `graphgen.lift(intra_fiber_m=m)`; el coloreo exacto sigue recuperando las fibras plantadas — verificado). Message-passing **desacoplado** (`structural.py`): el *centroide de agregación* y la *divergencia de clustering* se eligen por separado, para aislar el efecto del centroide. Dos settings: **S1** ruido una vez, **S2** ruido por ronda. Métrica de sesgo propagado (`metrics.embedding_bias_by_round`): sesgo del embedding de fibra vs la trayectoria sin ruido, ronda a ronda. Datos: `results/decoupling.csv`, figura `results/fig_decoupling.png`.

## (a) El grafo rescata — pero geometría-agnóstico
ARI vs `n_rounds` (S1, σ=0.5, ruido additive):

| $m$ | nr=0 | nr=1 | nr=2 | nr=3 |
|---|---|---|---|---|
| 0 (sin pooling) | 0.024 | 0.074 | 0.118 | 0.121 |
| 8 (pooling fuerte) | 0.050 | 0.605 | **0.992** | **1.000** |

Con pooling intra-fibra, el message-passing **rescata** la recuperación (0.05 → 0.99) donde el clustering crudo fracasa — lo opuesto a Fase 4. **Pero el rescate es del *pooling* (denoising), no de la info-geometría**: incluso L2 se rescata con $m$ alto. El grafo se vuelve útil; la geometría correcta es un efecto aparte (la divergencia, H2).

## (b) La dualidad del centroide NO se traduce a recuperación — la anti-traduce
Sesgo del embedding (fidelidad) y ARI (recuperación), por ronda (additive **interior**, S2; ver `fig_decoupling.png`):

| ronda | bias matched | bias mismatch | ARI matched | ARI mismatch |
|---|---|---|---|---|
| 1 | 0.020 | 0.025 | 0.187 | 0.229 |
| 3 | 0.040 | 0.092 | 0.054 | 0.180 |
| 5 | **0.058** | **0.209** | **0.027** | **0.204** |

- **A nivel embedding la dualidad VALE:** el centroide apareado (la MLE del ruido) es el **menos sesgado** (0.058 vs 0.209) — como predice la teoría.
- **A nivel recuperación se da vuelta:** el apareado (menos sesgado) recupera **peor** (0.027 vs 0.204), y la brecha **crece con las rondas**. El menos fiel recupera mejor.

> **Caveat (auditoría 2026-06-09).** Que el centroide apareado = MLE sea el menos sesgado es, en sintético, un **diccionario de consistencia** (el insesgado = MLE en la coordenada donde se inyectó el ruido — Gauss/MLE clásico; centroide derecho de Bregman = media, Banerjee 2005 / Nielsen), no un descubrimiento. Lo **no obvio** de Fase 5 es la **anti-traducción** a recuperación (tensión fidelidad↔separabilidad), que sí es contenido propio.

**Mecanismo:** el clustering no premia fidelidad a la verdad, premia **separación inter-fibra vs compacidad intra-fibra**. El centroide geométrico (e-proyección) **afila** las distribuciones (menor entropía → fibras más separadas → mejor clustering), aunque se aleje de la verdad; el aritmético es fiel pero **suaviza** (menos separación). De ahí la tensión.

## La desambiguación del artefacto (por qué confiamos en (b))
El primer indicio de (b) estaba contaminado: bajo ruido **dirichlet**, las muestras tocan el borde del símplex (`min_entry → 0`) y el `log` del centroide geométrico **explota** (sesgo 0.046 → **4.55**). Para separar artefacto de efecto real introdujimos un ruido **m-flat pero interior** (`additive`: gaussiano centrado en el tangente + piso). Resultado:
- **Sin artefacto:** el sesgo del geométrico queda **acotado** (0.21, no 4.55); `min_entry ~ 7e-4`.
- **La dualidad embedding sigue limpia:** apareado 0.058 < desapareado 0.209.
- **La anti-correlación persiste:** el menos sesgado recupera peor. → **(b) es robusto**, no artefacto.

## (c) Profundidad y over-smoothing (barrido fino) — el over-smoothing es geometría-agnóstico
Barrido fino de profundidad ($T$ hasta 12, `run_oversmoothing.py`, `fig_depth.png`):
- **Over-smoothing puro (clean, sin ruido): geometría-agnóstico.** La separación inter-fibra decae *idéntico* para los tres centroides (T=12, normalizada: 0.057 / 0.051 / 0.053). El geométrico **no** frena la convergencia a consenso.
- **Bajo ruido por ronda (S2): el geométrico resiste la profundidad mucho mejor.** ARI(T=12) = **0.113** (geom) vs **0.016** (arith) vs 0.041 (fisher).

**Corrección a la lectura preliminar:** el afilado **no** mitiga el over-smoothing (la homogeneización a consenso es geometría-agnóstica); lo que resiste es la **acumulación de ruido por ronda** — al mantener embeddings más afilados conserva mayor separación inter-fibra frente al ruido, sosteniendo el ratio separación/dispersión. Es robustez al **ruido en profundidad**, no al over-smoothing.

## Cuadro consolidado (Fases 4 + 5)
| geometría | qué decide | resultado |
|---|---|---|
| **divergencia** (clustering) | recuperación | info-geométrica (KL/Fisher-Rao) > L2 — **H2** ✅ |

> **Nota (auditoría 2026-06-09).** En ranking/kNN, Fisher-Rao ≡ Bhattacharyya/Hellinger (monótonas en $\Sigma\sqrt{p_iq_i}$ ⇒ mismo orden); acreditar Hellinger/Bhattacharyya en lo que sea ranking, no Fisher-Rao.
| **centroide** (agregación) | compresión / fidelidad | el apareado = MLE del ruido = menos sesgado — **dualidad** ✅ |
| **centroide** (agregación) | recuperación | el que **afila** (e) separa mejor; **fidelidad ↔ separabilidad en tensión** — **Fase 5** |
| **pooling** (grafo) | utilidad del grafo | el pooling intra-fibra denoisa y rescata — geometría-agnóstico |

## La contribución (reformulada)
No es "elegí el centroide = MLE de tu ruido" (eso es para compresión). Es un resultado **más fino y no obvio**: en GDL basado en fibraciones, **la geometría óptima de la agregación depende del objetivo** — *fidelidad/compresión* pide el centroide insesgado (MLE), *recuperación/clustering* pide el centroide que **afila** (e-proyección), y ambos están en **tensión**. Más: el afilado **resiste la acumulación de ruido en message-passing profundo** (no el over-smoothing, que es geometría-agnóstico), con interés propio para GNNs ruidosas.

## Amenazas a la validez
- `additive` es solo *aproximadamente* m-flat (el piso sesga coordenadas chicas); pero la conclusión (anti-correlación) se ve igual en logit (sin artefacto, sesgos chicos) y en additive interior.
- Régimen S2 difícil (ARI bajo, todo degrada); el efecto es claro en la *dirección*, los valores absolutos son del régimen ruidoso.
- K oráculo (robustez a ε pendiente).
- El "afilado mejora recuperación" se midió en este toy de denoising; falta confirmarlo en datos reales.

## Próximos pasos
- ~~Barrido fino de profundidad/over-smoothing~~ ✓ hecho (ver (c)): el over-smoothing es geometría-agnóstico; el geométrico resiste el ruido en profundidad.
- Robustez a ε (modo sin K).
- Datos reales (Velarde QM9/BRCA): ¿la tensión fidelidad↔separabilidad aparece?
- Posible enunciado a formalizar: "la e-proyección minimiza la entropía del agregado / maximiza separación bajo la métrica dually-flat".

## Reproducibilidad
```bash
cd gdl_info && source .venv/bin/activate
python src/run_structural.py   # (a) rescate + (b) desacople -> results/decoupling.csv + fig
pytest tests/                  # 69/69
```
