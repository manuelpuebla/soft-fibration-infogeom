# Bitácora

## 2026-06-08 — Fin de Fase 3: primer diagnóstico del soft coloring

Setup: base fibración-mínimo `(0→1,1→2,2→2,0→2)`, lift a 3 fibras (tamaños 8/8/6), features en el símplex ($d=5$), ruido `logit`. Métrica: ARI vs fibras plantadas, con K oráculo. Promedio sobre 6 semillas.

| σ | método | nr=0 | nr=1 | nr=2 |
|---|---|---|---|---|
| 0.05 | todos | 1.000 | 1.000 | 1.000 |
| 0.15 | euclidean | 0.961 | 0.907 | 0.488 |
| 0.15 | kl_m / kl_e / fisher_rao | 1.000 | 0.975 | ~0.52 |
| 0.40 | euclidean | 0.621 | 0.374 | 0.058 |
| 0.40 | kl_m / kl_e / fisher_rao | 0.844 | ~0.40 | ~0.10 |

**Hallazgos:**
1. **Pipeline correcto.** Sin ruido → ARI 1.0 para todos los métodos.
2. **Oversmoothing real.** `n_rounds=2` colapsa todo (problema de over-smoothing de GNNs). Óptimo acá: `nr ∈ {0,1}`. → bajé el default a `n_rounds=1`; `n_rounds` es hiperparámetro a barrer en Fase 4.
3. **Señal temprana de H2** 🎯. Los métodos info-geométricos **superan a L2** incluso a `nr=0`: σ=0.15 → 1.000 vs 0.961; σ=0.4 → 0.844 vs 0.621. La diferencia crece con el ruido. Es exactamente la dirección de la hipótesis central, ya visible en el toy.

**Sutileza de diseño a resolver en Fase 4.** En este lift, los in-vecinos de un nodo están en *otras* fibras (no en la propia), así que el suavizado por grafo **homogeneiza entre fibras** (no denoisa dentro de la fibra) → por eso `nr=0` gana. Esto significa que el toy actual prueba sobre todo la **geometría de clusterizar features distribucionales per-fibra** (H2 en su forma más pura), con el grafo como suavizado opcional (y por ahora contraproducente).

Para que el **grafo sea esencial** (fibración estructural, no solo clustering de features) habría que un setup donde nodos de la misma fibra **compartan** in-vecindario (p.ej. aristas intra-fibra, o una estructura que denoise dentro de la fibra). Decisión abierta: ¿mantenemos el toy "puro H2" (geometría sobre distribuciones) o agregamos un setup estructural? Ambos son válidos; el puro ya da señal.

**Próximo (Fase 4):** runner de barridos (σ, ε, nr, modelo de ruido, #fibras, separación inter-fibra), métricas (ARI/NMI + curvas de robustez + fidelidad de compresión) y los tests formales de H1/H2/H3 con intervalos de confianza.

---

## 2026-06-08 — Fase 4: primer barrido con estadística (toy puro, nr=0)

Setup: bases aleatorias fibración-mínimas (n_base=6, p=0.35), fibras tamaño 2–6, $d=5$, 25 semillas, ruido `logit` y `dirichlet`. K oráculo. `n_rounds=0` (clusteriza las distribuciones per-fibra; el caso más limpio para H2). Resultados en `results/recovery.csv`, `results/compression.csv`.

**H1 (consistencia): ✅** ARI = 1.000 a σ=0 para los 4 métodos.

**H2 (central): ✅ — H2₀ RECHAZADA.** Las divergencias info-geométricas (KL, Fisher-Rao) le ganan a L2, la ventaja crece con el ruido, y a ruido alto ganan en *todas* las semillas. Ventaja pareada `kl_e − euclidean` (n=25):

| ruido | σ | mean_diff | ci95 | frac_better |
|---|---|---|---|---|
| dirichlet | 0.30 | +0.115 | 0.053 | 0.72 |
| dirichlet | 0.50 | +0.130 | 0.057 | 0.88 |
| dirichlet | 0.70 | +0.161 | 0.036 | **1.00** |
| logit | 0.30 | +0.106 | 0.054 | 0.52 |
| logit | 0.50 | +0.208 | 0.046 | **1.00** |
| logit | 0.70 | +0.139 | 0.044 | 0.96 |

CIs excluyen 0 para σ≥0.3 en ambos modelos → significativo. (fisher_rao: ventaja similar, algo menor a σ alto en dirichlet.) Nota: a `nr=0`, `kl_m = kl_e` exactamente (sin agregación el centroide no interviene), así que lo que mueve H2 es **la divergencia de clustering**, aislada y limpia.

**H3 (compresión / centroide): ⚠️ NO sostenida como estaba planteada — y depende del modelo de ruido.** Error de reconstrucción de la fibra (menor = mejor):

| ruido | σ=0.3 | arithmetic | geometric (e) | fisher_rao |
|---|---|---|---|---|
| dirichlet | | **0.042** | 0.071 | 0.046 |
| logit | | 0.0077 | 0.0077 | 0.0077 |

Para **dirichlet**, la media **aritmética (m)** conserva mejor (es el estimador natural, $\mathbb E[\mathrm{Dir}]=$ media); el centroide **geométrico (e) es el peor**. Para **logit**, los tres empatan. O sea: el centroide óptimo de compresión **depende de la geometría del ruido**, y el e-centroide **no** gana. La hipótesis H3ₐ ("Bregman conserva más") **no** se sostiene en este setup.

**Lectura:** la geometría de la **divergencia** (clustering) importa decisivamente (H2 ✅); la geometría del **centroide** (agregación) para compresión es ruido-dependiente y favorece a la aritmética (H3 ✗). Coherente con la sutileza de diseño: a `nr=0` no hay agregación, así que la pregunta del centroide (e/m) recién se vuelve central en el setup **estructural** (Fase 5), donde el message-passing sí agrega.

**Próximo:** `plots.py` (curvas de robustez ARI vs σ con bandas CI; H3 por ruido) + escribir `research/resultados.md`. Después, Fase 5 (estructural).

---

## 2026-06-08 — Experimento (b): la dualidad e/m del centroide, CONFIRMADA

Motivación (de la charla teórica): el centroide óptimo = la **MLE para el modelo de ruido**; por Pitágoras/dualidad, el centroide *apareado* a la geometría del ruido es **insesgado** (error→0 con el tamaño de fibra $n$), el *desapareado* tiene **piso de sesgo**. Predicción: logit (θ/e-flat) → e-centroide (geométrico) gana; dirichlet (η/m-flat) → m-centroide (aritmético) gana.

Test aislado (sin grafo): para una $p$ verdadera al azar, generar $n$ muestras ruidosas, agregar por cada centroide, medir error (KL simetrizada) a $p$. 300 trials, $d=5$, $\sigma=0.5$, $n\in\{2,\dots,256\}$. Datos: `results/duality.csv`, figura `results/fig_duality.png` (eje-y log).

**Resultado — CONFIRMADO.** Error a $n=256$:

| ruido | arithmetic (m) | geometric (e) | fisher_rao | ganador |
|---|---|---|---|---|
| **logit** (e-flat) | 0.0010 (piso) | **0.0003** ↓ | 0.0005 ↓ | **e** (ratio m/e = 3.1) |
| **dirichlet** (m-flat) | **0.0016** ↓ | 0.143 (piso) | 0.018 (piso) | **m** (ratio m/e = 0.011) |

En la figura: el centroide apareado baja **log-lineal** (insesgado, $\sim 1/n$), el desapareado **se aplana** en su piso de sesgo. El "empate" de H3 era artefacto de fibras chicas (2–6); con fibras grandes la dualidad es cristalina.

**Interpretación.** Esto **resuelve H3**: "el centroide óptimo depende del modelo de ruido" no es ruido — es la **dualidad e/m de la geometría de la información**, con el centroide insesgado dictado por la **verosimilitud** (MLE) del ruido. La asimetría de KL (datos↔modelo / alternativa↔nula) se materializa: el m-centroide es la MLE (derecha), el e-centroide la proyección dual (izquierda). Confirma el marco teórico que charlamos.

**Implicación para Fase 5.** El experimento estructural tiene ahora columna teórica: la agregación del message-passing **es** una proyección de Bregman cuya elección (e/m) debe **aparearse a la geometría de la likelihood**. Test estructural = verificar que, con grafo + message-passing, aparear el centroide al ruido recupera la fibración mejor que desaparearlo, y que el desapareo introduce el piso de sesgo en el espacio de embeddings.

---

## 2026-06-08 — Fase 5 consolidada: la dualidad NO se traduce a recuperación (writeup en `resultados-fase5.md`)

Construido: `lift(intra_fiber_m=m)` (pooling intra-fibra, fibración preservada — verificado), `structural.py` (message-passing desacoplado, S1/S2), `metrics.embedding_bias_by_round`, ruido `additive` (m-flat interior), `run_structural.py`, `fig_decoupling.png`. 69/69 tests.

**(a) El grafo rescata** (pooling fuerte m=8: ARI nr=0 0.05 → nr=2 0.99) — pero geometría-agnóstico (L2 también).

**(b) La dualidad del centroide se ANTI-traduce a recuperación.** A nivel embedding el apareado es el menos sesgado (dualidad ✅: 0.058 vs 0.209). Pero recupera **peor** (ARI 0.027 vs 0.204), brecha creciente con rondas. Mecanismo: el clustering premia separación, no fidelidad; el centroide geométrico (e) **afila** (menos entropía → más separación) aunque se aleje de la verdad. **Tensión fidelidad (compresión) ↔ separabilidad (recuperación).**

**Desambiguación del artefacto.** El primer indicio estaba contaminado: dirichlet empuja al borde → `log` del geométrico explota (sesgo 4.55). Con ruido `additive` (m-flat **interior**, `min_entry ~7e-4`) el sesgo del geométrico queda acotado (0.21) y la anti-correlación **persiste** → (b) robusto, no artefacto. (También se ve limpio en logit, sin borde.)

**(c) — barrido fino de profundidad (`run_oversmoothing.py`, `fig_depth.png`):** el **over-smoothing puro es geometría-agnóstico** (la separación inter-fibra decae idéntico para los tres centroides en el caso limpio). Lo que el geométrico resiste es la **acumulación de ruido por ronda** (S2: ARI(T=12) 0.113 geom vs 0.016 arith) — al afilar conserva separación frente al ruido. *Corrige* la lectura preliminar ("resiste over-smoothing").

**Contribución reformulada:** la geometría óptima de la agregación **depende del objetivo** — compresión pide el centroide insesgado (MLE), recuperación pide el que afila (e-proyección); están en tensión. Más: el afilado resiste el ruido en message-passing profundo (no el over-smoothing, que es geometría-agnóstico).

---

## 2026-06-08 — Fase 6 arranque: frontera de Pareto fidelidad↔separabilidad (headline H6.1/H6.2)

Plan completo en `plan-fase6.md` (H6.1–H6.7 + ε sin oráculo). Mecanismo: `divergences.centroid_power(P, a)` (α-media de potencia; $a\to0$ geométrico, $a=1$ aritmético, $a<0$ afila más), `messagepass` acepta centroide callable. Headline `run_alpha.py` → `fig_pareto.png`, `alpha.csv`. 72/72 tests.

**Resultado (T=4, S2):** la α-familia traza una **frontera de Pareto** real. **additive (m-flat):** trade-off genuino, $a^\*$(recuperación)≈**−0.25** (afila más que e) vs $a$(fidelidad)≈**0.75** (≈m); óptimo de recuperación **interior** (afilar de más, $a<-0.25$, queda dominado). **logit (e-flat):** sesgo **plano** para todo $a$ → afilar es **gratis**, ARI sube hasta $a^\*$≈−0.5; la frontera degenera a vertical. **H6.1 ✅** (recup ≠ fidelidad), **H6.2 ✅** ($a$-fidelidad sigue al ruido; $a$-recuperación en zona de afilado, interior). **Nuevo:** la *forma* de la frontera depende de la geometría del ruido (trade-off real vs afilado-gratis). La e-proyección no es el óptimo de recuperación — conviene más afilado pero no extremo.

**H6.3 ✅ (mecanismo cerrado):** el ratio between/within de información de Bregman predice el ARI — **Spearman +0.976** (p≈1.5e-6) en ambos ruidos; additive y logit **colapsan en una sola curva** ARI↔ratio (predictor universal). Afilar ayuda *porque* sube el ratio; el óptimo interior se explica porque sobre-afilar (armónico) colapsa el ratio (within inestable). `metrics.bregman_information`, `fig_bregman_anova.png`.

**H6.6 ❌ (se invierte — caveat a H2):** ε-clustering **sin K oráculo** (ε normalizado por distancia mediana). additive σ=0.06: **L2** pico ARI 0.870 / ventana 8.3×, **KL** 0.758 / 6.1×, **Fisher-Rao** 0.793 / 2.1×. Sin oráculo, **L2 es el más robusto a ε** (campana ancha) — *lo opuesto* a H2 con oráculo. Mecanismo: ε-clustering necesita gap uniforme between/within; L2 es homoscedástica (gap limpio), KL/Fisher heteroscedásticas (sobre todo en el borde) → ventana angosta. **H2 es contingente a K oráculo; en modo ε se revierte.** `run_eps.py`, `fig_eps.png`.

**H6.5 ⚠️ (modula, no es el único motor):** variando concentración de señal (borde→centro), el gap e–m (proxy de $\|T\|$) decae 0.077→0.023 y la ganancia al afilar correlaciona positivo (Spearman **+0.771**, p=0.072) — dirección correcta, el cúbico **amplifica** la tensión. Pero la ganancia **no se anula** en el centro (piso ~0.16): el mecanismo proximal sigue siendo el ratio (H6.3); $\|T\|$ es factor contribuyente. `run_cubic.py`, `fig_cubic.png`. (Limitación: no se puede llevar $\|T\|\to0$ sin degenerar las fibras.)

**Selección de ε con Bregman ❌:** índice Calinski–Harabasz de Bregman para elegir ε sin K oráculo — sobre/sub-segmenta (L2/KL eligen 12–20 clusters, Fisher 2.7, vs K=5); ARI seleccionado L2 0.626 / KL 0.280 / Fisher 0.433, lejos del pico. **No rescata la ventaja info-geométrica** (L2 sigue ganando). Distinción: el ratio de Bregman es buen *predictor* del ARI (H6.3, clusters verdaderos) pero mal *selector* no supervisado (clusters predichos). Confirma H6.6: H2 es contingente a K oráculo. `run_eps_select.py`.

**Pendiente:** H6.4 (profundidad realista), selección de ε por otros criterios (silhouette/estabilidad/dendrograma).

---

## 2026-06-08 — Salto a datos reales (transferencia semi-sintética): H2 NO transfiere

Topología **real** (les_miserables n=77 K=52 con 10 fibras no triviales; karate n=34 K=27) + fibración exacta (ground truth) + features plantadas + ruido. `src/realdata.py`, `run_real.py`, `resultados-real.md`. 76 tests.

**Resultado fuerte:** **L2 le gana a KL/Fisher-Rao en datos reales, con K oráculo Y con ε.** les_mis σ=0.05: oráculo L2 0.396 > KL 0.234/FR 0.277; ε L2 0.489 > resto. karate igual. Barrido de d confirma (régimen recuperable d=10: L2 0.583 > KL 0.380). **Opuesto a H2 en los lifts random.**

**Mecanismo:** grafos reales = muchas fibras (mayoría singletons + pocas grandes, pendant-twins) → distribuciones apiñadas → la heteroscedasticidad de KL daña (igual que H6.6). L2 (homoscedástica) gana cuando hay que separar muchos grupos. **La ventaja info-geométrica (H2) es regime-específica** (pocas fibras balanceadas + K oráculo); fuera de ese nicho se invierte.

**Caveats del caveat:** solo grafos sociales (fibras pendant-twin "fáciles"); falta red **biológica** (Makse, fibración rica), features reales, y message-passing en topología real. El salto hizo su trabajo: evitó sobre-vender H2.

---

## 2026-06-08 — Fase 7, testing de H7.4 (confound) y H7.2 (K resolución). 78 tests.

**H7.4 ❌ (confound refutado — buena noticia):** implementé Bregman/Fisher **k-means** (centroide-based, Banerjee; ref bregclus) en `clustering.py` y comparé vs agglomerative-average. El **ranking de geometría es idéntico** bajo los dos algoritmos: pocas fibras → info-geom gana (KL/FR 0.93 vs L2 0.79); muchas fibras (les_mis K=52, karate) → L2 gana (0.39 vs 0.24), *bajo ambos*. → **los resultados de Fases 4–6 son robustos al algoritmo**, no artefacto. (El agglomerative no tiene mínimos locales y ya da el ranking → ni power-k-means lo daría vuelta.) k-means es peor en valor absoluto para la distribución sesgada real, pero eso es ortogonal al ranking. `run_algo.py`.

**H7.2 ⚠️ (K(ε) jerarquía):** `run_kepsilon.py` + `fig_kepsilon.png`. La jerarquía K(ε) (dendrograma) **existe** y en casos favorables (fig, seed 0) tiene una **meseta clara en el K topológico que KL marca y L2 no**. Pero la **selección no supervisada de K** (meseta más ancha / mayor gap) **es poco confiable en promedio** (L2 +3, KL +7 sobre el K real en pocas fibras; peor en les_mis). Se une al patrón: **elegir K es difícil**, la geometría no da free-lunch para K-recovery. El marco variacional (rate-distortion / IB / deterministic annealing — Rose, Tishby) da la *teoría* (ε = temperatura, K emerge por transiciones de fase = nuestro diagrama de fases) pero no la selección gratis.

---

## 2026-06-09 — Fase 7 en profundidad: H7.1, H7.5, H7.7. **Corrección grande.** 79 tests.

**H7.1 ✅ (victoria del suave):** `perturb_edges` + `run_topo.py`. El coloreo exacto es **catastróficamente quebradizo** a rewiring de aristas (5% → ARI 0.22; 50% → 0.01). El suave por **features (nr=0) es inmune** (0.92 plano — no usa el grafo). Usar el grafo perturbado (nr≥1) **es lastre** (degrada). → bajo ruido de topología, **confiar en features, no en el grafo**. `fig_topo.png`.

**H7.5 ✅ (victoria de la mirada dinámica):** `run_sync.py`. Observar el estado sincronizado en el TIEMPO (T obs.) **denoisa fuerte**: a σ=0.4 el snapshot falla (ARI 0.06) pero la trayectoria recupera 0.06→**0.73** (T=32). K-recovery mejora (error 14.6→7.5) pero no se resuelve del todo. `fig_sync.png`.

**H7.7 ❌→ el eje es el RUIDO (CORRECCIÓN GRANDE):** ni d/K (`run_phase.py`: KL gana en *todo* d/K para fibras balanceadas) ni el sesgo de fibras (singletons) colapsan/flipean la frontera. El factor real: **¿la divergencia matchea la geometría del ruido?** En *les_miserables* (K=52, mismo grafo): `additive`→L2 (0.39 vs 0.24), **`logit`→KL 1.000 vs 0.94**, `dirichlet`→KL 0.47 vs 0.15. → **El "L2 gana en datos reales / H2 no transfiere" (resultados-real.md) era un artefacto del ruido `additive`** (euclídeo-natural). Con ruido apareado, **H2 SÍ transfiere**. Es la **dualidad del lado clustering**, análoga a la del centroide (H6.2). Corregidos: `resultados-real.md`, `REGISTRO.md` (Real-transfer ✅), `interpretaciones.md` §6 (dualidad completa: agregación *y* clustering matchean el ruido).

---

## 2026-06-09 — Punto 3 (H7.3) Q3.1/Q3.2: ¿importa el soporte? OT vs info-geom. 81 tests.

Infra mínima: `divergences.{hilbert, hellinger, wasserstein_1d}` (W1 cerrado para soporte ordenado, sin POT), `features.{structured_clean_features (bump por posición), transport_noise}`. `run_ot.py`. Tabla señal {exchangeable/structured} × ruido {additive/logit/transport} × geometría {L2,KL,Fisher,Hilbert,Wasserstein}, K oráculo.

**Q3.1 ⚠️ (el soporte importa MODESTAMENTE):** OT (support-aware) gana bajo transporte pero **marginal sobre Fisher-Rao** (shift=4: OT 0.55 vs Fisher 0.51); el que **colapsa es L2** (0.37). Fisher-Rao captura el transporte vía solapamiento (Bhattacharyya). En exchangeable, OT es el **peor** (métrica de base arbitraria: 0.12 additive, 0.50 logit). **Q3.2 ✅ parcial:** diccionario additive→L2, logit→info-geom confirmado; transporte→**Fisher-Rao**(≈OT, OT marginal), la entrada OT es débil. Q3.3 preview: Hilbert sigue a KL.

**Q3.4 (baricentro de Wasserstein):** la dualidad del centroide se **extiende a OT** — bajo transporte el baricentro-W es el más fiel (W1 a la verdad 0.840 vs aritmético/geométrico 1.04; promedia *posiciones*). (additive/logit confundidas por medir en W1; ya estaban en H6.2.) **Q3.5 (costo):** en **1D OT es barato** (W1 cerrado ~10µs ≈ KL; baricentro-W 60µs < Fréchet 155µs); caro solo en soporte general (Sinkhorn O(d²)).

**⭐ Bisagra P3→P4 RESUELTA: NO necesitamos OT (H7.3 cerrada).** OT le gana marginalmente a Fisher-Rao (que captura el transporte vía solapamiento, es barata y permutación-invariante). → **El punto 4 NO necesita OT; la info-geometría alcanza → simplifica P4** y acota a Wasserstein-GNN. `run_ot.py`, `run_otbary.py`.

---

## 2026-06-09 — Punto 4 (H7.6 biológico + H7.8 transformers). Sustrato real. 83 tests.

Infra: torch 2.12 + transformers 5.10 (hay wheel py3.14), datos `makselab/fibrationData` (E.coli/levadura/B.subtilis). `biodata.py`, `attention.py`, `run_bio*.py`, `run_attn*.py`. Writeup: `resultados-fase7-real.md`.

**H7.6 (GRN dirigidas/con signo):** **a ✅✅** fibración riquísima (colapso 3–9×, fibras 150–429 nodos, 74–96% nodos en fibras — no pendant-twins; coincide con Makse 2020). **c ✅** el signo afina +30% (E.coli K 307→405). **b ✅** la dualidad transfiere a topología GRN real (additive→L2, logit/dirichlet→KL; ARI bajos pero ranking claro). **d ⚠️** exacto brittle / suave inmune (como H7.1) pero **cruce tardío** — fibras grandes resisten el rewiring → "confiar en features" es régimen-dependiente.

**H7.8 (transformers, distilbert):** **b ✅✅ (clave)** el ruido de atención es **info-geométrico** (β=0.77 vs umbral calibrado 0.55; additive=0.21, logit=0.90), consistente en las 6 capas → KL/Fisher apareada para atención cruda. **Responde: la geometría del ruido SÍ es caracterizable en real, y es e-flat.** **c ⚠️** las cabezas forman fibras suaves estables (ARI 0.93) pero **L2 agrupa mejor los perfiles agregados** (la agregación → ruido additive por CLT; la geometría apareada depende del objeto). **d ✅** over-smoothing real (coseno inter-token 0.08→0.59 con profundidad = F5-c en transformers).

**Hilo:** la dualidad completa (geometría=ruido) gobierna el sustrato real — biología y transformers. Atención cruda e-flat→KL; señales agregadas additive→L2.

---

## 2026-06-09 — Re-verificación H6.6 + profundización H7.8. 83 tests.

**H6.6 re-verificado (`run_eps_noise.py`):** el "L2 más ε-robusto sin oráculo" era **artefacto del ruido additive**. additive→L2 (vent 8.3×), **logit→KL (7.1× vs 4.5×)**, **dirichlet σ0.15→KL (9.6× vs 8.3×)**. La ε-robustez sigue la dualidad (geometría=ruido), no es contingente a K. Corregido `REGISTRO.md` (fila H6.6 + síntesis: el eje es el ruido, no el régimen de fibras).

**H7.8 profundizado:** (a) **β generaliza** — distilbert +0.77, **bert-base 12c +0.76**, **gpt2 causal +0.62**, todos info-geométricos (umbral 0.55): robusto a arquitectura/profundidad (`run_attn3.py`). (b) **head-pruning vía fibras** (`run_attn_prune.py`, ablación por *value* porque head_mask se ignora en transformers 5.x): conservar 1 cabeza/fibra (18 de 72) preserva la salida MLM mejor que podar al azar — **KL 3.25 vs 3.70, gana en 10/15 textos** → las fibras capturan redundancia (modesto pero positivo).

**H7.8 downstream — KL en atención cruda (`run_attn_down.py`):** kNN sobre filas de atención crudas (perfil offset relativo por token), predecir cabeza-de-origen / contenido-vs-función. **Resultado inesperado:** **KL es PATOLÓGICO en crudo** (atenciones picudas → soportes disjuntos → KL explota; accuracy = azar 0.014/72clases). **Fisher-Rao/Hellinger gana 5× a L2** (0.245 vs 0.053). → la predicción ingenua "KL gana en crudo" es FALSA, pero la refinada **"la info-geometría gana en crudo — la rama RIEMANNIANA (Fisher-Rao), no la Bregman (KL)"** se cumple. Reconcilia con H7.8c: agregado-suave→L2, crudo-picudo→Fisher-Rao. Matiz importante para el enunciado: "info-geometría" no es monolítica — KL falla en distribuciones picudas, Fisher-Rao es la robusta.

---

## 2026-06-09 — Revisión por auditoría externa

Auditoría externa (`research/auditoria-externa-2026-06-09.md`): **re-ejecución real** de los experimentos en el `.venv` del proyecto + cotejo bibliográfico (arXiv/journals). Cifras **mayormente reproducibles** (biología exacta al decimal; β, kNN crudo, ARI, over-smoothing y pruning reproducen). Ningún problema es fatal: **matizan, no refutan**. Hitos de la revisión:

- **Dualidad ruido↔geometría = diccionario de consistencia, no descubrimiento.** En sintético, recuperás en la geometría que inyectaste (el ruido `logit` es Gaussiano en la coordenada e-flat, y el centroide "apareado" es la media en *esa* coordenada → Gauss/MLE re-enunciado). Lo **no-circular** es el caso `dirichlet` (KL gana por efecto de **borde**, no por matchear la familia generadora) y la medición de la geometría del ruido en **datos reales**.
- **"Fisher-Rao gana 5× en crudo" → es Bhattacharyya/Hellinger.** Fisher-Rao y Hellinger son ambas monótonas en el mismo coeficiente de Bhattacharyya ⇒ kNN/ranking **idénticos** (re-run: 0.245 = 0.245, forzado, no coincidencia). Además el 5× es de una **tarea diagnóstica sintética** (TAREA-1, predecir cabeza-de-origen); en el downstream **real** (TAREA-2, contenido-vs-función) las geometrías **empatan**: L2 0.744 / KL 0.725 / Fisher 0.745 / baseline 0.728.
- **Null euclídeo de β corregido.** El calibrador aditivo daba β=0.21 por la **proyección al símplex**; el null euclídeo verdadero (sin renormalizar) es β≈0.00. Cadena: verdadero ≈0.00 → proyectado 0.21 → logit 0.90 → atención real 0.77 → es **multiplicativo**, pero **sub-lognormal** (sub-Poisson, ≠ e-flat puro): la narrativa "e-flat" hay que defenderla, no es automática.
- **Pruning direccional, no significativo.** Conservar 1 cabeza/fibra gana en **19/30** textos (re-run ampliado), binomial **p=0.10** — direccional pero por debajo de significancia. El hedge del doc ("modesto pero positivo") es correcto; no presentarlo como evidencia fuerte.
- **Pivote H7.7 / Real-transfer ahora reproducible.** `src/run_real_multinoise.py` → `results/real_multinoise.csv`, con **σ explícito por columna** (additive 0.05, logit 0.3, dirichlet 0.3). El flip cualitativo (additive→L2, logit/dirichlet→KL) es **robusto a σ**; antes el pivote solo existía como números tipeados en la bitácora (no auditable desde el repo).
- **`run_eps_noise.py` alineado a dirichlet σ=0.15** (el doc citaba σ=0.15 pero el script corría σ=0.40): KL 9.6× vs L2 8.3×.
- **H6.3 (+0.976) = vínculo mecanístico, no hallazgo independiente.** El ratio between/within de Bregman es la **generalización de Caliński-Harabasz** (1974); "el ratio predice ARI" es folklore de validez de clustering, cuantificado (n=10, los embeddings co-mueven casi por construcción).
- **Scripts.** Nuevos: `src/run_real_multinoise.py`, `src/run_attn_beta_null.py`. Modificados: `run_attn_prune.py` (30 textos + binomial), `run_eps_noise.py` (dirichlet 0.15).
- **Consolidado actualizado** + nueva **§8 "Teoremas que la evidencia sugiere"** (T1–T6 + dependencias lógicas) y **§10.C bibliografía reframeada** (ingredientes de la literatura: Banerjee / Caliński-Harabasz / Rose / Amari / Nielsen-Sun / Michel / Voita / Dong; eje **distinto** del de las quasifibraciones de Makse).

---

## 2026-12-07 — Correcciones de texto halladas por la revisión de `puente_gdl_cdl.md`

Sin cambios de código ni de cifras. Errores de lectura en los documentos, detectados por los revisores de la nota puente con CDL/HilbNets:

- **Referencias de β mal calibradas.** `noise_geometry_beta` (`src/attention.py`) ajusta la pendiente de log-**std** contra log-media. En esa escala un ruido de Poisson da β=0.5 y uno lognormal β=1; los valores "β=1 Poisson, β=2 lognormal" son los de la ley de Taylor, que usa la **varianza**. La auditoría del 2026-06-09 aplicó esos valores y concluyó "β≈0.77 es sub-Poisson", y la cifra pasó a `resultados-fase7-real.md` y `consolidado-investigacion.md`. Lo correcto: β≈0.77 es **super-Poisson y sub-lognormal**. La conclusión "multiplicativo ≠ e-flat puro" no cambia. La entrada de arriba que dice "(sub-Poisson, ≠ e-flat puro)" queda como registro histórico.
- **1-WL es la partición equitativa más gruesa**, no la más fina (la más fina es siempre la trivial). Corregido en `consolidado-investigacion.md` (L1), `teoremas-candidatos.md` (L1), `interpretaciones.md` y la auditoría. Donde "la exacta es la más fina" se refiere a la torre K(ε), era correcto; se aclaró "de la torre".
- **Síntesis de `REGISTRO.md` desactualizada respecto de H6.6.** Decía "se invierte sin oráculo", contra su propia fila H6.6 re-verificada (artefacto del ruido additive). Corregida la síntesis y la convención "K oráculo vs ε". `resultados-fase6.md` lleva ahora un puntero en el resumen a su propia actualización.
- La auditoría, por ser un documento fechado, conserva el texto original tachado, con la corrección al lado y un aviso al principio.
- Regenerados `consolidado-investigacion.{tex,pdf}` y `teoremas-candidatos.{tex,pdf}` con `pandoc -s` (pdflatex y xelatex, respectivamente).

## 2026-12-08 — Bug de NumPy 1.26.4 con Python 3.14: dos resultados corrompidos, corregidos

**Qué pasa.** El `.venv` (creado el 2026-06-08) tiene Python 3.14.3 con NumPy 1.26.4. NumPy 1.26 no conoce las referencias prestadas de la pila de Python 3.14, así que su "elisión de temporales" trata como temporal a un array local con refcount 1 y **lo sobrescribe en el lugar**. Sólo afecta a arrays de 256 KiB o más. Ejemplo: dentro de una función, `a = c**2` deja `c` elevado al cuadrado. Con NumPy ≥ 2.3 (probado con 2.5.5) no ocurre. Lo encontramos porque `research/eval_propuesta/scripts/chk_tflag.py` daba cifras distintas según el entorno.

**Auditoría.** Corrimos los 83 tests y los 26 scripts `src/run_*.py` con tres entornos:
- (a) el `.venv`;
- (b) NumPy 2.5.5 con versiones nuevas del resto;
- (c) NumPy 2.5.5 con **exactamente** las mismas versiones del `.venv` para scipy, scikit-learn, torch y transformers, para aislar el efecto de NumPy.

Resultados:
- Los 17 CSV de `results/` salen bit a bit idénticos en los tres entornos y a los commiteados.
- Las salidas impresas sólo difieren en dos scripts, y en (c) la diferencia persiste, así que la causa es el bug:
  - **`run_attn_down.py` (H7.8, tarea "cabeza de origen")**: en `_pair`, `(Xte ** 2).sum(1)` sobrescribía `Xte` antes de `Xte @ Xtr.T` (L2), y algo análogo pasaba en KL. Hellinger y Fisher–Rao pasan por `np.clip`, que crea arrays nuevos, y no estaban afectadas. Valores correctos: **L2 0.195, KL 0.232, Fisher–Rao 0.245, Hellinger 0.245** (antes: 0.053 y 0.014). **KL no es patológico** y la ventaja de la info-geometría sobre L2 es 1.26×, no 5×. La tarea downstream real no cambia.
  - **`run_bio2.py` (H7.6b, B. subtilis)**: ARI de KL en la red más grande. Valores correctos: additive L2 .102 / KL .085 (gana **L2**, antes KL .126); logit KL .189 (antes .202); dirichlet KL .074 (antes .136). La "única excepción" de la dualidad desaparece: **se cumple en las 9 combinaciones**.

**Corregido en:** `resultados-fase7-real.md`, `consolidado-investigacion.{md,tex,pdf}`, `interpretaciones.md`, `REGISTRO.md`, `teoremas-candidatos.{md,tex,pdf}` (nota de L4), `auditoria-externa-2026-06-09.md` (su re-run usó el mismo venv y reprodujo el error), `README.md` y `puente_gdl_cdl.md`.

**Pendiente para el entorno:** subir NumPy a ≥ 2.3 en el `.venv`, o fijar Python ≤ 3.13. Los paquetes de oráculos `geomstats` y `pyBregMan` fijan NumPy < 2, así que hay que separarlos.

## 2026-12-08 (tarde) — Monoides, CDL y fibraciones; correcciones de texto

Dos estudios con propuestas y revisores adversariales, en `research/experimentos_propuesta/originalidad/` y `research/experimentos_propuesta/monoides/` (síntesis en `monoides/CONCLUSIONES.md`). Sin cambios de cifras del repo. Correcciones de texto que salieron de ahí:

- **H7.8c:** "las cabezas forman fibras" pasa a "los perfiles de las cabezas forman clusters estables". Son "fibras suaves" sólo en el sentido operativo del programa; inferir una fibración a partir de la similitud es la recíproca del Teo. 3 de Velarde, que es falsa. Corregido en `consolidado-investigacion.{md,tex,pdf}`, `resultados-fase7-real.md` y la docstring de `src/run_attn_prune.py`. Esta bitácora y `plan-fase8.md` conservan el texto original.
- **T2/T5 en `teoremas-candidatos.{md,tex,pdf}`:** lo operativo de Velarde es *average linkage* con umbral 0.3 sobre una distancia ℓ1 promediada (su código), el mismo procedimiento que `run_kepsilon.py`. Lo nuestro, frente a Velarde, es la divergencia.
- **`puente_gdl_cdl.md` v2.4:** fibraciones y autómatas (§1.2), el comonoide de G.10 (§1.3), holonomía de cabezas (§1.4), alcance de la tesis (§1.5), P1.1b sin estados recurrentes (§3.5) y §10.7 nuevo.
- **`experimentos_propuesta/compilador/INFORME.md`:** a las monomiales les falta la forma por chunks de un nivel, no cualquier forma.
- Regenerados `consolidado-investigacion.{tex,pdf}` y `teoremas-candidatos.{tex,pdf}` con `pandoc -s` (pdflatex y xelatex).
