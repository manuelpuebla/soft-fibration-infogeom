# Resultados — Fase 7, sustrato real: H7.6 (biológico dirigido/signo) y H7.8 (transformers)

**Fecha:** 2026-06-09. **Infra nueva:** `biodata.py` (GRN reales de Makse), `attention.py` +
`run_attn*.py` (transformers vía torch 2.12 + transformers 5.10, distilbert). **Datos:**
[makselab/fibrationData](https://github.com/makselab/fibrationData) (E. coli, levadura, B. subtilis).

> **Revisión 2026-06-09.** Incorpora la auditoría externa `research/auditoria-externa-2026-06-09.md` (ver matices señalados en línea).

## Resumen ejecutivo
- **H7.6a ✅✅** GRN reales tienen fibración **riquísima** (colapso 3–9×, fibras de 150–429 nodos, 74–96% de nodos en fibras).
- **H7.6c ✅** el **signo** (activación/represión) **afina** la fibración (+30% fibras).
- **H7.6b ✅** la **dualidad geometría↔ruido transfiere** a topología GRN real (additive→L2, logit/dirichlet→KL).
- **H7.6d ⚠️** exacto quebradizo / suave inmune (como H7.1) **pero el cruce es más tardío** en GRN reales (fibras grandes → exacto más robusto).
- **H7.8b ✅✅ (clave)** el **ruido de atención es multiplicativo** (β=0.77 vs umbral 0.55, muy por encima del null euclídeo real ≈0.00 y del ancla proyectada 0.21) en las 6 capas → KL/Fisher es la geometría apareada para atención. *Caveat:* β=0.77 es sub-lognormal → "e-flat puro" queda por afinar.
- **H7.8c ⚠️** los perfiles de las cabezas **forman clusters estables** ("fibras suaves" en sentido operativo, no fibraciones de grafo; corr. 8-dic-2026) (ARI 0.93) pero **L2 agrupa mejor los perfiles agregados** (la agregación vuelve el ruido additive — dualidad).
- **H7.8d ✅** **over-smoothing real**: el coseno inter-token sube 0.08→0.59 con la profundidad (F5-c en transformers).

---

## H7.6 — sustrato biológico dirigido/con signo

### H7.6a — ¿fibración rica? (`run_bio.py`)
| red | n | m | K | K/n | #fibras≥2 | mayor | % nodos en fibras |
|---|---|---|---|---|---|---|---|
| E. coli | 879 | 1759 | 307 | 0.35 | 75 | 151 | 74% |
| levadura (full) | 4562 | 12449 | 1440 | 0.32 | 664 | 429 | 83% |
| B. subtilis | 1812 | 2921 | 209 | 0.12 | 133 | 338 | 96% |

**✅✅ confirmada con fuerza.** Fibración no-trivial pervasiva (no pendant-twins): colapsa la red 3–9×, fibras grandes, 74–96% de nodos en fibras. Mucho más rica que los grafos sociales (Fase real previa, K/n≈0.7 pendant-twins). *Compatible con Morone–Makse 2020* — el coloreo reproduce nuestros propios números exactamente (verificado por re-implementación independiente: E.coli 879/307/151/74%, levadura 4562/1440/429/83%, B.subtilis 1812/209/338/96%), pero el cotejo contra la Tabla 1/SI del paper PNAS 2020 está pendiente: "coincide" está afirmado, no demostrado.

### H7.6c — ¿el signo afina? (`run_bio.py`)
E. coli: K(sin signo)=307 → K(con signo)=**405** (+98). B. subtilis: 209 → **299** (+90). **✅ el signo afina ~30%** — una fibra exige in-vecinos del mismo color *y* mismo signo (activación/represión).

### H7.6b — ¿la dualidad transfiere a topología GRN real? (`run_bio2.py`, kmeans_div, K oráculo)
| red | additive | logit | dirichlet |
|---|---|---|---|
| E. coli | **L2** (.066/.051) | **KL** (.109/.123) | **KL** (.034/.062) |
| levadura(evid) | **L2** (.141/.123) | **KL** (.175/.179) | **KL** (.068/.104) |
| B. subtilis | **L2** (.102/.085)* | **KL** (.165/.189) | **KL** (.043/.074) |

**✅ la dualidad transfiere:** additive→L2, logit/dirichlet→KL, en topología dirigida biológica. (*Hasta el 8-dic-2026 esta fila daba KL en additive, como "única excepción". Era un artefacto del bug de NumPy 1.26.4 con Python 3.14, igual que las otras dos cifras de KL de la fila; ver `bitacora.md`. Con el cálculo correcto la dualidad se cumple en las 9 combinaciones.) ARI absolutos bajos (K=cientos, fibras sesgadas, kmeans) — el punto es el **ranking**, que se sostiene.

### H7.6d — ruido de topología en E. coli (`run_bio2.py`)
| rewiring | exacto | suave (features, KL) |
|---|---|---|
| 0.00 | 1.000 | 0.116 |
| 0.05 | 0.753 | 0.116 |
| 0.20 | 0.226 | 0.126 |

**⚠️ matiz vs H7.1:** el exacto **degrada** (brittle) y el suave es **inmune** (plano), como en sintético. PERO el cruce es **más tardío** — a 5% el exacto sigue en 0.75 (vs 0.22 en sintético) porque las **fibras grandes** (151) resisten cambios de pocas aristas, y el suave es débil (K=307 enorme). → "confiar en features" es **régimen-dependiente**: vale con fibras chicas, no con fibras grandes robustas.

---

## H7.8 — transformers (distilbert, 6 capas × 12 cabezas)

### H7.8b — ¿la geometría del ruido de atención? (`run_attn.py`) — LA CLAVE
Diagnóstico: pendiente **β** de log(std_k) vs log(media_k) de una fila de atención bajo perturbación del input (ruido en embeddings). **Calibrado** (`run_attn_beta_null.py`): el null euclídeo *verdadero* (aditivo SIN renormalizar) es β≈0.00; la proyección al símplex (clip+renorm) lo **infla** a β(additive)=+0.21; β(logit)=+0.90 (umbral +0.55).

| capa | 0 | 1 | 2 | 3 | 4 | 5 | **global** |
|---|---|---|---|---|---|---|---|
| β | +0.80 | +0.74 | +0.75 | +0.70 | +0.73 | +0.88 | **+0.77** |

**✅✅ el ruido de atención es MULTIPLICATIVO** (β=0.77 — por capa 0.70–0.88, ±0.15; distilbert 0.77, bert 0.76, gpt2 0.62 — **muy por encima incluso del ancla proyectada** 0.21, y del null real ≈0.00), **consistente en las 6 capas**. → por H7.7, **KL/Fisher es la geometría apareada para la atención**. *Responde la pregunta: la geometría del ruido SÍ es caracterizable en casos reales, y es info-geométrica.* Nuestro programa aplica a transformers. **CAVEAT:** β=0.77 es **sub-lognormal**: β es la pendiente de log *std* contra log media, donde un ruido lognormal puro da β=1 y uno de Poisson β=0.5, así que 0.77 queda entre ambos (super-Poisson). *(Corr. 2026-12-07: acá figuraban β=2 y β=1, que son las pendientes de la varianza, ley de Taylor.)* → "multiplicativo" ≠ "e-flat/lognormal puro"; la identificación fina con "e-flat" queda por afinar.

### H7.8c — ¿cabezas como fibras suaves? (`run_attn2.py`)
Cada cabeza → perfil de atención por offset relativo (distribución, soporte ordenado); estabilidad = ARI del agrupamiento entre dos mitades de textos (es **ESTABILIDAD de clustering**, no ARI contra fibras-verdad — que aquí no existen).
| geom | L2 | KL | Fisher | Wasserstein |
|---|---|---|---|---|
| estabilidad | **0.932** | 0.797 | 0.763 | 0.756 |

**⚠️ los perfiles de las cabezas SÍ forman clusters estables** (ARI 0.93 — agrupamiento robusto; son "fibras suaves" sólo en el sentido operativo del programa, no fibraciones de grafo: corr. 8-dic-2026), **pero L2 es la mejor geometría** para los perfiles **agregados**. Consistente con la dualidad: al **promediar** atención sobre muchas posiciones/inputs, el ruido de muestreo se vuelve **additive** (CLT) → L2 apareado. (β de H7.8b era del ruido de la fila *cruda*, multiplicativo → rama de solapamiento Bhattacharyya/Hellinger; KL patológico ahí.) La geometría apareada **depende del objeto y su agregación.**

### H7.8d — over-smoothing real (`run_attn2.py`)
Coseno medio inter-token por capa: 0→**0.08**, 1→0.31, 3→0.45, 5→**0.59**, 6→0.49. **✅ representation collapse con la profundidad** (sube ~7×; el dip final es la capa de salida) — **F5-c en transformers reales**. *Matiz:* es la **anisotropía/representation collapse conocida** (Ethayarajh 2019; *rank collapse*, Dong et al. 2021), **reencuadrada** como colapso hacia una fibra gruesa — no evidencia nueva de estructura de fibración.

---

## El hilo unificador
La **dualidad completa** (geometría = ruido) gobierna también el sustrato real, en biología *y* en transformers: additive→L2, logit/dirichlet→KL en GRN; **ruido de atención cruda multiplicativo → Bhattacharyya/Hellinger** (KL patológico en soportes picudos), pero **perfiles agregados additive→L2**. La fibración es **rica y real** (GRN: 74–96% de nodos en fibras; transformers: cabezas en grupos estables ARI 0.93), con sus regímenes (fibras grandes resisten ruido de topología; over-smoothing real).

**Para LLMs:** la geometría apareada **depende del objeto** — atención cruda (info-geom: rama de solapamiento Bhattacharyya/Hellinger, no KL) vs señales agregadas (euclídeo/L2). El programa info-geométrico aplica donde el ruido es multiplicativo (la atención cruda lo es; la identificación fina con "e-flat" queda por afinar, β=0.77 sub-lognormal).

## H7.8 profundizado + re-verificación de H6.6

**β generaliza (¿el ruido info-geométrico es robusto a arquitectura/profundidad?)** (`run_attn3.py`)
| modelo | distilbert (6c) | **bert-base (12c)** | **gpt2 (causal)** |
|---|---|---|---|
| β global | +0.77 | +0.76 | +0.62 |

**✅ info-geométrico en las tres** (umbral +0.55): encoder/decoder, 6/12 capas, bidireccional/causal. El hallazgo clave de H7.8b **no es un artefacto de un modelo**.

**Head-pruning vía fibras (aplicación: ¿fibras = redundancia comprimible?)** (`run_attn_prune.py`)
Agrupamos las 72 cabezas en 18 fibras (L2), conservamos una por fibra (ablación por *value* — `head_mask` se ignora en transformers 5.x), y medimos KL(MLM_full ‖ MLM_podado):
Re-corrido con más poder (30 textos, 20 sorteos):
- **fibras: KL=3.36** vs **azar: KL=3.82 ± 1.84**; fibras preserva mejor en **19/30 textos** (binomial p=0.10).
- ⚠️ **direccional, NO significativo** (p=0.10): las fibras *sugieren* redundancia de cabezas — podar por fibra preserva la salida algo mejor que al azar, pero el efecto no alcanza significancia.

**KL en atención CRUDA en una tarea downstream — ¿gana la info-geometría?** (`run_attn_down.py`)
Predicción afilada de la dualidad: H7.8c (perfiles *agregados*) → L2; H7.8b (atención *cruda* e-flat) → info-geom. kNN sobre el perfil de offset relativo **crudo** de cada token (por cabeza), KL/L2/Fisher/Hellinger:
| tarea | L2 | KL | Fisher-Rao | **Hellinger** | baseline |
|---|---|---|---|---|---|
| cabeza-de-origen (72 clases) | 0.195 | 0.232 | 0.245 | **0.245** | 0.014 |
| contenido vs función | 0.744 | 0.725 | 0.745 | — | 0.728 |

**Hallazgo (corregido el 8-dic-2026).** Las cifras originales de L2 (0.053) y KL (0.014, el azar) eran un artefacto del bug de NumPy 1.26.4 con Python 3.14: la elisión de temporales sobrescribía `Xte` en `_pair` (ver `bitacora.md`). Con el cálculo correcto: **Hellinger = Fisher-Rao 0.245 > KL 0.232 > L2 0.195** (azar 0.014). La info-geometría gana a L2 por 1.26×, no 5×, y **KL no es patológico**: queda a 0.013 de Hellinger. Lo que sigue en pie: Fisher-Rao = 2·arccos(Σ√(p·q)) y Hellinger = √(1−Σ√(p·q)) son monótonas del mismo coeficiente de Bhattacharyya → kNN idéntico (0.245 = 0.245, forzado), así que Fisher-Rao no aporta nada sobre Hellinger en ranking. La lectura "KL explota en soportes casi disjuntos" no tiene sustento en estos datos. **Reconcilia con H7.8c**, pero de forma más débil: agregados → L2; crudos → info-geometría (Hellinger ≳ KL), con ventaja chica. **Acotación** (sin cambios): en la tarea downstream REAL (contenido-vs-función por cabeza) todas las geometrías empatan cerca del baseline (L2=0.744, KL=0.725, Fisher=0.745, baseline=0.728).

**Re-verificación de H6.6 (¿el "L2 más ε-robusto sin oráculo" era artefacto additive?)** (`run_eps_noise.py`)
| ruido | L2 ventana | KL ventana | gana |
|---|---|---|---|
| additive σ0.06 | 8.3× | 6.1× | L2 |
| **logit σ0.4** | 4.5× | **7.1×** | **KL** |
| **dirichlet σ0.15** | 8.3× | **9.6×** | **KL** |

**✅ confirmado el artefacto:** el "L2 más ε-robusto" era del ruido additive; con ruido apareado (logit/dirichlet) **KL tiene la ventana de ε más ancha**. La ε-robustez sigue la **dualidad** (geometría=ruido), no es una excepción contingente a K. (Corrige `resultados-fase6.md`.)

## Reproducibilidad
```bash
# datos: data/makse/ (de github.com/makselab/fibrationData/rawData.zip)
python src/run_bio.py     # H7.6a/c  (fibración + signo)
python src/run_bio2.py    # H7.6b/d  (dualidad + ruido de topología)
python src/run_attn.py    # H7.8b    (geometría del ruido de atención, calibrado)
python src/run_attn_beta_null.py  # H7.8b  (calibración honesta de β: null euclídeo real ≈0)
python src/run_attn2.py   # H7.8c/d  (cabezas-fibras + over-smoothing)
python src/run_attn3.py   # H7.8b    (β en distilbert/bert/gpt2)
python src/run_attn_prune.py  # H7.8  (head-pruning vía fibras, binomial p)
python src/run_attn_down.py   # H7.8  (downstream: Bhattacharyya/Hellinger en atención cruda)
python src/run_eps_noise.py   # H6.6  (re-verificado por modelo de ruido)
pytest tests/             # 83/83
```
