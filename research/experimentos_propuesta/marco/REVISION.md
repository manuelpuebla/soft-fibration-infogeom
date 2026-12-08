# Revisión adversarial del camino "marco" (pilotos E1 y E3-lite)

Fecha: 8 de diciembre de 2026. Objeto: `INFORME.md` de este directorio, con veredicto **go con cambios**. Mandato: falsar, no confirmar.

- Los scripts propios están en `revision/`; las salidas de cómputo, en `revision/rev_*.csv|npz|json`.
- No se modificó ningún archivo del agente original. Los análisis se re-corrieron sobre una copia, en la scratchpad.
- Marcas: **[M]** medido por mí en esta máquina; **[E]** estimado; **[I]** inferencia; **[L]** literatura.

## Resumen

1. **Los números se reproducen [M].**
   - `e3_analysis.py` y `e1_analysis.py`, re-corridos sobre los CSV y el `e1_pos.npz` existentes, dan salidas **byte a byte idénticas**.
   - Las 60 sustituciones de E3, recomputadas en CPU, difieren de las de MPS en ≤ 4·10⁻⁶ relativo.
   - E1, con un forward independiente en CPU, difiere en ≤ 2·10⁻⁵ relativo (KL y JS).
   - La corrección del `bmm` de MPS está en el camino que produjo los números finales.
2. **El "go con cambios" no se sigue tal como está argumentado.** Lo sostienen dos efectos de "contabilidad de composición":
   - **la cota telescópica** es un teorema (triangular más Minkowski) y, además, no tiene valor operativo: para calcular el último término hay que construir el modelo compuesto, y con él ya se conoce el costo exacto;
   - **la regla con interacción** (`kl_int`) gana por una sola decisión: no saltear juntos los bloques 1 y 2, en los presupuestos de 10 % y 15 %.
     - Su γ(δ) se ajustó con una muestra que tiene 2 pares skip+skip de 120, ninguno adyacente.
     - La ventaja **es robusta** [M]: gana en todas las ventanas del libro y en otro texto (TinyStories).
     - Pero entre el 74 % y el 88 % de esa ganancia ya la da la regla trivial Σ√KL (`dh`), que no modela la interacción.
     - A 20–30 % pierde contra Puzzle en 11 de las 12 combinaciones de texto y presupuesto; a 35 % elige lo mismo.
3. **La interacción local es real pero conocida [L].** SLEB (2024) ya reporta que remover bloques contiguos daña y que la importancia de un bloque cambia al remover otros. Por eso re-puntúa iterativamente. Modelar términos cruzados por pares en un programa entero está en CLADO (2023) y en el Combinatorial Brain Surgeon (2022).
4. **Lo que el informe no probó, y es lo único genuinamente geométrico, sí funciona a medias [M].** Se trata del término cruzado de Fisher G_cd = Cov_{p0}(log p_c/p0, log p_d/p0), la predicción de P2.5 de la nota.
   - Calculado **sólo con las 60 corridas aisladas**, predice la interacción casi tan bien como la γ(δ) del informe, que se ajustó con 120 pares medidos. Spearman de la interacción: 0.70 contra 0.67 en pares, 0.49 contra 0.45 en tríos y 0.91 contra 0.93 en las selecciones del MIP.
   - También reproduce el decaimiento con la distancia: +28 % adyacentes, +18 % a 2–4 y +9 % a ≥ 5, contra lo medido: +32 %, +14 % y +1 %.
   - Pero, puesto en el MIP, el optimizador explota los términos cruzados negativos de sustituciones fuera del régimen local.
     - Sin guardas, la regla `kl_fisher` es **peor** que Puzzle: +0.16 a +0.35 nats en la suma de los 7 presupuestos.
     - Con los cruzados recortados a ≥ 0 (`kl_fisher_pos`) es la mejor en el libro: −0.92 a −1.07 contra Puzzle y −0.11 a −0.28 contra `kl_int`.
     - En TinyStories, en cambio, empata con Puzzle (+0.07, IC95 [−0.05, 0.20]) y pierde contra `kl_int` y `dh`.
5. **E1.** "Arquitectura > semilla" es robusto: con bootstrap jerárquico (semillas y ventanas), el IC95 de R en JS es [1.21, 1.25] para Mamba y [1.15, 1.21] para RWKV. En cambio, "el exceso es 1–11 % del piso" depende de la especificación:
   - con el mismo conjunto de ajuste, la JS da 1–16 % para Mamba y 7–26 % para RWKV;
   - el β se extrapoló por debajo del rango en que se ajustó, y la pendiente medida dentro de las semillas es ~3 veces menor.
   - La señal de RWKV en copia replica la de Zoology (*AR hits*), y la CE por sonda la ve igual.

**Veredicto: NO-GO para el embudo de pre-entrenamiento del jefe; GO acotado, con otros cambios, sólo para un experimento de conversión tipo Puzzle** (§5). Ninguno de los dos pilotos da una señal para ordenar arquitecturas de pre-entrenamiento más allá de la pérdida. Lo único que la geometría aporta se puede falsar en una semana con ~10 H100-h, y el programa de 6 meses no está justificado.

---

## 1. Reproducción

| afirmación (informe) | informe | esta revisión | cómo |
|---|---|---|---|
| salidas de `e3_analysis.py` | `e3_analysis.txt` + 7 CSV | idénticas byte a byte (`diff` vacío, `cmp` igual) | re-corrida sobre copia |
| salidas de `e1_analysis.py` | `e1_analysis.txt` + 8 CSV | idénticas byte a byte | re-corrida sobre copia, con `e1_pos.npz` de `$MARCO_DATA` |
| CE del padre GPT-2, ventanas 0–3 | 3.192 | 3.19241 (CPU) | `revision/rev_e3_fisher.py` |
| KL / H² / ΔCE de las 60 aisladas (MPS) | `e3_isolated.csv` | dif. relativa mediana 5·10⁻⁷, máx. 3.8·10⁻⁶ (KL); máx. 1·10⁻⁵ (ΔCE) | ídem, CPU |
| KL / ΔCE de pares, tríos y selecciones del MIP, ventanas 0–3 | `e3_combos.csv`, `e3_mip*.csv` | 51 combinaciones: dif. relativa máx. 1.2·10⁻⁶ (KL), 4.2·10⁻⁶ (ΔCE); sumas por regla idénticas (6.937 / 6.342 / 6.365 / 7.378 / 6.128) | `revision/rev_e3_windows.py`, CPU |
| ídem, ventanas 4–7 ("fuera de muestra") | `e3_holdout.csv` | 19 selecciones: máx. 1.6·10⁻⁶ (KL), 2.0·10⁻⁶ (ΔCE); sumas 7.285 / 6.679 / 6.761 / 7.944 / 6.526, iguales a la tabla de la l. 302 | ídem |
| E1: CE por posición, ventana 0 | `e1_pos.npz` | medias iguales a 10⁻⁵; máx. por posición 3.6·10⁻³ (Pythia), 8·10⁻⁵ (Mamba, RWKV) | `revision/rev_e1_forward.py`: forward completo de HF en CPU, sin fp16 ni MPS |
| E1: KL(a‖b), KL(b‖a), H², JS por par (6 pares entre Pythia-160m s0, s1, Mamba y RWKV) | `e1_pos.npz` | error relativo de la media por par ≤ 2.3·10⁻⁵ (KL, JS), ≤ 6.5·10⁻⁴ (H²); correlación por posición 1.000 | ídem |
| R (JS) Mamba / RWKV contra semillas de 160m | 1.230 [1.219, 1.239] / 1.180 [1.160, 1.205] | igual; con bootstrap jerárquico (semillas y ventanas): [1.207, 1.253] / [1.153, 1.210] | `revision/rev_e1_stats.py` |

**Camino de MPS.**
- En el código que produjo `e1_pos.npz`, KL, H² y Aitchison se calculan en CPU (`e1_pilot.py:187-216`: `L` sale de `np.fromfile` y nunca va a `dev`). En MPS queda sólo la JS (`:241-255`).
- La JS se calcula como `½(negH_a + negH_b − Σ xlogy(m,m)) + log 2`, una resta de términos O(3 nats) para un resultado O(0.06): también tiene cancelación. Mi forward independiente (tabla) muestra que el resultado está bien igual: 10⁻⁵ relativo.
- E3 usa MPS sólo con reducciones elemento a elemento (`common.py:75-90`), sin `bmm` sobre el vocabulario. Mi recomputación en CPU lo confirma.
- `e1_validate.py` no se puede re-correr. Necesita `e1_tmp/lp_*.bin`, que `run_all.sh:21` borra, y el directorio está vacío. Además, sólo valida la aritmética sobre las log-probs guardadas en fp16, no el forward. Mi `rev_e1_forward.py` cubre los dos.

**Cómputo de esta revisión [M].** Todo en CPU con 2 hilos y < 3 GB:
- `rev_e3_fisher.py`, 270 s, más un primer intento en float64 de 277 s por ventana, abortado;
- `rev_e3_windows.py`, 750 s;
- `rev_e1_forward.py`, ~30 s;
- `rev_e1_stats.py`, ~2 min;
- las re-corridas de los análisis, ~35 s.

En total, unos 25 minutos.

---

## 2. Hallazgos

### BLOQUEANTES

**B1. La cota telescópica (c) no es un hallazgo ni un aporte: es un teorema y, en este uso, no tiene valor operativo.**
- **Qué se midió.** Es la telescópica con términos **en contexto**, no la de costos aislados.
  - `e3_lite.py:190-199` acumula `subs` y corre `model.run_from(res, subs)` para cada prefijo. Cada término es `sum_divs(prev, lp)` entre prefijos consecutivos.
  - `e3_analysis.py:7` y `:140`: `viol_dh = dh > tele_dh`, con `tele_dh = Σ_j d_H(p_{j−1}, p_j)`.
  - El informe mismo lo dice en la línea 226 ("cada término se mide con los reemplazos anteriores ya aplicados").
- **Por qué es tautológico.** d_H = (media_t H²_t)^{1/2} es la norma L² sobre posiciones de una métrica por posición. Entonces d_H(p₀,p_k) ≤ Σ_j d_H(p_{j−1},p_j) es la desigualdad triangular más Minkowski. Lo mismo vale para √JS (Endres–Schindelin).
  - "0 violaciones en 193 casos" es un control de que el código no tiene errores, no una medición.
  - El informe lo reconoce en la línea 275 ("como debe"), pero lo vende como resultado en el resumen (l. 12), como aporte en la l. 22 ("lo que aporta es la contabilidad de composición, es decir, la interacción local y la cota telescópica") y en el veredicto (l. 415: "La cota telescópica en métrica vale siempre, y en KL no").
- **Por qué no sirve.** El último término telescópico necesita p_k, el modelo con **todas** las sustituciones. Con p_k en la mano, d(p₀,p_k) se calcula exacto en el mismo forward; el código del piloto lo hace en `e3_lite.py:199`. La "garantía" (l. 279) acota algo que ya se conoce, y cuesta k forwards en vez de 1. No sirve ni para el MIP ni para el embudo.
- **"En KL falla en el 71 %" es (a) dicho otra vez.** A segundo orden, KL(p₀‖p_S) ≈ ½‖Σδ_c‖²_F. La suma de pasos ½Σ‖δ_c‖²_F queda por debajo exactamente cuando los productos cruzados son positivos, que es la superaditividad de (a). No es un fenómeno independiente.
- **Lo que sí es empírico y queda en segundo plano en el informe.** Es la cota con d_H **aislados**: Σ_c d_H(p₀,p_c) ≥ d_H(p₀,p_S).
  - Falla en 2 de 193 casos: `3:mean|4:skip` y `0:local|1:attn_svd`.
  - Esos 2 pares son exactamente los únicos con γ = (KL_S − ΣKL_c)/√(KL_c KL_d) > 2, es decir, con alineación más que colineal [M].
  - Es lo que predice Cauchy–Schwarz en la métrica de Fisher si la red compone linealmente en log-probabilidad (|⟨δ_c,δ_d⟩| ≤ ‖δ_c‖‖δ_d‖ ⇔ γ ≤ 2). La cota aislada falla sólo cuando la red es fuertemente no lineal.
  - Es geometría que explica algo, aunque como cota es 1.3–1.6 veces holgada (l. 259) y no sirve para elegir.

**B2. El veredicto atribuye al marco lo que no es del marco y omite la única prueba que sí lo era.**
- **La "contabilidad de composición" no es del marco.**
  - La interacción local entre bloques vecinos está reportada en SLEB, que dice que "the removal of a continuous sequence of blocks can significantly impact the overall LLM inference result" y que la importancia "keeps changing as other blocks are removed". Por eso re-puntúa iterativamente, que es el "Puzzle iterativo" de la etapa D.
  - Términos cruzados por pares en un programa entero: CLADO, para cuantización mixta, los estima con forwards y resuelve un IQP; el Combinatorial Brain Surgeon lo hace con el Hessiano en poda.
  - Puzzle declara la aditividad ("the quality of a constructed architecture as the sum of its individual replace-1-block scores") y la repara con GKD.
  - Nada de eso necesita la geometría ni la "disciplina del marco" (l. 418).
- **La predicción propia del marco no se testeó.**
  - P2.5 de la nota (`puente_gdl_cdl.md:533`) dice: "con Fisher bloque-diagonal entre capas … los costos se suman. Los términos cruzados rompen la aditividad, y eso es medible".
  - El piloto no midió esos términos cruzados: comparó Hellinger con KL, que es la predicción de P5.2, y ajustó una γ empírica.
  - Al medirlos acá (§4), la geometría hace exactamente lo que la regla empírica hace con pares, pero sin pares. Es el único aporte operativo que encontré, y el informe no lo tiene.

### IMPORTANTES

**I0. La ganancia de "modelar la interacción" (d) se reproduce y es robusta, pero es estrecha: una sola decisión estructural, ajustada con otro tipo de par y casi toda alcanzable sin modelo de interacción.**
- **Robustez [M]** (`revision/rev_e3_windows.py`, `rev_e3_windows_analysis.py`). Suma de ΔCE real sobre los 7 presupuestos, con las selecciones fijas del piloto más las mías:

  | bloque de ventanas | Puzzle (KL) | `dh` (Σ√KL) | `kl_int` | `kl_fisher` | `kl_fisher_pos` |
  |---|---|---|---|---|---|
  | libro 0–3 (en muestra del piloto; 4) | 6.94 | 6.34 | 6.13 | 7.09 | **6.01** |
  | libro 4–7 ("fuera de muestra" del piloto; 4) | 7.29 | 6.68 | 6.53 | 7.63 | **6.32** |
  | libro 8–15 (no usadas por el piloto; 8) | 6.98 | 6.38 | 6.18 | 7.28 | **5.90** |
  | TinyStories 0–7 (otro dominio, posterior a WebText; 8) | 5.41 | 4.98 | **4.92** | 5.63 | 5.48 |

  Diferencia contra Puzzle, con IC95 por bootstrap de ventanas:

  | bloque | `kl_int` | `dh` | `kl_fisher_pos` | `kl_fisher` |
  |---|---|---|---|---|
  | libro 0–3 | −0.81 [−1.00, −0.65] | −0.60 [−0.65, −0.53] | −0.92 [−1.10, −0.60] | +0.16 [−0.47, +0.92] |
  | libro 4–7 | −0.76 [−0.81, −0.73] | −0.61 [−0.67, −0.56] | −0.97 [−1.08, −0.90] | +0.35 [+0.15, +0.56] |
  | libro 8–15 | −0.80 [−0.87, −0.71] | −0.60 [−0.64, −0.57] | −1.07 [−1.21, −0.96] | +0.31 [+0.10, +0.53] |
  | TinyStories | −0.49 [−0.54, −0.44] | −0.43 [−0.47, −0.39] | +0.07 [−0.05, +0.20] | +0.23 [+0.08, +0.37] |

  - `kl_int` y `dh` ganan en el 100 % de las ventanas de los cuatro bloques. **El resultado (d) del informe no es ruido de ventana ni del libro.**
  - Los IC son angostos porque la selección queda fija y el costo de cada selección varía poco entre ventanas. Eso no aumenta la cantidad de decisiones independientes, que siguen siendo dos.
- **Es una sola decisión estructural.**
  - Desde el 10 %, todas las selecciones de las reglas aditivas contienen `1:skip|2:skip` (`e3_analysis.txt`, sección (d)).
  - Ese par cuesta 0.393 contra 0.210 predicho, 1.87 veces, y está en el **percentil 98** de la razón real/suma de los 120 pares al azar [M].
  - `kl_int` gana a 10 % y 15 % porque lo evita (elige `1:skip|8:skip` y `1:skip|6:skip|9:skip`). Desde el 20 % lo vuelve a incluir (`e3_mip_extra.csv`) y pierde contra Puzzle en 11 de las 12 combinaciones de texto y presupuesto (20/25/30 %), por 0.4–9 %.
- **La mayor parte de la ganancia no necesita modelar la interacción.**
  - La regla `dh`, que suma √KL sin ningún término de interacción ni ajuste, logra entre el 74 % (libro 0–3) y el 88 % (TinyStories) de la mejora de `kl_int` sobre Puzzle, y nunca pierde contra Puzzle.
  - La ventaja propia de `kl_int` sobre `dh` es de 0.06 a 0.21 nats, sumando los 7 presupuestos.
- **Se ajustó con otro tipo de par.**
  - γ(δ) se ajusta en los 120 pares al azar (`e3_mip_extra.py:39-47`), de los cuales sólo 2 son skip+skip, a distancia 7 y 2, y **ninguno adyacente**. El MIP opera casi sólo con skips, porque cada skip ahorra 5.9 % y lo demás ≤ 2.8 %.
  - γ(1) = 0.67, mientras que el par decisivo tiene γ = 1.75: la regla subestima ese par, y acierta en la decisión porque la alternativa queda lejos.
- **Grados de libertad sin declarar.**
  - `e3_mip_extra.py` (la regla `kl_int`) tiene fecha de modificación 09:59:22, un minuto después de escrito `e3_mip.csv` (09:58:22). No prueba que la forma de la regla se eligiera mirando las fallas del MIP, pero el informe tampoco declara que se fijara antes.
  - "Ajustadas en los pares y tríos al azar y no en las selecciones" (l. 286) vale para los valores de γ, no para la forma: el binning por distancia, la normalización √(KL_c KL_d) y la restricción a pares.
  - El "fuera de muestra" del piloto (`e3_holdout.py:24-28`, tokens 4096–8191 del mismo libro) controla sólo el ruido de medición. Mi bloque TinyStories controla el dominio; ninguno de los dos controla otro padre ni sustituciones entrenadas.

**I1. "El exceso de arquitectura es 1–11 % del piso" (E1 (a)) depende del modelo y extrapola.** `revision/rev_e1_stats.py`, `revision/rev_e1_excess_sens.csv` [M].
- **β se ajustó en pares de tamaño con |ΔCE| ∈ [0.211, 0.439]** (`e1_analysis.py:181`; n = 78). Los 30 pares de contraste caen **todos por debajo**: Mamba–Pythia en [0.135, 0.196], RWKV–Pythia en [0.053, 0.113] y dedup–Pythia en [0.012, 0.073]. La recta pasa por el origen (`:196`) y se extrapola.
- **Dentro de las 45 semillas de 160m (|ΔCE| ≤ 0.06), la pendiente de la JS contra |ΔCE| es 0.026 ± 0.020 por nat**, contra β = 0.079. El término β|ΔCE| sobrecorrige a |ΔCE| chico. Se ve en el control de datos: el exceso de dedup da −6.4 % (JS) y −6.9 % (H²), una "distancia negativa" que es error del modelo.
- **La dispersión residual de los pares de tamaño alrededor del ajuste es de 6 % del piso por par.** Los excesos de 1 % (Mamba) y 7 % (RWKV) están dentro de esa dispersión.
- **Con el mismo conjunto de ajuste, otras 11 especificaciones razonables** (recta con ordenada, potencia, cuadrática; piso de Pythia-160m, piso interpolado por CE o piso de 410m) dan para la JS: **Mamba de +1.1 % a +16.1 %, RWKV de +7.4 % a +26.3 %**. La del informe es la que da el **mínimo** en los dos.
- Lo que sobrevive: R > 1 con AUC = 1, y la distancia es del orden de lo que predice la diferencia de pérdida. "Casi no queda nada" no se puede sostener con este diseño.

**I2. "Arquitectura" está confundida con la receta, y el piso no es transferible.**
- Pythia-160m: 300B tokens, contexto 2048, receta de GPT-NeoX. RWKV-4-169M: 332B tokens, contexto 1024 (ficha del modelo). Mamba-130m: su propio código y receta.
- Optimizador, schedule, batch, longitud de contexto y tokens vistos cambian todos con la "arquitectura". Las semillas de PolyPythias, en cambio, varían sólo la inicialización y la composición de los lotes, con la misma configuración.
- La multiplicidad entre semillas depende fuertemente del batch y del learning rate (arXiv 2206.08890). Usar el piso de Pythia para Mamba y RWKV no es sólo un supuesto [I], como dice el informe: hay razones publicadas para esperar que no valga.
- El bootstrap de ventanas no captura nada de esto. La frase "la distancia funcional entre un Transformer, un SSM y una RNN" (l. 124, 420) debería decir "entre estos tres checkpoints".

**I3. La única señal de E1 (RWKV en posiciones de copia) es una réplica de Zoology y la pérdida por sonda la ve igual.**
- La definición de "posición de inducción", un bigrama repetido, es la de *AR hits* de Zoology, que ya atribuye ~82 % de la brecha de perplejidad de las convoluciones con compuerta al recall en contexto.
- El informe admite (l. 148) que la CE en esas posiciones muestra lo mismo (0.504 contra 0.364).
- Resultado: E1 no aporta evidencia de que la distancia funcional agregue algo sobre la pérdida, ni de que la geometría (Aitchison) sirva.

**I4. "La suma de aislados ordena bien (ρ = 0.93)" está inflado por el rango de costos [M].**
- En la mitad más barata de los pares, que es donde opera el MIP, ρ = 0.79. En el cuartil más barato de los tríos, ρ = 0.58.
- El MIP elige justo entre candidatos baratos y parecidos.

**I5. (b): ajuste y evaluación en los mismos datos, y una conclusión que no cambia decisiones.**
- El exponente p = 1.71 se ajusta y se evalúa en las mismas 180 combinaciones al azar (`e3_analysis.py:84-104`, `e3_mip_extra.py:31-37`). Es un solo parámetro, así que la fuga es chica.
- `dhp` elige lo mismo que `dh` en los 7 presupuestos (`e3_analysis.txt`).
- "H² compone pitagóricamente" es "KL compone aditivamente" dicho otra vez, porque KL ≈ 4H². El informe hace bien en llamarlo cambio de exponente (l. 11, 411).
- Lo que sobra es la lectura de "concavidad" (l. 308) para el 1 de 7: es un mecanismo post hoc sobre un solo evento.

**I6. La maldición del optimizador, cuantificada [M].**
- En las 13 selecciones distintas de las reglas aditivas con k ≥ 2, real/suma va de 1.56 a 3.36, con mediana 1.79 (sólo la regla KL: 1.62–3.26, mediana 1.87). En pares al azar, la mediana es 1.06 (p90 1.37); en tríos, 1.21 (p90 1.70).
- El MIP elige el extremo superior: `1:skip|2:skip` está en el percentil 98 de los pares y `1:skip|2:skip|8:skip` en el 87 de los tríos.
- Con el modelo de interacción del propio informe (γ), la razón real/predicho de esas mismas 13 selecciones baja a una mediana de 1.20 [1.14, 2.18]; con Fisher, a 1.33 [1.11, 2.14]. Desde k ≥ 4, el modelo de pares no alcanza: el informe lo dice (l. 311), pero su "mitigación" (l. 449) no ataca la causa.

### MENORES

- **M1.** n95 ignora la autocorrelación entre tokens (el informe lo dice). Los IC por bootstrap de 20 ventanas contiguas de un solo libro cubren la variación dentro del texto, no entre textos.
- **M2.** Los 45 pares de semillas salen de 10 semillas y no son independientes. AUC y `sep` los tratan como independientes. El bootstrap jerárquico (tabla de §1) muestra que eso no cambia R.
- **M3.** γ(0) sale de 1 solo par (`e3_interaction_model.csv`). No se usa en el MILP (`e3_mip_extra.py:61` excluye pares del mismo bloque), pero figura en la tabla.
- **M4.** El resumen dice "re-medido fuera de muestra" (l. 9) sin aclarar que es el mismo libro.
- **M5.** El informe acota bien la equivalencia KL ≈ 4H² a KL ≤ 0.3 (l. 410), pero el MIP del piloto sigue teniendo entre sus candidatas las 4 "catastróficas". Sólo se excluyeron de los pares y tríos (`e3_lite.py:292`), no del MIP (`:309`). Ahí la aproximación local falla: el segundo orden predice KL = 2.75 para `11:skip`, contra 1.57 medido. Cualquier regla con términos cruzados (γ o Fisher) necesita excluirlas.

---

## 3. Literatura (sólo términos técnicos en las búsquedas)

| tema | referencia | qué dice | qué le queda al piloto |
|---|---|---|---|
| NAS por bloques con destilación local y MIP | Puzzle, arXiv 2411.19146 (ICML 2025) | "we estimate the quality of a constructed architecture as the sum of its individual replace-1-block scores". Reconoce que BLD "does not ensure compatibility between different blocks" y lo arregla con GKD. KL es el mejor puntaje frente a la pérdida LM. | El supuesto aditivo está declarado y se repara entrenando. Que la interacción importe **después** de GKD es la pregunta abierta, y el piloto sin entrenar no la toca. |
| ídem, visión | LANA, arXiv 2107.10624 (ECCV 2022) | ILP con un cambio de precisión lineal por operación | ídem |
| poda de profundidad con interacción | SLEB, arXiv 2402.09025 | vecinos muy similares; remover bloques contiguos daña; la importancia cambia al remover otros, y por eso re-puntúa iterativamente | la interacción local y el "Puzzle iterativo" ya están publicados; el piloto agrega el perfil por distancia en GPT-2 y para tipos distintos de skip |
| ídem | Gromov et al., arXiv 2403.17887 | elige el bloque **contiguo** por la distancia angular conjunta entre la entrada de ℓ y la de ℓ+n, y cura con QLoRA | mide el efecto conjunto, no la suma |
| ídem | Siddiqui et al., arXiv 2407.16286 | importancia adaptativa (Shapley) contra estática | ídem |
| capas intermedias intercambiables | Transformer Layers as Painters, arXiv 2407.09298 | las capas intermedias comparten espacio; saltear o permutar vecinas se tolera | coherente con la interacción por vecindad |
| términos cruzados por pares en un programa entero | CLADO, arXiv 2307.05657 | términos de error entre capas a segundo orden, estimados **con forwards**, más un IQP | es exactamente `kl_int` con términos por par, y lo que hace el término de Fisher de §4; el método es conocido en cuantización |
| ídem en poda | Combinatorial Brain Surgeon, arXiv 2203.04466 | interacción por pares vía el Hessiano; elige conjuntos que se cancelan | ídem |
| semillas | PolyPythias, arXiv 2503.09543 | 9 semillas × 5 tamaños, con la misma configuración, código y datos (el Pile estándar); varían la inicialización y los lotes; los únicos atípicos son dos semillas de 410m | valida el piso de 160m en JS; no dice nada de otras recetas |
| multiplicidad y churn | arXiv 2206.08890; Bahri y Jiang, arXiv 2102.05140; Watson-Daniels et al., arXiv 2402.07745 | la multiplicidad entre semillas depende del batch y del lr; el churn entre re-entrenamientos | el piso no se transfiere entre recetas |
| similitud entre LMs | CAPA, arXiv 2502.04313 | similitud ajustada por azar a partir de los errores | ya hay métricas de similitud funcional entre LMs |
| recall asociativo | Zoology, arXiv 2312.04927 | *AR hits* (bigrama repetido) explican ~82 % de la brecha | E1 (e) es una réplica con otro instrumento |
| equivalencia local de f-divergencias | Čencov; Amari (geometría de la información) | toda f-divergencia es a segundo orden un múltiplo de la forma de Fisher; KL ≈ 4H² | (b) es un teorema conocido |

**Qué agrega el piloto:** un perfil cuantitativo de la interacción por distancia en GPT-2 small, para cinco tipos de sustitución sin entrenar (+32 %, +14 %, +1 %), y una réplica de la firma de recall de RWKV con distribuciones completas. Ningún resultado nuevo de geometría.

---

## 4. ¿Hay algo que la geometría haga y una regla empírica sobre KL no?

**El argumento.**
- A segundo orden, con δ_c el cambio en log-probabilidad de la sustitución c y la red linealizada en las sustituciones, vale KL(p₀‖p_S) ≈ ½‖Σ_c δ_c‖²_F = Σ_c KL_c + Σ_{c<d} ⟨δ_c,δ_d⟩_F.
- El término de interacción es entonces el **producto interno de Fisher de las perturbaciones aisladas**, G_cd = Cov_{p₀}(log p_c/p₀, log p_d/p₀) promediado sobre posiciones.
- Se calcula con las n corridas aisladas, que Puzzle ya necesita, sin medir ningún par.
- Una regla empírica sobre KL (γ(δ) o un ajuste cualquiera) necesita medir pares, O(n²) o una muestra más una forma paramétrica.
- Eso es lo único operativo que la geometría ofrece aquí, y es la predicción de P2.5 de la nota.

**La prueba** (`revision/rev_e3_fisher.py` y `rev_e3_fisher_analysis.py`) [M]: ventanas 0–3, las mismas del piloto, contra los costos conjuntos que midió el piloto.

| predictor | usa pares medidos | pares (n = 120): err. log mediano / ρ de la interacción | tríos (n = 60) | selecciones del MIP (n = 18): err. / ρ / real÷pred (mediana, rango) |
|---|---|---|---|---|
| suma de KL (Puzzle) | no | 0.072 / — | 0.203 / — | 0.545 / — / 1.73 [0.97, 3.36] |
| γ(δ) del informe (leave-one-out en pares) | sí (120) | 0.059 / 0.67 | 0.101 / 0.45 | 0.169 / 0.93 / 1.18 [0.96, 2.18] |
| **Fisher, segundo orden** | **no** | 0.068 / **0.70** | 0.112 / **0.49** | 0.183 / 0.91 / 1.20 [0.94, 2.14] |
| compuesto e-afín exacto, q ∝ p₀ Π p_c/p₀ | no | 0.121 / 0.67 | — | 0.251 / 0.85 / 0.94 [0.71, 1.79] |

- **Interacción relativa mediana por distancia mínima entre bloques** (pares al azar):

  | | adyacentes | 2–4 | ≥ 5 |
  |---|---|---|---|
  | medida | +32 % | +14 % | +1 % |
  | Fisher | +28 % | +18 % | +9 % |
  | γ | +32 % | +11 % | +1 % |

  Fisher reproduce la localidad sin usar la distancia, y sobrestima a distancia.
- **Varianza explicada.** El R² lineal de la interacción es 0.32 con Fisher y 0.37 con γ en pares, y 0.17 contra 0.15 en tríos. Ninguno de los dos es bueno; son comparables.
- **El compuesto e-afín exacto** es peor que el segundo orden, porque lo dominan las colas: tokens raros que las dos sustituciones suben a la vez.
- **Los 2 pares con γ > 2** (`3:mean|4:skip`, `0:local|1:attn_svd`) no los predice ninguno: es no linealidad de la red.

**En el MIP** (regla `kl_fisher`: min Σ KL_c x_c + Σ G_cd x_c x_d, sin pares medidos):
- A 30 % y 35 %, elige `11:skip` (KL aislada 1.57), compensado con G(11:skip, ·) muy negativos (−4.2 con `0:skip`). El segundo orden predice para `11:skip` una KL de 2.75: está fuera del régimen local, y el optimizador explota justo ese error.
- La variante `kl_fisher_pos` recorta los términos cruzados a ≥ 0. La agregué al ver las selecciones y **antes** de medir su costo.
- **Costo real** (tablas de I0):
  - `kl_fisher` sin guardas es peor que Puzzle en los cuatro bloques (+0.16 a +0.35 nats). Por elegir `11:skip` a 30 % y 35 %, paga entre 0.2 y 0.8 nats más que Puzzle en cada uno de esos presupuestos.
  - `kl_fisher_pos` es la mejor regla en el libro (−0.92 a −1.07 contra Puzzle, −0.11 a −0.28 contra `kl_int`). En TinyStories empata con Puzzle (+0.07 [−0.05, +0.20]), sobre todo porque a 35 % elige un esqueleto de 6 skips que en ese texto cuesta 2.49 contra 1.94.
  - A 10 % y 15 %, las dos variantes eligen lo mismo que la otra y le ganan a Puzzle en el 100 % de las ventanas de todos los bloques. A 15 %, también le ganan a `kl_int` en el libro (−0.04 a −0.08 por ventana en media), pero no en TinyStories.

**Respuesta.**
- Sí hay algo: la geometría da los términos cruzados **sin medir pares**, con la misma calidad predictiva que la regla del informe ajustada con 120 pares. A escala de Puzzle (cientos de piezas), esa es la diferencia entre O(n) y O(n²) evaluaciones [I].
- Hace falta un sketch: G se estima muestreando tokens v ∼ p₀ por posición y guardando log p_c(v) − log p₀(v). La Gram sale entonces de un único producto matricial [E].
- Pero:
  - (i) es una técnica conocida en cuantización (CLADO);
  - (ii) sólo vale en el régimen local, y el MIP lo saca de ahí si no se le ponen guardas (excluir las sustituciones con KL > umbral, o recortar los términos cruzados);
  - (iii) no dice nada sobre arquitecturas de pre-entrenamiento.
- Hellinger, Aitchison y la cota telescópica no hacen nada que una regla sobre KL no haga.

---

## 5. Veredicto

**¿Se sigue "go con cambios"? No, tal como está argumentado.**
- De sus dos pilares, la cota telescópica es vacía (B1).
- La regla con interacción es robusta a la ventana y al texto (I0). Pero es una sola decisión en dos presupuestos, el 74–88 % de su ganancia lo da Σ√KL sin modelar nada, y es técnica conocida (B2).
- La "medición por sondas calibrada por semillas" replica Zoology y no supera a la pérdida por sonda (I3).
- El informe acierta en lo que descarta: Hellinger contra KL es un exponente, y el Aitchison no gana. Pero se equivoca en lo que rescata, y no prueba lo único geométrico que había para probar.

**Para el embudo del jefe (100 000 → 1, pre-entrenamiento): NO-GO.**
- E1 muestra que la distancia funcional en texto genérico es piso de semilla más diferencia de pérdida, dentro de un margen que este diseño no puede resolver (I1).
- La única señal localizada es la pérdida por sonda, que ya existe (I3).
- E3 trata de convertir un padre entrenado, no de ordenar arquitecturas de pre-entrenamiento.
- No hay en los pilotos ningún número que sugiera que el marco reduzca evaluaciones del embudo.

**Para conversión tipo Puzzle: GO acotado, un solo experimento, con estos cambios:**
1. **Sacar la cota telescópica** del programa (etapas B y D: "holgura telescópica", "re-medición telescópica") y de las conclusiones. "Puzzle iterativo" es SLEB: tratarlo como **línea de base**, no como aporte.
2. **La hipótesis a falsar pasa a ser la de §4**, pre-registrada. En un padre de 0.4–1B con alternativas destiladas localmente:
   - (a) los términos cruzados de Fisher estimados con las corridas aisladas (sketch por muestreo de tokens) predicen la interacción medida en ≥ 100 pares estratificados por tipo **y** por distancia, incluidos skip+skip adyacentes;
   - (b) la regla `kl_fisher` con guardas reduce el ΔCE **después de GKD** contra tres líneas de base con el mismo cómputo de evaluación: suma de KL (Puzzle), γ(δ) ajustada en pares, y re-puntuación iterativa (SLEB/Puzzle iterativo).
   - Si (a) falla tras la destilación local (interacción adyacente < 5 %), se cierra. Si (b) no le gana a la re-puntuación iterativa, se cierra: sería ingeniería de Puzzle sin aporte del marco.
3. **Evaluación honesta de la selección.**
   - Re-medir cada selección en ≥ 2 textos de dominio distinto y ≥ 16 ventanas, con IC pareado por ventana.
   - Usar ≥ 2 padres y presupuestos no anidados, o reportar la dependencia entre presupuestos: comparten el esqueleto `1:skip|2:skip`.
   - Fijar la forma de las reglas antes de correr el MIP, y fecharla.
4. **E1 / etapa A.**
   - Retirar la cifra "1–11 %" y reportar el rango por especificación.
   - Calibrar distancia contra |ΔCE| **dentro de la arquitectura y en el rango de los contrastes**, cruzando semillas con checkpoints intermedios de PolyPythias. Eso da pares con |ΔCE| de 0.05 a 0.2 y piso propio, sin entrenar nada [I].
   - A1 tiene que superar a la **CE por sonda** (correlación parcial), no a la distancia en texto genérico. Para gated convolutions la respuesta ya está en Zoology.
   - Bajar la prioridad de A2 y A3 (semillas propias, ~20 H100-h) hasta que A1 muestre algo sobre la pérdida por sonda.
5. **Presupuesto.**
   - El punto de parada es (2a) en la semana 2, con ~10 H100-h de destilación local y evaluaciones.
   - El programa de 6 meses (etapas C–E, 500–1000 H100-h) no está justificado por estos pilotos.
   - Si (2a) y (2b) pasan, el marco gana un lugar angosto: estimador de interacciones para conversión de modelos, no componente del embudo.

---

## 6. Reproducir esta revisión

```
PY=/private/tmp/claude-501/s/407049703035/scratchpad/venv_np2/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd revision
$PY rev_e1_stats.py                  # ~2 min; sensibilidad del exceso y bootstrap jerárquico (lee ../e1_pairs.csv y $MARCO_DATA/e1_pos.npz)
$PY rev_e1_forward.py                # ~30 s; forward independiente de 4 modelos en la ventana 0, contra e1_pos.npz
$PY rev_e3_fisher.py                 # 270 s; 60 aisladas en CPU, Gram de Fisher y logZ e-afín (ventanas 0-3)
$PY rev_e3_fisher_analysis.py        # reproducción, predicción de la interacción, reglas kl_fisher / kl_fisher_pos
$PY rev_e3_windows.py --book 16 --tiny 8   # 750 s; costo real por ventana (libro 0-15, TinyStories 0-7)
$PY rev_e3_fisher_analysis.py        # otra vez, para la reproducción de combinaciones (usa rev_e3_windows.csv)
$PY rev_e3_windows_analysis.py       # robustez de las reglas por ventana y por texto
```

Las re-corridas byte a byte de `e3_analysis.py` y `e1_analysis.py` se hicieron sobre una copia del directorio. Esos scripts escriben sus CSV en su propio directorio, y por eso no se corrieron en el original.
