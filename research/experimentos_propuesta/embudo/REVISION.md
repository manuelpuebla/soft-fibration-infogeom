# Revisión adversarial del piloto "Validar el embudo antes de construirlo"

8 de diciembre de 2026. Revisa `INFORME.md` (mismo directorio) y su código. Mandato: falsar, no confirmar. No se modificó ningún archivo del agente original; todo lo mío está en `revision/`.

**Marcas:** [M] medido por mí hoy en esta máquina; [E] estimado, con supuestos explícitos; [B] bibliografía que no re-verifiqué (viene de `r1_embudo`/`r2_hechos`); [W] leído hoy en la fuente (abstract o página).

---

## 0. Veredicto

**GO CON CAMBIOS, con un cambio previo que es bloqueante: una "fase 0" con checkpoints públicos antes de entrenar la referencia de 20 arquitecturas a 1.3B.**

1. **El veredicto del agente se sostiene en su parte defendible.** Validar antes de construir es lo correcto. Pero ese "go" viene de la evaluación previa y de la literatura, no del piloto.
2. **El "no-go por ahora para las etapas baratas como ranker" es un prior, no una medición.**
   - El piloto no lo respalda ni lo contradice a escala.
   - Su resultado negativo es real *en su régimen*: sobrevive a mis controles, incluidas 6 semillas nuevas.
   - Pero ese régimen es justamente uno en el que se sabe que las sintéticas no deberían predecir. Ver §2, I3.
3. **El programa a 3 meses ignora un diseño 10–25 veces más barato que responde primero las mismas preguntas**, y su referencia (A4) viola su propia regla de LR. Esos son los dos bloqueantes.
4. **El costo está subestimado unas 1,7–2 veces** respecto de las reglas que el mismo programa fija:
   - 2,6–4,7·10⁴ H100-h a 3 meses, contra 1,5–2,4·10⁴ en el informe;
   - 5,4–9,8·10⁴ acumulado a 6 meses, contra 3,9–6,3·10⁴.

---

## 1. Qué reproduje

### 1.1 Lo que pedía el mandato

| Afirmación | Informe | Mi corrida | Cómo |
|---|---|---|---|
| Tablas de `analyze.py` | `results/tables.md` + 7 CSV | **Bit a bit idénticos** (tables.md y los 7 CSV) | `revision/repro_analyze.py`: apunta `RES` a una copia, `diff`/`cmp` |
| Núcleos por chunks contra recurrencia (float64, T=64) | ≤ 2·10⁻¹⁴ | gla 1,8·10⁻¹⁴; delta 4,0·10⁻¹⁵; gdelta 2,7·10⁻¹⁵; scan 5,8·10⁻¹⁵; causalidad 0 (hyena 3,6·10⁻¹⁵) | `mixers.py` (`revision/selftest_original.txt`) |
| Núcleos a T=256 en fp32, con compuertas extremas | ≤ 1,1·10⁻⁶ (rel.) | gla 5,0·10⁻⁷; delta 2,3·10⁻⁷; scan 8,1·10⁻⁷; **gdelta 4,2·10⁻⁶** con log-decaimiento −8 por paso (más extremo que el del informe) | `revision/kernel_checks.py` |
| Hyena por FFT, RetNet paralela, RoPE relativa | no probados en el informe | Hyena FFT vs. convolución directa 1,4·10⁻¹⁷; RetNet paralela vs. recurrente 4,4·10⁻¹⁶; RoPE invariante a m−n 1,8·10⁻¹⁴ | idem |
| Parámetros igualados (±1,5 %) | sí | S no-emb 390 872–396 096 frente a 12·D²·L = 393 216 (−0,6 % a +0,7 %) | `mixers.py` |
| σ de semilla en LM S | 0,0116 nats (8 g.l.) | **0,0103** (13 g.l.), con 2 semillas nuevas de attn y de hyena y 1 de mamba | `revision/extra_runs.py`, `final_numbers.py` |
| Reproducibilidad con el código actual | — | attn-MQAR s0: 0,2256 y 0,2244 (piloto 0,2241); s2: 0,2018 y 0,2012 (piloto 0,2025); hyena-lmS s0: 2,9886 (piloto 2,9886) | `revision/repro_runs.py` |

**Por qué la última fila.** `mixers.py` tiene fecha 09:56:11, posterior a las sintéticas (09:07–09:24) y a lmS (09:24–09:41). El código actual reproduce esas corridas, así que no detecto impacto. Igual queda como menor: M8.

### 1.2 Corridas cortas nuevas

19 corridas, 16,2 min de proceso; más 5 re-corridas, 2,4 min. Total ≈ 19 min. Usan `train.run()` del piloto sin cambios, 2 hilos y MPS.

| Experimento | Resultado [M] |
|---|---|
| **E2** attn en MQAR, semillas 3–8 (LR 3·10⁻³) | **1,00 en las 6.** Con las 9 semillas: 0,22 / 0,89 / 0,20 / 1 / 1 / 1 / 1 / 1 / 1. Resuelven 7 de 9 y la media es 0,81, no 0,44. Que salieran ≥ 2 fallas en las 3 primeras tenía P ≈ 0,13 |
| **E3** attn en MQAR con LR 10⁻² | 0,18 / 0,19 / 0,18: **0 de 3 resuelven**. El mismo mezclador pasa de 78 % a 0 % de éxito al cambiar el LR ×3,3 |
| **E3** mamba en copia selectiva con LR 10⁻² | 0,14 / 0,14 / 0,06, contra 0,06 / 0,31 / 0,15 a 3·10⁻³. Subir el LR no ayuda: lo que le falta a Mamba es presupuesto (el informe vio 0,70 a los 1 750 pasos) |
| **E1** ruido LM | attn: 3,0545 / 3,0686 / 3,0445 / 3,0657 (sd 0,0110). hyena: 2,9886 / 2,9921 / 2,9897 / 2,9886 (sd 0,0016). mamba: 2,9712 / 2,9935 / 2,9889 (sd 0,0118). Mamba − Hyena = −0,0052 nats, t = −0,66: **sigue sin resolverse** |
| **E4** atención + conv corta (k = 4, silu) sobre q, k, v | 3,1107 / 3,1242: **+0,059 nats (5,7 σ) peor que attn**. El rango no cambia (sigue 4.ª). El cambio es 5× la brecha attn–gdn (0,011). Refuta mi hipótesis de que la conv corta explicaba el podio de LM |

---

## 2. Hallazgos

### BLOQUEANTES (para el programa, no para el piloto)

**BL1. El programa re-entrena desde cero lo que ya es público.** Hay checkpoints con los mismos datos en distintas arquitecturas; lo verifiqué hoy con la API de Hugging Face [M]:

- **SlimPajama, 100B tokens** (`fla-hub/{transformer, gla, gsa, hgrn, hgrn2, mamba, retnet, delta_net}-{1.3B, 2.7B}-100B`): 8 arquitecturas a 2 tamaños.
  - Las fichas de transformer, gla, gsa, hgrn, hgrn2 y retnet declaran `cerebras/SlimPajama-627B`.
  - Las de mamba y delta_net no declaran datos: hay que confirmarlo en el config o en el paper.
  - También hay `gla-340M-15B` y `transformer-340M-10B`.
- **Pile, 300B tokens, tokenizador GPT-NeoX** (los datos están [B], no los re-verifiqué):
  - `state-spaces/mamba-{130m, 370m, 790m, 1.4b, 2.8b}`;
  - `mamba2-{130m, 370m, 780m, 1.3b, 2.7b}`;
  - `mamba2attn-2.7b` y `transformerpp-2.7b`;
  - `fla-hub/rwkv7-{168M, 421M, 1.47B}-pile`;
  - Pythia, de 70M a 12B, con 154 checkpoints por corrida y 9–10 semillas hasta 410M en PolyPythias.
- **Pile a varios presupuestos de tokens**: `hazyresearch/{attn, based, mamba}-{360m, 1b, 1.3b}` con 10B, 30B y 50B tokens.

Con eso se puede medir, gastando sólo en evaluación más las etapas baratas, lo siguiente:
- A2 (sintéticas) contra una referencia de 8 arquitecturas a 1.3B y a 2.7B;
- 1.3B → 2.7B en 8 arquitecturas;
- una escalera 130M → 2.8B real en 3–5 arquitecturas, que es A3;
- el ruido de semilla hasta 410M, que es A1.

Costo [E, `revision/costs_check.py`]:
- 30 checkpoints evaluados sobre 2·10⁸ tokens: ~30 H100-h;
- sintéticas de 8 arquitecturas, más una escalera chica de 8 arquitecturas con 4 LR y 2–3 semillas: **0,6–1,4·10³ H100-h**;
- replicar 2 checkpoints públicos en el pipeline propio, para medir el efecto "codebase/receta": +1,1–1,8·10³.

Es decir, ~1,7–3,2·10³ H100-h, contra 1,5–2,4·10⁴ de A1–A4. `r1_embudo` §6 ya proponía esta "variante barata" pero no verificó la disponibilidad. Ahora está verificada.

Límites de la fase 0:
- recetas distintas entre suites (Pythia y Mamba no comparten LR);
- 1 semilla a ≥ 1.3B;
- contexto de 2k;
- arquitecturas de 2023–2024, que no incluyen GDN ni RWKV-7 en SlimPajama.

Por eso la fase 0 no reemplaza a A4: decide si A4 vale la pena y qué subconjunto entrenar.

**BL2. La referencia A4 viola la regla de LR del propio programa, y el piloto muestra por qué importa.**

- La regla (`INFORME.md:69`): "LR por arquitectura, obligatorio en toda etapa que ordene".
- A4 (`INFORME.md:88`; `program_costs.py:30-31`) entrena 20 arquitecturas a 1.3B con **un LR transferido por regla**, sin ningún chequeo a esa escala. El mismo informe recuerda que μP no transfiere a SSM ni a GDN [B].
- A4 es el patrón contra el que se miden A2, A3, B2 y B3. Si su ranking es un artefacto de la receta, todas las "fidelidades" del programa miden concordancia con ese artefacto.
- En el piloto, el LR común costó 6–26 σ. Es el IC de mi recálculo, con el IC de σ a 8 g.l. (`revision/reanalisis.txt`, R8). Eso es más que todas las brechas del top-4.

Cambio mínimo [E, +1–3·10³ H100-h, incluido en mi re-costeo]:
- schedule WSD (constante + enfriamiento);
- para las 6 mejores, LR ×0,5 y ×2 a ¼ de los tokens, con enfriamiento;
- o derivar μP por familia, donde el "motor matemático" de la propuesta tiene un uso concreto.

### IMPORTANTES

**I1. "El corte a mitad del entrenamiento es la etapa más fiel" (`INFORME.md:29, 321`) es una medición en el techo del ruido, y esconde un cruce de curvas en el único par que decide el ganador.**

1. **Techo del ruido.**
   - ρ(S@mitad → S) = 0,952 es *exactamente* el test-retest de S (dos semillas entre sí: 0,952).
   - ρ(L@mitad → L) = 0,976 es exactamente el test-retest de L.
   - S → L = 0,976, también igual al test-retest de L.

   Son correlaciones al nivel de "otra semilla de lo mismo", posibles sólo porque las brechas entre clases (hasta 17 %) son 20× las reales. Dentro del top-4, que tiene brechas de 0,2–2,6 % y es el régimen relevante, el test-retest baja a 0,8 (R4, R9).
2. **Cruce en el top-1.** En los 5 pares de corridas con la misma semilla que tengo (3 a S, contando mi semilla 2 de mamba, y 2 a L), **Mamba gana terreno sobre Hyena en la segunda mitad en 5 de 5**. El cambio de la diferencia es −0,023, −0,009, −0,018, −0,017 y −0,004 nats; test de signo p = 0,03 a una cola.
   - A la mitad, Hyena es top-1 en los dos tamaños.
   - Al final, el top-1 es Mamba.

   La tabla del informe lo muestra (`proxy_top = hyena`, `target_top = mamba`) pero no lo comenta. Que haya "0 pares resueltos invertidos" es cierto sólo porque ese par no se resuelve nunca.
3. **Ahorra poco y no es una corrida corta.** El corte a mitad ahorra 2×; el embudo necesita ~10× por etapa. Además, el checkpoint a mitad de un coseno no es una corrida corta: el propio informe vio Mamba en copia selectiva en 0,06 con un schedule de 488 pasos y en 0,30 con uno de 2 000.

   La literatura: el coseno "prevents training across different lengths for the same model size" y la alternativa es LR constante más enfriamiento [W: arXiv 2405.18392]. En NAS-Bench-201, la Spearman entre entrenamiento parcial y completo llega a 0,6 recién después de algunas épocas [W, resumen de búsqueda: RANK-NOSH, arXiv 2108.08019]. Con curvas que se cruzan, cortar temprano es riesgoso [W, NeurIPS 2026, "Nowcasting Future Performance for Population Pruning"].

**I2. El negativo de las sintéticas es real en su régimen, pero ese régimen está dominado por el protocolo. No es evidencia sobre las sintéticas a escala.**

- **Lo que sobrevive a mis controles:**
  - Con 9 semillas de atención, ρ(MQAR → lmS) pasa de −0,05 a +0,02, y ρ(MQAR → lmL) de −0,10 a −0,05.
  - El top-4 de MQAR sigue siendo {deltanet, gdn, attn, retnet}: el corte del 50 % sigue eliminando a mamba y hyena.
  - Entre pares resueltos *en el proxy y en el objetivo* (el informe sólo exige el objetivo, `analyze.py:147-155`), las inversiones son 10 de 14 (MQAR → S) y 12 de 20 (copia selectiva → S); con Holm, 6 de 10 y 9 de 15.

  El titular aguanta.
- **Pero las sintéticas miden la velocidad de una transición de fase bajo una receta fija, no una capacidad:**
  - Sólo 1 de 8 arquitecturas llega a ≥ 0,95 en MQAR y en copia selectiva, y la exactitud media todavía sube +0,13 entre la mitad y el final.
  - La atención resuelve MQAR en 7 de 9 semillas a 3·10⁻³ y en 0 de 3 a 10⁻².
  - Las tres tareas correlacionan entre sí (MQAR–copia selectiva 0,90), y el agregado `syn_mean` tiene **exactamente el mismo ranking que MQAR** (R7). Las 4 filas de `syn_mean` en la tabla de concordancia no son evidencia independiente.
- **En el subconjunto realista, la relación es inversa, no nula.**
  - Top-4 de LM: MQAR → lmS da ρ = −0,80 y copia selectiva −1,00. Sin linattn (n = 7): −0,57 y −0,50.
  - El ρ ≈ 0 global es "linattn concordante, más el resto invertido".
  - Es la firma de TinyStories con T = 256 y 0,4M de parámetros: la pérdida la domina el modelado local, y las arquitecturas de memoria que decae ganan LM y pierden recall.
  - En el Pile, a 70M–1.4B, la brecha de recall explica el 82 % de la brecha de perplejidad entre atención y convoluciones con compuerta [B: Zoology], es decir, el signo opuesto.
- **Conclusión:** el piloto confirma que la validez depende del régimen, lo cual es justamente la razón para no extrapolar su negativo. Okpekpe y Orvieto lo anticipan [W: arXiv 2508.19029]: "success is confined to an extremely narrow window of learning rates", "prior empirical expressivity comparisons may have been confounded by suboptimal tuning".

**I3. El IC "por semillas" está mal estimado con 2–3 semillas (`analyze.py:139-145`), y el programa pre-registra ese mismo estimador.**

- **El sesgo.** El bootstrap no paramétrico de la media de k réplicas tiene varianza esperada (k−1)/k de la verdadera: con k = 2 el IC sale 0,71× más angosto, y con k = 3, 0,82×.
- **Con un bootstrap paramétrico (normal, σ pooled)** los IC cambian así:
  - MQAR → S: de [−0,14; 0,10] a **[−0,45; 0,17]**;
  - paridad → S: [+0,02; +0,43];
  - copia selectiva → S sigue negativo: [−0,33; −0,05].
- **Consecuencia.** "El IC por semillas es angosto, así que no es ruido de medición" (`INFORME.md:275`) se debilita, aunque no se da vuelta.
- **El bootstrap sobre arquitecturas con n = 8** (`analyze.py:129-138`) remuestrea con reemplazo y crea empates. Conviene usar Fisher-z o la distribución exacta: para ρ = −0,05, Fisher-z (Bonett–Wright) da [−0,73; +0,68].

**I4. ¿El negativo está sub-potenciado como lo estaría un positivo? Sí, casi simétricamente. Y los criterios de A2 tienen poca potencia** (R1; simulación con latente normal bivariado).

- **Con n = 8:**
  - si el ρ_S verdadero fuera 0,68, observar ρ ≤ 0,21 tiene P = 0,07 (ρ ≤ −0,05: ~0,02);
  - con independencia, observar ρ ≥ 0,70 tiene P = 0,03.

  El piloto descarta "predictividad fuerte" *para estas 8 implementaciones en este régimen*, con la misma fuerza con que un positivo descartaría independencia. No distingue ρ = 0 de ρ ≈ 0,5: P = 0,22.
- **El positivo publicado más reciente es igual de débil.** La pantalla de ICML 2026 ("Mechanistic Capability Probes as a Cheap Screen for Sequence-Mixer Architectures") reporta Spearman −0,80 sobre **4** arquitecturas a 150M [W]. Con n = 4, P(|ρ| ≥ 0,8 | independencia) = 0,33.
- **El criterio "ordena" de A2** (`INFORME.md:86`: ρ ≥ 0,7 con el extremo inferior del IC > 0,3 y ≥ 80 % de pares) tiene, con n = 20 y un ρ_S verdadero de 0,68, P(ρ_obs ≥ 0,70) = 0,43.
  - Un ρ ≈ 0,7 da ~75 % de pares concordantes.
  - De hecho el criterio exige ρ ≳ 0,85. Es una elección legítima, pero conviene declararla, junto con que el resultado esperable es "filtra".

**I5. El costo está subestimado ~1,7–2× respecto de las reglas del propio programa** (`revision/costs_check.py`, [E]).

- **Lo que verifiqué.** `program_costs.py` reproduce sus totales exactos (15 050–24 445 y 39 393–63 392 H100-h). La aritmética 6ND / 989 TFLOP/s / MFU es correcta: 1.3B/100B = 548–876 H100-h y 7B/150B = 4 424–7 078.
- **Lo que omite:**
  - **sus propias reglas:**
    - A2: ≥ 5 semillas en las tareas con transición de fase, ≥ 2 presupuestos, 2–3 dificultades (≈ ×7);
    - A3: el n que dicta σ (2 → 4 semillas a 350M);
    - A4: la 3.ª semilla para las 6 mejores ("una 3.ª antes de evaluar") y el chequeo de LR de BL2;
  - los FLOPs de atención a 4k: +15 % por corrida con atención a 1.3B (Kaplan: ~6·n_layer·n_ctx·d por token) y +8 % a 7B;
  - el margen operativo del 15–25 %, que el informe declara pero no suma.
- **Con todo eso:**
  - 3 meses: **2,6–4,7·10⁴**;
  - 6 meses acumulado: **5,4–9,8·10⁴ H100-h**.
- **El MFU de 25 % como piso es optimista** para Mamba-1, Hyena y los vecinos nuevos sin kernel. Con 15 %, una corrida 1.3B/100B cuesta 1 461 H100-h.
- **Lo que va a favor (M3):** el diseño pareado reduce el n de semillas ~1,7×.

**I6. B1 (7B/150B) prueba el eje de parámetros, no el de tokens, que es el riesgo que el informe nombra** (`INFORME.md:89` frente a §3.2.3).

- La brecha de MMLU entre Mamba y Transformer a 8B se cerró de ~15 a ~1,4 puntos entre 1,1T y 3,5T tokens [B].
- 150B tokens a 7B es ~1 Chinchilla. B1 no puede detectar esa inversión.
- Más barato e informativo para ese riesgo: 1.3B a 100B frente a 400B en 2–4 arquitecturas (~2–7·10³). O usar las suites de Hazy (10B / 30B / 50B) y Pythia (checkpoints) como primera señal gratis.

### MENORES

- **M1.** "14 de 25, más que el 50 % que daría el azar" (`INFORME.md:273`): binomial p = 0,35 (y los pares no son independientes). Es consistente con ρ = 0, no con anticorrelación en el conjunto completo. Lo anticorrelacionado es el top-4 (I2).
- **M2.** "Resuelto" se define con 2 SE (`analyze.py:105-109, 148-155`) e ignora t₈ = 2,31 y las 28 comparaciones. Acá no cambia nada: con Holm siguen 25 de 28 pares resueltos en lmS, porque las brechas entre clases son enormes. A escala sí va a importar.
- **M3.** El análisis ignora el diseño pareado.
  - El efecto de semilla (orden de datos compartido) es significativo: F = 6,9, p = 0,034 a S; F = 8,3, p = 0,024 a L.
  - El SE pareado de una diferencia es 24–27 % menor (0,0088 contra 0,0116 a S).
  - La fórmula de semillas (`INFORME.md:68`) sobreestima n ~1,7×. Es favorable al programa: hay que usar la varianza de las diferencias pareadas.
  - La varianza además es heterocedástica: sd de hyena 0,0016, de mamba 0,0118. El σ pooled no sirve para el par Mamba–Hyena.
- **M4.** "Brecha Mamba–GDN de 6 σ a 0,4 σ al ajustar el LR" (`INFORME.md:308`) compara dos óptimos que están en el borde de la grilla (GDN en 8·10⁻³, Mamba en 4·10⁻³ sin el 8·10⁻³). Esa brecha está indeterminada, no vale 0,4 σ. El informe marca los bordes, pero el titular del §0 no.
- **M5.** "Init 1/√fan_in" (`INFORME.md:142`): el default de PyTorch es U(±1/√fan_in), con desvío 1/√(3·fan_in). Medido: std·√fan_in = 0,578.
- **M6.** El recorte del log-decaimiento de Mamba en −4 está tanto en la forma por chunks (`mixers.py:151`) como en la referencia (`mixers.py:442`).
  - El selftest prueba consistencia, no fidelidad a Mamba.
  - Al init no actúa (máx |δA| = 0,79).
  - Con δ = 1 cambia la salida un 1,9 % (K5) y anula el gradiente donde actúa.
- **M7.** ¿Son representativos los mezcladores? Los núcleos son correctos (K1–K4). Las simplificaciones (Mamba con expansión 1 y N = 8, Hyena-lite, RetNet sin xPos ni GroupNorm, GLA sin conv) son razonables para un juguete. Pero E4 muestra que un detalle de una línea mueve una arquitectura ~6 σ, más que las brechas del top-4. Para el programa: además de congelar flash-linear-attention, incluir variantes ±conv corta como "vecinos cercanos" y medir la varianza debida a la implementación. Es el punto de "Canon layers": la conv corta mejora a todas las familias [W: arXiv 2512.17351].
- **M8.** No hay versionado del código por corrida. `mixers.py` se editó a las 09:56:11, durante la corrida, que se lanzó a las 09:07. Verifiqué que el código actual reproduce tres corridas (§1.1), así que no detecto impacto. Igual, un programa real necesita el hash del commit en cada fila de `runs.csv`.

---

## 3. Literatura: ¿el piloto agrega algo?

| Pregunta | Evidencia | Estado |
|---|---|---|
| ¿Las sintéticas predicen la perplejidad entre clases? | MAD: correlación fuerte dentro de una clase; entre clases "subject to more noise"; sintéticas con barrido de LR × wd (3×2) y la mejor corrida | [B] |
| | Zoology: los benchmarks de AR que las convoluciones con compuerta "resolvían" no predecían el Pile; MQAR explica el 82 % de la brecha atención–conv | [B] |
| | Pantalla mecanística ICML 2026: ρ = −0,80 en 4 arquitecturas a 150M; "direction preserved at 1B on the two architectures we ran" | [W] |
| | "Tasklets" (arXiv 2611.27607): benchmark de tareas unitarias para mezcladores; el abstract no afirma validez predictiva a escala | [W] |
| ¿MQAR depende del LR? | Recurrentes: ventana de LR "extremely narrow"; comparaciones previas "may have been confounded by suboptimal tuning" (arXiv 2508.19029) | [W] |
| ¿Fidelidad entre escalas? | DataDecide: 150M → 1B, ~80 % de pares correctos, para *datos*, con 3 semillas | [W] |
| | Tay 2022; Narang 2021 | [B] |
| ¿Ruido a escala académica? | A 1.3B/100B las comparaciones están "dominated by noise and randomness" (arXiv 2512.17351) | [W] |
| ¿Cortes tempranos? | El coseno impide entrenar a largos distintos; usar LR constante + enfriamiento (arXiv 2405.18392) | [W] |
| | NAS-Bench-201: la ρ parcial → final llega a 0,6 recién tras algunas épocas (arXiv 2108.08019) | [W, resumen] |
| | Predictores de desempeño en NAS (arXiv 2104.01177) | [B] |
| ¿Ajuste de hiperparámetros como confusor? | Melis 2018; Wen 2025 | [B] |
| ¿Proxies zero-cost frente a #parámetros? | `r1_embudo` §1.1 | [B] |

**¿Qué agrega el piloto?** Reproduce en miniatura cuatro cosas conocidas:
- las sintéticas a presupuesto fijo miden ajuste al LR y velocidad de aprendizaje;
- la relación recall–perplejidad depende del régimen;
- la receta pesa más que la arquitectura;
- S → L con ×2 es trivial.

Lo nuevo es menor pero útil:
- un ensayo en seco, de punta a punta, de las reglas pre-registradas;
- la evidencia de que en un juguete hasta la atención es frágil al LR y a la semilla en MQAR (2 de 9 fallas; 0 de 3 a 10⁻²), cuando la literatura dice que es robusta;
- el cruce Mamba–Hyena en la segunda mitad (I1).

Ninguna de estas cosas es evidencia sobre 350M → 1.3B.

---

## 4. ¿El veredicto se sigue de la evidencia?

| Parte del veredicto | ¿Se sigue? |
|---|---|
| GO a "validar antes de construir" | Sí, pero por la evaluación previa y la literatura, no por el piloto |
| "Con cambios": sintéticas hasta saturar, fracción de semillas, LR por arquitectura, semillas según σ | Sí. E2 y E3 lo refuerzan |
| NO-GO "por ahora" a las etapas baratas como ranker | Como *default* (la carga de la prueba la tiene la etapa), sí. Como inferencia del piloto, no (I2, I4): el informe debería decir "el piloto no informa sobre esto" |
| "El corte temprano fue la etapa más fiel, así que conviene que las etapas baratas sean versiones cortas del pretraining" (§2.4 L6, §3.1.5) | No se sigue (I1). Puede ser cierto (es la apuesta de successive halving), pero el piloto no lo mide: mide el techo de ruido y muestra un cruce en el top-1 |

---

## 5. Cambios concretos al programa

**Fase 0, semanas 0–4, ~1,7–3,2·10³ H100-h [E].**

1. Fijar la métrica y la escala objetivo antes de nada; esto no cambia respecto del informe.
2. Evaluar los checkpoints públicos de BL1 con el panel:
   - bpb en un held-out común;
   - MQAR y phonebook sobre texto;
   - RULER-NIAH;
   - MMLU como probabilidad de la respuesta correcta.

   Antes, confirmar los datos de `mamba-1.3B-100B` y `delta_net-1.3B-100B`.
3. Medir sobre esas referencias públicas:
   - A2: sintéticas a saturación, con barrido de LR por arquitectura y ≥ 5 semillas en tareas con transición de fase, para las 8 familias de fla-hub;
   - A3: escalera 60M–350M con LR por arquitectura, en SlimPajama con la receta de fla;
   - la escalera gratuita de Pile (130M → 2.8B en Mamba, Mamba-2 y Pythia).
4. Replicar 2 checkpoints públicos en el pipeline propio para medir el efecto de codebase y receta (Narang).
5. **Decisión al mes 1**, con umbrales congelados:
   - si A2 no *filtra* sobre las 8 referencias públicas, A2 sale del embudo como ranker sin gastar 1,5·10⁴;
   - si A3 no ordena 1.3B ni 2.7B, igual.

**A4 recortada, meses 1–3.** Entrenar a 1.3B sólo lo que falta en público:
- GDN, RWKV-7 y Mamba-2 en SlimPajama;
- 2 híbridos;
- 4–6 vecinos cercanos, incluidas variantes ±conv corta (M7).

Unas 10–12 arquitecturas, no 20, con:
- WSD y chequeo de LR para las 6 mejores (BL2);
- diseño pareado por orden de datos y varianza de las diferencias pareadas (M3);
- ≥ 2 semillas en los pares cercanos.

**Estadística (pre-registrar):**
- IC de ρ por Fisher-z o la distribución exacta;
- IC por semillas con modelo jerárquico o bootstrap paramétrico, nunca bootstrap de 2 réplicas (I3);
- pares resueltos en proxy **y** objetivo, con t de Student y Holm;
- declarar que los umbrales de "ordena" equivalen a ρ ≳ 0,85 (I4).

**Cortes tempranos.** Con WSD, ramas de enfriamiento al 5, 10 y 25 % del presupuesto. Se evalúan contra el final *en los pares de brecha realista*, y se reporta explícitamente la identidad del top-1 (I1).

**Meses 4–6.**
- Reemplazar o complementar B1 con el eje de tokens (1.3B a 100B frente a 400B) (I6).
- B3, la prueba ciega, se mantiene.
- Presupuestar con margen. Mi estimación, si se sigue el programa completo con sus reglas: 5,4–9,8·10⁴ H100-h acumulados (I5). Con la fase 0 y la A4 recortada, ~3–6·10⁴ [E].

---

## 6. Archivos de la revisión (`revision/`)

| Archivo | Qué es |
|---|---|
| `repro_analyze.py`, `repro_results/` | Re-corrida de `analyze.py` sobre una copia de `runs.csv`; las salidas son idénticas |
| `selftest_original.txt` | Salida de `mixers.py` |
| `kernel_checks.py`, `kernel_checks.txt` | K1–K6: T = 256, fp32, Hyena, RetNet, RoPE, recorte de Mamba, init |
| `reanalisis.py`, `reanalisis.txt` | R1–R9: potencia de ρ, pares resueltos en ambos, bootstrap de semillas, techo test-retest, cruce Mamba–Hyena, ANOVA pareado, saturación, LR, top-4 |
| `extra_runs.py`, `extra_runs.csv`, `extra_runs.log` | E1–E4 (19 corridas) |
| `repro_runs.py`, `repro_runs.csv`, `repro_runs.log` | R0: re-corridas de corridas reportadas con el código actual |
| `final_numbers.py`, `final_numbers.txt` | Combinación del piloto con las corridas nuevas |
| `costs_check.py`, `costs_check.txt` | Re-costeo del programa y de la fase 0 |

Todo corre con `/private/tmp/claude-501/s/407049703035/scratchpad/venv_np2/bin/python`, con `OMP_NUM_THREADS=2` y `TORCH_THREADS=2`.
