# r1 — Evaluación del embudo experimental (100.000 → 10.000 → 1.000 → 100 → 10 → 1)

Foco: la parte experimental de la propuesta. La sección 3 describe el embudo, y lo alimentan B (tareas sintéticas tipo MAD), C (scaling laws automáticas), las ideas 4–6 (scaling laws, MAD, zero-cost proxies), 9 (active learning bayesiano) y 13 (contraejemplos).

**Marcas de evidencia**
- **[V]**: verificado en esta sesión en la fuente primaria (abstract, HTML o PDF del paper, o post original).
- **[V-s]**: verificado sólo con resúmenes de búsqueda o fuentes secundarias concordantes; no leí el texto primario.
- **[M]**: de memoria, no re-verificado en esta sesión.
- **[E]**: estimación propia, con los supuestos explícitos.

---

## 0. Resumen ejecutivo

1. **La forma del embudo es estándar; lo que falta es su validación.** Es *successive halving* o búsqueda multi-fidelidad, y ya hay implementaciones para arquitecturas de LM:
   - MAD (Poli et al. 2024);
   - ASI-Arch (2025): 20M → 340M;
   - Genesys (2025): 14M → 350M.

   La propuesta no da la fidelidad de ninguna etapa, y la literatura tampoco la da para "estructuras matemáticas nuevas", que es justamente el caso que la propuesta quiere cubrir.
2. **El tamaño de la señal es comparable al ruido.** Entre arquitecturas modernas a 340M–1.3B, las diferencias son de ~0,3–0,8 % de la loss y de ~0,4–0,7 puntos de accuracy promedio. Del otro lado:
   - el error de extrapolación de una scaling law va de ~0,7 % (en el mejor caso publicado) a ~4 % (lo "típicamente alcanzable");
   - la variación por semilla llega a ~4 % de la loss, según Choshen et al.

   Con 100 candidatos, la "maldición del ganador" infla la ventaja del mejor en ~2,5σ.
3. **Los proxies zero-cost no ordenan mejor que contar parámetros o FLOPs.** Y en una búsqueda de arquitecturas a tamaño fijo, esa línea base es constante. Sirven como filtro (entrenabilidad, estabilidad, throughput), no como ranker.
4. **Las tareas sintéticas MAD correlacionan sobre todo dentro de una misma clase de arquitecturas.** Entre clases, el mismo paper dice que la correlación es "más ruidosa". El caso documentado de fallo es el associative recall clásico: las convoluciones con gating lo resolvían perfecto y aun así perdían frente a atención en el Pile.
5. **El ranking a escala depende de la métrica.** Perplejidad, recall, MMLU y razonamiento multi-hop no ordenan igual:
   - modelos lineales mejores en perplejidad y peores en recall (Shen et al. 2024);
   - Mamba puro ~15 puntos abajo en MMLU 5-shot a 1,1T tokens (NVIDIA);
   - MiniMax volvió a full attention porque sus híbridos chicos "empataban en los leaderboards" y mostraron déficits en multi-hop a mayor escala.
6. **El cómputo no es el cuello de botella** [E]:
   - el embudo completo cuesta del orden de 10⁵ GPU-horas H100 (rango 10⁵–3·10⁵);
   - el costo se concentra en el pretraining de 7B, que además necesita una línea base con los mismos datos.

   Es alcanzable para un equipo mediano. El cuello de botella es la fidelidad.
7. **Recomendación central:** antes de construir el embudo, medir su fidelidad con 16–20 arquitecturas conocidas contra una escala de referencia de 1.3B/100B tokens, con un subconjunto a 7B. Costo estimado: ~1,5–4·10⁴ H100-h [E].

---

## 1. Fidelidad de cada etapa: ¿se conserva el ranking?

### 1.1 Proxies zero-cost frente a #params y FLOPs (etapa 10⁴)

**NAS-Bench-Suite-Zero** (Krishnakumar, White, Zela, Tu, Safari, Hutter; NeurIPS 2022) [V, PDF leído]
- 13 proxies y 28 tareas.
- Cita del texto: *"several recent works have shown that simple baselines such as 'number of parameters' and 'FLOPS' are competitive with all existing ZC proxies across most settings, and that most ZC proxies do not generalize well across different benchmarks"*.
- En el RQ1, con 1000 arquitecturas al azar por benchmark: *"nwot and flops have the highest rank correlations across all benchmarks"*.
- snip y grasp andan bien en NAS-Bench-201, pero *"on average are outperformed by params and flops on the other benchmarks"*.
- Hay sesgos explícitos. Por ejemplo, synflow tiene correlación 0,57 con el tamaño de la celda: *"favors larger architectures"*.

**White et al., "A Deeper Look at Zero-Cost Proxies for Lightweight NAS"** (ICLR Blog Track 2022) [V]
- *"flops, a simple baseline, was the ZC proxy with the best average rank over all 12 tasks"*; params quedó cerca (rango promedio 4,33).
- Concluye: *"there is no single ZC proxy which performs significantly better than the others"*.
- Sobre synflow: *"somewhat acts as a soft parameter counter"*.
- En algunas tareas (DARTS Darcy Flow) params y flops correlacionan negativamente (−0,23 y −0,20).

**Específico de LMs: LiteTransformerSearch** (Javaheripi et al., NeurIPS 2022) [V-s]
- El número de parámetros del decoder (sin embeddings) es el mejor proxy sin entrenamiento para la perplejidad de Transformers autorregresivos, mejor que los demás proxies zero-cost, en 200 arquitecturas muestreadas.
- Serianni & Kalita (ACL 2023) [V-s] sostienen que el espacio de búsqueda típico de Transformers "no está optimizado" para NAS sin entrenamiento.

**Implicancia para la propuesta** [E]. Para inventar arquitecturas, los candidatos se comparan a parámetros y FLOPs iguales. Ahí la línea base fuerte es constante, y lo que importa es el poder de ranking residual de un proxy a tamaño fijo. Ese poder residual no está documentado para operadores de mezcla de secuencia nuevos (recurrencias, deltas, gates). Además, los proxies tienen sesgos hacia lo grande y lo familiar: se calibraron sobre convoluciones y atención. Podrían descartar justamente las estructuras nuevas.

**Uso defendible:** filtros binarios.
- Que el modelo entrene: sin NaN, gradientes acotados.
- Estabilidad numérica en bf16.
- Throughput medido.
- Propiedades verificadas en Lean (asociatividad del scan, por ejemplo).

No usarlos como ranker entre 10⁴ y 10³.

### 1.2 Tareas sintéticas frente a perplejidad a escala (etapa 10³)

**MAD: "Mechanistic Design and Scaling of Hybrid Architectures"** (Poli et al., ICML 2024) [V, HTML leído]

*Qué afirma.* El abstract dice *"over 500 language models between 70M to 7B parameters"*; el apéndice C dice *"8e6 to 7e9"*, una inconsistencia menor. MAD *"correlate[s] with compute-optimal perplexity"*. La introducción habla de correlación de *rango*; el Finding 9 dice *"Aggregate MAD scores are linearly correlated with compute-optimal perplexity at scale for all compute budgets"* (apéndice B.8).

*Dónde y con qué se mostró.* La figura principal (5.1) es **a 2e19 FLOPs** (~400M parámetros compute-optimal [E]), sobre **variantes de Hyena** diseñadas con el propio pipeline.

*Entre clases.* El paper dice: *"particularly strong correlation for models in the same architecture class"* y *"Correlation across different architecture classes, although present […], is subject to more noise."*

*El número.* **No encontré un coeficiente de correlación numérico en el texto**; puede estar sólo en las figuras. La frase de la propuesta ("encontraron correlaciones") es correcta pero no dice cuánto.

*Protocolo sintético:*
- 2 bloques, 4 capas, ancho 128.
- AdamW, 200 épocas.
- Barrido de LR {1e-4, 5e-4, 1e-3} × weight decay {0; 0,1}, quedándose con la mejor corrida.
- 6 tareas (recall en contexto, recall ruidoso, recall difuso, copia selectiva, compresión, memorización), cada una con varias dificultades (longitud, vocabulario, tamaño del entrenamiento).
- Estado normalizado a 4.096.

*Protocolo de escalamiento:*
- Grupos IsoFLOP de 4e18 a 2e21 FLOPs, en el Pile.
- **El LR no se ajustó por arquitectura**: se interpoló de configuraciones comunes, con relación inversa al tamaño (9,77e-4 a 8M; 2,0e-4 a 7B).

*Limitaciones que reconocen los autores:*
- MAD *"relies on extrapolating performance from smaller (e.g., 2-block) models to deeper models"*.
- *"has not yet been applied to sophisticated topologies"*.
- Puede requerir ajustes *"to minimize the impact of spurious hyperparameters"*.
- La tarea de memorización casi no varía entre arquitecturas.

**Zoology** (Arora et al. 2023) [V, abstract]
- 17 modelos de atención y de convolución con gating.
- Las convoluciones con gating rinden hasta 2,1 puntos de perplejidad menos en el Pile.
- **El 82 % de la brecha** se explica por recall asociativo.
- Un modelo de atención de 70M supera a uno de convolución con gating de 1,4B en recall asociativo.

*Dato crucial para la idea B:* el abstract recuerda que trabajos previos mostraban que las convoluciones con gating **resolvían perfectamente** las pruebas sintéticas de associative recall. Ésa es la brecha entre lo sintético y el lenguaje real que motivó MQAR. Es un caso documentado de una tarea sintética que validó algo que no se sostuvo en LM real.

**Tareas derivadas de teoría** [V-s]
- Delétang et al., "Neural Networks and the Chomsky Hierarchy" (ICLR 2023): 20.910 modelos y 15 tareas. La jerarquía predice dónde falla la generalización fuera de distribución.
- Merrill, Petty y Sabharwal, "The Illusion of State in SSMs" (ICML 2024): los SSM tipo Mamba están en TC⁰ y no resuelven composición de permutaciones.

Estas tareas **discriminan** muy bien, pero no hay evidencia de que **predigan** la calidad del LM. Los Transformers también fallan en state tracking y dominan igual.

**Juicio** [E]. La fidelidad es moderada dentro de una familia conocida y desconocida fuera de ella. Para "leyes de estado nuevas", la validez del suite sintético es por construcción una extrapolación fuera de distribución.

### 1.3 De escala chica a escala grande (etapas 10² → 10 → 1)

**Tay et al. 2022, "Scaling Laws vs Model Architectures"** [V, abstract y HTML]
- *Diseño:* 10 arquitecturas encoder-decoder (estilo T5), de ~15M a ~30B parámetros.
- *Hallazgo principal:* *"the best performing model can fluctuate at different scales"*; *"the best model for every scale and compute region might be different"*.
- *Escalan mal:*
  - Performer: +2,7 % de mejora en perplejidad de base a large, contra +8,4 % del Transformer;
  - ALBERT escala negativamente (GLUE 73,7 → 62,9);
  - MLP-Mixer.
- *Divergencia entre pretraining y downstream:* Funnel Transformer está bien en la perplejidad de pretraining pero mal en downstream (GLUE 79,8 contra 86,4). En palabras del paper: *"upstream pre-training perplexity might not correlate well with downstream transfer"*.
- *Cuantificación:* los cambios de ranking se describen cualitativamente; no hay un estadístico de inversión.

**Narang et al. 2021, "Do Transformer Modifications Transfer…"** [V, PDF leído]
- *"most modifications do not meaningfully improve performance"*.
- Las que ayudaron fueron cambios menores (activaciones, normalización), cambios que agregan parámetros o FLOPs, o cambios *"originally invented in the Mesh TensorFlow codebase that we use"*.
- Los hiperparámetros se mantuvieron fijos a propósito.
- Caso Universal Transformer: 25 barridos de configuración; sólo 2 mejoraron, de 2,40 a 2,265, y **no igualaron al Transformer** (2,182).
- La correlación entre perplejidad y tarea es *"surprisingly weak"*: Spearman 0,87 en SuperGLUE, 0,80 en XSum y 0,69 en WebQuestions.

**DataDecide** (Magnusson et al., ICML 2025) [V, abstract]. Es sobre datos, no arquitecturas, pero es la mejor medición publicada de fidelidad de ranking entre escalas en LMs.
- El ranking a 150M predice el mejor a 1B en **~80 % de las comparaciones de a pares**.
- *"No scaling law methods among 8 baselines exceed the compute-decision frontier of single-scale predictions"*.
- Las métricas de verosimilitud continua hacen predecibles MMLU, ARC y otras.

Si para datos el techo es ~80 % de pares correctos, no hay razón para esperar más con arquitecturas nuevas [E].

**NVIDIA, "An Empirical Study of Mamba-based LMs"** (2024) [V-s]
- Modelos de 8B con los mismos datos, hasta 3,5T tokens.
- Mamba y Mamba-2 puros quedan atrás en copia y en aprendizaje en contexto: MMLU 5-shot ~15 puntos abajo a 1,1T tokens, con una brecha que se achica al entrenar más; también Phonebook.
- El híbrido (43 % Mamba-2, 7 % atención) supera al Transformer en las 12 tareas (+2,65 en promedio).
- Lección: **el ranking a escala depende de la métrica y de los tokens.**

**Shen et al. 2024, "Scaling Laws for Linear Complexity LMs"** [V-s]
- TNL, HGRN2 y cosFormer2 contra LLaMA, de 70M a 7B, con 300B tokens.
- Los lineales son *mejores* en perplejidad y en razonamiento de sentido común, y *peores* en recuperación.
- La forma del modelo (aspect ratio) y la longitud de contexto afectan la capacidad de los lineales.

### 1.4 Inversiones documentadas

| Caso | Qué se invirtió | Fuente |
|---|---|---|
| MiniMax M1 → M2 | Los híbridos Lightning+full "empataban" con full attention a escala chica y en leaderboards; a mayor escala, *"clear deficits in complex, multi-hop reasoning tasks"*. Con ventana deslizante, la calidad cae al crecer el contexto. Dicen: *"the real bottleneck is the limitations of evaluation"*. También: infraestructura limitada por memoria y *"Linear attention is currently far more sensitive to numerical precision"*. No lo descartan para el futuro. | Post "Why Did M2 End Up as a Full Attention Model?" [V] |
| Contrapunto: Kimi Linear | Afirman que el híbrido KDA:MLA 3:1 supera a full MLA con *"identical training recipe"* a 1,4T tokens. Es autorreportado. | arXiv 2510.26692 [V-s] |
| Mamba puro frente a Transformer a 8B | Paridad o mejora en perplejidad y tareas estándar; −15 puntos en MMLU 5-shot a 1,1T tokens. | NVIDIA 2024 [V-s] |
| Performer, ALBERT, MLP-Mixer, Funnel | Competitivos chicos o en pretraining; peores al escalar o en downstream. | Tay et al. [V] |
| Convoluciones con gating en recall asociativo | Resuelven la prueba sintética y pierden en el Pile. | Zoology [V] |
| Universal Transformer | "Mejor" en su paper; no iguala al vanilla en otro codebase, ni con 25 barridos. | Narang et al. [V] |
| Optimizadores (análogo metodológico) | Mejoras declaradas de "2×" que se reducen a ≤1,4× contra AdamW bien ajustado, y a ~1,1× a 1,2B. | Wen et al. 2025 [V-s] |

Que MiniMax (en contra) y Kimi (a favor) lleguen a conclusiones opuestas con experimentos de más de 1T tokens muestra algo más: **ni la etapa "1" del embudo cierra la pregunta si no se fija antes la métrica.** La métrica puede ser perplejidad, recall, multi-hop o comportamiento tras RL.

### 1.5 Precedentes directos de embudos automáticos (la mejor evidencia sobre qué rinde)

**ASI-Arch** ("AlphaGo Moment for Model Architecture Discovery", arXiv 2507.18074) [V, HTML]

*El embudo:*

| Etapa | Escala | Corridas | Cómputo |
|---|---|---|---|
| Exploración | 20M parámetros, 1B tokens | 1.773 | ~10.000 GPU-h |
| Verificación | 340M, 1B tokens | ~400 | ~10.000 GPU-h |
| Final | 340M, 15B tokens | top 5 | — |

- En la exploración, los benchmarks se muestrearon con 500 ejemplos.
- 1.350 de los 1.773 "superaban a DeltaNet". Eso sugiere un filtro poco selectivo, o ruido.

*Resultado (340M / 15B tokens):*

| Modelo | Wiki ppl | Acc. promedio |
|---|---|---|
| PathGateFusionNet (mejor) | 26,76 | 48,51 |
| Mamba2 | 27,08 | 47,84 |
| Gated DeltaNet | 27,62 | 47,32 |

- Ventaja del mejor sobre Mamba2: **+0,67 puntos**.
- No hay validación ≥1B en el texto que leí.

*Ruido* [E]. Con 500 ejemplos, el error estándar binomial por tarea es ≈2,2 puntos. El ruido de la exploración es mucho mayor que las diferencias que se buscan.

*Costo* [E, calibración]. 10.000 GPU-h en 1.773 corridas de 20M/1B tokens dan ~5,6 GPU-h por corrida. El costo ideal (6ND al 40 % de MFU) sería ~0,08 GPU-h: un **sobrecosto de ~70×**, que incluye evaluación, depuración y kernels no optimizados. En 340M/1B tokens, el sobrecosto es ~18×.

**Genesys** ("Language Modeling by Language Models", NeurIPS 2025) [V, HTML]
- 1.162 diseños, 1.062 verificados.
- Escalera de 1.000 modelos de 14M (0,7B tokens) a 5 modelos de 350M (50B tokens).
- Mejor diseño a 350M: **61,81 contra 61,78 de GPT** (**+0,03**; Mamba2: 61,45).
- No encontré un análisis de correlación entre la aptitud a 14M y el resultado a 350M: la escalera la *supone*, citando scaling laws.

**STAR** (Liquid AI, ICLR 2025) [V-s]
- Búsqueda evolutiva sobre "genomas" de sistemas lineales de entrada variable.
- El abstract dice que mejora sobre Transformers y striped hybrids en calidad, tamaño y caché.
- No verifiqué en el texto primario las cifras a 1B.

**Jet-Nemotron / PostNAS** (NVIDIA, NeurIPS 2025) [V-s]
- Parte de un modelo de full attention preentrenado, congela las MLP y busca dónde ubicar la atención completa y qué bloque lineal usar.
- Reduce el costo de búsqueda de forma drástica.
- Es una alternativa realista a la etapa "10² pretrainings desde cero" para ideas que reemplazan la mezcla de secuencia.

**Lectura** [E]. Los dos embudos automáticos documentados (ASI-Arch y Genesys) reportan ganancias de 0,03 a 0,7 puntos a ≤350M. Eso es del orden del ruido de semilla y de evaluación, y ninguno validó a ≥1B. Es la línea base empírica contra la que debería medirse la propuesta.

### 1.6 Tamaño de la señal frente al ruido (núcleo cuantitativo)

| Magnitud | Valor | Fuente |
|---|---|---|
| Diferencia GDN frente a Mamba2 (1.3B / 100B tokens) | Wiki ppl 16,42 contra 16,56 → **0,0085 nats ≈ 0,3 % de la loss**; acc. 55,32 contra 54,89 | GDN (arXiv 2412.06464) [V]; cálculo [E] |
| Diferencia mejor ASI-Arch frente a Mamba2 (340M / 15B) | 0,027 nats ≈ 0,8 % de la loss; +0,67 de acc. | [V] + [E] |
| Error de extrapolación de la loss, mejor caso | 0,7 % relativo (1,4B/900B y 6,9B/138B, con 300× menos cómputo) | Gadre et al. 2024 [V] |
| Error "típicamente alcanzable" | ARE ~4 %; hasta 20 % todavía distingue algunas decisiones | Choshen et al. 2024/25 [V] |
| Variación por semilla | *"up to 4%"* de la loss; ~3,5 % entre reinicios | Choshen et al. [V] |
| Tareas downstream individuales | HellaSwag: 25,7 % de error relativo (hasta ~80 % con otros datos); LAMBADA 14 % | Gadre et al. [V] |
| Escalera OLMo (1 % del cómputo) | 4 tareas dentro de 2 puntos; otras 4 con 6,9 puntos de error medio | Bhagia et al. [V-s] |
| Tareas con escalamiento predecible | **39 %** (18 de 46) | Lourie et al. 2025 [V-s] |
| Maldición del ganador | E[máx] de n normales: 1,55σ (n=10), 2,52σ (n=100), 3,24σ (n=1000) | Simulación [E] |

**Consecuencia** [E]. Las diferencias entre arquitecturas competitivas (~0,3–1 % de la loss) están por debajo o al nivel del error de extrapolación y del ruido de semilla. Si el ruido por semilla en accuracy promedio a 350M ronda ~0,3 puntos (supuesto), el ganador de 100 candidatos equivalentes mostraría ~+0,75 puntos espurios. Eso es casi exactamente la ventaja reportada por ASI-Arch.

Un matiz a favor: cuando se extrapolan dos arquitecturas con el mismo protocolo, parte del error sistemático se cancela, así que la *diferencia* se predice mejor que el nivel absoluto. Pero si las arquitecturas difieren en el exponente, que es lo que la idea C quiere capturar, ese error no se cancela.

---

## 2. Confusores

### 2.1 Hiperparámetros

- **Melis, Dyer y Blunsom (ICLR 2018)** [V-s]. Con ajuste de hiperparámetros a gran escala, *"LSTMs with proper regularisation beat newer models"*, entre ellos la celda encontrada por NAS (Zoph & Le). Es el antecedente más directo de que un "descubrimiento" de arquitectura puede ser un artefacto del ajuste de hiperparámetros.
- **Yang, Esperança y Carlucci, "NAS evaluation is frustratingly hard" (ICLR 2020)** [V-s]. Ocho métodos de NAS rinden cerca de la arquitectura *promedio* de su espacio. Más de 200 arquitecturas al azar del espacio DARTS quedan dentro de ~1 punto en CIFAR-10. El protocolo de entrenamiento pesa más que la arquitectura.
- **Narang et al.** [V]: hiperparámetros fijos (es decir, sesgo a favor del codebase propio), y el caso Universal Transformer (§1.3).
- **Wen et al. 2025, "Fantastic Pretraining Optimizers…"** [V-s]:
  - con ajuste por método (descenso por coordenadas), las mejoras pasan de 1,4× a 0,1B a ~1,1× a 1,2B;
  - *"many reported speedups of 2x simply reflect a weak baseline"*.
- **Porian et al. 2024, "Resolving Discrepancies in Compute-Optimal Scaling"** [V-s]. La discrepancia entre Kaplan y Chinchilla se explica por el conteo de FLOPs de la última capa, la duración del warmup y el ajuste de LR, batch y β2 según la escala. Es decir, **los hiperparámetros cambian hasta los exponentes ajustados.** Ajustar L = f(N, D, 𝒜) por arquitectura con una receta fija confunde arquitectura con receta.
- **Wortsman et al. 2023 (ICLR 2024)** [V-s]. Las inestabilidades de modelos grandes se reproducen en modelos chicos con LR alto. La sensibilidad al LR depende de la escala y de mitigaciones como qk-layernorm, z-loss y el épsilon de AdamW.

### 2.2 μP y operadores nuevos

- μP / μTransfer (Tensor Programs V, 2022) [M] permite ajustar en ancho chico y transferir en Transformers estándar.
- **Pero falla para SSM**: Vankadara et al. (NeurIPS 2024) [V-s] muestran que μP y las condiciones espectrales *no* garantizan aprendizaje de features en Mamba, y derivan µP-SSM.
- **Gated DeltaNet necesitó su propia derivación** ("Unlocking Feature Learning in Gated Delta Networks at Scale", arXiv 2606.04048) [V]: *"standard parametrization fails to transfer"*.
- **Implicancia** [E]. En un sistema que inventa operadores, la transferencia de hiperparámetros es un problema por operador. Sin una parametrización derivada para cada candidato, una receta compartida favorece a las arquitecturas parecidas a aquélla para la que se ajustó. Aquí el "motor matemático" de la propuesta podría aportar algo concreto: la propagación de escalas por coordenada es un cálculo simbólico, automatizable y verificable.

### 2.3 Tokenización, datos, contexto y kernels

- **Tokenización** [E/M]. La perplejidad no es comparable entre tokenizadores. Hay que fijar un tokenizador y reportar bits por byte. Los modelos a nivel de byte interactúan con la arquitectura (por ejemplo, MambaByte [M]).
- **Datos** [E]. La brecha de Zoology viene del recall de n-gramas repetidos, y su tamaño depende de cuánto contexto reutilizable tienen los datos (código, documentos largos). Cambiar la mezcla de datos puede reordenar arquitecturas.
- **Longitud de contexto y forma del modelo**: para los modelos lineales importan (Shen et al. [V-s]). Comparar a 2k y extrapolar a 32k–128k no es neutral.
- **Kernels**:
  - MiniMax [V]: *"many linear architectures are memory-bound even during training"*.
  - A FLOPs iguales y a tiempo de reloj igual, los rankings pueden diferir.
  - Una operación nueva sin kernel optimizado puede tener 5–20× peor throughput [E]. Eso no afecta la loss a FLOPs fijos, pero sí el costo de cada etapa y la viabilidad final.

### 2.4 Qué protocolos usan los labs serios

| Trabajo | Escalas y tokens | Datos y tokenizador | Hiperparámetros |
|---|---|---|---|
| MAD (2024) [V] | IsoFLOP 4e18–2e21; más de 500 modelos | Pile | LR interpolado por tamaño, **igual para todas las arquitecturas**; sintéticas con barrido 3×2 y la mejor corrida |
| Mamba (2023) [V] | 125M/2,5B; 350M/7B; 760M/15B; 1.3B/26B (Chinchilla) | Pile, tokenizador GPT-2 | LR de GPT-3 o "receta mejorada" con 5× el LR de GPT-3, **compartida** por Transformer++, Mamba, RetNet y H3++; sin barrido por arquitectura |
| DeltaNet (2024) [V] | 1.3B/100B (también 340M/15B [M]) | SlimPajama [M] | Receta compartida [M] |
| Gated DeltaNet (2024) [V] | 400M y 1.3B/100B | FineWeb-Edu, tokenizador Llama2 (32k), contexto 4k | **LR 4e-4 compartido**, cosine, warmup de 1B tokens, batch de 0,5M |
| ASI-Arch [V] | 20M/1B → 340M/1B → 340M/15B | — | Receta fija; benchmarks de 500 ejemplos en la exploración |
| NVIDIA Mamba (2024) [V-s] | 8B, hasta 3,5T tokens, mismos datos | Propios | — |
| Wen et al. (optimizadores) [V-s] | 130M–1.2B, hasta 8× Chinchilla | — | **Ajuste por método** por coordenadas, y extrapolación a 1.2B |

**Patrón:** los papers de arquitectura usan una receta *compartida* y *no* ajustan el LR por arquitectura. Es razonable entre variantes cercanas, que probablemente comparten el óptimo. Es arriesgado para operadores realmente nuevos. La validación estándar de la línea flash-linear-attention es 340M/15B y 1.3B/100B, con una sola semilla.

### 2.5 Protocolo "justo" recomendado (sin ajustar todo) [E]

1. Mismo tokenizador, datos, longitud de contexto, schedule y presupuesto de tokens. Igualar **parámetros sin embedding y FLOPs por token** (reportar ambos).
2. Barrido de LR por arquitectura sólo en la escala chica: 4 puntos espaciados ×2, verificando que el óptimo sea interior. En las escalas mayores, transferir con una regla de escalado del LR (μP derivado si existe; si no, ley de potencia del LR ajustada en 2–3 tamaños, como en Porian).
3. ≥2–3 semillas para los candidatos cuya diferencia con el segundo sea menor a 3σ.
4. Bits por byte en held-out como métrica primaria. Además:
   - un panel de capacidades: MQAR o phonebook a escala, RULER o needle, MMLU 5-shot como prueba de aprendizaje en contexto;
   - métricas continuas, que son más predecibles a escala chica (DataDecide [V]; Heineman et al., "Signal and Noise", 2025 [V-s]).
5. La línea base (Transformer++ con qk-norm, más un híbrido GDN 3:1) entrenada en el mismo pipeline y con el mismo esfuerzo de ajuste que el candidato.

---

## 3. Scaling laws automáticas (idea C, idea 4)

### 3.1 Qué tan bien extrapolan hoy

- **Gadre et al. 2024 (ICLR 2025)** [V]:
  - con 104 modelos de 0,011B a 6,9B, predicen la loss de 1,4B/900B tokens y de 6,9B/138B con **0,7 %** de error relativo, usando experimentos con 300× menos cómputo;
  - el error promedio downstream a 6,9B es ~1 punto;
  - las tareas individuales son *"significantly more noisy"*;
  - si se saca el modelo de 1,4B del ajuste, el error sube de 0,05 % a 10,6 %;
  - con poco entrenamiento (M=5) la extrapolación *"becomes unreliable"*.
- **Choshen et al., "A Hitchhiker's Guide to Scaling Law Estimation" (ICML 2025)** [V]:
  - más de 1.000 leyes ajustadas sobre ~485 modelos publicados;
  - el mejor ARE suele ser ~4 %, y la semilla sola mueve la loss hasta 4 %;
  - recomiendan ≥5 modelos de tamaños distintos, usar checkpoints intermedios y descartar los primeros ~10B tokens;
  - la extrapolación de OPT a 175B tuvo errores de 15–37 %;
  - *3 componentes principales explican el 99,49 % de la varianza* de los 5 parámetros de la ley: las leyes tienen pocos grados de libertad efectivos.
- **Bhagia et al. 2024 (OLMo, escaleras de modelos)** [V-s]: con 1 % del cómputo, 4 de 8 tareas quedan dentro de 2 puntos a 7B y 13B; las otras 4 tienen 6,9 puntos de error medio.
- **Lourie et al. 2025** [V-s]: sólo el **39 %** de 46 tareas escala de forma predecible; *"seemingly benign changes to the experimental setting can completely change the scaling behavior"*.
- **DataDecide** [V]: ningún método de scaling law (de 8) supera al ranking a una sola escala chica.

### 3.2 Benchmarks de descubrimiento de leyes

- **"Can Language Models Discover Scaling Laws?"** (arXiv 2507.21184, ICLR 2026) [V, abstract y página del proyecto]:
  - más de 5.000 experimentos y 8 tareas: paralelismo, vocabulario, SFT, mezcla de dominios, MoE, datos limitados, LR y batch, forma de U;
  - SLDAgent, un agente evolutivo, supera a las leyes humanas en R² de extrapolación. Por ejemplo, en LR y batch la ley humana tiene R² = −0,08 y SLDAgent 0,85;
  - **ninguna tarea tiene la arquitectura como variable** (MoE es lo más cercano).
- **"SLDBench v2: Active Scaling Law Discovery"** (arXiv 2610.16297) [V, abstract]:
  - 127 escenarios y 3,37M registros; 30 tareas difíciles (las que tienen R² ≤ 0,8 con ley de potencia);
  - cuando el agente debe **elegir qué experimentos comprar**, la mediana de R² cae de 0,72–0,75 a **0,24–0,57**, y el error crece 1,5–4,7×;
  - los agentes gastan 8–44 % del costo total del conjunto;
  - *"Experimental planning thus remains a key open challenge"*.

  La propuesta cita este resultado correctamente.
- **SL² ("Spend Less, Fit Better", arXiv 2604.22753)** [V, abstract]. Un método de diseño experimental con incertidumbre (no un agente LLM) se acerca al ajuste con el conjunto completo usando ~10 % del presupuesto. Es el antecedente correcto para la idea 9: diseño óptimo clásico, no "un LLM que decide".

### 3.3 ¿Es realista ajustar L = f(N, D, C, 𝒜) con 𝒜 como estructura matemática? [E]

**Hoy, no como regresión general sobre 𝒜.** Habría que aprender un mapa de estructuras a 5 parámetros con, a lo sumo, decenas de arquitecturas con curva completa. Es un problema muy subdeterminado. Ningún benchmark publicado lo intenta.

**Versión realista.** Modelar cada arquitectura como un **multiplicador de cómputo efectivo** k(𝒜) relativo a una línea base fija, más, si hace falta, un cambio de exponente. La pregunta falsable es si k(𝒜) se mantiene constante entre 100M y 1B. Tay et al. dicen que a veces no.

**Requisitos:**
- k(𝒜) tiene que ajustarse con barras de error (bootstrap sobre semillas y tamaños);
- con R² ~0,7–0,9 no se resuelven diferencias de 0,3–1 % en la loss;
- 𝒜 puede entrar como un vector de pocas propiedades (tamaño de estado, tipo de mezcla, rango de la transición, presencia de atención global). La observación de Choshen sobre los 3 componentes principales sugiere que el espacio efectivo es chico.

---

## 4. Aritmética del embudo [E]

**Supuestos:**
- H100 SXM con 989 TFLOP/s densos en BF16 [M].
- MFU del 40 % para arquitecturas con kernels buenos y del 15–25 % para operadores nuevos sin kernel optimizado.
- Costo de entrenamiento ≈ 6ND FLOPs (más ~10 % de atención); 1 GPU-h al 40 % equivale a 1,42e18 FLOPs.
- Calibración empírica: en ASI-Arch, el pipeline automático costó **18–70×** la cuenta ideal (§1.5).

| Etapa | Supuestos de tamaño | GPU-h ideales | Rango realista | Comentario |
|---|---|---|---|---|
| 10⁵ análisis estático | FLOPs y memoria simbólicos, chequeos en Lean, compilación | ~0 GPU | 0–10³ (si se microbenchmarkea el throughput a 1–2 min por candidato) | Domina la CPU y el tiempo de inferencia del LLM agente (ver nota) |
| 10⁴ proxies | 1 minibatch al inicializar, configuración de ~100M, 10–60 s | 30–170 | ~10² | Despreciable |
| 10³ sintéticas (protocolo MAD completo) | ~6 tareas × ~8 dificultades × 6 hiperparámetros ≈ 300 corridas por arquitectura; modelos de 4 capas y ancho 128; 200 épocas ≈ 20k pasos, 2–10 min por corrida | 3–25 por arquitectura → 3·10³–2,5·10⁴ | **~10⁴** | Contraintuitivo: puede costar tanto como la etapa siguiente, porque las corridas chicas usan mal la GPU |
| 10² pretrainings chicos | 125M/2,5B: 1,3 GPU-h; 350M/7B: 10,3 GPU-h. ×4 de barrido de LR; 2 semillas extra para el top 10 | 125M: ~6·10²; 350M: ~4·10³ | **10³–4·10⁴** (con sobrecosto 3–10×) | Sin barrido de LR la etapa es más barata y menos fiable |
| 10 curvas de scaling | 6 tamaños (60M–1B) × 20 tokens/parámetro ≈ 2,3e20 FLOPs ≈ **160 GPU-h por curva** (255 al 25 %); ×3 de LR o μP; +2 curvas de línea base | ~6·10³ | **5·10³–5·10⁴** | Si se usan IsoFLOP (3 presupuestos por tamaño), ×3 |
| 1 pretraining grande | 7B: 1T tokens ≈ 4,2e22 FLOPs ≈ **3·10⁴ GPU-h**; 2T ≈ 6·10⁴. Al 25 % de MFU: 4,7–9,4·10⁴. **Más la línea base con los mismos datos (×2)** | 6·10⁴–1,2·10⁵ | **6·10⁴–2·10⁵** | Contraste: Llama 2 7B = 184.320 A100-h para 2T [M] (≈ 6–9·10⁴ H100-h) |
| **Total de una pasada** | | **~10⁵** | **10⁵–3·10⁵** | A US$2–3 por H100-h [E]: **≈ US$0,2–0,9M** |

**Dónde se concentra.** En GPU-horas, ≥50 % va al pretraining grande si se hace con línea base, como corresponde. Pero hay tres costos que la tabla no muestra:
1. **Iteraciones.** El embudo es un bucle: la propuesta prevé retroalimentación al agente. ASI-Arch hizo 1.773 experimentos. Las etapas medias se multiplican por el número de vueltas, así que en un programa de varios meses es probable que dominen las etapas de 10² y 10.
2. **Ingeniería de kernels.** Cada operador que llega a la etapa de 10² necesita un kernel razonable para no multiplicar ×5–20 el costo. Eso son semanas-persona por familia, salvo que la idea E/12 (generar kernels automáticamente) funcione.
3. **Inferencia del agente LLM.** Generar, depurar y revisar 10⁵ candidatos, a ~10⁴–10⁵ tokens cada uno, son 10⁹–10¹⁰ tokens de un modelo de frontera. Del orden de 10⁴–10⁵ US$ [E, muy incierto].

**¿Es alcanzable?** [E]
- **Equipo mediano** (acceso a ~256–512 H100): sí. Una pasada completa entra en 1–2 meses de cluster.
- **Equipo chico** (8–32 GPUs):
  - las etapas hasta "10 curvas" entran en ~1 mes con 32 GPUs;
  - un 7B a 1T tokens más su línea base lleva ~3 meses con 32 H100 al 40 % de MFU.

  Es factible pero lento, y deja poco margen para iterar.

El cómputo no es la restricción dura: lo es la fidelidad de cada corte.

---

## 5. Idea 13 (contraejemplos), "la IA inventa experimentos sintéticos" e idea 9

### 5.1 Antecedentes

- **Diseño experimental para discriminar modelos**: Box & Hill (1967) y el diseño adaptativo para discriminación (Cavagnaro et al. 2010) [M]. Es la teoría correcta: elegir el experimento que maximiza la divergencia esperada entre las predicciones de los modelos rivales.
- **MAD competition (Maximum Discrepancy)**, Wang, Chen, Wang y Ma (ICLR 2020) [V-s]:
  - selecciona adaptativamente, de un corpus grande, los ejemplos donde dos clasificadores más discrepan;
  - distingue modelos con accuracy casi idéntica en ImageNet;
  - viene de la psicofísica ("maximum differentiation", Wang & Simoncelli 2008 [M]).
- **AutoBencher** (Li et al., ICLR 2025) [V-s]: construcción de benchmarks como optimización de dificultad, saliencia, **separabilidad** y novedad; logra 22 % más errores que los benchmarks existentes.
- **Benchmarks adversariales** (Dynabench, ANLI) [M] y **evaluaciones escritas por modelos** (Perez et al. 2022) [M].
- **Tareas derivadas de la teoría de la computación**: la jerarquía de Chomsky y el state tracking en TC⁰ frente a NC¹ [V-s]; los autovalores negativos en RNN lineales (Grazzi et al.) [M]. Es la versión con contenido matemático real de la idea 13: el contraejemplo se deriva de un teorema de expresividad, no de prueba y error.
- **CEGIS** (síntesis guiada por contraejemplos) [M] supone una especificación formal. En arquitectura no la hay: un "contraejemplo" sólo puede serlo de una afirmación de capacidad (por ejemplo, "resuelve MQAR con estado d").

### 5.2 Riesgos

1. **Discriminar no es predecir.** Una tarea construida para separar A de B siempre encuentra alguna diferencia. Que esa diferencia importe para la loss o el downstream a escala es otra pregunta. Los Transformers fallan en S5 y dominan igual. Cada tarea nueva debería pasar la misma validación que MAD (§6) antes de pesar en la selección.
2. **Precedente de Goodhart con tareas sintéticas**: el associative recall clásico, resuelto por convoluciones con gating que perdían en LM (Zoology [V]). Optimizar contra un suite sintético produce arquitecturas especializadas en el suite.
3. **Sobreajuste adaptativo y comparaciones múltiples.** Si el agente genera tareas hasta encontrar una que "distinga", por azar encontrará alguna. Hacen falta tres cosas:
   - familias de tareas de validación que el agente no vea;
   - preregistrar la regla de decisión;
   - corregir por el número de tareas probadas.
4. **El LLM como juez dentro de la función de aptitud** (ASI-Arch mezcla accuracy con una nota de "calidad arquitectónica" puesta por un LLM [V-s, crítica secundaria]): introduce incentivos a la persuasión, no al rendimiento.
5. **Tareas chicas, modelos chicos.** La advertencia de MAD [V]: se extrapola de modelos de 2 bloques. Una tarea que sólo distingue a profundidad 4 puede desaparecer a profundidad 24.
6. **Idea 9 (active learning bayesiano)**:
   - "información por dólar" requiere un surrogate calibrado sobre el espacio de arquitecturas;
   - para estructuras nuevas, el prior es pobre;
   - la evidencia más directa (SLDBench v2 [V]) muestra que la planificación activa por agentes **empeora** la extrapolación (mediana de R² de 0,72–0,75 a 0,24–0,57);
   - los métodos clásicos de diseño (SL² [V]) sí ahorran ~90 %, pero en espacios de baja dimensión (N, D, LR);
   - en NAS, la búsqueda al azar es una línea base difícil de batir (Yang et al. 2020 [V-s]).

   Recomendación: usar el diseño bayesiano para *ubicar los puntos de la curva de scaling*, no para elegir arquitecturas en un espacio abierto.

---

## 6. Experimento de validación del embudo (hacerlo primero) [E]

**Objetivo.** Medir, para cada etapa, cuánto se conserva el ranking contra una referencia a escala, *con el mismo pipeline* que usaría el sistema.

**Conjunto de 16–20 arquitecturas**, en cuatro grupos:
- *Clases distintas*: Transformer++ (con y sin qk-norm), Mamba, Mamba-2, GLA, RetNet, DeltaNet, Gated DeltaNet, Hyena, RWKV (alguna versión reciente), Based.
- *Híbridos*: GDN + atención 3:1, Samba o SWA + SSM.
- *Controles negativos conocidos*: Performer, un modelo con parámetros compartidos tipo ALBERT.
- *4–6 "vecinos cercanos"*: variantes de gating o normalización de GDN. Emulan el régimen real de búsqueda, donde las diferencias son chicas y la fidelidad es más difícil.

**Referencia:**
- **1.3B / 100B tokens** para todas: ≈550 H100-h al 40 % y ~900 al 25 % → **~1–1,5·10⁴ GPU-h**.
- 2 semillas para las 6 mejores (+~5·10³).
- **7B / 150B tokens** para 3–4 arquitecturas: ≈4,4–7·10³ GPU-h cada una → **1,5–2,5·10⁴**. Sirve para ver si el ranking a 1.3B se sostiene a 7B.

**Etapas a medir** (baratas frente a la referencia):
- proxies zero-cost a parámetros iguales: ~0;
- suite MAD completo: ~20 × 10 = 2·10²;
- 125M/2,5B y 350M/7B con barrido de 4 LR: ~1,5·10³;
- curvas de 60M a 350M extrapoladas a 1.3B y a 7B: ~10³;
- estudio de ruido: 5 semillas de 2 arquitecturas a 125M y 350M, para estimar σ: ~2·10².

**Métricas:**
- **Precisión de a pares** (% de pares bien ordenados, como en DataDecide), en función del tamaño de la brecha real.
- **Recall@k de cada corte**: ¿el top 3 real sobrevive a un corte de 10×? Es lo que importa en un embudo, más que la correlación global.
- Spearman y Kendall con IC por bootstrap. Ojo: con n=15 y ρ=0,7, el IC 95 % es ≈[0,29; 0,89], así que n chico no alcanza para conclusiones finas; con n=20, [0,37; 0,87].
- Calibración de la brecha predicha frente a la observada (para la etapa de scaling laws).
- Todo separado por métrica: bits por byte, recall (MQAR, phonebook, RULER) y MMLU 5-shot.

**Criterio de aprobación** (a fijar antes): una etapa se usa para *ordenar* sólo si cumple las dos condiciones siguientes. Si no, se degrada a filtro o se elimina.
- precisión de a pares ≥85 % para brechas reales ≥0,5 % de la loss;
- recall@3 ≥0,9 en un corte de 10×.

**Costo total: ~1,5–4·10⁴ H100-h** (≈ US$40–120k [E]).

**Variante barata** (~1,2·10⁴): sólo la referencia a 1.3B, reutilizando checkpoints públicos entrenados con un protocolo común si existen para la familia (no verifiqué su disponibilidad). Esta variante no responde si 1.3B predice 7B.

**Valor.** Si una etapa falla, se ahorra su costo en todas las iteraciones futuras. Si todas pasan, el embudo tiene, por primera vez, números de fidelidad que la propuesta hoy no tiene.

---

## 7. Veredicto

### Dónde es más probable que pierda el embudo

1. **En el paso de 10² pretrainings chicos a 10 curvas y a 1 modelo grande.** Las diferencias entre candidatos competitivos (~0,3–1 % de la loss) son del orden del ruido de semilla y menores que el error de extrapolación típico. La maldición del ganador sobre 100 candidatos (~2,5σ) puede fabricar ventajas del tamaño de las reportadas por ASI-Arch. Y una receta de hiperparámetros compartida (o μP no derivado para el operador nuevo) confunde arquitectura con ajuste. Precedentes:
   - Narang: cambios que no transfieren entre codebases;
   - Melis: LSTM bien ajustada contra celdas encontradas por NAS;
   - Wen: optimizadores que pasan de 2× a 1,1×.
2. **En la definición de la métrica final.** La perplejidad ordena distinto que el recall, el razonamiento multi-hop o MMLU (MiniMax, NVIDIA 8B, Shen). Un embudo optimizado contra la perplejidad puede elegir exactamente las arquitecturas que fallan a escala en lo que importa. MiniMax lo dice explícitamente: *"the real bottleneck is the limitations of evaluation"*.
3. **En la etapa de 10⁴ proxies, como ranker.** No supera a #params y FLOPs, que a tamaño fijo es constante; y tiene sesgos hacia estructuras familiares. Es barata: inofensiva como filtro, dañina si poda clases nuevas.
4. **En la etapa sintética, para estructuras realmente nuevas.** MAD está validado sobre todo dentro de una clase. Para "leyes de estado" inventadas, la validez del proxy es fuera de distribución por construcción.

### Qué tan plausible es la parte experimental tal como está escrita

**Plausible como arquitectura de pipeline; no plausible como promesa de resultados sin validación previa.**

- El embudo no es nuevo: MAD, ASI-Arch y Genesys lo implementan.
- El cómputo de una pasada (~10⁵ H100-h) está al alcance de un equipo mediano.
- Lo que falta: fidelidades por etapa, protocolo de ruido y semillas, protocolo de hiperparámetros, métrica final y línea base del modelo grande (el "1" debería ser "2").
- El historial de los embudos automáticos publicados (+0,03 a +0,67 puntos a ≤350M, sin validar a ≥1B) sugiere ganancias esperadas del orden del ruido.

La propia propuesta aclara que las cantidades son "ilustrativas, no estimaciones verificadas", y es correcto. Las ideas C y 9, tal como están, sobreestiman lo que hoy logran los agentes: SLDBench v2 muestra que planificar experimentos es un problema abierto, y ningún benchmark trata la arquitectura como variable de la ley.

### Protocolo mínimo recomendado

1. **Fijar primero la métrica objetivo y la escala objetivo.** Por ejemplo: bits por byte más un panel de recall, aprendizaje en contexto y multi-hop, a 7B.
2. **Correr el experimento de validación del §6** (~1,5–4·10⁴ H100-h) antes de construir el sistema. Sólo las etapas que pasen el criterio preregistrado ordenan; las demás filtran.
3. **Receta fija:** tokenizador, datos, contexto y schedule. Barrido de LR por arquitectura en la escala chica y transferencia por regla. Derivar μP por operador cuando se pueda: es un buen uso del motor matemático.
4. **Proxies y Lean sólo como filtros binarios:** entrenabilidad, estabilidad en bf16, throughput medido, propiedades algebraicas (por ejemplo, asociatividad para el scan paralelo).
5. **Suite sintético validado contra la escalera.** Las tareas nuevas inventadas por la IA entran sólo después de pasar esa validación sobre arquitecturas que el agente no vio, con corrección por comparaciones múltiples.
6. **Pretraining chico a dos escalas** (por ejemplo, 150M y 400M), con métricas continuas y ≥2 semillas para todo candidato a menos de 3σ del líder. Antes de promover un ganador, re-entrenarlo con semillas nuevas para corregir la maldición del ganador.
7. **Scaling laws como multiplicador de cómputo frente a la línea base**, con ≥5 tamaños, checkpoints intermedios e IC por bootstrap. Se promueve sólo si el IC de k(𝒜) excluye 1 y se mantiene estable entre tamaños.
8. **Compuerta intermedia a 1.3B/100B tokens** (~600–900 GPU-h por candidato) antes del 7B. Para ideas que reemplazan la mezcla de secuencia, considerar una ruta tipo PostNAS: convertir un modelo preentrenado, que es mucho más barato.
9. **El 7B, con su línea base entrenada con los mismos datos y con decisión preregistrada.**

---

## 8. Referencias (con estado de verificación)

- Poli et al. 2024, *Mechanistic Design and Scaling of Hybrid Architectures* — https://arxiv.org/abs/2403.17844 ; HTML v2 [V]
- Arora et al. 2023, *Zoology* — https://arxiv.org/abs/2312.04927 [V]
- Tay et al. 2022, *Scaling Laws vs Model Architectures* — https://arxiv.org/abs/2207.10551 [V]
- Narang et al. 2021, *Do Transformer Modifications Transfer…* — https://arxiv.org/abs/2102.11972 [V, PDF]
- Krishnakumar, White et al. 2022, *NAS-Bench-Suite-Zero* — https://arxiv.org/abs/2210.03230 [V, PDF]
- White et al. 2022, *A Deeper Look at Zero-Cost Proxies for Lightweight NAS* — https://iclr-blog-track.github.io/2022/03/25/zero-cost-proxies [V]
- Javaheripi et al. 2022, *LiteTransformerSearch* — https://arxiv.org/abs/2203.02094 [V-s]
- Serianni & Kalita 2023 — https://arxiv.org/abs/2306.00288 [V-s]
- MiniMax, *Why Did M2 End Up as a Full Attention Model?* — https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model [V]
- Kimi Linear — https://arxiv.org/abs/2510.26692 [V-s]
- Waleffe et al. 2024, *An Empirical Study of Mamba-based LMs* — https://arxiv.org/abs/2406.07887 [V-s]
- Shen et al. 2024, *Scaling Laws for Linear Complexity LMs* — https://arxiv.org/abs/2406.16690 [V-s]
- Gu & Dao 2023, *Mamba* (apéndice E.2) — https://arxiv.org/abs/2312.00752 [V]
- Yang et al. 2024, *DeltaNet* — https://arxiv.org/abs/2406.06484 [V, abstract]
- Yang, Kautz & Hatamizadeh 2024, *Gated Delta Networks* — https://arxiv.org/abs/2412.06464 [V]
- ASI-Arch 2025 — https://arxiv.org/abs/2507.18074 [V]; crítica: https://www.lesswrong.com/posts/mEbokDhXD8EFgqw4s/asi-arch-does-this-hold-up [V, opinión]
- Cheng, Clark & Richardson 2025, *Language Modeling by Language Models* (Genesys) — https://arxiv.org/abs/2506.20249 [V]
- STAR 2024/25 — https://arxiv.org/abs/2411.17800 [V-s]
- Jet-Nemotron / PostNAS 2025 — https://arxiv.org/abs/2508.15884 [V-s]
- Magnusson et al. 2025, *DataDecide* — https://arxiv.org/abs/2504.11393 [V]
- Heineman et al. 2025, *Signal and Noise* — https://arxiv.org/abs/2508.13144 [V-s]
- Gadre et al. 2024, *Language models scale reliably with over-training…* — https://arxiv.org/abs/2403.08540 [V]
- Choshen et al., *A Hitchhiker's Guide to Scaling Law Estimation* — https://arxiv.org/abs/2410.11840 [V]
- Bhagia et al. 2024, *Model Ladders* — https://arxiv.org/abs/2412.04403 [V-s]
- Lourie et al. 2025, *Scaling Laws Are Unreliable for Downstream Tasks* — https://arxiv.org/abs/2507.00885 [V-s]
- Lin et al., *Can Language Models Discover Scaling Laws?* (SLDBench) — https://arxiv.org/abs/2507.21184 ; https://linhaowei1.github.io/scaling_law_discovery [V]
- *SLDBench v2: Active Scaling Law Discovery* — https://arxiv.org/abs/2610.16297 [V, abstract]
- *Spend Less, Fit Better* (SL²) — https://arxiv.org/abs/2604.22753 [V, abstract]
- Melis, Dyer & Blunsom 2018 — https://arxiv.org/abs/1707.05589 [V-s]
- Yang, Esperança & Carlucci 2020, *NAS evaluation is frustratingly hard* — https://arxiv.org/abs/1912.12522 [V-s]
- Wen et al. 2025, *Fantastic Pretraining Optimizers…* — https://arxiv.org/abs/2509.02046 [V-s]
- Porian et al. 2024, *Resolving Discrepancies in Compute-Optimal Scaling* — https://arxiv.org/abs/2406.19146 [V-s]
- Wortsman et al. 2023, *Small-scale proxies for large-scale Transformer training instabilities* — https://arxiv.org/abs/2309.14322 [V-s]
- Vankadara et al. 2024, *On Feature Learning in Structured State Space Models* — NeurIPS 2024 [V-s]
- *Unlocking Feature Learning in Gated Delta Networks at Scale* — arXiv 2606.04048 [V, resumen de HF]
- Delétang et al. 2023, *Neural Networks and the Chomsky Hierarchy* — https://arxiv.org/abs/2207.02098 [V-s]
- Merrill, Petty & Sabharwal 2024, *The Illusion of State in SSMs* — https://arxiv.org/abs/2404.08819 [V-s]
- Wang, Chen, Wang & Ma 2020, *I Am Going MAD: Maximum Discrepancy Competition* — https://arxiv.org/abs/2002.10648 [V-s]
- Li et al. 2025, *AutoBencher* — https://arxiv.org/abs/2407.08351 [V-s]
- [M] sin re-verificar: Tensor Programs V (μTransfer); Box & Hill 1967; Cavagnaro et al. 2010; Wang & Simoncelli 2008; Grazzi et al. (autovalores negativos); Llama 2 (184.320 A100-h para 7B); pico de 989 TFLOP/s del H100; MambaByte; Dynabench/ANLI; Perez et al. 2022.

Cálculos ([E]) reproducibles en `scripts/embudo_calc.py`.
