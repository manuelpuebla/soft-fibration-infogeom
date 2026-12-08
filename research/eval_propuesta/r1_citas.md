# R1 — Verificación de citas y antecedentes omitidos

Fecha: 2026-12-07. Alcance: sólo las citas de la propuesta (`propuesta.md`) y los antecedentes que omite. No evalúo la propuesta en general.

**Método y grado de evidencia.** Cada afirmación lleva una de estas marcas:
- **[PDF]**: leí el texto completo del paper (lo bajé y lo busqué con grep). Así revisé Primer, MAD, ASI-Arch v1 y v2, STAR, Genesys, AIRA-Compose, Composer, SLDBench y SLDBench v2, TTT-Discover, Narang et al., Tay et al., DeltaNet, LLaMA y Automated LLM Speedrunning.
- **[abs]**: leí sólo la página del abstract (arXiv, proceedings o blog oficial).
- **[sec]**: el dato viene de un resultado de búsqueda o de una fuente secundaria y no lo verifiqué en la fuente primaria.
- **(inferencia)**: es conclusión mía, no algo que diga la fuente.

En las búsquedas usé sólo títulos de papers y términos técnicos; ningún nombre del equipo ni de la empresa.

---

## 1. Tabla de verificación de las citas de la propuesta

| # | Cita en la propuesta | Referencia real | Etiqueta | Resumen |
|---|---|---|---|---|
| a | Primer: "reducciones de hasta 4× en costo de entrenamiento en determinadas configuraciones" | So, Mańke, Liu, Dai, Shazeer, Le. *Primer: Searching for Efficient Transformers for Language Modeling*. NeurIPS 2021. arXiv 2109.08668 | **VERIFICADO**, con matices | El 4× existe: es 4.2× frente al T5 **original** a 537M en C4. Contra la línea base fuerte (T5++) es **2×**. A 1.9B es 3×; a 35M, ≥1.7×. Los propios autores advierten que estas comparaciones pueden quedar "gamed" (infladas por cómo se elige la línea base). |
| b | MAD: "más de 500 modelos de entre 70M y 7B… correlaciones entre ciertas pruebas sintéticas y el comportamiento a escala" | Poli et al. *Mechanistic Design and Scaling of Hybrid Architectures*. ICML 2024 (PMLR 235). arXiv 2403.17844 | **VERIFICADO** (literal) | Las cifras son exactas. Pero la correlación descansa en **5 variantes de Hyena** (más 2 de Mamba en el apéndice), no trae coeficiente numérico, y el paper dice que entre clases de arquitectura distintas la correlación "is subject to more noise". |
| c | "Can Language Models Discover Scaling Laws?" (2026) | Lin, Ye, …, Zou. arXiv 2507.21184 (v1 de **jul-2025**); ICLR 2026 | **PARCIAL** | El año está estirado: es un preprint de 2025 publicado en 2026. SLDBench existe. Pero en SLDBench la arquitectura entra sólo como **índice de grupo** (los coeficientes se ajustan por arquitectura). El paper no aporta evidencia para "descubrir L = f(N,D,C,𝒜)" que extrapole a arquitecturas nuevas. |
| d | "SLDBench v2: Active Scaling Law Discovery" (2026); "la planificación todavía es un problema abierto" | Meng, Huang, …, Lin. arXiv 2610.16297 (12–17 oct 2026) | **VERIFICADO** | El abstract dice textualmente "Experimental planning thus remains a key open challenge for agents". La mediana de R² cae de 0.72–0.75 (pasivo) a 0.24–0.57 (activo). |
| e | "Learning to Discover at Test Time" (2026): RL durante el descubrimiento; resultados en matemática, algoritmos y kernels GPU | Yuksekgonul, Koceja, …, Guestrin, Sun. arXiv 2601.16175 (ene-2026); ICML 2026 | **VERIFICADO**, pero el uso que le da la propuesta se estira | Hace RL en tiempo de test sobre **un solo problema**, con gpt-oss-120b, a "a few hundred dollars per problem". También reporta biología. Tiene resultados negativos que la propuesta no menciona. No es un investigador que aprende de forma continua entre problemas, que es lo que propone la idea F. |
| f | DreamCoder (Ellis et al.) | Ellis, Wong, Nye, Sablé-Meyer, Morales, Hewitt, Cary, Solar-Lezama, Tenenbaum. PLDI 2021. arXiv 2006.08381 | **VERIFICADO** | La descripción ("aprende bibliotecas de abstracciones y mejora su estrategia de síntesis") es correcta. La propuesta omite sus sucesores directos: Stitch, babble (con e-graphs) y LILO (con LLM). |

---

## 2. Detalle por cita

### (a) Primer — VERIFICADO, con matices
- URL: https://arxiv.org/abs/2109.08668 · NeurIPS 2021: https://neurips.cc/virtual/2021/poster/27995
- **El 4×** [PDF]: el abstract dice "at a 500M parameter size, Primer improves the original T5 architecture on C4 auto-regressive language modeling, reducing the training cost by 4X". En la Tabla 1 (537M, régimen T5 completo), Primer alcanza la perplejidad 13.25 con 3.8K horas de TPUv3. El T5 original necesita 15.7K y T5++ 4.6K. El texto lo resume así: "Primer is 4.2X more compute efficient than the original T5 model and **2X more efficient than our strengthened Transformer++ baseline**".
- **A otras escalas** [PDF]: en la tarea de búsqueda (35M parámetros, LM1B) "Primer provides a speedup factor of 1.7X or more over Transformer in all cases". A 1.9B, contra Transformer+GELU, "achieves the same pretraining perplexity and one-shot downstream performance … while using 3X less compute".
- **Advertencia de los propios autores** [PDF]: "comparisons such as the ones given here can be 'gamed' by investing more compute than is necessary for baseline models". El ahorro con tamaño fijo crece cuanto más se entrena. Por eso el "4×" depende de la línea base y del horizonte de entrenamiento.
- **Qué modificaciones encontró** [PDF]: "squaring ReLU activations and adding a depthwise convolution layer after each Q, K, and V projection in self-attention". Con convoluciones 3×1, los autores llaman a esta combinación **Primer-EZ**.
- **Costo y diseño de la búsqueda** [PDF]: evolución regularizada con *hurdles* (umbrales de corte que descartan candidatos temprano) sobre programas de primitivas de TensorFlow. Fueron ~25K individuos de ~35M parámetros, con un presupuesto de 24 h de TPUv2 cada uno (recortado a ~1.1 h efectiva). En total gastaron **1145.8 días de TPUv2** (≈27.5K horas de TPUv2), según el apéndice A.13. Un dato relevante para la idea A de la propuesta: "78% of random programs in our space with length equal to a Transformer program cannot train more than five minutes". Por eso tuvieron que **sembrar la población con copias del Transformer** ("conceptual initialization").
- **Adopción posterior:**
  - Squared ReLU: lo usan Nemotron-4 15B ("squared ReLU activations in the MLP layers", arXiv 2402.16819) [sec, fragmento del reporte], Persimmon-8B (Adept; la configuración de HF dice `relu2`) [sec] y modded-nanogpt (récord del 14-10-2024: "ReLU²") [sec].
  - Convolución depthwise corta después de Q/K/V: hoy es estándar en modelos lineales/recurrentes. DeltaNet la incluye ("lightweight depthwise-separable convolution layer after the query/key/value projections") [PDF, arXiv 2406.06484], pero **la atribuye a Mamba, xLSTM, Mamba2 y Hyena, no a Primer**. No puedo establecer que esa adopción venga de Primer.
  - LLaMA usa SwiGLU, no squared ReLU ("We replace the ReLU non-linearity by the SwiGLU activation function, introduced by Shazeer (2020)") [PDF].
  - No encontré evidencia de que algún modelo de frontera adoptara Primer completo. Un negativo no es demostrable con búsqueda.

### (b) MAD (Poli et al.) — VERIFICADO literal; la evidencia de correlación es fina
- URLs: https://arxiv.org/abs/2403.17844 · https://proceedings.mlr.press/v235/poli24a.html
- **Cifras** [PDF]: "training over 500 language models between 70M to 7B parameters". En el apéndice C los grupos IsoFLOP (corridas a cómputo fijo) van de 4e18 a 2e21 FLOPs.
- **Qué correlación encontraron** [PDF]:
  - "Finding 9: Aggregate MAD scores are linearly correlated with compute-optimal perplexity at scale for all compute budgets (Fig. 5.1 left, Appendix B.8)". La Fig. 5.1 muestra **5 puntos**: Hyena+SwiGLU, MH Hyena, Striped Hyena, Striped Hyena+MoE y Striped Hyena Experts+MoE, a 2e19 FLOPs. El apéndice la extiende a 8e18–8e19.
  - La réplica con Mamba compara **2 arquitecturas** (Mamba y Striped Mamba) en 8e18 y 2e19.
  - El paper no reporta ningún coeficiente (ni r ni ρ).
  - Cita textual: "Correlation across different architecture classes, although present (see Fig. 1.1), **is subject to more noise**. Improvements to the pipeline and selection of evaluation settings MAD may be required to minimize the impact of spurious hyperparameters."
  - Para la tarea de memorización no encontraron asociación ("very little variation").
  - Introducción: "MAD accuracy is rank-correlated with compute-optimal perplexity at scale …, with particularly strong correlation for models **in the same architecture class**".
  - Limitación declarada: el marco "relies on extrapolating performance from smaller (e.g., 2-block) models to deeper models trained at scale".
- **Para la propuesta** (inferencia): MAD sirve para **iterar dentro de una familia**. La evidencia de que separe bien **clases nuevas** de operadores, que es justo lo que busca la propuesta, es débil y los propios autores la califican de ruidosa. La escala de la correlación (8e18–8e19 FLOPs; el óptimo ronda los cientos de M de parámetros) está muy lejos del pretraining de frontera.

### (c) "Can Language Models Discover Scaling Laws?" — PARCIAL
- URLs: https://arxiv.org/abs/2507.21184 · ICLR 2026: https://proceedings.iclr.cc/paper_files/paper/2026/hash/636d57c09a5baacd83722639265802f6-Abstract-Conference.html
- **Fecha** [abs]: v1 del 27-jul-2025, v5 del 22-ene-2026, publicado en ICLR 2026. Decir "de 2026" sólo vale por la fecha de publicación.
- **Benchmark** [PDF]: SLDBench, "contains eight distinct tasks" (en la versión ICLR son siete), armado con más de 5.000 experimentos de la literatura. El agente propuesto, **SLDAgent**, es evolutivo y coevoluciona la expresión de la ley y el método de ajuste.
- **Resultados** [PDF, Tabla 2, GPT-5, 5 corridas]: R² promedio de 0.748 para SLDAgent, 0.517 para las leyes humanas, 0.695 para Goose y 0.550 para CodeX. Tareas como `lr&bsz` y `u_shape` siguen con R² negativo o bajo para casi todos.
- **Por qué es PARCIAL** [PDF + inferencia]: la propuesta lo usa para respaldar que "la IA debería descubrir L = f(N,D,C,𝒜)". En SLDBench, en cambio, las arquitecturas son **grupos de control**. Las variables x son N, D, lr, etc.; la arquitectura (decoder-only, encoder-decoder, RNN) define grupos con coeficientes propios: "Different control settings correspond to different corpora … or architectures". La ley **no extrapola a una arquitectura no vista**. Predecir el escalado de una arquitectura nueva sin entrenarla es un problema de investigación abierto que estos papers no atacan.

### (d) SLDBench v2 — VERIFICADO
- URL: https://arxiv.org/abs/2610.16297 (v1 del 12-oct-2026, v2 del 17-oct-2026)
- Textual del abstract [PDF]: "Across 8 frontier agent systems, median R² drops from 0.72–0.75 (passive) to 0.24–0.57 (active), and prediction error rises 1.5–4.7×… Agents favor cheap experiments, spending 8–44% of the full-pool cost on average … **Experimental planning thus remains a key open challenge for agents**".
- El corpus tiene 127 escenarios, de los que seleccionan 30 difíciles (aquellos donde un ajuste de ley de potencia de referencia da R² ≤ 0.8).
- Limitaciones declaradas [PDF]: "Replay reveals recorded outcomes, so an agent can buy only experiments that were run; it cannot propose new configurations". Además: "8 systems with three repeats … per-system estimates are coarse".
- La paráfrasis de la propuesta es fiel.

### (e) "Learning to Discover at Test Time" (TTT-Discover) — VERIFICADO; el uso como antecedente de F se estira
- URLs: https://arxiv.org/abs/2601.16175 · ICML 2026: https://proceedings.mlr.press/v306/yuksekgonul26a.html
- **Método** [abs/PDF]: "We perform reinforcement learning at test time, so the LLM can continue to train, but now with experience specific to the test problem". Su objetivo es "to produce one great solution rather than many good ones on average". Usa gpt-oss-120b, a un costo de "a few hundred dollars per problem".
- **Resultados** [PDF]:
  - Matemática: cota de Erdős (solapamiento mínimo) de 0.380876, frente a 0.380924 de AlphaEvolve. Primera desigualdad de autocorrelación: 1.50287. En la segunda: "we have not made a discovery".
  - Kernels: en TriMul (competencia GPUMode) mejora al mejor humano en A100, H100, B200 y MI300X; el entrenamiento usó sólo el tiempo medido en H100.
  - **MLA-Decode (MI300X)**: "in none of the cases our best kernel where better than the top human submission with statistical significance".
  - La revisión de los organizadores advierte que el fp16 "could potentially lead to numerical stability issues in full workloads".
  - El texto afirma ">15% improvement … for all GPU types", pero en su propia Tabla 4 la mejora en B200 es ≈12% en tiempo (inconsistencia del paper).
  - Algoritmos: AtCoder ahc039 y ahc058, "would have gotten the 1st place".
  - Biología: denoising en single-cell, que la propuesta no menciona.
- **Matiz** (inferencia): TTT-Discover funciona porque cada problema tiene una **recompensa barata, densa y verificable** (una cota numérica o un runtime). La recompensa de una arquitectura nueva es pretraining caro, ruidoso y con transferencia incierta entre escalas (ver §4). Además aprende **dentro** de un problema; no acumula conocimiento entre problemas. Como evidencia de viabilidad para la idea F ("un LLM que se entrena continuamente con los resultados") es indirecta.

### (f) DreamCoder — VERIFICADO
- URLs: https://arxiv.org/abs/2006.08381 · PLDI 2021, DOI 10.1145/3453483.3454080
- Abstract: "A 'wake-sleep' learning algorithm alternately extends the language with new symbolic abstractions and trains the neural network on imagined and replayed problems" [abs]. La versión PLDI dice que la refactorización usa "E-graph matching" [sec, resumen de la página PLDI].
- **Omitidos relevantes** para las ideas 3, 11 y D:
  - Stitch (POPL 2023), "3-4 orders of magnitude faster … than DreamCoder's library learning" [sec].
  - babble: "library learning modulo theory", con e-graphs y anti-unificación (POPL 2023) [sec].
  - LILO (ICLR 2024): LLM + Stitch + autodocumentación [sec].
  - Todos trabajan sobre DSL chicos (cadenas, gráficos, razonamiento sobre escenas). No encontré ninguna aplicación a operadores de redes profundas.

---

## 3. Antecedentes omitidos (fichas)

### 3.1 Los más cercanos a la propuesta: agente o evolución, búsqueda de arquitecturas de LM y proxies baratos

**STAR — Synthesis of Tailored Architectures** (Thomas, Parnichkun, Amini, Massaroli, Poli; Liquid AI). ICLR 2025, oral. https://arxiv.org/abs/2411.17800
- *Qué hace* [PDF]: búsqueda evolutiva sobre "genomas" jerárquicos, en un espacio basado en "linear input-varying systems" (LIVs). Optimiza en varios objetivos a la vez: calidad, parámetros y caché de inferencia. Reporta "up to 37% smaller cache sizes than striped hybrids, and 90% smaller than Transformers" y una reducción de parámetros de hasta 13%.
- *Escala* [PDF]: evolución a **125M** parámetros, con poblaciones de 16 y 18 generaciones; cada candidato se entrena con 1.3B tokens y la evaluación usa 5B. Algunos modelos se llevaron a **1B / 40B tokens**.
- *Adopción*: el reporte técnico de **LFM2** (arXiv 2511.23404) describe una búsqueda "hardware-in-the-loop … under edge latency and memory constraints" [abs]. Llama a STAR "our earlier academic prototype" y no dice que se haya usado STAR tal cual [sec, lectura del HTML].
- *Dato clave*: el resultado de esa búsqueda fue un híbrido **mínimo** (convoluciones cortas con compuertas más unos pocos bloques GQA). Dice que agregar atención lineal o SSM "does not improve aggregate quality … and typically worsens device metrics" [sec, lectura del HTML].
- *Críticas públicas*: no encontré.

**ASI-Arch** (Xu, Liu, Nan, …, Liu; SJTU/GAIR). arXiv 2507.18074.
- *v1, jul-2025* [PDF]: título "AlphaGo Moment for Model Architecture Discovery". Afirma "1,773 autonomous experiments over 20,000 GPU hours … 106 innovative, state-of-the-art (SOTA) linear attention architectures", "the first empirical scaling law for scientific discovery itself" y una analogía con el "Move 37".
- *v2, 8-oct-2026, COLM 2026* [PDF]: el título pasa a ser "**Neural Architecture Discovery via Autonomous Evolution**", **105** arquitecturas, y el abstract **ya no** incluye ni la "scaling law for scientific discovery" ni el "Move 37". Es una retirada implícita del encuadre inicial (inferencia).
- *Escala* [PDF]:
  - exploración: 20M parámetros / 1B tokens, ~10K horas de GPU;
  - verificación: 340M / 1B tokens, ~10K horas de GPU;
  - validación final (v2): 5 arquitecturas a **1.3B / 15B tokens**.
- *Magnitud del resultado* [PDF v2]:
  - "Our best model improves over DeltaNet by **+0.97 points** on the overall average, nearly 3× the gain of … Mamba2 (+0.34 points)".
  - Promedio de los 5 modelos: **+0.77** en los benchmarks de desarrollo y **+0.29** en los 6 benchmarks nuevos.
  - No hay semillas múltiples ni intervalos: la palabra "seed" no aparece en v2.
  - El ranking final incorpora "LLM subjective evaluation".
  - **Tabla 4 de v2**: los 5 modelos descubiertos entrenan **más lento** (3.426–4.168 tok/s contra 5.063 de DeltaNet) y usan **16–23 GB** de memoria pico contra 11.4 GB.
- *Críticas*:
  - LessWrong, "ASI-Arch: does this hold up?" [abs]: la llama "a narrow, compute-hungry architecture search tool". Dice que la "scaling law for science" es "a local trend, not a universal law" y critica la puntuación con LLM-juez ("invites 'persuasive writing' hacks").
  - Pith Review: el claim de 106 SOTA "is not supported by the reported evaluations" [sec].
  - No encontré replicación independiente.

**Genesys — "Language Modeling by Language Models"** (Cheng, Clark, Richardson; AI2). NeurIPS 2025. https://arxiv.org/abs/2506.20249
- *Afirma* [abs/PDF]: sistema multiagente con programación genética y una "Ladder of Scales" (escalera de escalas: entrenar a tamaños crecientes) de **14M a 350M**. Produjo 1.162 diseños (1.062 verificados con pretraining) y "outperform GPT2, Mamba2, etc., on 6/9 common benchmarks".
- *Magnitud* [PDF, Tabla 5, 350M / 50B tokens]: promedio de 61.81 para el mejor descubierto (Geogate) contra **61.78 de GPT**. Los demás descubiertos (60.61, 59.80, 59.57, 59.05) quedan **por debajo** de GPT, Mamba2 (61.45) y RWKV7 (61.14). Varios de los 9 benchmarks (WNLI, RTE, WinoGrande, CoLA, MRPC) están cerca del azar a esa escala (inferencia, con el azar = 49.49 de la tabla).
- *Limitaciones declaradas*: no pudo integrar eficiencia de hardware ("FlashAttention … hindered by complex hardware-specific evaluations") ni escalar a miles de millones de parámetros.

**AIRA-Compose / AIRA-Design** (Pepe, Lin, Magka, Acun, …, Wu, Bachrach; FAIR at Meta). arXiv 2605.15871 (may-2026; v2 oct-2026). **Es el antecedente más parecido a "agente LLM + búsqueda de arquitecturas + tareas sintéticas MAD + extrapolación"**.
- *Afirma* [PDF]:
  - AIRA-Compose: 11 agentes sobre combinaciones de Attention/MLP/Mamba en 16 capas, con proxies **MAD**, BabiStories y DCLM. "170 agentic runs yielded 2,248 unique architectures". Se extrapola a 350M/1B/3B; a 1B con 37.5B tokens supera a Llama 3.2: +2.4% y +3.8% en downstream.
  - AIRA-Design: hasta 20 agentes escriben mecanismos de atención para LRA.
- *Limitaciones que reconocen ellos mismos* [PDF]:
  - "AIRA-Compose relies on small-scale proxy evaluation, which **does not always faithfully predict large-scale performance**."
  - Sobre AIRA-Design: "agents still fell short of producing paradigm-shifting scientific innovation … The discovered architectures **largely recombine and adapt ideas from prior work** (e.g., Performer, Longformer, Conformer) rather than introducing new theoretical insights".
  - Los híbridos de 3 primitivas se reportan con "a single seed".

**Composer** (Acun et al.; Meta). ICLR 2026. https://arxiv.org/abs/2510.00379
- *Afirma* [PDF]: búsqueda de híbridos a escala chica con MAD como evaluador, extrapolados a 350M–3B. Mejora en downstream "up to 2.8–8.3% (1.1–3.1% on average)" sobre Llama 3.2.
- *Correlación proxy→escala* [PDF]: "Spearman rank correlation between small-scale 6-layer search and 1B scale is 0.97". Pero se calcula sobre **5 arquitecturas (p0–p100)**, y p0 y p25 son degeneradas ("only MLP or only Attention layers"). Un ρ alto con dos extremos triviales dice poco sobre la capacidad de discriminar entre candidatos buenos (inferencia).

**AlphaEvolve** (Novikov et al.; Google DeepMind, 2025). https://arxiv.org/abs/2506.13131 · blog oficial.
- *Afirma* [abs/blog]:
  - "sped up this vital kernel in Gemini's architecture by 23%, leading to a **1% reduction in Gemini's training time**", gracias a una mejor partición de un matmul;
  - FlashAttention "up to a 32.5% speedup";
  - scheduler de Borg que recupera 0.7% del cómputo global;
  - 4×4 complejo con 48 multiplicaciones.
- *Para la propuesta*: el blog **no** reporta arquitecturas de modelo nuevas, sólo heurísticas y kernels. Es el antecedente con adopción real en producción de la idea E/12 (hardware), no de la idea A.

**Evolved Transformer** (So, Liang, Le). ICML 2019 (PMLR 97). https://arxiv.org/abs/1901.11117
- *Afirma* [abs]: 29.8 BLEU en WMT'14 En-De e igual calidad que el Transformer "big" "with 37.6% less parameters".
- *Transferencia* [PDF Narang]: en el entorno común de Narang et al. su pérdida final es 1.863 contra 1.838 del Transformer vainilla (peor), entrena a 3.09 contra 3.50 steps/s (más lento) y saca 10.76 contra 17.78 en XSum.
- [PDF Tay]: "the Evolved Transformer seems to do well against the standard Transformer at tiny to small region (downstream) but this quickly changes when scaling the model up".
- *Adopción*: no encontré.

**AutoML-Zero** (Real, Liang, So, Le). ICML 2020. https://arxiv.org/abs/2003.03384
- *Afirma* [abs]: "discover complete machine learning algorithms just using basic mathematical operations as building blocks" y redescubre redes de dos capas con backprop sobre variantes de CIFAR-10.
- Es una prueba de concepto; no encontré adopción. Es el antecedente directo de la idea 2 ("síntesis de programas matemáticos") y muestra el techo práctico: tareas de juguete.

**Éxitos de búsqueda automática a nivel de primitivas** (omitidos; apoyan una versión más modesta de la idea A):
- *Searching for Activation Functions* (Ramachandran, Zoph, Le, 2017; https://arxiv.org/abs/1710.05941) encontró **Swish** por búsqueda exhaustiva y con RL [abs]. Swish vive hoy en SwiGLU (Shazeer 2020), que usan LLaMA [PDF] y PaLM [sec].
- *Symbolic Discovery of Optimization Algorithms* (Lion; Chen et al., 2023; https://arxiv.org/abs/2302.06675) [abs] habla de un "large generalization gap between proxy and target tasks" que resolvieron con selección y simplificación de programas. Se desplegó en "Google search ads CTR model".
- (Inferencia) Lo que se adoptó de la búsqueda automática son primitivas **chicas, locales y baratas de probar** (una activación, un optimizador, un kernel), no arquitecturas enteras.

**The AI Scientist** (Sakana). Nature 2026, "Towards end-to-end automation of AI research" [sec; la página de Sakana fecha la publicación el 26-mar-2026].
- *Afirma*: un manuscrito pasó la primera ronda de un **workshop** de ICLR 2025 con puntaje 6.33, y lo retiraron antes de publicar.
- *Crítica independiente*: Beel, Kan, Baumgart, SIGIR Forum 2025 (https://arxiv.org/abs/2502.14297) [abs]: "42% of experiments failed due to coding errors"; "poor novelty assessments, often misclassifying established concepts"; "Some papers contained hallucinated numerical results".
- No trabaja sobre arquitecturas. Aplica a la propuesta como advertencia sobre la base de conocimiento y la autoevaluación del agente.

**The Automated LLM Speedrunning Benchmark** (Zhao, Magka, Jiang, et al.; Meta). NeurIPS 2025 D&B. https://arxiv.org/abs/2506.22419
- [PDF]: "all agents failing to recover more than 20% of the speed-up achieved by human solutions on average without hints". Abstract: los LLM de razonamiento "struggle to reimplement already-known innovations … even when given detailed hints".
- (Inferencia) Si a los agentes les cuesta **reimplementar** mejoras conocidas de nanoGPT, la meta de que **inventen** sucesores del Transformer no tiene hoy evidencia directa.

**Otros antecedentes por idea** (verificados por abstract o resultado de búsqueda):
- *Idea 10, quality-diversity con LLM*: LLMatic (Nasir, Earle, Togelius et al., arXiv 2306.01102; CIFAR-10 y NAS-Bench-201) [sec]. *LLM como operador evolutivo de NAS*: EvoPrompting (Chen, Dohan, So; NeurIPS 2023) [sec].
- *Idea 12/E, hardware*: Jet-Nemotron / PostNAS (NVIDIA–MIT; NeurIPS 2025; arXiv 2508.15884) parte de un modelo preentrenado y hace una búsqueda de hiperparámetros consciente del hardware. Sostiene que el número de parámetros es un mal proxy de la velocidad de generación [sec].
- *Idea 3, e-graphs*: TASO (SOSP 2019) y **Tensat** (Yang et al., MLSys 2021; arXiv 2101.01332), con "up to 16% speedup over state-of-the-art, while spending on average 48x less time optimizing" [sec]. La propuesta no cita ningún trabajo de e-graphs aplicados a grafos tensoriales.

### 3.2 Evidencia de que las mejoras a escala chica no transfieren

**Narang et al. 2021**, *Do Transformer Modifications Transfer Across Implementations and Applications?*, EMNLP 2021. https://aclanthology.org/2021.emnlp-main.465
- [PDF] "Surprisingly, we find that most modifications do not meaningfully improve performance. Furthermore, most of the Transformer variants we found beneficial were either developed in the same codebase that we used or are relatively minor changes."
- Contactaron a los autores de 12 técnicas, respondieron 6, y todos confirmaron que la reimplementación era correcta.
- Caso de ajuste de hiperparámetros: con 25 configuraciones de Universal Transformer no lograron igualar al Transformer vainilla.

**Tay et al.**, *Scaling Laws vs Model Architectures: How does Inductive Bias Influence Scaling?* arXiv jul-2022; **publicado en Findings of EMNLP 2023** (la consigna dice 2022: es la fecha del preprint). https://aclanthology.org/2023.findings-emnlp.825
- [PDF]: 10 arquitecturas, de 15M a 40B parámetros.
- "the best performing model can fluctuate at different scales"; "amongst all ten architectures … the vanilla Transformer has the best scaling behaviour, even if its absolute performance at each compute region is not the greatest".
- "most models (e.g., LConv, Evolved) all seem to be on-par or better than standard Transformers but fail to scale with a higher compute budget".
- "'linear' Transformers such as Performer fail to scale".

**MiniMax: M1 → M2 → M3**
- *M1* (arXiv 2506.13585) [sec]: 456B totales / 45.9B activos, con un bloque de softmax attention cada 7 bloques de lightning attention.
- *M2*: blog oficial "Why Did M2 End Up as a Full Attention Model?" (30-oct-2025; https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model) [abs].
  - Escala: "a hybrid of Lightning Attention and Full Attention looked just as good as pure full attention. Our own small-scale hybrid models confirmed this on the leaderboards", pero a mayor escala "the model had clear deficits in complex, multi-hop reasoning tasks".
  - Evaluación: "the real bottleneck is the limitations of evaluation", y se preguntan si un proxy "still correlate[s] with real-world downstream performance at an even larger scale?".
  - Infraestructura: "many of [linear architectures] are memory-bound — even during training"; "Linear attention is currently far more sensitive to numerical precision"; prefix caching y decodificación especulativa.
  - Futuro: no descartan la atención lineal ("the benefits of linear and sparse attention will gradually emerge").
  - Fuentes secundarias dicen que probaron variantes GDN y Mamba2 y que Songlin Yang cuestionó la metodología [sec, sin verificar].
- *M3, 2026* [sec]: atención **sparse** por bloques (MSA) sobre softmax, no lineal. Hay discrepancias entre fuentes sobre el tamaño (229.9B contra 428B).
- *Contraejemplo* [sec]: **Qwen3-Next-80B-A3B** adoptó un híbrido de 3 Gated DeltaNet por 1 gated attention, según la model card de HF. Que una arquitectura gane a escala es contingente y depende de la evaluación y la infraestructura de cada laboratorio.

### 3.3 Críticas a la evaluación de NAS y de los proxies

- **Li & Talwalkar**, *Random Search and Reproducibility for NAS*, UAI 2019. https://arxiv.org/abs/1902.07638 [abs]: la búsqueda aleatoria con early stopping es "a competitive NAS baseline, e.g., it performs at least as well as ENAS" en PTB y CIFAR-10. También señalan "the lack of source material needed to exactly reproduce these results".
- **Yang, Esperança, Carlucci**, *NAS evaluation is frustratingly hard*, ICLR 2020. https://arxiv.org/abs/1912.12522 [abs]: "many NAS techniques struggle to significantly beat the average architecture baseline"; "the use of tricks in the evaluation protocol has a predominant impact on the reported performance"; "the cell-based search space has a very narrow accuracy range".
- **White, Khodak, Tu, Shah, Bubeck, Dey**, *A Deeper Look at Zero-Cost Proxies for Lightweight NAS*, ICLR Blog Track 2022. https://iclr-blog-track.github.io/2022/03/25/zero-cost-proxies [abs]: "ZC proxies still require further research since `flops` and `params` are very competitive baselines"; "Data-agnostic ZC proxies such as `synflow` have inconsistent performance across different tasks". En el ranking promedio, flops queda primero (4.0), synflow segundo (4.08) y params tercero (4.33).
- **NAS-Bench-Suite-Zero** (Krishnakumar, White, Zela, Tu, Safari, Hutter; NeurIPS 2022 D&B; arXiv 2210.03230) [sec]: 13 proxies en 28 tareas, con análisis de sesgos (p. ej., hacia redes más grandes).
- **LiteTransformerSearch** (Javaheripi et al., NeurIPS 2022; arXiv 2203.02094) [sec]: en Transformers autoregresivos, el número de parámetros del decoder tiene "SRC of 0.97 with the perplexity". (Inferencia) En LM, el mejor "zero-cost proxy" es contar parámetros. Eso sirve dentro de una familia, pero es ciego a un operador nuevo, que es justo lo que la propuesta quiere encontrar.

---

## 4. Lo que esto implica para la propuesta

1. **El núcleo ya está publicado y la propuesta no lo cita.** Agente LLM o evolución, más búsqueda de arquitecturas u operadores de secuencia, más filtro sintético (MAD), más escalera de escalas: eso es ASI-Arch (COLM 2026), Genesys (NeurIPS 2025), AIRA-Compose (Meta, 2026), Composer (ICLR 2026) y STAR (ICLR 2025). Hay que definir la novedad frente a ellos; el aporte diferencial candidato es Lean, e-graphs y geometría de la información. El "no queremos NAS tradicional" ya lo dicen ASI-Arch ("a paradigm shift from automated optimization to automated innovation") y AIRA.

2. **Lo que se logró hasta ahora es chico y no fue adoptado.**
   - Los mejores resultados de descubrimiento autónomo rondan **+0.3 a +1 punto** de promedio en benchmarks: ≤1.3B (ASI-Arch), ≤350M (Genesys) y 1B (AIRA, con ganancias de hasta ~3.8%).
   - Casi siempre con una sola semilla y, en ASI-Arch, con modelos **más lentos y con más memoria** que la línea base.
   - Lo que sí se adoptó de búsquedas automáticas son primitivas locales (Swish→SwiGLU, ReLU², Lion, kernels de AlphaEvolve) y un híbrido mínimo elegido con el hardware en el lazo (LFM2).
   - El embudo "100.000 → 1" debería presupuestarse contra esa evidencia, no contra Primer en su mejor configuración.

3. **El eslabón débil del embudo son los proxies, y la propuesta los cita con más confianza de la que dan sus fuentes.**
   - La correlación de MAD descansa en 5 variantes de una familia y, entre clases, es "subject to more noise".
   - El ρ = 0.97 de Composer incluye arquitecturas degeneradas.
   - AIRA admite que el proxy "does not always faithfully predict".
   - MiniMax vio híbridos chicos empatar y fallar a escala.
   - Tay et al. muestran que el ranking cambia con la escala, y Narang et al. que la mayoría de las modificaciones no transfiere.
   - Recomendación: **antes** de construir el embudo, validar con preregistro la correlación de rango de cada filtro entre **clases** de arquitectura, a ≥2 escalas, con varias semillas.

4. **La idea C (scaling laws con 𝒜) no tiene el respaldo que se le atribuye.** SLDBench trata la arquitectura como grupo con coeficientes propios, sin extrapolar a arquitecturas nuevas. SLDBench v2 muestra que, cuando el agente elige los experimentos, la mediana de R² cae a 0.24–0.57 y que su setting de replay no permite proponer configuraciones nuevas. La fecha de "Can LMs Discover Scaling Laws?" hay que corregirla: preprint de 2025, ICLR 2026.

5. **Los zero-cost proxies (idea 6) premian el tamaño, no la novedad.** params y flops compiten con los proxies (White et al.), y en LM el número de parámetros del decoder ya da ρ = 0.97 (LTS). Cualquier ranking debe controlar por parámetros y FLOPs, o va a seleccionar modelos más grandes con otro nombre.

6. **Las líneas base deciden el titular.** Primer da 4.2× contra T5 original y 2× contra T5++, y sus autores advierten que estas comparaciones se pueden "gamear". La búsqueda aleatoria y la "arquitectura promedio" son líneas base obligatorias (Li & Talwalkar; Yang et al.). Hay que exigir una línea base fuerte con hiperparámetros ajustados (Transformer++ o un híbrido Gated DeltaNet) y reportar varias semillas.

7. **La idea F (RL del investigador) extrapola desde dominios con recompensa barata.** TTT-Discover funciona con cotas o runtimes verificables a unos cientos de dólares por problema, aprende dentro de cada problema y aun así no superó al mejor humano en MLA-Decode. Los agentes actuales recuperan <20% de mejoras **conocidas** de nanoGPT sin pistas (Automated LLM Speedrunning). AIRA-Design concluye que los agentes "largely recombine and adapt ideas from prior work".

8. **La parte de hardware y compilación (E, 3, 12) tiene antecedentes sólidos que conviene reutilizar en vez de reinventar.** LFM2, con hardware en el lazo, descartó SSM y atención lineal por métricas de dispositivo; también están Jet-Nemotron/PostNAS, los kernels de AlphaEvolve y TTT-Discover, TASO/Tensat (e-graphs sobre grafos tensoriales) y babble/Stitch/LILO (library learning con e-graphs). La propuesta tampoco señala que **Primer necesitó sembrar la búsqueda con un Transformer**, porque el 78% de los programas aleatorios no entrenaba. La "búsqueda de leyes matemáticas desde cero" (idea A) enfrenta ese problema documentado.

---

### Lo que no pude verificar
- El claim de que LFM2 usó STAR tal cual: el reporte lo llama "earlier academic prototype", y lo leí sólo vía resumen del HTML.
- Las objeciones de investigadores a la metodología de MiniMax M2: sólo las vi en fuentes secundarias.
- Las cifras exactas de MiniMax M3, que difieren entre fuentes.
- Datos de LLMatic, EvoPrompting, Tensat, NAS-Bench-Suite-Zero y LTS: sólo por resultado de búsqueda.
- La adopción de squared ReLU en Nemotron-4 y Persimmon: por fragmentos de búsqueda de las fuentes primarias.
- No encontré replicaciones independientes de ASI-Arch, Genesys ni AIRA-Compose.
- No pude demostrar el negativo de que ningún modelo de frontera usa una arquitectura descubierta por un agente; sólo puedo decir que no encontré evidencia.

Los PDFs y los textos extraídos que se usaron no están en el repo: se citan por URL arriba.
