# Crítica de arte previo: P1, P2 y P3 (monoides de transiciones para token mixers)

8-dic-2026. Revisor adversarial de arte previo. No repito lo de `originalidad/critica_arte_previo.md` ni lo de `RESPUESTA_CORREGIDA.md`.

**Etiquetas.** [L] leí el abstract o el texto (WebFetch). [B] sólo resultado de búsqueda o fuente secundaria (nLab, Wikipedia, listados). Búsquedas hechas sólo con términos técnicos y títulos.

## 1. Pieza por pieza

### P1 (fuera de lo afín, PD-SSM por chunks, κ, deduplicación, g(k))

| Pieza (afirmación de P1) | Arte previo | Qué queda nuevo |
|---|---|---|
| "Corrección al [CTX]: las monomiales SÍ tienen forma por chunks" (§0, §F) | **Flash PD-SSM, 2605.19150** (may-2026, rev. nov-2026) [L]: forma por chunks en tres fases (Φ_c y estado por chunk en paralelo, scan corto entre chunks, replay en paralelo). Dentro del chunk es secuencial: "every step is a gather and a scaling" (App. E). Sin GEMM ni tensor cores. Entrena a ≤6 % de DeltaNet hasta 3B y usa 12–44 % menos memoria que DeltaNet y GDN. PD-SSM original (2509.22284) [L]: sólo scan paralelo, Θ(N) por combinación; dice que Mamba-2 es >40× más rápido. | La variante **intra-chunk con GEMM** (85–93 % de ops GEMM) no la encontré publicada. Que "hay forma por chunks" ya no es una corrección: está publicado. |
| A3(ii) dominancia GEMM; "la monomial de dos niveles no cumple A3(ii)" (§D) | Flash PD-SSM [L] compite sin GEMM. Con transición O(N) por paso, el GEMM no es lo que decide. | El criterio A3(ii) descartaría un kernel que ya compite. Hay que relajarlo o medirse contra Flash PD-SSM. |
| B4: el bicíclico no embebe en M_n(K) y sí en 2×2 tropicales triangulares [PROBADO-AQUÍ] | **Izhakian–Margolis 2010** (Semigroup Forum, 0902.1174) [B]: representación fiel del bicíclico en UT₂(𝕋). La no embebibilidad en matrices sobre un cuerpo es clásica (no es semisimple) [B]. Daviaud–Johnson–Kambites 2018 [B]: UT₂(𝕋) y el bicíclico satisfacen las mismas identidades. | Nada matemático. Sólo leerlo como candidato a mezclador. |
| B3: Lindley max(0,h+x) fuera de lo lineal | Separación entre series max-plus y series sobre cuerpos: tema estudiado (Krob; Lombardy–Mairesse) [B, títulos]. No encontré el enunciado exacto de P1. | Probablemente folklore. La prueba con ψ inyectiva arbitraria y lectura racional de grado δ no la vi escrita. |
| Lindley "prefijo-max, sin GEMM"; tropical por scan | **Greenberg–Lubachevsky–Mitrani, ACM TOCS 1991** [B]: simulan colas G/G/1 con prefijos paralelos sobre la recursión de Lindley. **Hassan–Särkkä–García-Fernández, IEEE TSP 2021** (2102.05743) [B]: max-product (Viterbi) como scan asociativo en GPU. **Torch-Struct** (2002.00876) [B]: scan sobre semianillos con kernels CUDA `genbmm` (log, max). | Nada en el algoritmo. |
| Tropical/max-plus como mezclador de tokens | **Rational Recurrences, EMNLP 2018** [B]: RNN = forward de WFSA en semianillo real o max-plus; la variante max-plus rindió peor que la real y que LSTM en LM. **Tropical Attention** 2505.17190 [B]: atención en (max,+), no recurrente. | Un mezclador tropical **con scan y forma por chunks** en LM: no lo encontré. Hay evidencia previa en contra (Rational Recurrences). |
| Filas "Nilpotente (Heisenberg)" y "SL₂~" de la tabla C | **Lie-SSMs, 2610.00329** (sep-2026) [L, abstract]: transiciones en grupos de Lie (SO(3), SU(2), SO(4), SO(5)), Heis(F_p), cascadas semidirectas de profundidad 2 que resuelven S₅ y 2I ≅ SL₂(F₅), scans de Blelloch en GPU. | Las filas no son celdas vacías: tienen competidor de sep-2026. |
| B6/η-robustez y NFSM (2609.32447) | [L] Verificado. Teo. 4.1 con dos casos (ρ(A_w) ≥ 1 para alguna w: no realiza nada con independencia del largo; ρ < 1 para toda w: a lo sumo definidos). Def. 2.2: peor caso sobre η-trayectorias. App. D: la recurrencia de permutación sobre one-hot es exacta ("rounding error is zero") pero esa corrección "is not robust". NFSM: Φ_x(h) = rd(θ_x rd(h)), scan por tablas σ_x ∈ T_d compuestas por gather. | P1 lo cita bien. App. D no habla de paridad por −1: el ejemplo es permutación one-hot. |
| Modelo κ (§A3, §D) | **SIMD²** (ISCA 2022, 2205.01252) [B]: hasta 38,59×, promedio >10,63×, **emulado**. **FA3** [B]: el blog de Tri Dao dice 256× (989 vs 3,9 TF); el de PyTorch dice 512×. **H100 DPX** [B]: add+min/max fusionado (`__viaddmax_s32`, `s16x2`), sólo enteros; NVIDIA anuncia hasta 7× vs A100 en programación dinámica. Bibliotecas: cuASR (GEMM de semianillo sobre CUTLASS), tropical-gemm, genbmm [B]. Floyd–Warshall min-plus en Summit: 136 PF/s con 24 576 GPUs [B]. | El modelo κ es una proyección propia. Faltan las líneas base que existen (cuASR, DPX). |
| E1 conjugación de tuplas | CIK, ISSAC 1997 [B]; Brooksbank–Luks, J. Algebra 2008 [B]. Brooksbank–Wilson 2015 [B]: el isomorfismo de módulos **en general** es tan difícil como GI, pero no para tuplas dadas. | Bien citado. |
| E3 ⊗ | Van Loan–Pitsianis; Leedham-Green–O'Brien, IJAC 1997 [B]; Ankaralioglu–Seress, DMTCS 2011 [B]. | El test de "no ⊗" por dimensión de Lie para familias conexas: no lo encontré; parece propio y menor. |
| E4 g(k) "separa finito, polinomial y libre" | **Okniński–Salwa 1995** [B]: alternativa de Tits para semigrupos lineales **cancelativos** (libre o grupo virtualmente nilpotente). **Okniński 1993** [B]: semigrupos lineales no cancelativos con **crecimiento intermedio**. | La tricotomía no es exhaustiva justo donde importa (β = 1, compuertas 0: transiciones singulares). |
| Indecidibilidad tropical (Krob) | [B] Verificado: ICALP 1992 e IJAC 1994; reducción desde el décimo problema de Hilbert. | — |

### P2 (CDL y monoides; regla sin inversos; comonoide)

| Pieza (afirmación de P2) | Arte previo | Qué queda nuevo |
|---|---|---|
| "CDL no menciona atención, LLMs, tokens" (§1.3) | Cierto del paper. Pero **O'Neill, 2501.02931** [L]: autoatención como 1-morfismo paramétrico en Para(Vect), capas apiladas = mónada libre, codificaciones posicionales aditivas = acciones de monoide. **Algebraic Positional Encodings**, 2312.16045 [B]: PE como homomorfismos a subgrupos de O(d), RoPE caso particular. **Liu et al., ICLR 2023** (2210.10749) [B]: Transformers simulan semiautómatas vía Krohn–Rhodes. **Prefix-Scannable Models**, 2506.10918 [L]: dualidad secuencial-paralela por operador asociativo. | La tabla "CDL vs. autómatas" queda incompleta sin estos. |
| Hecho 1: (1+A×−)-álgebras = A*-conjuntos punteados | Estándar en coálgebras/autómatas (Rutten 1998, "Automata and coinduction") [B]. | Nada. P2 ya lo marca como inmediato. |
| Proyector fijo f(S) = S P_U, equivariante; "una SVD adaptativa no lo es" (§2) | **2610.36617** (oct-2026) [L]: truncación balanceada **exacta** a través de la transición escalar-identidad de Mamba-2 (un subespacio fijo), asignación de rango por capa según el espectro de Hankel; reduce el estado a la mitad con +0,3 de perplejidad (130M–2,7B). | El ejemplo de P2 es la versión abstracta de un resultado ya medido. |
| Re-tokenización: δ homomorfismo, τ no (§3) | **Gastaldi et al., ICLR 2025** (2407.11606) [B]: tokenizadores "multiplicativos" = el decodificador respeta la concatenación; BPE, WordPiece y Unigram lo son. Phan et al. 2024 (2406.16829) [B] trata el sesgo de muestreo, no el homomorfismo. | "Restringir un estado de bytes a lo largo de δ": no lo encontré como diseño. Sigue siendo conjetura de utilidad. |
| Softmax en línea como monoide; "[NUESTRO]" (§4) | Milakov–Gimelshein 2018 [B]; **Aaren**, 2405.13956 [B]: operador asociativo explícito para el scan de atención. | Nada. Quitar [NUESTRO]. |
| Unicidad del comonoide en cartesiana "(Fox 1976)" (§5) | [B, nLab] El teorema de Fox caracteriza: una simétrica monoidal es cartesiana sii sus objetos llevan comonoides cocommutativos **naturales y coherentes**. La unicidad en una cartesiana es un lema estándar, compatible pero no idéntico. | La lectura "G.10 no dice qué atar" es correcta y propia como crítica. |
| Relaxed Recursive Transformers (§5) | [L] Verificado: un bloque compartido, LoRA por capa inicializada con SVD truncada de los residuos, el rango interpola entre recursivo y vanilla. | — |
| **Regla R-inv** y T1 (§7) | **GLA §3.2–3.3** [L]: los productos acumulados "can be extremely small" y los cocientes explotan; chunking secundario. **Mamba-2** `ssd_minimal.py` [L]: `segsum_unstable` (cumsum y resta) contra `segsum` "more stable" (sin resta). **GSA** 2409.07146 [B]: dividir decaimientos acumulados es inestable. **TFLA** 2503.14376 [B]: formulación estable vs. inestable. Precedente estructural: modelo de semigrupo vs. de grupo para sumas parciales (Yao 1982; Chazelle–Rosenberg 1989) [B]. | El **diseño 2×2** que separa "log" de "inversos" no lo encontré. El blanco concreto: **log-sub es el scan de Heinsen** (2311.06281) [L]: log x_t = a*_t + log(x_0 + Σ exp(log b − a*)), que resta el log-producto acumulado; el paper lo llama "numerically stable" y no trata a_t = 0. minGRU lo usa [B]. T1 lo refuta con compuertas nulas o con underflow. |
| T3: atar con pesos de Fisher | Fisher merging (Matena–Raffel 2022) [B]; init SVD de Relaxed Recursive [L]. | Comparar contra la init SVD es lo correcto; P2 ya lo dice. |

### P3 (fibraciones, Hankel, fibraciones suaves, HilbNets)

| Pieza (afirmación de P3) | Arte previo | Qué queda nuevo |
|---|---|---|
| A1–A2: DFA = opfibración; balanced coloring en G^op = Myhill–Nerode; base = DFA mínimo "(Teorema) [PROBADO-AQUÍ]" | **Boldi–Vigna**, sitio de fibraciones de grafos [L]: las presentaciones right-resolving de un shift sófico corresponden a autómatas deterministas, y el autómata determinista mínimo "is exactly the minimum opfibration base"; cita Cardon–Crochemore (refinamiento al estilo Hopcroft). Wikipedia [B]: base mínima = partición equitativa más gruesa = forma canónica de WL. Coalgebraico: Rutten 1998 [B]. Genérico: CoPaR (Wißmann et al., 1705.08362 y siguientes) [B], que tiene a Hopcroft, Paige–Tarjan, lumping y color refinement como instancias. | Nada como teorema. Los conteos de A4 sirven como chequeo. |
| A4: "sin invertir = bisimulación hacia atrás con conteos" | Forward/backward bisimulation (Cardelli–Tribastone–Tschaikowski–Vandin, CONCUR 2015, 1507.00163) [B]: forward ↔ ordinary lumpability, backward ↔ exact lumpability. | Nada. |
| B2: "fibración lineal"; Boreale | **Boreale, CONCUR 2009** [B]: verificado; la mayor bisimulación lineal coincide con la equivalencia de lenguajes ponderados y da el autómata mínimo. **Bonchi–Bonsangue–Boreale–Rutten–Silva 2012** [B]: coálgebras en Set dan bisimilaridad ponderada; en Vect, equivalencia de lenguajes. | Atribución correcta. |
| Lema de amalgamación ("observación") | De manual: partición equitativa ⇔ AP = PB con P característica (teoría algebraica de grafos). Bonchi et al. 2012 [B]. | Nada. |
| B3: "las particiones pierden" [PROBADO-AQUÍ] | Boreale 2009 [B]: Larsen–Skou es estrictamente más fina que la bisimilaridad lineal. **CLUE** (Ovchinnikov et al., 2004.11961) [B]: lumping lineal más general que el inducido por particiones. | Nada. |
| B4: d ≥ rank H_f ≥ d_min^K(G) con lectura inyectiva | No lo encontré en la literatura de RNN lineales. La forma general es clásica: rank[f(gh)] = Σ_ρ d_ρ · rank f̂(ρ) (matriz de grupo de Frobenius, Peter–Weyl); la cota sale de ahí. | Probable folklore con enunciado útil. Sobrevive como lema, no como resultado. |
| B5: cota de destilación por la cola de Hankel (Eckart–Young) y versión KL | Truncación espectral de WFA: Balle–Panangaden–Precup, LICS 2015 (1501.06841) y MSCS 2019 (1711.05994) [B]. AAK: Balle–Lacroce–Panangaden–Precup–Rabusseau, ICALP 2021 (2102.06860) [L, abstract] y MSCS 2024 [B]: aproximación óptima en norma espectral, una letra. Destilar RNN en WFA por método espectral: **Eyraud–Ayache**, Machine Learning 2021 (2009.13101) [B]. **Priming**, 2605.08301 [L]: rango de Hankel **por entrada** del mezclador de atención (semiseparable) para asignar estado por capa al convertir un Transformer en híbrido; sin valores singulares. 2610.36617 [L]: rango por capa según el espectro de Hankel. Transformers ↔ WFA: 2610.04569 [L, abstract]. | Hankel **de palabras** (multi-letra) como cota inferior de caja negra, con versión KL: no lo encontré. La idea de "usar Hankel para dimensionar el estado" ya está tomada (Priming, 2610.36617), con otro Hankel. |
| Compresión de SSM por valores de Hankel (4 IDs) | [L] Los cuatro existen y dicen eso: 2402.15993 (truncación balanceada en S4/DSS), 2510.02823 (CompreSSM, en entrenamiento), 2510.22951 (regularizar la suma de valores de Hankel, NeurIPS 2025), 2610.36617 (Mamba-2). | Todos usan el Hankel de sistemas LTI o por entrada, no el de WFA. |
| C: fibración suave | **Quasifibrations**, Boldi–Leifer–Makse 2021 (2111.06999) [L, abstract]: fibraciones aproximadas, misma línea que Velarde. **Pseudobalanced coloring**, Leifer et al. 2022 (2111.07821) [B]. **ε-particiones equitativas** por refinamiento: Squillace–Tribastone–Tschaikowski (2409.10160) [B]; Scholkemper–Schaub, NeurIPS 2023 (2305.19087) [B]. **Equivalencia diferencial aproximada** con ε (Cardelli et al., 1807.06888) [B]. **Lumping lineal aproximado** (2411.14242) [B]. **Cuasi-agrupabilidad**, Franceschinis–Muntz 1993 [B]. Agregación KL generalizada, Amjad–Blöchl–Geiger (1709.05907) [B]. | La tabla de P3 omite la línea más cercana: quasifibrations y ε-EP. |
| "Pitágoras de Bregman como costo del cociente" y "elegir la divergencia según el ruido: no lo encontramos" | **Banerjee et al., JMLR 2005** [B]: la pérdida de información de Bregman **es** el costo de una partición; biyección familias exponenciales ↔ divergencias de Bregman (elegir la divergencia según el ruido es su tesis). En cadenas de Markov: Geiger et al. (1304.6603) [B]. | Sólo la aplicación a la fusión de estados de autómatas y el rótulo de 2-celda. |
| D: HilbNets ↔ familias de transición; holonomía | HilbNets = **2605.06395** (NeurIPS 2026) [L, abstract]. RNN con productos de Householder: Mhammedi et al., ICML 2017 [B]. **PaTH**, 2505.16381 [B]: transporte entre tokens como producto acumulado de Householder, con algoritmo por bloques. **Lie-SSMs** 2610.00329 [L]. Holonomía y atención: **Attention as Lattice Gauge Theory** 2610.37656 [L] (la atención estándar es el límite de conexión plana; puntajes por lazos de Wilson); **A Gauge Theory of Superposition** 2603.00824 [L] (fijación de gauge por árbol generador; mide holonomía en Llama-3.2-3B); **Do Sheaf NNs Use Holonomy?** 2607.19514 [L]. | D1 (árbol ⇒ gauge trivial) es clásico. D2 es definicional. La advertencia sobre el App. B de HilbNets es válida, pero otros ya miden holonomía en grafos no causales. |
| E(b): "la herramienta es espectral (Suresh et al., Lacroce et al.)" | **Suresh et al., Comput. Linguistics 2021** [B]: minimiza KL con un paso de conteo y optimización DC sobre una topología; **no es espectral**. | — |

## 2. Correcciones concretas al texto

### P1
1. §0 y §F, fila "[CTX] monomiales sin chunks: FALSO" → agregar: "Flash PD-SSM (2605.19150) ya publica una forma por chunks de tres fases, con replay por gather y sin GEMM, a ≤6 % de DeltaNet hasta 3B. Lo nuestro es sólo la variante intra-chunk con GEMM."
2. §D, "no cumple A3(ii)" → "A3(ii) descartaría un kernel que ya compite. Con transición O(N) por paso, la dominancia GEMM no es necesaria. Medir contra Flash PD-SSM, no contra el modelo κ."
3. §B4, bicíclico "[PROBADO-AQUÍ]" → "conocido: Izhakian–Margolis 2010 (UT₂ tropical); la no embebibilidad en matrices sobre cuerpos es clásica".
4. §C, Lindley y tropical → citar Greenberg–Lubachevsky–Mitrani 1991, Hassan–Särkkä–García-Fernández 2021, Torch-Struct, Rational Recurrences 2018 (max-plus peor en LM) y Tropical Attention 2505.17190.
5. §C, filas Heisenberg y SL₂~ → citar Lie-SSMs 2610.00329 como competidor directo.
6. §D, "hardware dedicado, que H100 no tiene" → "H100 no tiene tensor cores de semianillo. Sí tiene DPX: add+min/max fusionado, sólo para enteros. Para Lindley en enteros, DPX es la línea base."
7. §A3, κ_e ≈ 256 → "256 a 512 según cómo se cuente la FMA (blogs de FA3)".
8. §D, agregar como líneas base medibles: cuASR (GEMM de semianillo sobre CUTLASS) y tropical-gemm.
9. §E4, "g_grow separa finito, polinomial y libre" → "en monoides cancelativos (Okniński–Salwa 1995). Con transiciones singulares hay crecimiento intermedio (Okniński 1993): la tricotomía no es exhaustiva."
10. §B6 → dejar como está. Precisar que el ejemplo de App. D es la permutación sobre one-hot, no la paridad por −1.

### P2
1. §1.3 y tabla de §2 → "CDL no habla de atención. Trabajos derivados sí: O'Neill 2501.02931 (Para(Vect), mónada libre, PE como acciones de monoide), APE 2312.16045, Liu et al. 2210.10749, PSMs 2506.10918."
2. §2, ejemplo del proyector fijo → citar 2610.36617 como su versión medida en Mamba-2.
3. §3, re-tokenización → apoyar "τ no es homomorfismo" en Gastaldi et al. (ICLR 2025, tokenizadores multiplicativos). Phan et al. queda para el sesgo.
4. §4, softmax en línea "[NUESTRO]" → "Milakov–Gimelshein 2018; operador asociativo explícito en Aaren (2405.13956)".
5. §5, "(Fox 1976)" → "lema estándar. El teorema de Fox caracteriza las cartesianas por comonoides cocommutativos naturales y coherentes (nLab)."
6. §7, T1 → nombrar el blanco: "log-sub es el scan de Heinsen (2311.06281), que usa minGRU. El paper lo llama 'numerically stable' y no trata a_t = 0. T1 muestra que falla con compuertas nulas o con underflow."
7. §7, "Lectura honesta" → agregar GSA 2409.07146 y TFLA 2503.14376, que ya escriben la inestabilidad de dividir. Agregar el precedente del modelo de semigrupo vs. de grupo para sumas parciales (Yao 1982; Chazelle–Rosenberg 1989).
8. §8 → "lo propio de T1 es el diseño 2×2 que separa log de inversos, y la refutación concreta del scan de Heinsen".

### P3
1. A2, "(Teorema) [PROBADO-AQUÍ]" → "conocido: Boldi–Vigna (el DFA mínimo es la base mínima de la opfibración); refinamiento: Cardon–Crochemore, Hopcroft; coalgebraico: Rutten 1998; genérico: CoPaR". Bajar a "re-derivación".
2. A2, "[CITADO-L: refinamiento de colores = partición equitativa más gruesa; Kamei–Cock]" → Cardon–Crochemore 1982 o Paige–Tarjan 1987. Kamei–Cock calcula el retículo de **todas** las relaciones balanceadas.
3. A4 → citar forward/backward bisimulation (Cardelli et al. 2015) y lumpability ordinaria/exacta.
4. B2, lema de amalgamación → "de manual (AP = PB); versión coalgebraica en Bonchi et al. 2012".
5. B3, "[PROBADO-AQUÍ]" → "conocido: Boreale 2009 (Larsen–Skou estrictamente más fina); CLUE".
6. B4 → agregar la forma general rank[f(gh)] = Σ_ρ d_ρ · rank f̂(ρ). La cota sale de ahí. Mantener "puede ser folklore".
7. B5 y E(b) → citar Priming 2605.08301 y 2610.36617 como competidores de "Hankel para dimensionar el estado". Distinguir el Hankel por entrada (de ellos) del Hankel de palabras (de P3). Citar Eyraud–Ayache 2021 para la destilación espectral RNN → WFA, y ICALP 2021 para la cota AAK σ_{k+1}.
8. E(b), "la herramienta es espectral (Suresh et al., Lacroce et al.)" → Suresh et al. no es espectral. Reemplazar por Eyraud–Ayache y Balle et al.
9. Tabla C → agregar quasifibrations (2111.06999), pseudobalanced coloring (2111.07821), ε-EP (2409.10160, 2305.19087), equivalencia diferencial aproximada (1807.06888), lumping lineal aproximado (2411.14242), Franceschinis–Muntz 1993 y Amjad–Blöchl–Geiger.
10. Tabla C, "elegir la divergencia según el ruido: no lo encontramos" → "Banerjee et al. 2005 en general (biyección familias exponenciales ↔ Bregman). Para fusión de estados de autómatas no lo encontramos."
11. Tabla C, "Pitágoras de Bregman … costo del cociente" → "pérdida de información de Bregman de una partición: Banerjee 2005; en Markov, Geiger et al. Lo nuestro es el rótulo de 2-celda."
12. D → citar PaTH 2505.16381, Mhammedi et al. 2017, Lie-SSMs 2610.00329, 2610.37656, 2603.00824 y 2607.19514. En D(iii), aclarar que otros ya miden holonomía con fijación por árbol, en grafos no causales.

## 3. Verificación de citas

| Cita | Existe | Dice eso | Nota |
|---|---|---|---|
| 2609.32447, Teo. 4.1 y App. D (P1) | sí [L] | sí | Teo. 4.1 con dos casos de ρ(A_w); App. D: permutación sobre one-hot exacta pero "not robust"; NFSM rd(θ_x rd(h)), scan por σ_x ∈ T_d |
| PD-SSM 2509.22284 (P1) | sí [L] | sí | Θ(N) por combinación; sólo scan paralelo; sin chunks en el texto que leí; NeurIPS 2025 |
| Krob, tropical indecidible (P1) | sí [B] | sí | ICALP 1992, IJAC 4 (1994) 405–425; desde Hilbert 10 |
| Tzeng 1992 (P1) | sí [B] | sí | SIAM J. Comput. 21(2):216–227 |
| CIK 1997; Brooksbank–Luks 2008 (P1) | sí [B] | sí | Polinomial para tuplas dadas. Ojo: Brooksbank–Wilson 2015, el caso general es tan difícil como GI |
| Leedham-Green–O'Brien 1997; Ankaralioglu–Seress 2011 (P1) | sí [B] | sí | IJAC 1997; DMTCS 13:4 (2011) |
| SIMD², 10,63× y 38,59× (P1) | sí [B] | sí | Emulado en GPUs con tensor cores |
| FA3, exp 256× más lento (P1) | sí [B] | parcial | Blog de Tri Dao: 256×; blog de PyTorch: 512× |
| "H100 no tiene hardware de semianillo" (P1) | — | parcial | Sin tensor cores de semianillo, sí DPX para enteros [B] |
| Boreale, CONCUR 2009 (P3) | sí [B] | sí | Mayor bisimulación lineal = equivalencia de lenguajes; autómata mínimo; Larsen–Skou estrictamente más fina |
| Kemeny–Snell (P3) | sí [B] | sí | Finite Markov Chains, 1960; lumpability |
| Kamei–Cock (P3) | sí [B] | parcial | SIADS 12(1) 2013; calcula todas las relaciones balanceadas y su retículo; no es la referencia para "el refinamiento alcanza la más gruesa" |
| Balle–Panangaden–Precup LICS 2015 y MSCS 2019 (P3) | sí [B] | sí | 1501.06841, 1711.05994; forma canónica SVD y truncación |
| Lacroce et al., AAK (P3) | sí [L, abstract] | sí | ICALP 2021 (2102.06860) y MSCS 2024; una letra, norma espectral |
| Deng–Mehta–Meyn (P3) | sí [B] | sí | Título exacto; IEEE TAC 2011; tasa de KL, problema espectral |
| Geiger et al. (P3) | sí [B] | sí | 1304.6603, IEEE TAC; information bottleneck |
| Thollard–Dupont–de la Higuera, ICML 2000 (P3) | sí [B] | sí | MDI con KL, alternativa a ALERGIA |
| Suresh et al. 2021 (P3) | sí [B] | sí, pero mal usada en E(b) | Minimiza KL; no es método espectral |
| Rabusseau–Li–Precup 2019 (P3) | sí [B] | sí | AISTATS; WFA ≡ 2-RNN lineal |
| Balle et al. 2017, métricas para WFA (P3) | sí [B] | sí | "Bisimulation Metrics for Weighted Automata", 1702.08017 |
| Compresión de SSM por Hankel: 2402.15993, 2510.02823, 2510.22951, 2610.36617 (P3) | sí [L] | sí | Los cuatro: truncación balanceada o valores de Hankel; LTI o por entrada |
| HilbNets (P3) | sí [L, abstract] | no verificado en el App. B | 2605.06395, NeurIPS 2026; el abstract no habla de atención ni de Householder |
| Fox 1976 (P2) | sí [B] | parcial | Caracteriza las cartesianas; la unicidad es un lema estándar |
| Relaxed Recursive Transformers 2410.20672 (P2) | sí [L] | sí | ICLR 2025; init SVD de residuos; el rango interpola |
| Milakov–Gimelshein 2018 (P2) | sí [B] | sí | 1805.02867 |
| Phan et al. 2024 (P2) | sí [B] | parcial | 2406.16829 trata el sesgo de muestreo; para el homomorfismo, Gastaldi et al. |
| Mamba-2 `segsum` (P2) | sí [L] | sí | `segsum_unstable` con cumsum y resta; `segsum` "More stable" sin resta |
| GLA §3.2–3.3 (P2) | sí [L] | sí | "extremely small"; chunking secundario por inestabilidad |

## 4. Cierre

**Competidor o antecedente más directo.**
- P1: Flash PD-SSM (2605.19150) para el candidato de costo. Lie-SSMs (2610.00329) y Rational Recurrences para "fuera de lo afín". Izhakian–Margolis 2010 para el bicíclico.
- P2: GLA §3.2–3.3 y Mamba-2 `segsum` para la regla. Heinsen 2311.06281 es el método que T1 refuta. O'Neill 2501.02931 para CDL aplicado a atención.
- P3: Boldi–Vigna (DFA mínimo = base mínima de la opfibración). Boreale 2009 y Bonchi et al. 2012 para lineal contra particiones. Priming 2605.08301 y 2610.36617 para Hankel como tamaño de estado. Quasifibrations 2111.06999 para la fibración suave.

**Qué sobrevive como aporte propio.**
- P1: la forma intra-chunk con GEMM para PD-SSM, si se mide contra Flash PD-SSM. Las pruebas de B3 (probable folklore). El instrumento Lean congelado y el filtro por firma semisimple.
- P2: el diseño 2×2 de T1 y la refutación del scan de Heinsen/minGRU con compuertas nulas. La tabla de homomorfismos de operaciones de caché.
- P3: B4 como lema limpio (probable folklore). B5 sobre el Hankel de palabras, con versión KL. El contraejemplo de las ReLU muertas en Velarde. La advertencia de que el grafo causal es un DAG.

**Lectura obligatoria.** Flash PD-SSM 2605.19150 (App. E); 2609.32447 (Teo. 4.1, App. D); Lie-SSMs 2610.00329; Izhakian–Margolis 0902.1174; GLA 2312.06635 §3.2–3.3; Heinsen 2311.06281; O'Neill 2501.02931; sitio de fibraciones de Boldi–Vigna; Bonchi et al. 2012; Priming 2605.08301 §3.1; 2610.36617; quasifibrations 2111.06999; Banerjee et al. JMLR 2005.
