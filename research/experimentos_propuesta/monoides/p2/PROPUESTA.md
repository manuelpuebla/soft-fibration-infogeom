# Monoides en CDL y diseño de arquitecturas de LLMs: propuesta

8-dic-2026. Agente p2. Fuente principal: Gavranović et al., *Position: Categorical Deep Learning is an Algebraic Theory of All Architectures*, ICML 2024, arXiv:2402.15332v2. Leído página por página (`pdftxt/`). La numeración de página del PDF coincide con la impresa.

**Etiquetas.** [CDL-TEXTUAL p.X]: lo dice el paper, en esa página. [PROBADO-AQUÍ]: prueba elemental incluida. [VERIFICADO-NUM]: chequeado con los scripts de `scripts/`. [CITADO-L]: verificado en esta sesión contra la fuente (código, abstract o texto). [CITADO-B]: de memoria bibliográfica, sin re-verificar. [NUESTRO]: lectura o propuesta nuestra. [CONJETURA]: sin prueba ni evidencia.

## 0. Resumen

- CDL menciona los monoides como el primer escalón fuera de los grupos (Obs. 2.7), pero no los desarrolla. La vía que sí desarrolla es otra: endofuntores → mónadas libres → 2-mónadas sobre Para con álgebras laxas.
- Para LLMs, el encuadre "acción del monoide libre A* factorizada por un monoide de transiciones M" es correcto. Pero su contenido operativo viene de la teoría de autómatas, de la programación funcional (Bird, Blelloch) y del análisis numérico, no de CDL.
- Un test pre-registrado (T1) separa dos reglas de diseño para algoritmos por chunks. Gana la que sale del encuadre de monoides: la robustez depende de si el algoritmo usa inversos, no de si calcula en espacio log. La práctica ya la aplica (Mamba-2, GLA, UT/WY).
- Veredicto: **BAJO** como guía de diseño. Tiene un nicho **MEDIO** como lista de chequeos de homomorfismo.

## 1. (A) Qué dice CDL sobre monoides, textual

### 1.1 Dónde aparecen

| Lugar | Pág. | Qué dice (cita corta) | Peso |
|---|---|---|---|
| §1.1, motivación | 1–2 | "not all operations we may wish neural networks to align to are invertible (Worrall & Welling, 2019) or fully compositional (de Haan et al., 2020a)"; "we must go beyond GDL" | motiva; no nombra monoides |
| Ej. 1.3 | 3 | "we can identify one-object categories, whose morphisms are not necessarily invertible, with monoids" | definición |
| **Obs. 2.7** ("Remark") | 4 | "When our monad is of the form M × −, with M a monoid, algebras are equivalent to M-actions, i.e. functors BM → Set (…) and algebra morphisms are equivalent to natural transformations." Coincide con la equivarianza funtorial de de Haan et al. 2020a. Sigue: "But the connection here is much deeper—for any monad (…)" y pasa a teorías de Lawvere | observación; apunta a lo general |
| §2.2, apertura | 5 | "GDL (…) is fundamentally constrained by the axioms of group theory. Monads and their algebras, however, are naturally generalised beyond group actions." Lo que sigue son endofuntores, no monoides | la vía elegida |
| Ej. 2.12 | 6 | fold = morfismo de (1+A×−)-álgebras; "these operations (concatenating) are not group actions" | no invertible, vía endofuntor |
| Ej. D.8 | 18 | "'unary Lawvere theories' exactly correspond to monads of the form M × −, where M is a monoid" | apéndice |
| Ej. D.10 | 18 | semirretículo = "commutative idempotent monoid" | apéndice |
| Ej. E.7 | 19 | las mónadas A×− son fuertes "for any monoid A" | técnico |
| Ej. F.4–F.5 | 21 | 2-mónada de M-módulos; cociclos de monoides como morfismos laxos (asincronía, Dudzik et al. 2024) | apéndice |
| Teo. G.10 | 24 | las celdas laxas son **comonoides** (dual; no monoides) | Para |

[CDL-TEXTUAL, pp. indicadas]. Búsqueda en todo el texto: no aparecen "scan", "prefix", "semigroup", "tropical", "token", "language model", "chunk", "Krohn" ni "Nerode". "Attention" sólo aparece en §1 (citando a Vaswani como caso de GDL) y en referencias [VERIFICADO-NUM: grep sobre `pdftxt/`].

### 1.2 Las cuatro vías de generalización, y dónde quedan los monoides

Ordenamos el texto en cuatro ejes [NUESTRO; cada eje con su lugar CDL-TEXTUAL]:

| Eje | Qué se suelta | Dónde en CDL | Desarrollo |
|---|---|---|---|
| 1. Monoides | la invertibilidad | Obs. 2.7 (p.4), D.8 (p.18) | una observación; ningún ejemplo trabajado de capa |
| 2. Teorías con operaciones n-arias | la unariedad | App. D (pp.17–18): semianillos, retículos | apéndice; sin arquitectura nueva |
| 3. Endofuntores sin ecuaciones | las leyes de mónada | §2.2 (pp.5–7): listas, árboles, Mealy, Moore | central; RNNs y redes recursivas |
| 4. Parámetros y laxitud | la conmutación estricta | §3 (pp.7–9), App. F–J | central; tesis del paper (p.8) |

Los monoides son el eje menos desarrollado. Según D.8, las acciones de monoides son justo las teorías algebraicas con **sólo operaciones unarias**. GDL es el caso unario invertible. El resto del paper agrega operaciones de mayor aridad (ejes 2–3) y parámetros (eje 4).

### 1.3 Qué no dicen

- No hay ningún ejemplo de capa equivariante para un monoide no invertible. Los ejemplos no invertibles son álgebras de endofuntores [CDL-TEXTUAL pp.5–7].
- No dicen que las (1+A×−)-álgebras sean acciones del monoide libre A*. Es inmediato (§2), pero no está escrito.
- No hablan de scans, de algoritmos paralelos ni de asociatividad más allá de los axiomas de categoría. El fold es un morfismo de (1+A×−)-álgebras, recursivo y secuencial. Los homomorfismos de listas son de Bird; el scan, de Blelloch 1990; el tercer teorema de homomorfismo, de Gibbons 1996; la paralelización de scans por clausura de composición, de PLDI 1994 [CITADO-B].
- No mencionan atención, LLMs, tokens, costo, expresividad en precisión finita ni aprendibilidad.
- La tesis es explícitamente una posición. Dicen que Para "provide[s] a formal theory (…) establish[es] formal criteria for weight tying correctness and inform[s] design of new architectures" [CDL-TEXTUAL p.8]. La equivalencia que haría rigurosa la derivación de RNNs queda como Conjetura G.12 [CDL-TEXTUAL p.25].

### 1.4 Sobre la lectura del usuario

"Los monoides son una de las vías de generalización que proponen los autores": **cierta en parte**. Están en la motivación (no invertibilidad, p.1–2) y en la Obs. 2.7. Pero la vía que los autores desarrollan es la de endofuntores y Para. Los monoides quedan como una observación que conecta con de Haan 2020a y con Lawvere [CDL-TEXTUAL p.4].

## 2. (B1) El token mixer como acción de A* factorizada por M

**Hecho 1** [PROBADO-AQUÍ]. Una (1+A×−)-álgebra (X, x₀, r) es un A*-conjunto punteado. La acción es w·x = r(a₁, r(a₂, …r(aₙ, x))). Los morfismos de álgebras son las funciones equivariantes que preservan el punto. El fold de Ej. 2.12 es la órbita w ↦ w·x₀. *Prueba:* A×X→X es lo mismo que A→End(X), y por la propiedad universal del monoide libre eso es un morfismo A*→End(X). □ Coherente con B.19: la mónada libre de 1+A×− es A*×(−+1) [CDL-TEXTUAL p.15].

**Consecuencia 1: la equivarianza desde el libre es vacía** [PROBADO-AQUÍ, con CDL Obs. 2.13, p.6]. Toda recurrencia, lineal o no, es el único morfismo desde el A*-conjunto libre. En GDL, la equivarianza **restringe** la capa (circulantes, Obs. H.2). Acá no restringe nada: define qué es una recurrencia.

**Consecuencia 2: diseñar = elegir el cociente** [NUESTRO]. La recurrencia se factoriza A* → M ⊆ End(X) → X. Lo que se diseña es la imagen M, su representación compacta y la lectura.

| Mezclador | Cociente A*→M | Representación | Nota |
|---|---|---|---|
| Transformer (caché KV) | ninguno: M = A* | la caché crece con el prefijo | el estado es el prefijo |
| Ventana deslizante n | A* → D_n (monoide n-definido) | últimos n tokens | homomorfismo (§3) |
| Atención lineal sin compuerta | A* → (ℝ^{d×d}, +) | traslaciones S ↦ S + vkᵀ | **es un grupo**: caso GDL |
| GLA / Mamba-2 | afines con parte lineal diagonal en [0,1] | escalares o diagonales | no invertible en 0 |
| DeltaNet | ⟨I − βkkᵀ⟩ | WY/UT: I − WKᵀ, W de C×d | singular en β = 1 |
| S4 / LTI | el kernel conmuta con traslaciones de ℤ | convolución | GDL puro [CDL Obs. H.2, p.25] |

**Qué agrega CDL frente a autómatas y Krohn–Rhodes** [NUESTRO; resultados clásicos CITADO-B].

| Concepto | CDL | Teoría de autómatas / semigrupos |
|---|---|---|
| M-conjunto | funtor BM→Set, álgebra de M×− (Obs. 2.7) | semiautómata, conjunto de transformaciones (años 60) |
| capa equivariante | transformación natural | morfismo de autómatas |
| cociente mínimo | — | monoide sintáctico, Myhill–Nerode; rango de Hankel (Fliess 1974) en el caso lineal |
| capas apiladas | — (no hay producto de corona) | cascada = producto de corona; Krohn–Rhodes |
| qué lenguajes se reconocen | — | variedades de Eilenberg; star-free ⇔ aperiódico (Schützenberger) |
| parámetros, atado | Para, Teo. G.10 | — |

Lo que CDL agrega es uniformidad: el mismo cuadrado cubre grupos, listas y autómatas, y Para pone los parámetros. Para elegir M y contar capas no aporta ningún teorema. Esa parte es Krohn–Rhodes, Myhill–Nerode y complejidad de circuitos (Liu et al. 2023; Sarrof–Veitsman–Hahn 2024) [CITADO-B].

**Capas equivariantes para A* o M.** f: X→Y con f(a·x) = a·f(x) para todo token a. En Vect: f ρ_X(a) = ρ_Y(a) f.
- Desde el libre: vacía (Consecuencia 1).
- Entre representaciones genéricas: trivial. Un par genérico de matrices genera todo M_d (Burnside), y por Schur los únicos entrelazadores son escalares o cero [PROBADO-AQUÍ, argumento estándar]. La receta de GDL ("resolver la restricción y obtener un patrón de pesos compartidos") degenera.
- Útil sólo con estructura: con transiciones diagonales de decaimientos distintos, los entrelazadores respetan los canales. Las reducciones exactas del estado son proyecciones sobre subespacios invariantes: realización mínima, poda de canales inobservables [NUESTRO; es teoría de realización, CITADO-B].
- Ejemplo LLM concreto: comprimir la caché de atención lineal con un proyector fijo, f(S) = S P_U. Es equivariante a lo largo del morfismo de monoides k ↦ P_U k: f(aS + vkᵀ) = a f(S) + v(P_U k)ᵀ [PROBADO-AQUÍ]. Por eso no depende del cronograma de compresión. Una SVD adaptativa no es equivariante, y su resultado depende de cuándo se trunca.

## 3. (B2) Simetrías no invertibles en LLMs

| Operación | ¿Homomorfismo? | De qué a qué | Restricción de diseño | Etiqueta |
|---|---|---|---|---|
| Causalidad | sí: un LM causal es una máquina de Mealy, desplegada al coálgebra final (Ej. 2.11, 2.15) | coálgebras de I→O×− | ninguna nueva: es la máscara causal | CDL-TEXTUAL pp.5–6; final = funciones causales de streams: Rutten, CITADO-B |
| Algoritmo por chunks | sí, pero de **monoides** A*→M (no está en CDL) | A* → M | exacto en ℝ; en flotante, **no usar inversos de M** (T1) | PROBADO-AQUÍ + VERIFICADO-NUM |
| Ventana deslizante (last_n) | sí: last_n(uv) = last_n(last_n(u)·last_n(v)) | A* → D_n | L capas de SWA puras computan funciones (L(n−1)+1)-definidas: sin paridad global ni recuerdo fuera de la ventana | PROBADO-AQUÍ; es el argumento de campo receptivo |
| Sumideros + ventana (tipo StreamingLLM) | sí: (first_s, last_n) es morfismo a F_s × D_n | A* → F_s × D_n | ídem, más los s primeros tokens | PROBADO-AQUÍ; StreamingLLM CITADO-B |
| Desalojo por puntaje (tipo H2O) | no en general | — | la salida depende del cronograma (prefill por chunks contra token a token) | CONJETURA (fácil de medir) |
| Cuantizar KV por token | sí (token a token) | A* → Â* | por bloques de tokens, no: depende de la alineación | PROBADO-AQUÍ |
| Truncar el rango del estado | no: P_r(aS + vkᵀ) ≠ aP_r(S) + vkᵀ | — | depende de cuándo se trunca | PROBADO-AQUÍ |
| Truncar el contexto | sí (last_n) | A* → D_n | ídem ventana | PROBADO-AQUÍ |
| Re-tokenización | destokenizar δ: A*→B* **sí**; tokenizar τ: B*→A* **no** (BPE: τ(ab) = [X] ≠ τ(a)τ(b)) | — | ver abajo | PROBADO-AQUÍ; sesgo de tokenización: Phan et al. 2024, CITADO-L |

**Una restricción que sale de δ** [NUESTRO, CONJETURA de utilidad]. Si el estado es un B*-conjunto (bytes), basta restringirlo a lo largo de δ: ρ(token) = ρ(b₁)⋯ρ(b_k). El estado queda **invariante a la tokenización** en los bordes de token, a costo O(1) por token (el producto se precalcula). La invariancia es tautológica. Lo abierto es si la restricción de expresividad (ρ(token) en el submonoide generado por los bytes) cuesta pérdida de LM. No lo medimos.

## 4. (B3) Semianillos y teorías de Lawvere (App. D)

**Lo que CDL dice** [CDL-TEXTUAL pp.17–18]. Los morfismos de álgebras se leen como transformaciones naturales vía Kleisli y Lawvere. Los semianillos conmutativos tienen teoría de Lawvere, la de "finite polynomials", que Dudzik y Veličković 2022 relacionan con *message passing*. D.8 trata los monoides como teorías unarias; D.9 y D.10, los retículos. **No hay atención, log-semianillo ni tropical.**

**Lo nuestro** [NUESTRO].
- Fijada una consulta, la atención softmax es un morfismo desde el monoide conmutativo libre de pares (s, v) (multiconjuntos) al monoide de softmax en línea (m, l, o). Ese monoide es la suma del log-semianillo con normalización tropical (máx).
- Como es conmutativo, cualquier partición y orden de las claves da lo mismo en ℝ. Eso valida flash-decoding, split-KV y ring attention. La técnica es de Milakov–Gimelshein 2018 [CITADO-L] y FlashAttention [CITADO-B].
- Que todo morfismo desde el libre lo fije su valor en los singletons es el teorema de Deep Sets en otro idioma (Zaheer et al. 2017) [CITADO-B].
- Atención "tropical" (máx, +) es el límite de temperatura cero, la deshidratación de Maslov [CITADO-B]. Cambiar de semianillo, como en el parsing de semianillos de Goodman 1999 [CITADO-B], es lo que el lenguaje de Lawvere sugiere. No encontramos en CDL ninguna predicción sobre cuál conviene.
- Para todas las consultas a la vez, el cociente mínimo de la caché es el de Nerode para la lectura q ↦ Σ_j e^{q·k_j}(1, v_j). Es de dimensión no acotada. Cualquier estado finito, como en atención lineal, es un cociente con pérdida [PROBADO-AQUÍ, elemental].

## 5. (B4) Para, el comonoide y atar pesos (Teo. G.10)

**CDL** [CDL-TEXTUAL pp.8–9, 24–25]. Las celdas laxas de un álgebra de Para(T) son un comonoide en M: copiar Δ_P y borrar !_P. "The fact that we can duplicate or delete entries in vectors—the essence of tying weights—is the informal face of this comonoid structure." Desplegar una RNN usa Δ_P (Ej. J.1).

**Observación crítica** [PROBADO-AQUÍ]. En una categoría monoidal cartesiana, todo objeto tiene una **única** estructura de comonoide: la diagonal (Fox 1976 [CITADO-B]). *Prueba:* la counidad P→1 es única, y la ley de counidad fuerza π₁d = π₂d = id, o sea d = ⟨id, id⟩. □ Los ejemplos de CDL viven en Para(Set) o Para(Smooth), que son cartesianas (G.3, p.23), y la Conj. G.12 asume M cartesiana. Ahí G.10 dice que la única reparametrización coherente es copiar exactamente. No dice **qué** atar ni **cuánto cuesta**. G.10 sólo tendría contenido de diseño en una M no cartesiana o con costos.

**Para LLMs** [NUESTRO]. Atar entre capas (ALBERT, Universal Transformers, transformers recursivos), entre cabezas (MQA/GQA) o embedding con unembedding es Δ_P. CDL certifica que la composición es coherente; no ordena las opciones.
- La versión "casi copia" ya existe. *Relaxed Recursive Transformers* (arXiv:2410.20672, ICLR 2025) comparte un bloque y agrega LoRA por capa, inicializado con SVD truncada del residuo. El rango va de recursivo a vanilla [CITADO-L]. En el lenguaje de la nota es una 2-celda laxa con costo.
- **P2.3** de la nota pone precio a Δ_P: ½(p−q)ᵀA(A+B)⁻¹B(p−q), con el óptimo u* = (A+B)⁻¹(Ap+Bq). Es Fisher merging (Matena–Raffel 2022) [CITADO-B].
- **P5.6** (Wasserstein–Fisher–Rao como métrica del comonoide: copiar = fusionar átomos, borrar = llevar masa a cero) sigue [CONJETURA].
- Por la observación de Fox, esto es justo lo que haría falta para que G.10 diga algo: pasar a una M con costos. Pero el contenido lo pone Fisher, no CDL.

## 6. (B5) Lo que CDL no da

| Pregunta de diseño | ¿CDL? | Quién la contesta |
|---|---|---|
| Costo (FLOPs, memoria, pared) | no | análisis de kernels y medición (RESPUESTA_CORREGIDA: KDA por pares, mismos FLOPs, ~9× más lento) |
| Forma por chunks compacta | no | álgebra lineal numérica (WY 1987, UT), Blelloch [CITADO-B] |
| Expresividad en precisión finita | no | Krohn–Rhodes, Merrill, Sarrof et al., Grazzi et al. [CITADO-B] |
| Aprendibilidad, dinámica de optimización | no | — |
| Optimalidad ("no hay ley más barata") | no | falsa en general (crítica matemática, #5) |
| Equivarianza aproximada o con costo | no (laxo = 2-celda sí o no) | nota §1.3, P1.C, P2.3 [NUESTRO] |
| Numérica (overflow, cancelación) | no | T1, T2 |

## 7. (C) Predicciones falsables y tests

Las predicciones se escribieron antes de correr nada, en `PREREGISTRO.md` (20:20 h). Todo en CPU (M1), numpy 2.5.5, con `-I`; cada script tarda menos de 5 s.

### T1 (corrido). ¿La robustez de un algoritmo por chunks la decide "usar inversos" o "calcular en log"?

**Pregunta.** Para S_t = a_t S_{t−1} + v_t k_tᵀ, el encuadre de monoides dice que el algoritmo por chunks es el homomorfismo A*→M evaluado por bloques. Si usa el **grupo de fracciones** (dividir por productos acumulados, restar sumas acumuladas), falla cerca de los elementos no invertibles (a → 0). Llamamos a esto la regla R-inv. El folklore dice "hacelo en espacio log" (R-log).

**Diseño 2×2 en fp32**, contra una referencia secuencial en fp64. T = 1024, d = 16, compuertas −log a ~ Exp(μ), μ ∈ [0,003; 30], C ∈ {16, 64, 256} y 4 semillas.

| Régimen | frac-lin (lineal, inversos) | log-sub (log, inversos) | seg-lin (lineal, monoide) | seg-log (log, monoide) | rec32 |
|---|---|---|---|---|---|
| Λ_max < 88, sin ceros | ≤ 4,2e-6 | ≤ 2,4e-5 | ≤ 3,0e-6 | ≤ 3,5e-6 | ≤ 3,4e-6 |
| Λ_max 224–2790, a > 0 | **no finito** (91–99 %) | 2,6e-5 – 2,9e-4 | ≤ 1,7e-6 | ≤ 1,7e-6 | ≤ 1,6e-6 |
| μ = 30 (3,1 % de compuertas = 0 por underflow fp32) | no finito | **no finito** (98 %) | 1,5e-6 | 1,5e-6 | 1,2e-6 |
| 1 % de compuertas exactamente 0 | no finito (79–100 %) | **no finito** (79–98 %) | ≤ 3,3e-6 | ≤ 3,3e-6 | ≤ 4,3e-6 |

Error = máx |o − o_ref| / RMS(o_ref). Λ_max es la mayor log-decaída acumulada dentro de un chunk [VERIFICADO-NUM: `out/e1_summary.txt`, `out/e1_threshold.txt`, `out/e1_slope.txt`].

| Predicción | Resultado |
|---|---|
| P1: todo coincide si Λ < 20 | sí |
| P2: frac-lin falla cuando Λ_max ≳ 88,7 = ln(FLT_MAX) | sí. En 108 corridas la separación es perfecta (OK con Λ ≤ 87,7; falla con Λ ≥ 224). Barrido fino con compuertas constantes: OK hasta 88,0; falla desde 88,5 (1,6 % no finito; 26 % en 89; 88 % en 90). Corre ~0,5 antes porque la suma Σ v k/Γ desborda antes que cada término |
| P3: log-sub finito sin ceros; error ∝ Λ | sí con compuertas aleatorias (pendiente log-log 0,83; error ≈ 2·ε₃₂·Λ en la mediana). **No** con compuertas constantes: 1,1e-6 aun con Λ = 10⁴, porque los pares con decaimiento O(1) tienen L_t = L_s exacto. Con ceros, NaN, como se predijo |
| P4: seg-lin y seg-log robustos en todo | sí: máx 3,5e-6 en todos los regímenes, ceros incluidos |
| P5: frac-lin con ceros, no finito | sí |
| Invariancia al tamaño de chunk (chequeo de homomorfismo) | seg-*: ≤ 3,9e-6 siempre. log-sub: hasta 4,2e-4 y después no finito. frac-lin: no finito desde μ = 1 |

**Veredicto T1.** R-log queda refutada: seg-lin, lineal y sin inversos, es robusto, y log-sub, en log y con inversos, falla. R-inv sobrevive.

**T1b (DeltaNet, corrido).** Transiciones H = I − βkkᵀ: son elementos de grupo si β ≠ 1, ortogonales si β ∈ {0, 2}. T = 256, d = 16. Error máximo en fp32:

| β | frac, claves indep., C=64 | frac, claves correlacionadas, C=64 | seg (todas) | ut (todas) |
|---|---|---|---|---|
| 0,1 | 3,3e-6 | 4,7e-4 | ≤ 6,4e-6 | ≤ 1,8e-6 |
| 0,9 | 2,1e3 | 3,9e4 | ≤ 6,4e-6 | ≤ 2,8e-6 |
| 1,0 | 1,9e5 | 1,1e4 | ≤ 6,4e-6 | ≤ 3,5e-6 |
| 1,5 | 4,0e-5 | **7,4e3** | ≤ 6,4e-6 | ≤ 5,8e-6 |
| 2,0 | 5,2e-6 | 5,7e-6 | ≤ 6,4e-6 | ≤ 1,9e-5 |

- P6 se cumple: frac es catastrófico cerca de β = 1 y bueno con reflexiones (β = 2).
- No predicho: frac también falla con β = 1,5 y claves alineadas. La variable que manda es el condicionamiento del producto prefijo, no la invertibilidad de cada factor: productos de contracciones invertibles quedan casi singulares.
- P7 se cumple: seg y UT andan en β = 1. UT se degrada levemente cerca de β = 2 con claves correlacionadas (2e-5).
- Datos en `out/e1b_summary.txt` [VERIFICADO-NUM].

**Lectura honesta.** La regla ya está en la práctica:
- el `segsum` "more stable" de Mamba-2 hace la suma enmascarada sin restar, frente a `segsum_unstable` (cumsum y resta) [CITADO-L: `mamba_ssm/modules/ssd_minimal.py`];
- GLA usa chunking de segundo nivel porque los productos de compuertas "can be extremely small" (§3.2–3.3, arXiv:2312.06635) [CITADO-L];
- WY/UT nunca invierte transiciones.

El encuadre **re-deriva** la práctica con un enunciado limpio, "no usar el grupo de fracciones de un monoide no invertible". No descubre nada nuevo. Lo mismo puede decirlo un analista numérico sin CDL. Sí explica los NaN de DECISION §2 (compuertas 0 o con underflow).

### T2 (corrido). Softmax en línea como homomorfismo; el papel del máximo (tropical)

Una consulta, n = 4096, scores uniformes en [−s_max, s_max], C ∈ {1, 16, 128, 4096}, orden directo y permutado [VERIFICADO-NUM: `out/e2_summary.txt`].

| Predicción | Resultado |
|---|---|
| P8: con máx, desviación entre chunkings ≤ 1e-6 (fp32) y ≤ 1e-2 (fp16) | **falla en tolerancia**: fp32 hasta 1,3e-5; fp16 hasta 0,18 (acumuladores fp16, C = 1). En ℝ es homomorfismo; en flotante la suma no es asociativa. Por eso se acumula en fp32 |
| P9: sin máx, no finito justo cuando un score supera 88,7 (fp32) u 11,09 (fp16) | **falla en el umbral**: fp32 ya desborda en s_max = 88; fp16 desde 8 (5/8 finitos) y en todo desde 10. Desborda la suma acumulada, no un término. Con máx, nunca |

Las dos predicciones cualitativas se cumplen: el máximo es necesario, y el homomorfismo vale en ℝ pero no en fp16. Las cuantitativas, no. T2 no discrimina nada nuevo: confirma práctica estándar.

### T3 (propuesto, no corrido). ¿Ponerle precio al comonoide mejora qué y cómo atar?

- **Montaje.** GPT-2 small en CPU. Fisher diagonal con unos 5·10⁴ tokens. Atar pares de capas adyacentes (inicialización de un transformer recursivo), sin reentrenar.
- **Predicciones.** (a) El promedio con pesos de Fisher (P2.3) da menor aumento de pérdida que el promedio simple en ≥ 80 % de los pares. (b) El costo predicho por P2.3 ordena el aumento real con Spearman ≥ 0,6.
- **Falsación.** (a) < 60 % o ρ < 0,3.
- **Qué mide.** El valor de la geometría de Fisher, no el de CDL. G.10 sólo nombra la copia.
- **Riesgo.** Atar capas enteras no es una perturbación chica (bandera ‖T‖ de P2.2). Hay que compararlo con la inicialización de Relaxed Recursive Transformers.

### Qué distinguen estos tests

T1 es el único que enfrenta dos reglas de diseño, y gana la del encuadre de monoides. Pero esa regla ya es práctica corriente. T2 confirma práctica. T3 mediría lo que agregamos nosotros (Fisher), no CDL. Ningún test muestra un diseño que el encuadre de CDL produzca y que no exista ya.

## 8. (D) Veredicto

**BAJO** como guía de diseño de arquitecturas de LLM. **MEDIO** en un nicho: verificación y chequeos.

- **Dónde rinde.**
  - Chequeos de homomorfismo baratos: invariancia al tamaño de chunk, al orden y al cronograma de compresión.
  - La regla "sin inversos" (T1).
  - Clasificar operaciones de caché y contexto (§3).
  - Hacer explícito que la equivarianza desde A* es vacía: la decisión está en M y su representación.
- **Qué es re-etiquetar.**
  - Token mixer = semiautómata (años 60).
  - Forma por chunks = scan (Blelloch, Bird, PLDI 1994).
  - Atención = agregación de multiconjuntos (Deep Sets, softmax en línea).
  - Atar pesos = copiar en una categoría cartesiana (Fox).
  - Ventana = monoide definido (campo receptivo).
- **Qué no da.** Costo, expresividad, aprendibilidad ni optimalidad (§6).
- **Coherencia con DECISION.md.** Esto no cambia las compuertas del 8-dic. Si acaso, la regla sin inversos y los chequeos de homomorfismo entran en la suite adversa 0c del compilador.

## 9. Ataques esperados

1. *"La regla sin inversos no es de CDL."* Correcto: CDL no tiene grupo de fracciones ni numérica. La regla sale de leer el chunk como homomorfismo de monoides, que es Bird/Blelloch. Por eso el valor es BAJO.
2. *"Burnside–Schur no aplica a transiciones estructuradas."* Correcto: con diagonales hay más entrelazadores (§2). La afirmación es para representaciones genéricas.
3. *"La lectura de Fox vacía a G.10."* Sólo en M cartesiana, que es el caso de CDL. En una M con costos o probabilística, G.10 sí restringe; eso está abierto (P5.6).
4. *"Escala de juguete."* T1 y T2 usan numpy en CPU, sin bf16 ni tensor cores. Los umbrales (88,7; 11,09) son propiedades del formato y valen igual en GPU. Las magnitudes de error, no necesariamente.

## 10. Archivos

- `PREREGISTRO.md`: predicciones previas.
- `scripts/e1_scalar_gate.py`, `scripts/e1_analyze.py`, `scripts/e1_threshold.py`: T1.
- `scripts/e1b_deltanet.py`: T1b.
- `scripts/e2_online_softmax.py`: T2.
- `out/*.txt`, `out/*.json`: salidas.
- `pdftxt/p*.txt`: texto de CDL por página.

Reproducir con `/private/tmp/claude-501/s/407049703035/scratchpad/venv_np2/bin/python -I scripts/<script> out/<salida>.json`.
