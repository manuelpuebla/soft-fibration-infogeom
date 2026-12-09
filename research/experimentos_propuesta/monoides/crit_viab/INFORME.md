# Crítica de viabilidad y valor: monoides (P1, P2, P3)

8-dic-2026. Revisor adversarial de viabilidad. Leí las tres propuestas, `DECISION.md`, `RESPUESTA_CORREGIDA.md`, `critica_viabilidad.md`, `puente_gdl_cdl.md` §1, §3 y §10.5–10.6, y `consolidado-investigacion.md` §0–1.

Corridas propias en este directorio, con `venv_np2 -I`, todas en CPU y de menos de 2 minutos:
- `k1_gemm_shapes.py` → `k1_out.txt`: re-censo de la forma de dos niveles de P1, separando los GEMM por forma.
- `k2_best_partition.py` → `k2_out.txt`: control del piloto 3 de P3, con una mejor búsqueda de particiones.
- `rerun_e2_indecomp.txt` y `rerun_e4_gk.txt`: reproducen las salidas de P1, idénticas.

Etiquetas: [MEDIDO-AQUÍ], [DERIVADO-AQUÍ] (cuenta en el texto, sin medir), [LEÍDO] (fuente leída hoy), [CONJETURA].

## 0. Resumen

- **Ninguna de las tres propuestas cambia el orden de DECISION.** El embudo sigue primero. Cambian tres cosas chicas:
  - el alcance y el filtro del piloto 0e;
  - tres chequeos que se suman a 0c;
  - una hipótesis opcional para el experimento de conversión del marco.
- **PD-SSM de dos niveles** es el artefacto más concreto, pero no el de mejor valor por costo. Le faltan tres costos:
  - **Generar P.** El paper de PD-SSM lo mide como el costo dominante: la variante diagonal es 7× más rápida que PD-SSM en una A100 [LEÍDO].
  - **El backward**, con el estimador que usa PD-SSM [DERIVADO-AQUÍ].
  - **El tiempo en tensor cores.** Con su propio modelo κ, la forma falla A3(ii) en casi todas las configuraciones [MEDIDO-AQUÍ].
- **El modelo κ no decide nada cerca de 1.** El veredicto cambia de signo dentro de su propia banda de incertidumbre. Sirve para descartar lo que está 10× afuera, como el semianillo tropical.
- **Fuera de lo afín: NO-GO para la búsqueda con agentes.** El espacio realista es "dentro de lo afín, menor costo", y ése también depende de 0b y de la métrica del jefe.
- **P3 exagera la derrota de la fibración suave.** Con una búsqueda de particiones mejor:
  - en r = 2 empata con la truncación espectral;
  - en r = 3, el K plantado, pierde una mediana de 1,6–2×;
  - en r = 8 pierde 21–69×, no 10³.

  La dirección sí es robusta: a igual dimensión, lo lineal le gana a las particiones (Eckart–Young). Eso pega en una frase de la nota (§3.5), no en los resultados del repo.
- **El código de Velarde no afecta ningún número del repo:** el repo no lo ejecuta. Sí afecta dos textos: el arte previo de T5 en `teoremas-candidatos.md` y el lenguaje de "fibras" de cabezas en H7.8c y en `run_attn_prune.py`.

## 1. Hallazgos

### BLOQUEANTES (para las piezas que los tienen; ninguno bloquea DECISION)

**B1. El censo de PD-SSM de dos niveles omite el costo que el paper original mide como dominante.**
- PD-SSM genera P por token con una selección suave sobre un diccionario de matrices N×N, seguida de un *hardmax* por columna. Lo mide en una A100 con L = 64 y D = 5632: la variante diagonal es **7× más rápida** que PD-SSM, y los autores le atribuyen el sobrecosto "mainly" a generar P [LEÍDO: arXiv 2509.22284, HTML].
- P1 toma f como dato (`c_monomial_chunk.py` sortea `f` al azar). Generar P cuesta del orden de K_dict·d² flops por token y por cabeza, más d² comparaciones [DERIVADO-AQUÍ].
  - Con d = 64 y K_dict = 8 son ≈ 3,3·10⁴ flops. El mezclador entero cuesta 3,1·10⁴ por token (`k1_out.txt`, d = 64, C = 64).
  - Si P se materializa, son d² valores por token y por cabeza, unas 20× las proyecciones q, k, v. Es tráfico de memoria, no flops.
- **El censo de A3 tiene que incluir la generación de parámetros. Si no, es explotable** (ver B3).

**B2. El backward no es un detalle de ingeniería** [DERIVADO-AQUÍ, sin medir].
- PD-SSM entrena reemplazando el gradiente del *hardmax* por el de la softmax [LEÍDO]. Ese estimador necesita ∂L/∂P_t completo, denso d×d, porque la jacobiana de la softmax mezcla toda la columna.
- Con estado vectorial (PD-SSM original), ∂L/∂A_t = δ_t x_{t−1}ᵀ es de rango 1. Su costo es O(d²) por token.
- Con el estado matricial de P1 (S ∈ ℝ^{d_v×d}), ∂L/∂A_t = S_{t−1}ᵀ G_t cuesta d²·d_v por token y pide S_{t−1} en cada paso, justo lo que el chunking evita. Es el término d³ que prohíbe A3(i).
- Hay salidas: un estimador ralo (sólo la entrada elegida y unas pocas candidatas) o recomputar por chunks. Pero cualquiera cambia la receta con la que PD-SSM obtuvo sus resultados de expresividad.

**B3. "85–93 % GEMM" cuenta GEMMs que el propio A3 no acepta** [MEDIDO-AQUÍ, `k1_out.txt`].
- A3 pide las tres dimensiones ≥ m₀ ≈ 16. Con sub-chunks c = 4 u 8, los bloques fuera de la diagonal son GEMMs c×d×c.
- Filtrando por forma, la fracción baja de 0,88 a 0,71–0,73 (d = 32) y de 0,93 a 0,75 (d = 64, C = 128, c = 8).
- Con κ_o = 15, la razón κ·(no-TC)/TC da:

| d | C | c | GEMM total | GEMM con min ≥ 16 | κ=1 | κ=4 | κ=15 |
|---|---|---|---|---|---|---|---|
| 32 | 64 | 8 | 0,885 | 0,726 | 0,38 | 1,51 | 5,66 |
| 32 | 64 | 16 | 0,854 | 0,854 | 0,17 | 0,69 | 2,57 |
| 64 | 128 | 16 | 0,917 | 0,917 | 0,09 | 0,36 | 1,35 |
| 128 | 128 | 16 | 0,939 | 0,939 | 0,07 | 0,26 | **0,98** |

  A3(ii) pide ≤ 1. Con κ = 15 sólo pasa, raspando, en d = 128 con c = 16. Con κ = 4 pasa en todas las de c = 16.
- **El veredicto depende de un κ que nadie midió.** Además, en H100 el wgmma usa M = 64. Un GEMM 16×d×16 lo llena a 1/4, salvo que se apilen los sub-chunks.

**B4. Lugar 1 (fuera de lo afín) no tiene un candidato que pase las tres compuertas a la vez.** Las compuertas son forma por chunks con GEMM, deduplicación decidible y relevancia para la métrica.
- Los candidatos en el sentido (α) de P1 (tropical, Lindley, \tilde{SL}₂) pierden el GEMM exacto. El (max,+) cuesta 78–255× un GEMM fp32 en CPU (`d_out.txt` de P1). Ni siquiera hace falta κ para descartarlo.
- La deduplicación tropical es indecidible (Krob).
- En el sentido (β), el arte previo es NFSM, cuyo monoide es T_d: lineal one-hot.
- Con agentes sólo se encontrarían variantes de eso. **NO-GO.**

### IMPORTANTES

**I1. El modelo κ es una cota dimensional, no un dato.**
- Los dos picos son reales: 67 TF en FP32 contra ≈ 989 TF en BF16, y 3,9 TF de funciones especiales contra 989 TF.
- Su cociente, como peso de gather, scatter y solves, no está validado:
  - un gather en GPU depende de la memoria compartida y de los conflictos de banco, no del pico FP32, así que κ_o puede quedar corto;
  - los kernels por chunks de FLA no saturan los tensor cores (a d = 64–128 son en buena parte de memoria), así que el κ efectivo puede ser menor.

  La banda razonable es κ_o ∈ [3, 30] [CONJETURA].
- Dentro de esa banda, la tabla de B3 cambia de veredicto.
- **Uso correcto:** filtro grueso, que descarta lo que está más de 10× fuera de la dominancia. Nunca para ordenar sobrevivientes. Eso coincide con lo ya aceptado: "los FLOPs filtran; no ordenan".

**I2. La expresividad que compra PD todavía no tiene enlace con ninguna métrica.**
- Las sintéticas no predijeron la pérdida (ρ entre −0,24 y 0,21, DECISION §1).
- El paper de PD-SSM reporta exactitud en tareas de autómatas y en un híbrido, no pérdida de LM a escala [LEÍDO, abstract].
- El competidor maduro para "seguir un DFA" es DeltaProduct, que tiene kernels en FLA. Una transposición es una reflexión de Householder con β = 2.
- Sin una métrica del jefe que premie el seguimiento de estado (código, agentes de horizonte largo), PD de dos niveles no tiene mercado aunque sea rápido.

**I3. El filtro de ⊕ deja pasar cascadas, y las cascadas no son nuevas** [P1 E2, reproducido: `rerun_e2_indecomp.txt` idéntico].
- [[DN₆, εC], [0, PD₅]] es indescomponible para todo ε ≠ 0.
- Una matriz de transición triangular por bloques es una **cascada**: dos capas lineales apiladas sin no linealidad en el medio. Es el producto de Krohn–Rhodes, que un modelo de varias capas ya tiene gratis.
- La regla para 0e: **misma semisimplificación (factores de composición) que una ⊕ de leyes del archivo ⇒ duplicado**, salvo que cambie un invariante de expresividad en el modelo fijado.
- Hacen falta además m ≥ d muestras y una tolerancia fijada de antemano. P1 muestra que con m < d el filtro da falsos "descomponibles", y que con ε = 10⁻⁹ el veredicto depende de la tolerancia.

**I4. g(k) no sirve como señal graduada de calidad, y premia lo caro** [P1 E4, reproducido: `rerun_e4_gk.txt` idéntico].
- No separa β ∈ (0,1) de β ∈ (0,2) (paridad), ni PD de GLA.
- Una suma directa o un n_h mayor lo inflan.
- Si se usa como recompensa, el agente aprende a agrandar la representación. RESPUESTA_CORREGIDA (paso 4) lo propuso justamente para resolver la señal rala (B2 de `critica_viabilidad.md`). **Ese problema queda abierto otra vez:** no hay una señal graduada de calidad. Es una razón más para que 0e sea una comparación contra la enumeración y no un bucle de optimización.

**I5. El control "enumeración sin LLM" tiene que cruzar plantillas conocidas con familias conocidas.**
- P1 encontró la forma de dos niveles de PD en una tarde, aplicando el chunking secundario de GLA a las monomiales.
- Si la enumeración de 0e no incluye el cruce {SSD, GLA de dos niveles, WY/UT} × {familias cerradas del archivo}, un hallazgo así parece descubrimiento del LLM cuando es una recombinación.
- No encontré una forma por chunks de PD con estado matricial publicada. Fue una sola búsqueda [LEÍDO, resultados de búsqueda]. Es novedad de ingeniería, no de álgebra.

**I6. La cota de Hankel B5 (P3) vale para un tipo de alumno que casi no se usa.**
- Pide lectura lineal desde el estado.
  - Las leyes de FLA (GLA, GDN) aplican RMSNorm y una compuerta de salida: la lectura no es lineal.
  - La atención lineal normalizada divide por zᵀφ(q): es racional.
  - En cualquiera de los dos casos, la cota vale sólo para el numerador antes de normalizar.
- La versión KL trae la constante e^{−2B}/2C. Con C = 5·10⁴ clases y logits acotados por B ≈ 10–20, la cota es ≈ 0.
- El bloque de Hankel usa empalmes u·v que no están en la distribución. Un alumno entrenado con texto natural no está obligado a andar bien en ellos, así que la cota acota el error sobre el bloque, no la pérdida en la distribución.
- Lo que sí es legítimo: **por capa** (como la transferencia de atención capa por capa), con entradas vectoriales y transiciones que dependen de x_t, rank H ≤ d sigue valiendo. Cuenta d por fila de salida en atención lineal [DERIVADO-AQUÍ].
- El arte previo del espíritu está en las cotas de estado para recall (Zoology/Based, por comunicación) y en la compresión de SSM por valores de Hankel, que P3 ya cita.

**I7. El piloto 3 de P3 confunde la clase con el optimizador** [MEDIDO-AQUÍ, `k2_out.txt`].
- Reemplacé el k-means KL de P3 por una fusión codiciosa más movidas locales, sobre **el mismo objetivo de evaluación** y con la misma construcción del cociente. Es una cota optimista para cualquier fibración suave con ese cociente.
- Cociente KL(mejor partición) / KL(espectral), mediana de 5 semillas:

| σ | K=2 | K=3 (plantado) | K=5 | K=8 |
|---|---|---|---|---|
| 0,1 | 1,1 | 2,0 | 14 | 65 |
| 0,3 | 1,0 | 1,8 | 15 | 69 |
| 1,0 | 0,92 | 1,6 | 3,8 | 21 |

- P3 decía "la espectral gana desde r = 2, por 2×–10³×". Con un optimizador mejor:
  - en K = 2 empatan;
  - en el K estructural pierde unas 2× (rango 0,5–9×; en algunas semillas gana la partición);
  - la brecha crece cuando K supera la estructura, que es justo cuando la partición tiene que absorber ruido.
- El k-means de P3 infla la brecha unas 10× en K = 8. Además no es monótono en K: es una falla de optimización, no de la clase.
- La dirección sigue siendo un casi-teorema: en ℓ₂ sobre el Hankel, la truncación es óptima entre todas las realizaciones de rango r (Eckart–Young), y las particiones son un caso particular.

### MENORES

- **M1.** La "discrepancia" de Velarde es en parte interna al paper. En la p. 21 definen ξ = |media de d| con ε = 0,1 y, en la misma página, Λ = media de |d|. El código usa Λ con *average linkage* y umbral 0,3 (`plot_mlp_fibrations_gral.py:55-59`, verificado). `multilayer_fibers` guarda `sizes_fibers` y `forward` no los usa (verificado, `models.py`).
- **M2.** El contraejemplo de las ReLU muertas es correcto. Ataca la compresión 5–6× de Velarde, que cuenta como "fibra" a un 40–60 % de nodos muertos, no al repo.
- **M3.** T2 de P2 (softmax en línea) confirma práctica y no discrimina. T3 (Fisher para atar capas) mediría el marco, no CDL, y compite con el único experimento del marco ya aprobado.
- **M4.** RESPUESTA_CORREGIDA, línea 23, dice que las monomiales de PD-SSM no tienen forma por chunks con matmul. Es falso (P1). Hay que corregirlo: "tienen forma por chunks exacta, en dos niveles; que sea rápida no está demostrado".

## 2. Respuestas a las preguntas

**1. Qué cambia DECISION o 0e.** Ver §4. Se agregan tres chequeos a 0c, cinco cambios a 0e y una hipótesis (c) opcional al experimento del marco. PD de dos niveles queda como ítem condicionado después de 0b. No se reordena nada.

**2. PD-SSM de dos niveles.**
- Es la pieza más concreta, no la más accionable.
- Para que valga, en este orden:
  1. censo completo, con generación de P y backward con un estimador explícito, más error en bf16 emulado: 2 días, CPU;
  2. métrica del jefe que premie el seguimiento de estado;
  3. prototipo Triton, fwd + bwd, contra GLA y DeltaProduct n_h = 2 de FLA con el mismo d en H100: 1–2 semanas y ≤ 10 H100-h.
- El paper de PD-SSM publica código (`IBM/expressive-sparse-state-space-model`), con scan paralelo de estado vectorial y sin kernel por chunks. Es la base de comparación del paso 3 para el estado vectorial.
- κ, por ahora, es un número con forma de dato (I1).

**3. Lugar 1.**
- NO-GO para la búsqueda con agentes (B4).
- El espacio realista es dentro de lo afín y a menor costo. Ahí 0b decide si la especialización tiene mercado, y 2610.28887 ya busca con agentes sin certificados.
- Lo que sí queda de P1 §B es una nota de una página con el porqué (Hankel infinito o η-robustez). Sirve para no volver a abrir el tema.

**4. Hankel y destilación.**
- Hoy es un resultado de libro con un uso posible: un diagnóstico sin entrenar para elegir qué cabezas o capas conservar como atención en una conversión híbrida.
- Para dimensionar el estado no sirve: d lo fija el hardware (64 o 128).
- El experimento que lo decide se describe en §4(c). Su criterio: ρ de Spearman ≥ 0,6 entre la cola de Hankel por cabeza (antes de normalizar) y el error de destilación local con el mismo d, sobre ≥ 48 cabezas. Parada si ρ < 0,3.

**5. Fibraciones suaves del repo.**
- **El piloto compara cosas distintas.** El repo evalúa **recuperación de la partición** (ARI contra fibras plantadas, H6–H7; GRN en H7.6). P3 evalúa **compresión a igual dimensión** por KL predictivo. La truncación espectral no produce partición, así que no compite en ARI. H7.1, H7.6 y H7.7 quedan intactos.
- **Qué sí debilita.**
  - La tesis, en su lectura de compresión. "Proyección con presupuesto de error" tiene que decir: proyección sobre subespacios polidiagonales, dominada a igual dimensión por la proyección lineal libre. Su ventaja es interpretable y da un PFA válido. Pierde unas 2× en el K estructural y bastante más por encima.
  - `puente_gdl_cdl.md` §3.5, "contabilidad del piso de pérdida de cualquier compresión de estado (… estados cuantizados o recurrentes)". Para estados recurrentes continuos, la partición inducida es casi la discreta y el piso P1.1b es vacío. El piso correcto es B5 (Hankel). Hay que sacar "recurrentes" o remitir a B5.
- **Velarde.** Ningún resultado numérico del repo usa su código: `src/` no lo importa, y el cross-check del coloreo es contra Bertè (`tests/test_crosscheck_berte.py`). Dos ajustes de texto:
  - `teoremas-candidatos.md` (≈ l. 178) describe la ε-sincronía de Velarde con ξ y ε = 0,1. Lo operativo es Λ con *average linkage* a 0,3, el mismo algoritmo que `run_kepsilon.py` (*average linkage* sobre divergencias de a pares). La "cuña" de T5 se angosta a la divergencia y a las features distribucionales de in-vecinos. La idea de "suave por umbral y linkage" ya estaba.
  - H7.8c dice "las cabezas forman fibras", y la docstring de `run_attn_prune.py` invoca el Teo. 3 en la dirección falsa (sincronía ⇒ fibra). Son clusters de perfiles. El consolidado ya admite que no hay fibras verdaderas.

**6. CDL (P2).**
- Al jefe hay que decirle esto: CDL da un **lenguaje uniforme**, no un generador.
  - Para secuencias, la equivarianza desde A* es vacía: define la recurrencia, no la restringe.
  - Atar pesos es copiar en una categoría cartesiana (Fox).
  - El contenido operativo viene de autómatas (Krohn–Rhodes, Myhill–Nerode), de scans (Blelloch, Bird) y de análisis numérico.
  - Su valor en el sistema es **especificar qué chequear** (homomorfismos), no **qué buscar**.
- Esto coincide con §10.5 de la nota: "eliminar regiones con equivalencias aproximadas no se sostiene".
- 0c cubre en parte los chequeos de P2: compuertas en 0, negativas y con underflow. Faltan, explícitos:
  - la invariancia al tamaño de chunk (C ∈ {16, 32, 64, 128}, con L no múltiplo de C);
  - la auditoría "sin inversos": ninguna división por productos acumulados ni resta de log-sumas acumuladas;
  - el condicionamiento del producto prefijo (T1b: frac falla con β = 1,5 y claves alineadas).

**7. Riesgos explotables y controles que faltan.**

| Pieza | Cómo se explota | Control |
|---|---|---|
| g(k) | sumas directas o más factores inflan g sin expresividad nueva | no usarlo como recompensa; sólo como descriptor de costo |
| Filtro ⊕ | acoples ε triangulares (cascadas); m < d muestras; tolerancia | semisimplificación, regla de cascada, m ≥ d, tolerancia y banco de leyes transformadas fijados antes |
| Censo κ | GEMMs diminutos contados como GEMM; costos movidos a la generación de parámetros; backward omitido | clasificar por forma de tile H100 (M ≥ 64, K ≥ 16); el censo incluye generación de parámetros y backward; κ sólo filtra |
| Suite adversa congelada | sobreajuste a la suite | suite oculta más un generador con semilla revelada después |
| Enumeración de control | sin cruce de plantillas, la recombinación parece descubrimiento | enumerar {plantillas de chunk} × {familias} |
| Certificados de Hankel y d_C | bajar d con lectura no lineal (colapso B1) | la celda fija la clase de lectura, las capas y la aritmética |
| Dominio | certificar la expresividad con β ∈ (0,2) y la estabilidad con β ∈ (0,1) | ya aceptado: el mismo dominio para todo |

## 3. Tabla de decisión

| Pieza | Valor | Costo | Decisión | Criterio de parada |
|---|---|---|---|---|
| PD-SSM de dos niveles (P1 §C–D) | MEDIO-BAJO | 2 d CPU; si pasa, 1–2 sem Triton y ≤ 10 H100-h | **GO condicionado**: censo completo, después métrica del jefe, después 0b | El censo con generación de P y backward da κ=4·(no-TC)/TC > 1 en d = 128, o el backward cuesta > 3× el forward; en H100, fwd + bwd > 1,5× GLA o > DeltaProduct n_h = 2 con el mismo d |
| Modelo κ | BAJO como dato; MEDIO como filtro | 0 | GO sólo como filtro de > 10× | — |
| Lugar 1 con agentes | BAJO / NULO | 2 sem del piloto | **NO-GO**; archivar con la nota de P1 §B | Reabrir sólo si la métrica del jefe premia la η-robustez |
| Dedup por conjugación, ⊕ y ⊗ (P1 E1–E3) | MEDIO (sin esto, 0e se llena de basura) | 2–3 d | GO dentro de 0e | > 10 % de falsos "nuevos" en un banco de 20 leyes conocidas transformadas (conjugadas, sumas, cascadas ε) ⇒ no automatizar |
| g(k) | BAJO | 0 | Archivar como recompensa; queda como descriptor | — |
| Lean congelado más pruebas diferenciales (P1 E5) | MEDIO | ya está en 0a | GO (0a) | El de 0a |
| CDL como guía de diseño (P2) | BAJO | 0 | Archivar como generador | — |
| Chequeos de homomorfismo (P2 T1) | MEDIO | 1–2 d | **GO dentro de 0c** | — (son tests) |
| Fisher para atar capas (P2 T3) | BAJO-MEDIO | 1 sem | NO-GO ahora | Reconsiderar si el experimento del marco pasa (a) |
| Fibraciones = minimización de autómatas (P3 A) | NULO para diseño | 0 | Archivar | — |
| Cota de Hankel B5 como diagnóstico | BAJO-MEDIO | 2–4 d y 1–2 H100-h | GO condicionado, como (c) del experimento del marco | ρ < 0,3, o la cota queda > 100× por debajo del error logrado en todas las cabezas |
| B4 / d_C en el archivo de 0e (P3) | BAJO-MEDIO | 2–3 d CPU | GO sólo si 0e arranca | — |
| Fibración suave para comprimir estados de mezcladores | BAJO | — | **NO-GO** | — |
| HilbNets ↔ RNN (P3 D) | BAJO | 0 | Archivar | — |
| Correcciones de texto (nota §1.5 y §3.5, T5, H7.8c, RESPUESTA l. 23) | MEDIO (evita afirmaciones falsas) | horas | **GO** | — |

## 4. Cambios concretos

**A DECISION.md:**
- **§2 (0c).** Agregar la invariancia al tamaño de chunk (con L no múltiplo de C), la auditoría "sin inversos" y el condicionamiento del producto prefijo. +1–2 días, 0 GPU.
- **§2, nuevo ítem condicionado "0f: PD de dos niveles".**
  1. Censo completo en CPU (2 días).
  2. Compuerta: la métrica del jefe premia el seguimiento de estado.
  3. Triton fwd + bwd contra GLA y DeltaProduct en H100, después de 0b, con ≤ 10 H100-h.

  Parada: la de la tabla. Si la métrica del jefe no premia el seguimiento de estado, se archiva sin escribir el kernel.
- **§3 (marco), hipótesis opcional (c), pre-registrada.**
  - Hipótesis: la cola de Hankel por cabeza (Σ_{k>d} σ_k², antes de normalizar, sobre empalmes de entradas reales de la capa con |P| = |S| ≥ 256 y largo ≥ 512) predice el error de destilación local hacia un mezclador recurrente de dimensión d.
  - Requisitos: ρ ≥ 0,6 sobre ≥ 48 cabezas, y elegir las k cabezas "duras" por la cola queda a ≤ 10 % de PPL de elegirlas por el error entrenado.
  - Sólo si el catálogo de sustitutos incluye mezcladores recurrentes. +2 días, +1–2 H100-h.
  - Se cierra con el resto si (a) falla, salvo que los datos ya estén.
- **§4 (qué se descarta).** Agregar:
  - la búsqueda con agentes fuera de lo afín;
  - g(k) como recompensa;
  - la fibración suave como método de compresión de estados;
  - CDL como generador de arquitecturas.

**Al piloto 0e (RESPUESTA_CORREGIDA, "Próximo paso"):**
1. **Alcance:** sólo dentro de lo afín, a menor costo y expresividad fija. Se saca el Lugar 1.
2. **Compuerta temprana:** si el mapa de ~40 leyes (paso 1, unos 3 días) no deja ninguna celda "abierta" compatible con A3, 0e se cierra antes de las 100 propuestas. Ahorra unos 7 días.
3. **Deduplicación:** semisimplificación, regla de cascada, m ≥ d muestras y tolerancia fijada; conjugación con testigo e invariantes (P1 E1). El banco de 20 leyes transformadas se arma antes, como control del filtro.
4. **g(k):** fuera del puntaje; queda en el archivo como descriptor de costo.
5. **Enumeración de control:** incluye {SSD, GLA de dos niveles, WY/UT} × {familias del archivo}.
6. **Éxito:** si la familia es conocida y la novedad es el algoritmo por chunks, cuenta sólo como "terna de ingeniería" y pasa a 0f, no al embudo.

**A notas existentes** (no toqué el repo; propongo):
- `puente_gdl_cdl.md` §1.5 (tesis): acotarla a "proyección polidiagonal". La compresión lineal libre la domina a igual dimensión (P3 y `k2_out.txt`).
- `puente_gdl_cdl.md` §3.5: sacar "recurrentes" del piso P1.1b, o remitir a la cota de Hankel.
- `teoremas-candidatos.md`, T5: corregir el arte previo de Velarde (Λ, *average linkage*, 0,3).
- `consolidado` H7.8c y la docstring de `run_attn_prune.py`: decir "clusters de perfiles", no "fibras", y no invocar el Teo. 3 en la dirección inversa.
- `RESPUESTA_CORREGIDA.md`, l. 23: lo de M4.

## 5. Tres líneas

- **Riesgo principal:** que el trabajo de monoides siga produciendo objetos correctos sin enlace con la métrica final (sintéticas con ρ ≈ 0; PD-SSM 7× más lento que la diagonal en su propio paper), con filtros que se engañan con cascadas ε, GEMMs diminutos y costos omitidos.
- **Versión mínima que vale hacer:** una semana-persona sin GPU. Los chequeos de homomorfismo en 0c, el filtro de dedup con su banco de control y la enumeración con plantillas para 0e, y el censo completo de PD con generación de P y backward. Cero H100 hasta tener la métrica del jefe.
- **Orden:** embudo fase 0 y 0a–0d como están. Los chequeos de P2 dentro de 0c (semanas 1–2). 0e, con los cambios y la compuerta temprana, después de 0a y 0d. 0f (PD en H100) sólo después de 0b y de la métrica. La hipótesis de Hankel sólo dentro del experimento del marco.
