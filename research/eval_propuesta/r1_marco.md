# Qué aporta el marco gdl_info + geometría de la información + CDL a la propuesta de descubrimiento automático de arquitecturas

Evaluación del 7 de diciembre de 2026. Responde a las seis preguntas del encargo sobre la idea 1 de la propuesta ("Simetrías y equivalencias aproximadas: eliminar regiones redundantes del espacio de búsqueda").

**Fuentes leídas.**

- `propuesta.md`, entera.
- `gdl_info/research/puente_gdl_cdl.md` v2.1: §0, §1, §3–§7, §9, §10 y los Apéndices A y B.
- `gdl_info/research/consolidado-investigacion.md`: §0, §1, §3–§6, §9 y el Ap. A.
- `resultados-fase7.md`, para la escala de H7.1.
- `git log` de gdl_info: el último commit es la nota v2.1 y no hay corridas de la fase 8.
- Los dos papers, en texto completo con `pdftotext`.
- `cdl.txt`, por grep: §3.1–§4.
- Seis búsquedas web, sólo para cifras de benchmarks NAS y precedentes. Están marcadas.

**Convenciones.**

| Marca | Significa |
|---|---|
| **[MEDIDO gdl_info: Hx]** | resultado empírico del repo, con su escala |
| **[NOTA: Px, ETIQUETA]** | enunciado de la nota puente, con su etiqueta de madurez (CITAR / ESPECIALIZAR / REFINAR / PUENTE / PROBADO-AQUÍ / ABIERTO) |
| **[PAPER]** | lo reporta uno de los dos papers de ecuaciones |
| **[LIT-web]** | cifra de literatura confirmada hoy con búsqueda; sólo vi resúmenes, no los papers |
| **[LIT-mem]** | citado de memoria, sin verificar |
| **[MÍO]** | interpretación o propuesta de este informe, sin evidencia directa |

---

## 0. Veredicto

**El aporte real es modesto y en su mayor parte organizativo. La idea no merece el primer lugar por impacto.**

**Lo que el marco no da.** No da un mecanismo demostrado para "eliminar regiones" de un espacio de arquitecturas:

- Nada de gdl_info se hizo en un contexto de búsqueda.
- Los modelos más grandes que tocó (distilbert, bert-base, gpt2) se **analizaron** ya entrenados. No se entrenaron, no se compararon arquitecturas y no se buscó nada.
- El obstáculo técnico central es componer costos de aproximaciones en serie, capa tras capa (composición horizontal). La propia nota lo deja **abierto** (P2.5).

**Lo que sí da** son tres cosas chicas y concretas:

1. **Una contabilidad correcta para identificaciones aproximadas.** No las trata como una relación de equivalencia: las trata como un orden de restricciones con costos monótonos que, si el costo es una métrica, se pueden componer verticalmente (P5.2).
2. **Dos consejos medidos para el motor geométrico.** No comparar con KL distribuciones picudas (como las de siguiente token): usar Hellinger o Bhattacharyya. Para perfiles promediados, L2.
3. **Un chequeo algebraico verificable.** Las leyes de álgebra de la mónada de distribuciones detectan si un agregador se puede re-asociar (P3.1–P3.2). Eso toca la idea A de la propuesta, pero para una clase chica de leyes de estado.

**Dónde ubicarlo.** En el sistema propuesto, esto entra como herramienta del motor geométrico y del embudo: diversificar el presupuesto de evaluaciones y llevar la cuenta del error. No entra como generador de ganancias por sí mismo. Para afirmar que ahorra evaluaciones hace falta un experimento que hoy no existe (§7).

---

## 1. Qué respalda hoy al marco, y a qué escala

| Tipo | Qué hay | Escala |
|---|---|---|
| Sintético | fibraciones plantadas, ruido logit/dirichlet/aditivo | H7.1: 6 fibras base, d=5, 20 semillas; las grillas de H6.x son del mismo orden |
| Grafos reales | *les misérables* (K=52), *karate*; redes regulatorias (*E. coli* 879 nodos, levadura 4562, *B. subtilis* 1812) | cientos a miles de nodos |
| Transformers | distilbert, bert-base, gpt2 **preentrenados**; se analizan filas de atención (72 cabezas en distilbert) | ~10⁸ parámetros; sin entrenamiento, sin búsqueda |
| Teoría | P1.A–P5.6, con pruebas en papel y chequeos numéricos (Ap. A, script de ~5 s) | **no hay nada formalizado en Lean** en gdl_info |
| Experimentos propuestos y **no corridos** | escort contra `centroid_power` (dirección 1), Aitchison (dir. 2), H8.1/H8.3 (dir. 3), fusión de neuronas en FFN (§10.4) | --- |

La nota se juzga a sí misma así:

- "Lo **demostrado** es elemental, y su valor es organizar" (§7).
- "Si ninguno [de los candidatos a contenido nuevo] rinde, la nota es sólo un glosario" (§9.2).

Este informe parte de esa autoevaluación y no la contradice.

---

## 2. Pregunta 1: dónde se enchufa en el sistema

Clases: (a) demostrado empíricamente en gdl_info; (b) resultado teórico u organizativo de la nota; (c) especulativo.

### 2.1 Agente investigador

| Enchufe | Clase | Respaldo | Juicio |
|---|---|---|---|
| A1. Heurística de diseño: "la invariancia fija la familia, el ruido o los datos eligen el miembro" (Chentsov + Banerjee) | (b) | [NOTA: P3.4, CITAR + PUENTE]. La propia nota marca que hay **dos** criterios de "apareado" (verosimilitud contra insesgadez) que para el ruido dirichlet eligen álgebras distintas | Sirve como prior para proponer geometrías y agregadores. No genera arquitecturas |
| A2. CDL como gramática tipada del generador | (c) para generar; (b) para describir | CDL es un *position paper* sin experimentos (§5.1) | Organizativo |

### 2.2 Motor matemático (Lean, categorías, e-graphs)

| Enchufe | Clase | Respaldo | Juicio |
|---|---|---|---|
| M1. Chequear las leyes de álgebra (unidad y multiplicación de 𝒟) de un agregador o mezcla propuesto: decide si la agregación se puede re-asociar (torres coherentes; t rondas = una sola agregación sobre caminatas de t pasos) | (b) el teorema; (c) su uso para leyes de estado | [NOTA: P3.1, P3.2, PROBADO-AQUÍ]. Ap. A: ξ^pot viola la ley entre 1.8·10⁻² y 2.7·10⁻¹; escort la cumple a ~10⁻¹⁶ | Es el enchufe matemático más concreto. Alcance chico (§5.2) |
| M2. Álgebra de costos para reescrituras aproximadas en un e-graph | (b) la parte vertical; (c) la aplicación | [NOTA: P5.2, PROBADO-AQUÍ]: 25 casos softmax lineales, holgura de hasta 0.18. [NOTA: P2.5, ABIERTO]: la composición horizontal | Necesario si se quieren aristas aproximadas. No alcanza para congruencia (§3.3) |
| M3. Compresión exacta por fibraciones (P1.A, P4.1) | (b) | PROBADO-AQUÍ | Comprime **grafos de datos**, no arquitecturas. Irrelevante salvo para GNNs |

### 2.3 Motor geométrico (simetrías, divergencias, equivalencias)

**G1. Qué divergencia usar para comparar candidatos por su salida.**

- Clase: (a) en un caso de laboratorio; débil aguas abajo.
- [MEDIDO: H7.8]: distilbert, 72 cabezas, kNN sobre filas crudas, tarea diagnóstica de predecir la cabeza de origen. Hellinger = Fisher–Rao 0.245, L2 0.053, KL 0.014 (el azar).
- [MEDIDO: H7.8c]: perfiles promediados. Estabilidad con L2 0.932, con KL 0.797, con Fisher 0.763.
- En la tarea real aguas abajo **empatan**: L2 0.744, KL 0.725, Fisher 0.745, línea de base 0.728.
- Juicio: el consejo negativo es sólido (KL es patológica con soportes casi disjuntos). El positivo, que la info-geometría gana, no está demostrado donde importa.

**G2. Clustering suave en lugar del cociente exacto.**

- Clase: (a) en sintético chico; (c) para arquitecturas.
- [MEDIDO: H7.1]: con 5 % de *rewiring*, el coloreo exacto da ARI 0.22 y el suave por features 0.92. Escala: 6 fibras, d=5, 20 semillas.
- [MEDIDO: H7.2], negativo: elegir K sin supervisión **no es confiable**.
- Juicio: la lección que transfiere es "no armar un cociente; agrupar por features y fijar K por presupuesto".

**G3. Costos de las 2-celdas en el espacio de parámetros (atar, podar, cuantizar) y Fisher merging.**

- Clase: (b); (a) sólo direccional.
- [NOTA: P2.2 CITAR + REFINAR; P2.3 PROBADO-AQUÍ, elemental; P2.4 CITAR].
- [MEDIDO: poda guiada por fibras, H7.8]: KL 3.36 contra 3.82 ± 1.84 al azar, gana en 19/30 textos, binomial p = 0.10. No es significativo.
- Juicio: aplica al **vecindario de compresión** de un candidato ya entrenado. No sirve para explorar arquitecturas.

**G4. Diagnóstico con ‖T‖ para saber cuándo confiar en un costo cuadrático.**

- Clase: (b).
- [NOTA: P2.2(ii), PROBADO-AQUÍ, exacto en logits]. [MEDIDO: H6.5]: Spearman +0.771, en sintético. H8.3 no se corrió.
- Juicio: es una bandera de confiabilidad secundaria.

**G5. Propagación del error de una sustitución con la profundidad.**

- Clase: (b).
- [NOTA: P1.2, PROBADO-AQUÍ sólo para capas de Markov]. Sus cotas son correctas pero holgadas: el peor cociente medido es 0.252, y 0.034 con teleportación. T4 para atención está ABIERTO.
- Juicio: sería la pieza necesaria para composición horizontal. Hoy no existe para capas reales.

### 2.4 Embudo experimental

| Etapa | Enchufe | Clase |
|---|---|---|
| 100k → 10k (estático) | M1 (chequeo de leyes) para la subclase de leyes de mezcla. La deduplicación exacta (isomorfismo, e-graphs) **no es del marco** | (b)/(c) |
| 10k → 1k (proxies) | Firma funcional + diversidad (G1 + G2): agrupar candidatos por Hellinger entre sus salidas y repartir evaluaciones por grupo. Hay precedentes que agrupan por salidas: DC-NAS (2020) y un NAS jerárquico de 2025 [LIT-web, sólo resumen] | (c) |
| 1k → 100 (sintéticos) | Nada generativo. Un consejo [MÍO]: medir las distancias sobre **sondas dirigidas**, no sobre la distribución promedio (§3.2, problema 5) | (c) |
| 100 → 10 (pretraining chico) | Piso P1.1b: cualquier mecanismo que haga depender la predicción del contexto sólo a través de una clase (un estado cuantizado, una caché fusionada) suma a la entropía cruzada al menos W·I(V;Y∣C). Con un maestro, da una cota medible de cuánto pierde un estado de K clases, o sea una medida de **compresibilidad del estado**, una de las propiedades que pide la idea A. [NOTA: P1.1, CITAR + PROBADO-AQUÍ]; el uso está como "hipótesis" en §8. Es teoría conocida (regla de la cadena; cuello de botella de la información) | (b)/(c) |
| 10 → 1 (scaling laws, gran escala) | Nada | --- |

### 2.5 Base de conocimiento

| Enchufe | Clase | Juicio |
|---|---|---|
| K1. Una ontología de operaciones con costo: atar = copia del comonoide, podar = borrado, restringir, fusionar (2-celdas de **Para** con costo), más el mapa de P-numbers | (b) | Organizativo. Útil como esquema para registrar resultados |
| K2. La práctica de higiene de gdl_info: registro de negativos, auditoría externa, rebajar lo sobrevendido | --- | Metodológico, no matemático. Es valioso igual |

---

## 3. Pregunta 2: ¿es realista eliminar regiones con equivalencias aproximadas?

**Respuesta corta: no en sentido fuerte**, o sea eliminar con garantía. Sí en sentido débil: priorizar y diversificar, sin eliminar.

### 3.1 Tres cosas distintas que se llaman "equivalencia"

1. **Simetrías de parámetros dentro de una arquitectura**: permutar neuronas, reescalar en ReLU, GL(r) en LoRA, GL(d) en recurrencias lineales.
   - Son exactas y conocidas. El marco las trata bien: son el núcleo de la Fisher [P2.4, CITAR]; los parámetros como medidas [§10.2].
   - **No achican el espacio de arquitecturas**: actúan dentro de cada una.
2. **Equivalencias sintácticas o de grafo**: celdas isomorfas, identidades algebraicas. Son exactas, baratas, correctas y transitivas, y es el terreno de los e-graphs y de la canonicalización. Órdenes de magnitud [LIT-web]:
   - NAS-Bench-201: 15 625 celdas → 12 751 al identificar los isomorfismos por *skip-connect* → 6 466 al identificar también los de *zeroize*. Factor ≈ 2.4.
   - NAS-Bench-NLP: 14 322 celdas recurrentes entrenadas en PTB; una fuente informa 12 107 únicas (factor ≈ 1.2). La cifra no está verificada en el original, y otra fuente dice 14 332.
3. **Equivalencia funcional aproximada**: d(A,B) chico. Es lo que propone la idea 1, y es la única de las tres que es de nuestro marco.

### 3.2 Problemas técnicos concretos

**(1) No es transitiva.** Con una métrica (Hellinger, Fisher–Rao), la desigualdad triangular da A₁ ≈_ε A₂ ≈_ε … ≈_ε A_k ⟹ d(A₁,A_k) ≤ (k−1)ε. Con KL no hay **ninguna** cota (nota §9.3).

- **Union-find** sobre el grafo de pares ε-cercanos calcula componentes conexas. Eso es *single linkage*: hace cadenas, y el diámetro de una clase no está acotado.
- **E-graphs.** La saturación aplica reescrituras un número no acotado de veces y supone transitividad y **congruencia** (a ≈ b ⟹ f(a) ≈ f(b)). Con reescrituras aproximadas, el error se acumula sin control. La extracción elige el término más barato de la clase, que puede estar lejos del término original.
- Para la congruencia hace falta una constante de Lipschitz de f, en la métrica de salida, con la que propagar el error. Es la composición horizontal: P1.2 la da sólo para capas de Markov, y T4 / P2.5 están abiertos.
- Precedente de sistemas: PET (OSDI 2021) usa transformaciones **parcialmente** equivalentes, pero después **corrige** para recuperar la equivalencia exacta [LIT-web]. La práctica de compiladores restaura la exactitud; no trabaja con ε acumulado.

**(2) inf_θ′ KL(p_{A,θ} ‖ p_{B,θ′}) es caro.**

- Calcularlo es destilar A en B, por par y por θ: O(N²) destilaciones, cada una del orden de entrenar B.
- Con 10⁴–10⁵ candidatos no es viable. Aun eligiendo representantes, son k·N destilaciones.

**(3) Depende de θ y de los datos.**

- El costo está definido **en un punto** θ de A: es el cost_θ(r) de la nota, una cantidad local.
- ¿Qué θ usar? Si es el entrenado, hay que entrenar A, que es justo lo que se quería ahorrar. Si es el de la inicialización, se cae en el terreno de los *zero-cost proxies*. Ahí la evidencia es mala: el número de parámetros y los FLOPs son líneas de base competitivas, y en NLP la mayoría de los proxies no las supera [LIT-web: blog de ICLR 2022 "A Deeper Look at Zero-Cost Proxies"; NAS-Bench-Suite-Zero; LPZero].
- Si son equivalentes sobre la distribución de sondas, no se sigue que lo sean sobre otras: contexto largo, extrapolación de longitud.

**(4) [MÍO, el problema más serio] El ínfimo en θ′ mide representabilidad, no aprendibilidad.**

- Si la clase de B contiene a la de A (un MLP contiene a una CNN; un transformer ancho contiene muchas cosas), el costo es **cero siempre**.
- Una ε-equivalencia por expresividad colapsa a todo lo que sea aproximador universal. Además es un **preorden**, no una equivalencia.
- Las arquitecturas difieren en sesgo inductivo, entrenabilidad y eficiencia, no en lo que pueden representar.
- La comparación con sentido es entre modelos **entrenados con la misma receta**, d(p_{A, θ̂_A(D)}, p_{B, θ̂_B(D)}). Eso exige entrenar a los dos, y para la búsqueda es circular.

**(5) [MÍO + LIT-mem] Los promedios esconden capacidades.**

- Zoology (Arora et al. 2023) atribuye la mayor parte de la brecha de perplejidad entre convoluciones con compuerta y atención a tokens de *associative recall*.
- Una distancia promedio sobre distribuciones de siguiente token está dominada por los tokens fáciles. Fusionaría justo a los candidatos que difieren en la capacidad que importa.
- Remedio: distancias sobre sondas dirigidas, lo que acopla la idea 1 a la idea 5 (MAD).

**(6) La escala.** La propia propuesta dice que "la arquitectura que gana con 50M no necesariamente gana con 50B".

- Una equivalencia funcional medida a escala chica no dice nada de los exponentes de escalamiento.
- LSTM y Transformer se parecen a escala chica y se separan a escala grande (Kaplan et al. 2020) [LIT-mem].
- Fusionar a escala chica arriesga podar justo a los candidatos cuya ventaja aparece al crecer.

### 3.3 Qué rescata el marco

**(i) Un orden con costos, no una equivalencia** [b + MÍO].

- Las restricciones (2-celdas r: P′→P) forman un orden parcial, y el costo es monótono en él: la desigualdad izquierda de P5.2, y P1.3 sobre el retículo de particiones.
- La estructura de datos correcta es un **orden parcial con costos monótonos**, no union-find.
- Esto cubre bien las relaciones "A es restricción de B": atar pesos, podar, bajo rango, MHA→GQA, quitar una compuerta, A diagonal en un SSM.
- Esas relaciones son reales, pero son relaciones de **compresión de un candidato**, no entre familias distintas como atención contra SSM, donde ninguna es restricción de la otra.

**(ii) P5.2, el presupuesto vertical** [NOTA: PROBADO-AQUÍ].

- Con una métrica: cost(r∘s) ≤ cost(r) + cost^{(r)}_{θ′*}(s).
- El segundo término se mide **en el punto reindexado** θ′*. No es un peso fijo de arista: hay que recalcularlo después de cada paso.
- Con esa salvedad, los caminos verticales de un grafo de reescrituras anotado con costos métricos tienen costo acotado por la suma.
- **No** da congruencia: la composición horizontal es P2.5, ABIERTO.

**(iii) El presupuesto de error de las fibraciones suaves.**

- P1.1 (Pitágoras de Bregman) es exacto. P1.2 da t·ε_H para capas de Markov y una cota uniforme con teleportación.
- Las cotas son correctas y holgadas: entre 4× y 30× en los chequeos del Ap. A.
- Traducido a búsqueda [MÍO]: con pérdida cuadrática, P1.1 es la ANOVA. Si cada grupo se representa por un candidato evaluado, el error al predecir el desempeño de los demás es la varianza dentro del grupo. Esa cantidad (1 − within/total, o sea un R²) es **medible** y decide si el agrupamiento vale la pena.
- Ojo: eso es ANOVA y no tiene nada específico de geometría de la información. Lo info-geométrico entra sólo en las features que se usan para agrupar.

**(iv) Clustering métrico en lugar de cociente.**

- H7.1 dice que el método robusto es agrupar por features **ignorando** la estructura (nr=0).
- La traducción: agrupar candidatos por firma funcional y usar los grupos para **repartir** evaluaciones (diversidad, estratificación). No para eliminar.
- Precedentes: DC-NAS y el NAS jerárquico de 2025 [LIT-web]. No es nuevo.
- Por H7.2, K hay que fijarlo por presupuesto, no descubrirlo.

**(v) La elección de la geometría.** Hellinger para distribuciones crudas, no KL (H7.8). Es chico, pero correcto y medido.

### 3.4 ¿Qué tan grande podría ser la reducción?

**Exacta.**

- Del orden de 1.2–2.4× en benchmarks de celdas [LIT-web].
- En espacios de expresiones (las leyes F de la idea A), canonicalizar operadores conmutativos y asociativos da factores que crecen combinatoriamente con el tamaño de la expresión. Lo correcto es hacerlo **en el generador** (generar sólo formas canónicas): es correcto y casi gratis.
- En los papers de ecuaciones, la simetría exacta reduce la dimensión de coeficientes de 12 a 2 o 3, y de 60 a 34 [PAPER].

**Aproximada.** No hay ningún número, ni en gdl_info ni en la literatura que revisé. Una forma honesta de acotarla [MÍO]:

- Las evaluaciones caras son las ~100 de pretraining chico y las ~10 de scaling. La deduplicación aproximada sólo ahorra en la medida en que cambia **cuáles** van ahí.
- El ahorro está acotado por la fracción f de casi-duplicados en el top-k del proxy.
- Mi estimación, sin datos, es a lo sumo un factor constante modesto (≲ 2×) en evaluaciones caras. Es comparable a, o menor que, la deduplicación exacta más un buen proxy. **No** son órdenes de magnitud.
- Y tiene un costo que la exacta no tiene: el riesgo de podar al ganador (§3.2, (4)–(6)).

**El contraste.** Las simetrías de parámetros o de grafos son exactas, correctas y componibles. La equivalencia funcional aproximada no es ninguna de las tres cosas. Lo que el marco aporta es la contabilidad para usarla sin engañarse, no la reducción.

---

## 4. Pregunta 3: los dos papers de descubrimiento de ecuaciones

### 4.1 Yang, Rao, Dehmamy, Walters, Yu: "Symmetry-Informed Governing Equation Discovery" (NeurIPS 2024)

[PAPER]

**El problema.** ODEs autónomas ẋ = h(x), de dimensión 2 (4 en SEIR), con biblioteca de polinomios de grado ≤ 2 (estilo SINDy) o programación genética. Usa simetrías de Lie puntuales independientes del tiempo: la simetría de la ODE equivale a la equivariancia del flujo (Teo. 3.3).

**Simetría lineal conocida.** Se resuelve la restricción lineal y se parametriza vec(W) = Qβ en el núcleo. La dimensión baja de 12 a 2 (oscilador, rotación), de 12 a 3 (crecimiento, escala) y de 60 a 34 (SEIR).

Probabilidad conjunta de recuperar todas las ecuaciones:

| Sistema | Ruido | SINDy | EquivSINDy-c | Corridas |
|---|---|---|---|---|
| Oscilador | 20 % | 0.15 | 0.90 | 100 |
| Crecimiento | 5 % | 0.03 | 1.00 | 100 |
| SEIR | 5 % | 0.00 | 0.14 | 50 |

**Simetría aprendida** (con LaLiGAN), usada como regularización:

| Sistema | Ruido | Base → con simetría | Corridas |
|---|---|---|---|
| Lotka–Volterra | 99 % | SINDy 0.24 → 0.36 | 50 |
| Lotka–Volterra | 99 % | programación genética 0.0 → 0.8 | 10 |
| Oscilador glucolítico | 20 % | SINDy 0.14 → 0.28 | 50 |
| Oscilador glucolítico | 20 % | programación genética 0.0 → 0.1 | 10 |

**En espacio latente.** Reacción-difusión en una grilla 100×100, llevada a un latente 2D: menor error de predicción, en 3 corridas.

**Lectura.** La ganancia es grande cuando la simetría es exacta, lineal y conocida, y el espacio de hipótesis es chico y lineal en los coeficientes. Se achica (≈1.5–2× en tasa de éxito para SINDy) cuando la simetría es aprendida y entra como regularizador. Los autores dicen que extender el método a simetrías dependientes del tiempo "requeriría nuevos avances en el aprendizaje de simetrías".

### 4.2 Chen, Yang, Yu: "Governing Equation Discovery with Relaxed Symmetry Constraints" (TAG-DS 2025)

[PAPER] Es un workshop de 6 páginas.

**El método (SBFT).** PySR en dos fases, cada una con la mitad de las iteraciones de la línea de base:

1. Complejidad 1 para los invariantes y α = 5 para las variables crudas.
2. Pesos iguales, arrancando desde el *Hall of Fame* de la fase 1.

**Los experimentos.**

- 6 escenarios: Darcy ×2, reacción-difusión ×2, calor 2D ×2.
- 10 000 muestras, **3 corridas**, RMSE, sin intervalos de confianza.
- Simetría **conocida** (SO(2)), con términos de ruptura chicos y simples: ε = 0.03 y 0.15, o un término 0.1x.

**Resultados.**

- Mediana de reducción del RMSE: 85.56 % frente a la búsqueda sin simetría y 67.83 % frente a la que usa sólo invariantes.
- **No recupera la ecuación verdadera exacta** (Tabla 3).
- Hay un caso donde la versión sólo con invariantes, sin normalizar, gana: Darcy a₂, 1.3·10⁻⁴ contra 8.9·10⁻⁴.

**Qué es la "relajación".** Es un **prior o un orden de búsqueda** (pesos de complejidad y un cronograma), no un cociente con presupuesto de error. No hay ε ni garantía.

### 4.3 Qué muestran para "comprimir con simetría" y "relajarla"

1. **Simetría exacta**: restricción dura sobre un espacio lineal de coeficientes, o sea una reducción de dimensión. **Simetría aproximada o desconocida**: un sesgo blando, sea regularización (paper 1) u orden de búsqueda (paper 2). **Ninguno elimina regiones bajo simetría aproximada.** Es precedente directo de que, en la práctica, "relajar" significa "sesgar la búsqueda". Eso coincide con mi lectura de que la versión aproximada de la idea 1 debería ser priorización y diversidad, no eliminación.
2. **Puente con las fibraciones suaves** [MÍO, (c)]. La descomposición de SBFT en esqueleto simétrico más ruptura es análoga a P1.1: total = proyección simétrica (*between*) + residuo de ruptura (*within*).
   - Lo que el marco podría agregar es un **criterio de cuándo relajar**: pasar a la fase 2 cuando el residuo del mejor modelo sólo con invariantes supera el piso de ruido.
   - También daría una medida del costo de imponer la simetría.
   - SBFT usa un cronograma fijo (mitad y mitad). No está probado.

### 4.4 Transferencia a leyes de estado h_t = F(h_{t−1}, x_t) para modelos de lenguaje

**Por qué la magnitud de las ganancias no transfiere:**

- **No hay ley verdadera.** El éxito no es recuperar términos: es la pérdida a escala.
- **Tamaño del espacio.** Allá son decenas de coeficientes; acá son familias paramétricas F_θ de 10⁶–10⁹ parámetros. La "ley" es la **forma** de la familia, no un vector de coeficientes.
- **Simetrías de los datos de lenguaje.** Son pocas y débiles: traslación temporal (estacionariedad, posición relativa) y permutación del vocabulario (trivial). No hay un grupo de Lie natural actuando sobre secuencias de tokens, como las rotaciones sobre el espacio de fases.

**Qué sí transfiere:**

1. **Simetrías exactas de la familia, no de los datos.** La similaridad GL(d) en recurrencias lineales, (A,B,C) ↦ (SAS⁻¹, SB, CS⁻¹). El cociente por ella son las formas canónicas (diagonal, compañera), que es lo que usan S4D, S5 y Mamba [LIT-mem]. Es el análogo exacto de la parametrización en el núcleo del paper 1, **y ya está explotado**: reexpresa lo conocido.
2. **El truco de la restricción lineal** [c]. Si el generador escribe F en una biblioteca de términos (como SINDy), las restricciones estructurales se resuelven como restricciones sobre coeficientes: afinidad en h (paralelizable por *scan*), equivariancia bajo una acción declarada sobre h, contractividad. Eso es compresión **exacta del generador**. La técnica transfiere; el beneficio no está medido.
3. **El patrón de SBFT como currículo** [c, MÍO]. Buscar primero en el subespacio "simétrico" (leyes afines o asociativas) y admitir después términos de ruptura (correcciones no lineales).
   - Eso coincide con una tendencia real: paralelizar RNN no lineales de forma aproximada con iteraciones de punto fijo tipo Newton (DEER y sucesores) [LIT-mem].
   - Ahí la "asociatividad aproximada" tiene un costo natural y medible: el número de iteraciones.
   - Es un análogo de "simetría relajada" **mejor** que la ε-equivalencia funcional.

**Mi estimación.** La transferencia de las ganancias numéricas (de 0.15 a 0.90 de éxito) es prácticamente nula. La del patrón metodológico (restricción exacta en el generador; relajación como currículo) es moderada.

---

## 5. Pregunta 4: otros enchufes

### 5.1 CDL como lenguaje tipado del espacio de diseño

**Qué es el paper** [cdl.txt, §3.1–§4].

- Es un *position paper* **sin experimentos**.
- "Recupera" lo conocido: las restricciones de GDL como homomorfismos de álgebras; RNN y redes recursivas como álgebras laxas de mónadas paramétricas libres; atar pesos como comonoide (Teo. G.10).
- La equivalencia de álgebras laxas es la Conjetura G.12, abierta.
- La sección "New Horizons" está escrita en modo "we hope" y "we hypothesise".
- Atención y transformers aparecen sólo a través de marcos previos.

**Evidencia de que genere arquitecturas nuevas útiles: ninguna en el paper.** Los trabajos derivados del mismo grupo diseñan con inspiración categórica (por ejemplo, cociclos para alineamiento algorítmico, Dudzik et al. 2024). Se prueban en razonamiento algorítmico con GNNs y reportan mejoras modestas [LIT-mem]. Nada en pretraining de modelos de lenguaje.

**Valor para el sistema:**

- Una representación intermedia tipada que garantiza buena formación, equivariancia por construcción y ataduras de pesos correctas.
- Lo más útil: **leyes algebraicas como especificaciones** que Lean puede chequear. Por ejemplo, "un *fold* es paralelizable si factoriza por un homomorfismo de monoides hacia un monoide de transformadores de estado con composición compacta".
- Esa parte es clásica (Bird–Meertens, Blelloch) y **no necesita** CDL.

**Veredicto.** Valor organizativo y de especificación. Valor generativo demostrado: cero.

### 5.2 La ley de álgebra (escort contra `centroid_power`) como chequeo de propiedad

**Lo probado** [NOTA: P3.1, P3.2, PROBADO-AQUÍ, con chequeo numérico]:

- Las medias escort son álgebras de 𝒟 para todo a.
- La media de potencia normalizada (`centroid_power`) viola la ley de multiplicación para a ∉ {0,1}.
- La coherencia (torres de cocientes; t rondas de *message passing* = una sola agregación sobre caminatas de t pasos) **equivale** a la ley de multiplicación.

**Lectura para la idea A** [MÍO]:

- Tómese una recurrencia de mezcla h_t = ξ((1−γ_t)δ_{h_{t−1}} + γ_t δ_{x_t}). Si ξ cumple las leyes, h_t = ξ(Σ_s w_{t,s} δ_{x_s}), con pesos w que salen de un *scan* de productos: es paralelizable. Con ξ^pot no lo es.
- La regla de diseño que sale es: **mantener el estado sin normalizar y normalizar sólo al leer**.
- La atención lineal (el estado del denominador) y el *normalizer state* del mLSTM ya la siguen [LIT-mem]. Otra vez, **reexplica una práctica existente**.
- Una observación más, a verificar: las álgebras de 𝒟 son los espacios convexos, y las cancelativas se embeben en espacios vectoriales (Stone 1949). Si eso vale acá, "cumple las leyes" equivale, para la clase cancelativa, a "es lineal en coordenadas adecuadas". Es justo la clase donde el *scan* es trivial.

**Como chequeo automatizable:**

- Numérico: mezclas anidadas al azar, en milisegundos. Así se refutó ξ^pot.
- Prueba en Lean de los casos positivos: factible con `Real.rpow` de Mathlib, pero no hecha (gdl_info no tiene Lean).

**Advertencia importante.** El único dato empírico va en contra de leer la ley como predictor de calidad. En H6.1, el mejor exponente de recuperación (a* ≈ −0.25) usaba **justamente el agregador que no cumple la ley**. Cumplir la ley es una propiedad **computacional** (coherencia, paralelizabilidad), no de calidad. El experimento que lo distinguiría (escort contra `centroid_power`, unas horas) no se corrió.

**Alcance.** Agregadores sobre el símplex o espacios convexos. Una F no lineal general queda fuera.

### 5.3 Los parámetros como medidas: fusión de neuronas y ancho

**Lo que hay.** [NOTA: P5.4 PROBADO-AQUÍ, elemental: la salida es el baricentro e de las neuronas; P5.5 CITAR: la Fisher de una mezcla está dominada; P5.6 ABIERTO: Wasserstein–Fisher–Rao como costo del comonoide].

**El uso:**

- Fusionar neuronas es una fibración suave sobre los átomos de μ, con costo ½F + ⅙T.
- La curva de distorsión contra número de átomos (P1.3) mediría **después de entrenar** cuánto ancho necesita realmente un candidato.
- Eso informa al embudo en las etapas tardías. **No inventa arquitecturas.**

**Estado.** Hay literatura de fusión y alineamiento de neuronas (Fisher merging, Git Re-Basin, ZipIt!) [LIT-mem]; la nota pide revisarla antes de reclamar novedad. El experimento de fusión en las FFN de distilbert no se corrió.

**Clase:** (b)/(c).

### 5.4 Métricas de Fisher y KL para comparar candidatos por su salida

**Lo medido** (a, parcial): Hellinger > L2 > KL en la tarea diagnóstica, y empate aguas abajo (G1).

**Precisión necesaria** [MÍO]:

- Entre **arquitecturas distintas** sólo se pueden comparar divergencias en el espacio de **salidas**.
- La Fisher en parámetros vive en el espacio de parámetros de **una** arquitectura y sirve para su vecindario local (atar, podar, fusionar), no para comparar familias.

**Recomendación práctica:**

- Hellinger o Jensen–Shannon sobre distribuciones de siguiente token, nunca KL cruda.
- Calcularla sobre sondas dirigidas además de texto general.

### 5.5 Diagnóstico con el tensor cúbico

- **Teoría** [NOTA: P2.2(ii), PROBADO-AQUÍ]: en logits, KL = ½F + ⅙T + O(δ⁴). El error relativo de un costo cuadrático es ≈ T(δ,δ,δ) / 3F(δ,δ).
- **Medición**: H6.5, sintético, Spearman +0.771. H8.3 no se corrió.
- **Uso en el sistema**: una bandera de confiabilidad para cualquier costo estimado de segundo orden en el embudo (poda, fusión, equivalencia local).
- **Juicio**: secundario y sin validar.

---

## 6. Pregunta 5: dónde el marco NO aporta

Lo digo sin matices: **en la mayor parte del sistema propuesto, el marco no aporta nada.**

- **Hardware y kernels** (idea 12, sección E). Ancho de banda, SRAM y registros, Tensor Cores, fusión de kernels, comunicación entre GPUs, costo del backward, energía, ASIC: nada.
- **Compilador y derivación de implementaciones paralelas.** Fuera del chequeo de leyes de §5.2, que es chico, nada. La teoría del *scan* asociativo es clásica.
- **Scaling laws** (idea 4, sección C): nada. P2.4 menciona el umbral log-canónico de Watanabe como dimensión efectiva. Conectarlo con exponentes de escalamiento sería especulación, y no es parte del marco.
- **Diseño de tareas sintéticas y MAD** (idea 5, sección B) y **síntesis guiada por contraejemplos** (idea 13): nada generativo. Sólo el consejo de medir distancias sobre sondas dirigidas.
- **Aprendizaje activo bayesiano y diseño de experimentos** (idea 9): la información de Fisher como criterio de diseño óptimo es estadística clásica, no este marco.
- **Síntesis de programas** (ideas 2 y A), **library learning** (idea 11, sección D), **RL del investigador** (idea 14, sección F): nada.
- **Quality-diversity** (idea 10): sólo aporta una distancia (§5.4).
- **Estabilidad numérica de recurrencias:** sólo cotas de contracción para capas de Markov (P1.2). Para atención es una conjetura (T4).
- **Capacidad de memoria y contexto largo:** sólo el piso P1.1b de compresión de estado, como hipótesis.
- **Datos de pretraining y optimizadores:** P2.1 (naturalidad laxa del gradiente natural) es una lectura sin predicción.

---

## 7. Pregunta 6: el experimento más barato que mostraría (o no) un aporte medible

**Diseño.** Una simulación de búsqueda en mundo cerrado, sobre un benchmark tabular donde los resultados finales ya se conocen.

### 7.1 Sustrato

- **NAS-Bench-NLP** [LIT-web]: ~14.3k celdas recurrentes al azar (hasta 24 nodos, 7 operaciones), entrenadas en PTB. Son exactamente leyes h_t = F(h_{t−1}, x_t), la clase de la idea A.
- **Hay que verificar** que el código permita instanciar y entrenar brevemente las celdas para obtener firmas. El benchmark trae métricas finales, no los pesos.
- **Alternativa** si no se puede: un mini-benchmark propio. 1–2k leyes generadas por una gramática (afines, con compuerta, bilineales), de ~1M de parámetros, a nivel de carácter, entrenadas hasta el final. Del orden de 100–200 GPU-h.

### 7.2 Protocolo (pre-registrado)

1. **Firmas.** Submuestrear 2–3k celdas. Entrenar cada una el 1–2 % del presupuesto y guardar las distribuciones de siguiente token sobre un conjunto fijo de sondas: texto general más sondas dirigidas (MQAR, copia). Costo: decenas de GPU-h.
2. **Informatividad.** Es gratis con el benchmark. Agrupar con varias firmas:
   - (a) Hellinger, que es la del marco;
   - (b) L2 en logits;
   - (c) CKA en estados;
   - (d) bandas de número de parámetros y FLOPs;
   - (e) sólo deduplicación exacta;
   - (f) particiones al azar con los mismos tamaños.

   Para una grilla de K, calcular **R²_K = 1 − within/total** de la log-perplejidad final. Es P1.1 con pérdida cuadrática: la ANOVA.
3. **Búsqueda.** Medir el número de evaluaciones completas para llegar al top-1 %, y el arrepentimiento con presupuesto fijo de 50 y 100 evaluaciones. Con 200 semillas, comparar:
   - azar;
   - evolución regularizada;
   - los top-k del proxy;
   - los top-k del proxy con diversidad por grupos (un representante por grupo);
   - evolución con deduplicación por grupos.

   El costo de las firmas se carga al método.
4. **Fusiones falsas.** Medir qué fracción de las celdas del top-1 % cae en un grupo cuyo representante (el mejor del proxy dentro del grupo) está fuera del top-10 %.
5. **Escala** (opcional, segundo presupuesto). Entrenar 50 celdas a dos anchos y medir la estabilidad del ranking dentro de cada grupo.

### 7.3 Qué resultado mostraría un aporte

Las dos condiciones juntas:

- El R² de los grupos por Hellinger le gana al de L2 y al de número de parámetros, con intervalo bootstrap que excluye 0.
- La búsqueda con diversidad por grupos llega al top-1 % con **≥ 20–30 % menos evaluaciones completas** que la misma búsqueda sin grupos, con igual arrepentimiento y contando el costo de las firmas.

### 7.4 Qué lo falsaría

| Falsador | Resultado | Qué significa |
|---|---|---|
| F1 | R²(Hellinger) ≤ R²(parámetros) o ≤ R²(L2) | la geometría de la información no le agrega nada al motor geométrico; queda sólo un clustering genérico |
| F2 | el R² de cualquier agrupamiento funcional ≈ el de particiones al azar | la similitud funcional al 1–2 % de entrenamiento no lleva información sobre el desempeño final: la idea 1 muere en esta forma |
| F3 | no hay ahorro de evaluaciones frente a deduplicación exacta + proxy | la equivalencia aproximada no paga |
| F4 | fusiones falsas por encima del umbral pre-registrado (p. ej. > 20 % del top-1 % escondido) | fusionar poda ganadores; usar los grupos sólo para diversidad, nunca para eliminar |
| F5 | ranking dentro de los grupos no correlacionado al ancho mayor | la equivalencia a escala chica no transfiere |

### 7.5 Dos chequeos que no son ese experimento

- **Más barato todavía (horas, gpt2-small).** Probar qué tan ajustada es P5.2 sobre una cadena vertical real: MHA→GQA, después podar cabezas, después bajo rango. Se compara el costo de Hellinger medido con la cota. Si la cota es más de 10× holgada, el "álgebra de presupuestos" no sirve operativamente. Ojo: esto prueba la composicionalidad en **compresión**, no en descubrimiento.
- **No confundir.** Los experimentos pendientes de gdl_info (escort contra `centroid_power`, Aitchison, H8.3; unas horas cada uno) prueban afirmaciones internas del marco, no el valor del marco para el sistema.

---

## 8. Resumen: qué está probado o medido y qué es interpretación

| Afirmación | Estado |
|---|---|
| El coloreo exacto es frágil y el suave por features es robusto (ARI 0.22 contra 0.92) | **Medido**, sintético chico (H7.1) |
| Elegir K sin supervisión no es confiable | **Medido**, negativo (H7.2) |
| KL es patológica con filas de atención crudas; Hellinger 0.245 contra L2 0.053 en tarea diagnóstica; empate aguas abajo | **Medido**, distilbert (H7.8) |
| Poda guiada por fibras mejor que el azar | **Direccional**, p = 0.10 |
| Pitágoras del cociente; cuadrado laxo en Hellinger para capas de Markov; álgebras escort; coherencia ⟺ ley de multiplicación; P5.2 vertical | **Probado** (elemental) + chequeo numérico; nada en Lean |
| Composición horizontal de costos (P2.5); T4 para atención; P5.6 | **Abierto** |
| Simetría exacta conocida: de 0.15 a 0.90 y de 0.03 a 1.00 de éxito, en ODEs de dimensión 2 | **Paper 1** |
| Simetría relajada: −68 a −86 % de RMSE mediano, 3 corridas, 6 PDE | **Paper 2** (workshop) |
| CDL genera arquitecturas nuevas útiles | **Sin evidencia** (position paper) |
| Eliminar regiones de un espacio de arquitecturas con equivalencias aproximadas | **Especulativo**, con objeciones técnicas fuertes (§3.2) |
| Usar grupos funcionales para diversificar evaluaciones; que reduzca el costo ≲ 2× | **[MÍO]**, sin datos; precedentes en NAS |
| La ley de álgebra como regla "normalizar al leer" para leyes de estado paralelizables | **[MÍO]**; reexplica una práctica existente |
| La asociatividad aproximada (corrección por Newton) como mejor análogo de "simetría relajada" | **[MÍO]**, especulativo |

**En una línea.** El marco no le da al sistema una reducción del espacio de búsqueda: le da una contabilidad honesta de las aproximaciones y un par de herramientas de diagnóstico. Su aporte medible depende de un experimento de unas decenas de GPU-h (§7) que todavía nadie corrió.

---

**Fuentes web consultadas** (sólo para las cifras marcadas [LIT-web]):

- [NAS-Bench-NLP (arXiv:2006.07116)](https://arxiv.org/abs/2006.07116v1)
- [NAS-Bench-201 (arXiv:2001.00326)](https://arxiv.org/pdf/2001.00326)
- [A Deeper Look at Zero-Cost Proxies for Lightweight NAS (ICLR 2022, blog)](https://iclr-blog-track.github.io/2022/03/25/zero-cost-proxies)
- [NAS-Bench-Suite-Zero (NeurIPS 2022)](https://papers.neurips.cc/paper_files/paper/2022/file/b3835dd49b7d5bb062aecccc14d8a675-Paper-Datasets_and_Benchmarks.pdf)
- [LPZero (Findings EMNLP 2024)](https://aclanthology.org/2024.findings-emnlp.502.pdf)
- [PET (OSDI 2021)](https://www.usenix.org/conference/osdi21/presentation/wang)
- [DC-NAS (arXiv:2005.14456)](https://arxiv.org/pdf/2005.14456)
- [Neural Architecture Search by Learning a Hierarchical Search Space (arXiv:2503.21061)](https://arxiv.org/html/2503.21061v1)
