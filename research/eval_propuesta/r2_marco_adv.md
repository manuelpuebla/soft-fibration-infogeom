# r2: revisión adversarial de r1_marco (marco gdl_info + geometría de la información + CDL)

Fecha: 8 de diciembre de 2026. Objeto: `r1_marco.md`, la evaluación de qué aporta el marco a la "idea 1" de la propuesta. El mandato es doble: (A) encontrar dónde r1_marco **sobrevende** el marco y (B) dónde lo **subestima** o se pierde aportes reales. Después vienen (C) el arte previo que reduce la novedad y (D) un veredicto ajustado.

**Marcas de evidencia**

| Marca | Significa |
|---|---|
| **[V]** | lo leí en la fuente durante esta sesión (texto del paper o página primaria) |
| **[VS]** | resumen de búsqueda o página secundaria; no leí el paper completo |
| **[M]** | de memoria, sin verificar hoy |
| **[C]** | cálculo propio, con script reproducible |
| **[I]** | inferencia mía |

Scripts: `scripts/chk_algebras.py` y `scripts/chk_tflag.py` (numpy, segundos).

---

## Resumen en seis líneas

1. **Sobre la pregunta 1, r1_marco acierta a medias.** El ínfimo en θ′ mide representabilidad y no aprendibilidad (d'Ascoli et al. 2019). Pero "un MLP cubre a una CNN y todo colapsa" sólo vale **sin presupuesto**. Con presupuesto igual de parámetros o de estado, la inclusión falla. Y en LMs las separaciones de expresividad a presupuesto fijo (recall contra tamaño de estado) son justamente la diferencia que importa. r1_marco se contradice: cita Zoology en su propio punto (5).
2. **La omisión más grande es la versión anclada a un modelo entrenado.** El costo cost_θ(r) de la nota, evaluado en un modelo padre entrenado y sumado capa por capa, es **el método de Puzzle** (NVIDIA, ICML 2025), de LANA, DNA y DONNA, y en esencia también de PostNAS (Jet-Nemotron), que encontró un bloque nuevo, JetBlock. Esto es arte previo y, a la vez, evidencia de que la idea funciona. r1_marco estimó ese costo como "O(N²) destilaciones del orden de entrenar B": se equivoca por órdenes de magnitud. Puzzle usa 1B tokens de destilación local para un padre entrenado con 15T.
3. **El supuesto no probado de esos pipelines es la aditividad horizontal.** Es exactamente el P2.5 de la nota, que está abierto. Ahí el marco tiene un aporte acotado y comprobable: la cota telescópica en una métrica, el término de interacción medible y el aviso de que la KL, por no ser métrica, no da garantía.
4. **r1_marco sobrevende tres cosas.** (i) La "contabilidad" de P5.2, que es la desigualdad triangular. (ii) El consejo "Hellinger, nunca KL", medido sobre otro objeto y que la propia teoría de la nota (P3.4) contradice para el ruido de semilla. (iii) La ley de álgebra como "el enchufe más concreto": es Kolmogorov–Nagumo (1930) y certifica justo la clase de recurrencias que no hace *state tracking*.
5. **r1_marco subestima la bandera cúbica.** En distribuciones tipo LM, ‖T‖/3F predice el error del costo cuadrático con correlación de 0.92 a 1.00 y explica bastante más que la entropía [C]. Pero su nicho en el embudo es chico.
6. **El experimento de NAS-Bench-NLP no es el adecuado.** El sustrato es de 2020: PTB, celdas aleatorias no lineales, 23 % que explotan. El R² se infla por la bimodalidad entre celdas que funcionan y celdas que no. Le falta el control contra la pérdida temprana, que es el método que gana ese benchmark. Hay un experimento mejor **sin entrenar nada**: familias abiertas entrenadas con los mismos datos (Pile), más 10 semillas por tamaño (PolyPythias).

---

## (A) Sobreventas de r1_marco, con evidencia

### A1. "Una contabilidad correcta para identificaciones aproximadas" (P5.2, orden con costos monótonos)

r1_marco la pone **primera** entre lo que el marco "sí da" (§0, §3.3(i)–(ii)).

- **La parte monótona es trivial.** Que el ínfimo sobre un subconjunto sea mayor o igual que sobre el conjunto (im(r∘s) ⊆ im r) no necesita marco.
- **La cota superior de P5.2 es la desigualdad triangular**, con el segundo término medido en el punto reindexado θ′*. r1_marco reconoce que eso obliga a recalcular después de cada paso. O sea: el "peso de arista" no es fijo, y un grafo de reescrituras con costos precalculados no hereda la cota. Además, la cota exige que el ínfimo se alcance.
- **La práctica que más lejos llegó no la usa y funciona igual.** Puzzle suma puntajes de "reemplazar un solo bloque" medidos sobre el padre, en un MIP, sin ninguna cota, y produjo Llama-3.1-Nemotron-51B: 2.17× de throughput y 98.4 % de las capacidades [VS]. Lo que el marco formaliza ahí es el supuesto que Puzzle no testea (ver B2), no la "contabilidad" en sí.

**Lectura.** Llamarlo "contabilidad correcta" como aporte central sobrevende un hecho elemental. Lo útil es más angosto: identificar el **término de interacción** que la suma ignora.

### A2. "No comparar con KL: usar Hellinger o Bhattacharyya" como consejo **medido**

- **Se midió sobre otro objeto.** H7.8 compara filas crudas de atención de distilbert en una tarea diagnóstica (predecir la cabeza de origen). Ahí Hellinger saca 0.245, L2 0.053 y KL 0.014. Aguas abajo, las tres empatan (0.744/0.725/0.745 contra una base de 0.728) (r1_marco §2.3 G1).
- **Las salidas de un LM son softmax de soporte completo**, así que la KL es finita. Las patologías de soporte casi disjunto aparecen en filas de atención muy picudas, no en distribuciones de siguiente token.
- **En el único pipeline industrial que compara puntajes**, la KL al padre elige mejores arquitecturas que la pérdida de LM (Puzzle §8.1.4: *"KL divergence scoring results in better Puzzle architecture choices than scoring with LM loss"*) [V, por WebFetch del HTML]. Nadie comparó todavía contra una métrica (Hellinger o JS).
- **La propia teoría de la nota contradice el consejo fijo.** Según P3.4 y la "dualidad", la geometría apareada depende del modelo de ruido. El ruido que importa en el embudo es la variación entre semillas de un mismo candidato. Si esa variación es aproximadamente gaussiana en logits centrados (el modelo "logit" de gdl_info), la geometría apareada es **Aitchison (L2 en clr)**, no Hellinger. Esa predicción figura en la nota como abierta (§10.1, dirección 2) y nunca se probó.

**Lectura.** "Hellinger, nunca KL cruda" no está respaldado para comparar candidatos. Lo honesto es: **medir el modelo de ruido de semilla y elegir la divergencia en consecuencia**, con KL, Hellinger, JS y Aitchison como candidatas (ver B5).

### A3. La ley de álgebra (P3.1–P3.2) como "el enchufe matemático más concreto"

Hay tres problemas que r1_marco no ve.

**(a) Es un teorema de 1930.** La condición de la ley de multiplicación es la *B-asociatividad*: reemplazar un bloque de valores por su media no cambia la media total. Kolmogorov y Nagumo (1930) la usaron para caracterizar las **medias cuasi-aritméticas** φ⁻¹(Σwᵢφ(xᵢ)) [VS: Marichal et al., arXiv 1406.4345 y 1411.5897]. Las medias escort son la media cuasi-aritmética con φ igual a la carta escort. Que las álgebras de 𝒟 sean los espacios convexos también es conocido (Świrszcz 1974; Fritz 2009) [M]. El propio r1_marco cita a Stone (1949).

**(b) La clase que certifica es justo la que no hace *state tracking*.** Corrí la recurrencia h_t = ξ((1−γ_t)δ_{h_{t−1}} + γ_tδ_{x_t}) [C, `chk_algebras.py`, d=6, T=40]:

| a | escort: recurrencia contra fórmula aplanada | escort: recurrencia contra scan lineal en la carta ε_a | potencia normalizada: recurrencia contra fórmula aplanada |
|---|---|---|---|
| 0.75 | 5.6·10⁻¹⁷ | 5.6·10⁻¹⁷ | 6.5·10⁻⁴ |
| 0.5 | 5.6·10⁻¹⁷ | 0 | 9.7·10⁻⁴ |
| −0.25 | 1.4·10⁻¹⁶ | 1.4·10⁻¹⁶ | 1.7·10⁻³ |
| −1 | 5.6·10⁻¹⁷ | 1.4·10⁻¹⁷ | 1.3·10⁻² |

- **Cumplir la ley equivale exactamente a una recurrencia lineal con compuerta escalar en una carta fija.** Las transiciones s ↦ (1−γ)s + γc tienen autovalor 1−γ ∈ [0,1].
- Esa es la clase de Mamba-2 y minGRU: diagonal positiva. Según Grazzi et al. (ICLR 2025) y Merrill et al. (ICML 2024), citados en r1_leyes §3.1, no resuelve paridad.
- **La ley caracteriza el rincón del espacio de leyes que la literatura de 2024–2026 está abandonando** para ganar expresividad (DeltaNet/DeltaProduct, PD-SSM, autovalores negativos).

**(c) Las escort no dan una familia nueva para LMs.** La carta ε_a (y en general cualquier φ) se aplica a la entrada antes del scan y se deshace a la salida. En una capa de LM, las proyecciones de entrada y de salida ya son mapas aprendidos, así que una carta fija queda **absorbida** por ellos.
- El caso ξ_e (carta logarítmica) es el scan en espacio logarítmico que ya se usa [M: Heinsen 2023; minGRU/minLSTM en log-space].
- La regla "normalizar al leer" es el estado normalizador del mLSTM y el denominador de la atención lineal (r1_marco lo dice).

**(d) "Con ξ^pot no es paralelizable" es demasiado fuerte.** Mostré que la recurrencia de potencia normalizada equivale **exactamente** a [C, error ≤ 8·10⁻¹⁷]

  u_t = (1−γ_t)·u_{t−1} + γ_t·‖u_{t−1}‖_{1/a}·x_t^a,  h_t = N(u_t^{1/a}).

- Es una recurrencia lineal cuya única no linealidad es una **ganancia escalar**: la norma del estado previo. Es "normalizar antes de mezclar".
- Su Jacobiano es diagonal más rango 1. Se paraleliza por Newton (tipo DEER o ELK con aproximación diagonal) como cualquier recurrencia, y con un Jacobiano especialmente barato.
- **La ley decide si se puede aplanar con pesos fijos, no si se puede paralelizar.**

**Lo que sí queda** [I]:
- Un **test de caja negra** barato: mezclas anidadas al azar.
- Su lado constructivo (Kolmogorov–Nagumo): si la ley vale, la carta φ queda determinada salvo una transformación afín, y con ella el scan.
- Si falla, la descomposición de arriba localiza la obstrucción en un escalar.

Sirve para atrapar errores del generador del tipo "normalizar antes de mezclar". No sirve para guiar hacia la frontera.

### A4. El piso P1.1b como "medida de compresibilidad del estado"

- El piso W·I(V;Y∣C) vale para predictores que dependen del contexto **sólo a través de una partición** en K clases: estados cuantizados, cachés fusionadas. Un estado recurrente continuo de dimensión d no es una partición, así que el piso no se aplica tal como está.
- **Para secuencias, esto ya existe como teoría.** Particionar historias por su distribución predictiva da los **estados causales**. La curva de distorsión contra K de P1.3, aplicada a historias, es el **rate–distortion predictivo**: Still, Crutchfield y Ellison, *Optimal Causal Inference* (2010); Marzen y Crutchfield (J. Stat. Phys. 2016) [VS].
- **Para el recall**, que es la propiedad que importa, las cotas de MQAR y de copia ya son más finas y probaron ser predictivas [M]:
  - Zoology (Arora et al. 2023);
  - Based (Arora et al. 2024), con el *tradeoff* entre recall y throughput;
  - Jelassi et al. 2024: un estado fijo no puede copiar secuencias largas.

### A5. El criterio R² del experimento propuesto se puede ganar sin información útil

Lo detallo en la respuesta a la pregunta 4 (B7). En corto: con 23 % de celdas que explotan [V] y una cola de celdas malas, cualquier firma que separe "funciona / no funciona" da un R² alto.

### A6. "Clustering suave" (H7.1) trasladado a arquitecturas

- La evidencia es de 6 fibras con d=5. Trasladar "agrupar por features ignorando estructura" a 10⁴ candidatos es un salto grande. r1_marco lo marca como (c), pero lo usa como pilar del diseño.
- **Hay además un efecto que no menciona** [I + M]. La hipótesis de representación platónica (Huh et al., ICML 2024) y los resultados de *model stitching* (Bansal, Nakkiran y Barak 2021: "more is better") indican que los modelos mejores se parecen más entre sí.
  - Entonces, agrupar por similitud funcional agrupa sobre todo **por nivel de calidad**.
  - "Un representante por grupo" reparte evaluaciones entre niveles de calidad, que es lo opuesto a lo que se busca. Y la deduplicación fusiona a los buenos entre sí.
  - Remedio: agrupar sobre **residuos**, es decir, distancias entre candidatos de pérdida parecida, o firmas de las que se descuenta la pérdida media.

---

## (B) Subestimaciones y aportes omitidos

### B1. Pregunta 1: ¿el ínfimo mide expresividad y "todo colapsa"?

**Lo que es correcto.**
- inf_θ′ KL(p_{A,θ} ‖ p_{B,θ′}) es una propiedad de la **clase** B. Define un preorden, no una equivalencia.
- No mide aprendibilidad. La evidencia más limpia es d'Ascoli, Sagun, Bruna y Biroli (NeurIPS 2019) [VS]:
  - una CNN entrenada, embebida en el espacio de una FCN ("eFCN"), cae en cuencas raras de muy buena generalización;
  - la FCN desde su inicialización estándar no las alcanza;
  - la representabilidad es idéntica y la alcanzabilidad no.

  Neyshabur (2020), con β-LASSO, muestra que hace falta otro optimizador para que un MLP aprenda conectividad local [M].

**Lo que es incorrecto o exagerado.**

1. **"Todo colapsa" sólo vale sin presupuesto.** Embeber una CNN en un MLP exige que el MLP tenga el ancho de los mapas de features. La matriz pasa de k²·C_in·C_out a (HW)²·C_in·C_out parámetros: para 32×32 y k=3, un factor 1024²/9 ≈ 1.2·10⁵ [C, aritmética]. En NAS se compara a presupuesto igual de parámetros, FLOPs o estado, y ahí la inclusión falla.
2. **En LMs, la expresividad a presupuesto fijo es la diferencia relevante.** Con estado de tamaño fijo, el recall asociativo y la copia tienen cotas inferiores que dependen del número de pares o de la longitud (Zoology, Based, Jelassi) [M]. Esas cotas **predijeron** la brecha real de perplejidad: Zoology la atribuye mayormente a los tokens de recall.
   - r1_marco usa ese mismo resultado en su punto (5) y dice en (4) que las arquitecturas "no difieren en lo que pueden representar". Es inconsistente.
   - r1_leyes §3 muestra lo mismo para *state tracking*.
3. **El costo de la nota está definido en un punto θ** (cost_θ(r), §4.3). Evaluado en el θ̂ **entrenado** de un modelo de referencia, no es la expresividad de la clase. Es la **brecha de destilación a presupuesto**: cuánto pierde B al imitar lo que A efectivamente aprendió, que es una función concreta y no la clase entera.

**Tres versiones mejores, con su evidencia.**

| Versión | Qué captura | Evidencia | Costo |
|---|---|---|---|
| **(i) Anclada a un padre entrenado, a presupuesto, por bloque:** inf sobre θ′ de B de d(p_{A,θ̂_A}, p_{B,θ′}), sumado sobre bloques | "¿B puede hacer lo que A aprendió?" Es operativa y comparable entre familias (atención → lineal/SSM) | Puzzle (KL al padre, MIP aditivo) [V]; LANA, DNA y DONNA [VS]; PostNAS encontró JetBlock [VS]; LoLCATs linealiza con 40M tokens [VS]; MOHAWK [M] | **Bajo**: 1B tokens de destilación local en Puzzle, contra 15T del padre [V]. Lineal en el número de alternativas por bloque, no N² |
| **(ii) Equivalencia del entrenamiento** (NTK o Fisher) | Dinámica, no sólo función | **En la inicialización no sirve**: Mok et al. (CVPR 2022) muestran que las métricas de NTK no son confiables sin entrenar; con un entrenamiento corto, su LGA logra correlación de rango significativa [VS]. El NTK empírico cambia rápido al principio y después se estabiliza (Fort et al. 2020) [M] | Medio: exige entrenar del 1 al 5 % |
| **(iii) Por funciones aprendidas** (CKA, *stitching*, similitud con un modelo de referencia) | Cercanía de las representaciones | El *stitching* funciona entre arquitecturas y los mejores modelos "cosen" mejor [M]; RMI-NAS (CVPR 2022) rankea por información mutua con un maestro [M] | Bajo una vez entrenados. Riesgo: mide sobre todo calidad (A6) |

**Mi respuesta.** r1_marco acierta en "expresividad ≠ aprendibilidad" y se equivoca en "todo colapsa" y en el costo. La versión (i) es la que tiene sentido y además tiene un precedente industrial. Su punto ciego no es la expresividad sino que **está anclada a un padre**:
- busca arquitecturas que imiten bien a un modelo existente, no arquitecturas que **entrenen** mejor desde cero;
- no dice nada sobre exponentes de escalamiento.

Encaja con la ruta "convertir un modelo preentrenado" que recomienda r1_embudo (§7, punto 8), no con el pretraining desde cero de la idea A.

### B2. El costo de 2-celdas es el corazón del NAS de LLMs que mejor funciona hoy, y r1_marco no lo vio

r1_marco dice (§3.3(i)) que las relaciones de restricción son "de compresión de un candidato, no entre familias distintas como atención contra SSM". Los hechos son estos:

- **Puzzle** [V]: puntúa cada alternativa de bloque con el efecto de reemplazar sólo ese bloque en el padre. La métrica propuesta es la KL a la distribución de siguiente token del padre. Supone que la calidad de la arquitectura es "la suma de sus puntajes de reemplazar un bloque" y resuelve con un MIP. La destilación local usa 1B tokens; la global, 45B (el modelo recupera 98.8 % con 3.7B).
- **Puzzle no mide la no aditividad.** Trata la compatibilidad entre bloques adyacentes con destilación global, no cuantificando el error de la suma [V].
- **LANA** (ECCV 2022) [VS]: destila muchas alternativas por capa del maestro y elige con programación lineal entera, que es otra suma aditiva. Reporta hasta 5× de aceleración.
- **DNA** (CVPR 2020) y **DONNA** (ICCV 2021) [VS]: bloques alumnos que imitan bloques maestros. DONNA arma un predictor de precisión a partir de las pérdidas de destilación por bloque.
- **PostNAS / Jet-Nemotron** (NeurIPS 2025) [VS]: parte de un modelo preentrenado con atención completa y congela los MLP. Busca primero dónde poner la atención completa, después qué bloque lineal usar, y así encontró **JetBlock**, un bloque nuevo. Es descubrimiento de arquitectura **entre familias** (atención → atención lineal), anclado a un padre.

**Qué aporta el marco ahí** [I]. Es concreto y comprobable.
- **La suma de Puzzle no es una cota.** La desigualdad triangular, en una métrica, da una cadena telescópica:
  d(p_padre, p_todo reemplazado) ≤ Σᵢ d(p_{reemplazado hasta i−1}, p_{reemplazado hasta i}).
  Cada término se mide **en el contexto de los reemplazos anteriores**, no sobre el padre. La diferencia entre ese término y el puntaje de "reemplazar un bloque" es el **término de interacción**: es la composición horizontal de P2.5, que la nota dice que "es medible".
- **Con KL**, que no es métrica, ni siquiera hay cota telescópica.
- **Predicción falsable:** sumar puntajes de Hellinger (o √JS) debería dar una mejor cota superior y quizá mejores elecciones en el MIP que sumar KL. Nadie comparó métricas contra KL en ese contexto.

r1_marco subestimó la **relevancia** del objeto: no es "sólo compresión". Y no vio que el problema abierto de la nota (P2.5) es exactamente el supuesto sin testear del pipeline industrial.

### B3. La simetría aproximada como sesgo o generador, y no como poda (pregunta 3b)

r1_marco (§4.4) dice que las simetrías de los datos de lenguaje son "pocas y débiles" y que no hay "un grupo de Lie natural actuando sobre secuencias". Es exagerado. En la historia de los modelos de secuencia hay al menos tres casos de **simetría exacta que después se relaja haciéndola depender de la entrada**:

| Simetría exacta | Ley resultante | Relajación (dependencia de la entrada) | Resultado |
|---|---|---|---|
| Traslación temporal (LTI) | S4 (núcleo convolucional) | compuertas y Δ selectivos | Mamba |
| Dilatación temporal (grupo afín del tiempo) | HiPPO-LegS: operador **equivariante a escala de tiempo**, sin hiperparámetro de ventana; generaliza a escalas de tiempo no vistas [VS] | Δ aprendido o selectivo | S4 → Mamba |
| Traslación vía SO(2) (rotaciones de posición relativa) | RoPE | rotaciones complejas dependientes de los datos | Mamba-3 (estado complejo ≈ "RoPE dependiente de los datos"; r1_leyes §7) [VS] |
| Decaimiento fijo (invariancia temporal de la memoria) | RetNet | decaimiento con compuerta | GLA, Mamba-2 [M] |

**Lectura** [I]. Esto es el patrón de SBFT (esqueleto simétrico, después términos de ruptura) aplicado como **operador generativo**: tomar una acción de grupo exacta sobre el estado y volver dependiente de la entrada el elemento del grupo. Ese operador recupera varios hitos, lo que lo hace más que un "currículo". La mitad de r1_marco que sí es cierta es por qué la ganancia sería menor que en ecuaciones:

1. **Las simetrías útiles ya están cobradas.** Toda arquitectura comparte pesos en el tiempo, y también están RoPE y las formas canónicas de GL(d) (diagonal). En SBFT la ganancia sale de un espacio sin sesgo previo; acá el sesgo ya está en las líneas de base.
2. **En lenguaje, el esqueleto simétrico es subóptimo.** Las LTI pierden en recall (Zoology), y la ganancia vino de **romper** la simetría. Un prior que favorezca la simetría empuja hacia lo que ya se sabe que pierde. Sólo sirve como **orden** (simétrico primero, ruptura después), no como peso permanente.
3. **Diferencia de costo.** En SBFT, evaluar una hipótesis cuesta milisegundos y el prior reordena miles. Acá cada evaluación cara es un pretraining. El prior vale en la medida en que adelante a los ganadores dentro de ~100 posiciones.

**Qué simetrías tienen sentido.**
- **Traslación temporal**: ya impuesta por el *weight sharing*. Su relajación es la selectividad.
- **Escala del estado**, (h,x) ↦ (λh,λx): exigirla es pedir homogeneidad de grado 1, que **favorece las leyes lineales, o sea las asociativas**. Es una conexión real entre simetría y paralelizabilidad, y está implícita en la regla "normalizar al leer".
- **Dilatación temporal**: HiPPO. Es relevante para extrapolar longitud.
- **Permutación de cabezas o de coordenadas del estado**: exacta. Se resuelve con formas canónicas en el generador (idea 3), no con el marco.

**Test barato** [I]: en MAD/MQAR, comparar la tasa de aciertos por evaluación de un generador con el operador "acción exacta + relajación dependiente de la entrada" contra un generador sin sesgo.

**Atribución.** Este aporte viene de la literatura de simetrías relajadas que trae la propuesta (los dos papers de ecuaciones; las redes aproximadamente equivariantes del mismo grupo), **no** de gdl_info. El marco sólo agregaría un criterio de cuándo relajar (P1.1: residuo contra piso de ruido), que r1_marco ya menciona.

### B4. La bandera cúbica ‖T‖ vale más de lo que dice r1_marco ("secundaria y sin validar")

Hice un chequeo en distribuciones tipo LM [C, `chk_tflag.py`]:
- V = 50 000; Zipf con exponente 0.8–1.2, temperatura 0.6–1.5 y ruido;
- perturbaciones de logits isotrópicas, o concentradas en los 50 tokens más probables (el caso "podar una cabeza");
- 20 repeticiones por celda.

| Perturbación | Escala | Error del costo cuadrático (mediana / p90) | Error con corrección cúbica (mediana) | corr(T/3F predicho, error real) |
|---|---|---|---|---|
| isotrópica | 0.3 | 1.3 % / 9 % | 0.1 % | 0.99 |
| isotrópica | 1.0 | 3 % / 27 % | 1.6 % | 0.92 |
| top-50 | 0.3 | 4 % / 10 % | 1.2 % | 0.98 |
| top-50 | 1.0 | 15 % / 35 % | 12 % | 0.88 |
| top-50 | 2.0 | 29 % / 67 % | **36 %** (la serie ya no sirve) | 0.70 |

**¿Es sólo la entropía?** No. Para explicar |error| a escala 0.3, la entropía sola da R² 0.32 y la entropía más |T/3F| da 0.94. A escala 1.0, 0.13 contra 0.63.

**Lectura.**
- La bandera es barata (sale de p y δ) y **predice qué costos cuadráticos están mal**, incluso donde la corrección cúbica ya no sirve (correlación 0.70 a escala 2).
- **Pero su nicho es chico.** Puzzle mide la KL directamente en lugar de aproximarla [V], y los métodos de compresión de LLMs usan reconstrucción por capa, que es exactamente cuadrática [M].
- Sirve donde haya puntajes de segundo orden: poda tipo OBS, EWC o aproximaciones de Laplace en la idea 9.
- Es un chequeo sintético, del mismo tipo que H6.5. Falta H8.3 en un modelo real.

### B5. Distancia funcional calibrada por semillas (pregunta 3c)

El problema central del embudo, según r1_embudo, es que la señal (0.3–0.8 % de la pérdida) es del orden del ruido de semilla (hasta ~4 %) y que aparece la maldición del ganador.

- **El marco da la descomposición correcta.** Se aplica P1.1 (ANOVA de Bregman) con "arquitectura" como clase y "semilla" como réplica:
  - la varianza **entre** arquitecturas contra la varianza **entre semillas** de la misma arquitectura;
  - medidas en una divergencia sobre las salidas, no sólo en la pérdida escalar.
- **Pregunta operativa:** ¿la distancia funcional entre los candidatos A y B supera la distancia entre dos semillas de A? Si no, el embudo no debería distinguirlos, aunque las pérdidas difieran por azar.
- **La elección de la divergencia sigue la propia teoría de la nota.** Primero se estima el modelo de ruido de semilla (¿gaussiano en logits centrados? entonces Aitchison) y después se elige la divergencia.
- **Para dimensionar los conjuntos de sondas:** la afinidad de Bhattacharyya BC da el número de tokens necesario para distinguir comportamientos, n ≈ log(1/δ)/(−log BC̄) (Le Cam) [I].
- **No es nuevo como idea.** Están *prediction churn*, MultiBERTs y PolyPythias (10 semillas por tamaño, de 14M a 410M) [VS]. Lo que aporta el marco es el encuadre y la geometría.

### B6. Lo que r1_marco evaluó bien

Para que la simetría sea honesta:
- la no transitividad y la congruencia en e-graphs (§3.2(1));
- "los promedios esconden capacidades" (§3.2(5));
- la escala (§3.2(6));
- la lectura de los dos papers de ecuaciones (§4);
- la conclusión de que el marco no aporta nada en hardware, *scaling laws*, síntesis ni RL (§6).

Coincido. Que la deduplicación exacta (isomorfismos, e-graphs) no es del marco también es correcto.

### B7. Pregunta 4: el experimento de NAS-Bench-NLP

**Representatividad: baja** [V salvo indicación].
- 14 322 celdas recurrentes **aleatorias no lineales** sobre PTB (~1M de tokens [M]), con nhid = 600 y receta AWD-LSTM con dropout fijo, 50 épocas.
- 4 114 celdas con 3 semillas, el resto con una.
- **Cerca del 23 % sufre explosiones numéricas.**
- Las mejores son las hechas a mano: LSTM con perplejidad 78.5, GRU en el top-3. Según los autores, las celdas aleatorias "difícilmente" alcanzan ese desempeño.
- No hay recurrencias lineales paralelizables, ni atención, ni SSM selectivos. A esa escala no aparecen recall ni aprendizaje en contexto.
- **Lo que mide es sobre todo entrenabilidad.** Además, **Hyperband**, que es multi-fidelidad y se apoya en la pérdida temprana, obtiene el menor arrepentimiento del benchmark: la pérdida temprana ya es un proxy fuerte.
- Corrección a r1_marco: el paper dice que se guardaron "the total number of trainable parameters and their final values". Hay que verificar si los pesos se publicaron; si es así, se pueden sacar firmas de los modelos finales sin entrenar.

**¿Los falsadores son justos?**

| Falsador | Juicio |
|---|---|
| **F2** (el agrupamiento funcional ≈ particiones al azar) | **Está armado para pasar.** Con una cola de celdas malas, una partición binaria "funciona / no funciona" da R² alto. Aritmética ilustrativa [C]: 20 % de celdas malas a +1 nat con desvío 0.5, y 80 % buenas con desvío 0.15. Entre grupos: 0.2·0.8·1² = 0.16. Dentro: 0.8·0.0225 + 0.2·0.25 = 0.068. R² ≈ **0.70**, sin información sobre las decisiones del top-1 %, donde las diferencias son de centésimas de nat |
| **F1** (Hellinger contra L2 en logits y número de parámetros) | Razonable, pero le faltan **Aitchison** (la predicción de la propia nota) y la **pérdida temprana** como competidora |
| **F3** (sin ahorro frente a deduplicación exacta + proxy) | Justo, pero la línea de base fuerte de ese benchmark es **Hyperband**, no "top-k del proxy" |
| **F4** (fusiones falsas > 20 %) | El umbral es arbitrario, aunque el falsador está bien planteado |
| **F5** (escala) | Es opcional y debería ser **obligatorio**: la transferencia de escala es el centro del problema (r1_embudo) |

**Correcciones mínimas si se corre igual.**
1. Excluir las celdas que divergen y calcular R² **dentro del decil superior**.
2. Reportar el **R² parcial** de los grupos **después de regresar sobre la pérdida temprana**: ¿explican varianza residual?
3. Agrupar sobre residuos (ver A6).
4. Comparar contra Hyperband.

**Un experimento más informativo de costo parecido o menor** [I; disponibilidad VS/M].

- **E1. Sin entrenar nada (horas de GPU de inferencia).** Hay familias abiertas entrenadas con **los mismos datos** (Pile, ~300B tokens):
  - Pythia (160M–2.8B);
  - Mamba y Mamba-2 (130M–2.7/2.8B);
  - RWKV-4-Pile (169M–3B, ~330B tokens);
  - Transformer++ 2.7B;
  - PolyPythias para el ruido de semilla (10 semillas a 160M y 410M).

  El tokenizador de GPT-NeoX es común según recuerdo [M, verificar]. Para cada par, calcular Hellinger, JS, KL y Aitchison entre distribuciones de siguiente token sobre texto de validación y sobre sondas dirigidas (posiciones de recall en texto natural, copia). Tests pre-registrados:
  - **(a)** ¿la distancia funcional a escala chica predice la diferencia de pérdida y de recall a escala grande, más allá de la pérdida a escala chica?
  - **(b)** ¿la distancia entre arquitecturas supera a la distancia entre semillas (B5)?
  - **(c)** ¿qué fracción de la masa de la distancia cae en los tokens de recall? Es la predicción de Zoology contra los promedios.

  Es mucho más representativo de "LMs a escala" que PTB y cuesta menos. Su límite: 4–5 familias no permiten simular una búsqueda.
- **E2. Gratis sobre la escalera de r1_embudo.** Guardar las distribuciones de salida sobre un conjunto fijo de sondas en cada peldaño del experimento de fidelidad (16–20 arquitecturas; r1_embudo §6). El costo marginal es casi cero. Test: R² parcial de las firmas funcionales del peldaño chico para predecir el peldaño grande.
- **E3. El que pone a prueba la matemática del marco (~10² GPU-h).** Un mini-Puzzle sobre un modelo de 360M–1B:
  - biblioteca de bloques: GQA, atención lineal, Mamba-2, GDN, salto;
  - puntajes de "reemplazar un bloque" en KL y en Hellinger;
  - medición del **término de interacción** (P2.5) al componer 2, 4 y 8 reemplazos;
  - ajuste de la cota telescópica;
  - si el MIP con Hellinger elige distinto o mejor que con KL;
  - si ‖T‖ marca dónde falla una aproximación cuadrática.

  Es donde el marco tiene un compromiso teórico real y donde hay una línea de base industrial contra la cual comparar.

---

## (C) Arte previo que reduce la novedad

| Aspecto de la nota | Arte previo | Qué cubre | Qué queda de la nota |
|---|---|---|---|
| **P2.2 / P2.3 / P5.2 / P2.5**: costo de restricciones o sustituciones y su composición | OBD/OBS; Fisher merging (Matena–Raffel 2022) [M]; **DNA (2020), DONNA (2021), LANA (2022)** [VS]; **Puzzle (ICML 2025)** [V]; **PostNAS (NeurIPS 2025)** [VS]; LoLCATs [VS], MOHAWK [M] | Puntajes locales de sustitución con KL al padre, composición **aditiva** en un MIP o ILP, destilación barata, búsqueda entre familias | La cota telescópica métrica; el término de interacción como objeto medible; KL contra métrica; la bandera ‖T‖ |
| **P5.4, §10.2(c)**: neuronas como medida, "fusionar neuronas = fibración suave sobre los átomos de μ", curva de distorsión contra átomos (P1.3) | **OT fusion** (Singh–Jaggi 2020: neuronas como medidas, alineamiento por OT, anchos distintos) [M]; **Git Re-Basin** (2023) y la conjetura de permutaciones (Entezari 2022) [M]; **ZipIt!** (2024: fusión dentro del mismo modelo, *partial zipping*) [M]; REPAIR (2023) [M]; **Model Folding** (ICLR 2025: k-means sobre neuronas, sin datos, llega a LLaMA-7B; sucesor en ICLR 2026) [VS]; *neuron merging* (2020) y Srinivas–Babu (2015) [M] | El cociente por permutaciones; la fusión por clustering, que es la fibración suave de neuronas; el k-means como curva distorsión–K | La identidad P5.4 (salida = producto de expertos de las neuronas: lectura nueva, no predicción); el costo ½F + ⅙T con bandera |
| **P5.6**: Wasserstein–Fisher–Rao como costo del comonoide (copiar = transporte, borrar = masa) | Dinámicas WFR y de nacimiento–muerte para neuronas: Chizat (2022), Rotskoff et al. (2019) [M]; **OTMANN/NASBOT** (Kandasamy et al. 2018) [V] | OTMANN: OT **desbalanceado** entre "masas de capa" (cómputo), con penalización por etiqueta y por estructura y una **penalización lineal por masa no asignada**. Es el análogo arquitectónico de "transporte + creación o destrucción de masa", pero **sintáctico**: no usa pesos ni salidas | La versión funcional (sobre medidas de neuronas entrenadas) y su conexión formal con el comonoide de CDL |
| **P2.4**: simetrías = núcleo de la Fisher; cociente de parámetros | Sussmann (1992); Phuong–Lampert (ICLR 2020); Grigsby–Lindsey–Rolnick (ICML 2023); Farrugia-Roberts (NeurIPS 2023); teoría singular del aprendizaje (Watanabe) [M] | Equivalencia funcional exacta y sus clases | Nada nuevo (la nota ya lo marca CITAR) |
| **P3.1–P3.2**: álgebras de 𝒟, coherencia ⟺ ley de multiplicación | **Kolmogorov–Nagumo (1930)**: B-asociatividad ⟺ media cuasi-aritmética [VS]; espacios convexos (Świrszcz 1974; Fritz 2009) [M]; práctica: minGRU/minLSTM, scans en espacio logarítmico, estado normalizador [M] | La caracterización entera; la familia escort es un caso | La lectura como torres de cocientes y profundidad del *message passing* en GNNs (interna a gdl_info) |
| **P1.1b + P1.3** aplicados a contextos o estados | Estados causales y **rate–distortion predictivo** (Still–Crutchfield–Ellison 2010; Marzen–Crutchfield 2016) [VS]; cotas MQAR y de copia (Zoology, Based, Jelassi) [M] | Comprimir historias por su distribución predictiva; pisos de recall a estado fijo | Nada específico para arquitecturas |
| Similitud funcional y Fisher como señal de NAS | Proxy "fisher" entre los *zero-cost* (Abdelfattah 2021; Turner 2020), que rinde mal [M]; TE-NAS/NASI con NTK [M], criticados por Mok (2022) [VS]; DC-NAS (2020) [VS en r1_marco]; RMI-NAS (2022) [M] | Fisher y NTK como proxies en la inicialización; agrupamiento y ranking por salidas | Lo info-geométrico del clustering, sin ventaja demostrada |
| Deduplicación exacta | Hashing de grafos de NAS-Bench-101 (423k únicas) [V, citado en NAS-Bench-NLP]; codificadores invariantes por isomorfismo (GATES, WL en NAS-BOWL) [M] | El cociente exacto | Nada (no es del marco; r1_marco lo dice) |

**Balance.** La novedad que le queda al marco en este contexto es angosta:
1. el término de interacción horizontal (P2.5) con su cota métrica telescópica, sobre pipelines tipo Puzzle;
2. la bandera ‖T‖;
3. la elección de divergencia según el ruido de semilla, que P3.4 predice y nunca se probó;
4. el encuadre unificado (organizativo).

Todo lo demás tiene precedente directo, a menudo industrial.

---

## (D) Veredicto ajustado: qué lugar debería ocupar la "idea 1"

**Coincido con r1_marco en el rango y discrepo en el contenido.**

1. **Sacarla del primer lugar y renombrarla.** "Equivalencias aproximadas para eliminar regiones" no se sostiene: no hay transitividad ni congruencia, y no hay ningún número de reducción. El nombre correcto es **"costos de sustitución anclados a un modelo entrenado"**: un preorden con costos, no una equivalencia. Le corresponde un lugar medio, del 5.º al 7.º, como **instrumento del embudo y del motor geométrico**, no como generador de arquitecturas.
2. **Dónde rinde: en la ruta de conversión** (tipo PostNAS o Puzzle) que r1_embudo recomienda como atajo para leyes que reemplazan la mezcla de secuencia. Ahí ya tiene precedentes exitosos, y el marco suma una pregunta abierta concreta (P2.5) y un diagnóstico (‖T‖). En el pretraining desde cero, la idea 1 aporta a lo sumo diversificación, contra el riesgo de agrupar por calidad (A6).
3. **Repartir el resto entre las ideas que corresponden.**
   - Simetrías exactas → canonicalización en el generador (idea 3).
   - Relajación de simetrías como operador generativo → ideas 2 y A, con su test de tasa de aciertos (B3).
   - Ley de álgebra → filtro estático barato contra "normalizar antes de mezclar", sabiendo que certifica la clase sin *state tracking* (A3).
4. **Orden de experimentos.** Primero **E1** (horas, sin entrenar: familias del Pile + PolyPythias) y **E2** (gratis sobre la escalera de r1_embudo). Después **E3** (~10² GPU-h, mini-Puzzle con Hellinger contra KL y término de interacción). NAS-Bench-NLP queda sólo como chequeo secundario, con las correcciones de B7.
5. **Criterio para subirla de rango.** Que E1 o E2 muestren que la distancia funcional calibrada por semillas explica varianza de la pérdida a escala grande **después de controlar por la pérdida a escala chica**, con un intervalo que excluya 0. O que E3 muestre que puntuar con una métrica y modelar la interacción mejora las elecciones de un pipeline tipo Puzzle. Sin eso, la idea 1 es un glosario útil más un par de diagnósticos.

---

## Fuentes consultadas hoy

- [Puzzle: Distillation-Based NAS for Inference-Optimized LLMs (arXiv 2411.19146, HTML v5)](https://arxiv.org/html/2411.19146v5)
- [LANA: Latency Aware Network Acceleration (arXiv 2107.10624)](https://arxiv.org/abs/2107.10624)
- [DONNA: Distilling Optimal Neural Networks (arXiv 2012.08859)](https://arxiv.org/abs/2012.08859v3)
- [Jet-Nemotron / PostNAS (arXiv 2508.15884)](https://arxiv.org/html/2508.15884v3)
- [LoLCATs (arXiv 2410.10254)](https://arxiv.org/abs/2410.10254v3)
- [NASBOT / OTMANN (arXiv 1802.07191), texto completo extraído](https://arxiv.org/abs/1802.07191v2)
- [NAS-Bench-NLP (arXiv 2006.07116), texto completo extraído](https://arxiv.org/abs/2006.07116)
- [Model Folding (arXiv 2502.10216)](https://arxiv.org/abs/2502.10216v1)
- [Mok et al., NTK para NAS (arXiv 2203.14577)](https://arxiv.org/abs/2203.14577?context=cs)
- [d'Ascoli et al., eFCN (arXiv 1906.06766)](https://arxiv.org/abs/1906.06766v2)
- [HiPPO (arXiv 2008.07669)](https://arxiv.org/pdf/2008.07669)
- [Caracterización de medias cuasi-aritméticas y B-asociatividad (arXiv 1406.4345)](https://www.arxiv.org/pdf/1406.4345) y [arXiv 1411.5897](https://arxiv.org/pdf/1411.5897)
- [Optimal Causal Inference (arXiv 0708.1580)](https://arxiv.org/abs/0708.1580)
- [PolyPythias (arXiv 2503.09543)](https://arxiv.org/abs/2503.09543)
- [Mamba-2 / SSD (arXiv 2405.21060)](https://arxiv.org/pdf/2405.21060); [RWKV-4 Pile 430M](https://huggingface.co:443/BlinkDL/rwkv-4-pile-430m); [fla-hub](https://huggingface.co/fla-hub)
