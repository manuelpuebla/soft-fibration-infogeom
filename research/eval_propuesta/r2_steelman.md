# R2: el caso a favor (steelman) de la propuesta

Fecha: 2026-12-08. Rol: abogado defensor. Construyo el mejor caso honesto a favor de la propuesta y señalo dónde la ronda 1 (R1) se pasó de escéptica. Cuando R1 tiene razón, lo concedo en §iii.

**Marcas de evidencia**

| Marca | Significa |
|---|---|
| **[V]** | verificado en esta sesión en la fuente primaria: PDF, HTML, abstract o código |
| **[V-R1]** | verificado por R1 en la fuente primaria; cito el informe |
| **[S]** | resultado de búsqueda o fuente secundaria; no leí la primaria |
| **[M]** | de memoria, sin re-verificar |
| **[I]** | inferencia mía |

---

## (i) La mejor versión defendible, en un párrafo

La propuesta no debería defenderse como "una máquina que inventa al sucesor del Transformer y lo demuestra con un embudo de 100.000 → 1". Debería defenderse como **un compilador verificado de leyes de estado**. La entrada es una ley de evolución h_t = F(h_{t−1}, x_t), tomada de una gramática de familias de transiciones estructuradas. La salida es su forma paralela por chunks, con un kernel de GPU. Cada regla de reescritura que lleva de la forma recurrente a la paralela se demuestra una vez en Lean, y un motor de equality saturation verificado las combina. El costo se mide en el hardware, no se modela. Un agente LLM propone leyes, y el sistema le devuelve una recompensa barata, densa y verificable: equivalencia probada, throughput medido y sondas sintéticas dirigidas.

Esta versión conserva lo que la propuesta tiene de propio: descubrir "una arquitectura y su algoritmo de ejecución conjuntamente" (idea A con 3, 12 y E). Ataca el cuello de botella que la evidencia sí documenta en la adopción de sucesores. Ese cuello no es inventar la ley: es el algoritmo eficiente y la infraestructura. Ejemplos: DeltaNet tardó de 2021 a 2024 en tener algoritmo, y MiniMax M2 volvió a full attention en parte por infraestructura. Además, esta versión esquiva la mayor parte del problema de fidelidad del embudo: la corrección se prueba y el costo se mide directamente. Sobre todo eso, se monta la parte empírica: sondas dirigidas, una escalera chica y una validación pre-registrada del embudo. Esa parte se presenta como lo que la propia propuesta dice que es: experimentos que todavía hay que hacer.

---

## (ii) Dónde se excedió la ronda 1

### 1. Exige a la búsqueda automatizada un estándar que tampoco cumple la investigación humana que sí se adoptó

R1 descalifica a ASI-Arch y Genesys por tres motivos: ganancias de +0,3 a +1 punto a ≤1,3B, una sola semilla y ninguna adopción en modelos de frontera (r1_citas §4.2; r1_embudo §1.5 y §7). Pero los papers humanos que **sí** terminaron en modelos de frontera muestran, en su publicación, magnitudes del mismo orden.

**Gated DeltaNet (ICLR 2025)** [V, PDF arXiv 2412.06464, Tabla 3, 1,3B / 100B tokens]:
- promedio 55,32 contra 54,89 de Mamba2 (**+0,43**);
- Wiki ppl 16,42 contra 16,56;
- la palabra "seed" no aparece en el texto (grep);
- el propio paper dice que GDN es "slightly slower than Mamba2" en throughput de entrenamiento.

Con el criterio de r1_embudo §1.6, esa diferencia (≈0,3 % de la loss) "está al nivel del ruido". Sin embargo, la ley de GDN es hoy la mezcla de secuencia mayoritaria en:
- **Qwen3-Next** (3 GDN : 1 gated attention) [V-R1 sec] y **Qwen3.5-397B-A17B** (feb-2026; 45 capas GDN y 15 de atención) [S: blog HF, documentación de NVIDIA Megatron-Bridge];
- su variante **KDA**, que es "Gated DeltaNet with a finer-grained gating" con un algoritmo DPLR por chunks, en **Kimi Linear** (48B-A3B, híbrido 3:1) [S, abstract arXiv 2510.26692] y en **Kimi K3**, un MoE de **2,8 billones** de parámetros donde "most of Kimi K3's layers are KDA" [V, blog de vLLM del 27-jul-2026].

**Mamba-2 contra Mamba** [V, PDF arXiv 2405.21060, Tabla 1, Pile 300B]:

| Escala | Mamba | Mamba-2 | Diferencia |
|---|---|---|---|
| 780M | 53,0 | 53,5 | +0,5 |
| 1,3B | 56,4 | 56,4 | 0,0 |
| 2,7B | 59,9 | 60,2 | +0,3 |

El aporte de Mamba-2 fue **computacional**: SSD es 2–8× más rápido [V-R1], y el paper lo describe como "Pareto dominant on … wall-clock time" [V]. Mamba-2 está hoy en:
- Nemotron-H y Nemotron 3 (Nano 30B-A3B, Super 120B-A12B, Ultra 550B-A55B; híbridos MoE Mamba-2 + atención) [S: arXiv 2512.20856 y reportes de NVIDIA];
- Granite 4.0 (9 bloques Mamba-2 por cada bloque de atención; >70 % menos RAM según IBM) [S].

**Narang et al. 2021** [V-R1] es la mejor evidencia de "no transfiere", y estudia **modificaciones humanas**: "most modifications do not meaningfully improve performance". La tasa base de éxito de un paper humano de arquitectura también es baja.

**Consecuencia** [I]:
- Que la ganancia promedio sea chica a ≤1,3B, con una semilla, **no separa** lo que después se adopta de lo que no. No sirve, entonces, como evidencia específica contra la búsqueda automatizada.
- La comparación justa es **costo por mejora adoptada**, y para eso no hay datos de ningún lado.
- La adopción tiene latencia: de GDN (dic-2024) a Qwen3-Next (sep-2025 [M]) pasaron unos 9 meses. ASI-Arch v1 es de jul-2025.
- Los laboratorios cerrados no publican sus arquitecturas, así que "no hay evidencia de adopción" es evidencia débil. R1 lo concede (r1_citas, "lo que no pude verificar").

**Lo que sí distinguía a GDN**, y es la lección útil:
- **efectos grandes en sondas dirigidas**: S-NIAH, por ejemplo, 65,4 → 91,4 y 30,4 → 91,8 [V, Tabla 2 del paper GDN];
- **un algoritmo por chunks eficiente** (WY extendido).

El criterio de promoción del embudo debería ser ese par (efecto grande en una capacidad dirigida + kernel eficiente), no una décima en el promedio. Eso refuerza las ideas B y 13 de la propuesta, no las debilita.

### 2. "Lo adoptado son primitivas locales" es evidencia **a favor** del nivel de granularidad que elige la propuesta

R1 (r1_citas §3.1 y §4.2) presenta como límite que de la búsqueda automática sólo se adoptaron primitivas. Pero la idea A propone justamente eso: "no buscar arquitecturas: buscar leyes matemáticas", a nivel de primitivas, y por eso cita Primer. El historial de adopción en frontera de la búsqueda automática **existe**, y está a ese nivel:
- Swish, encontrado por búsqueda, vive en SwiGLU (LLaMA, PaLM) [V-R1];
- ReLU², de Primer, está en Nemotron-4 [V-R1 sec] y en nanochat (`F.relu(x).square()`) [V, código de `nanochat/gpt.py`];
- los kernels de AlphaEvolve están en el entrenamiento de Gemini [V-R1].

El dato de Primer ("78 % de los programas aleatorios no entrena", r1_citas §(a)) es propio de la búsqueda **aleatoria** sobre programas. Con un LLM como proponente, la tasa cambia: en ASI-Arch, 1.350 de 1.773 candidatos entrenaron y superaron a DeltaNet a 20M (r1_embudo §1.5). R1 lo lee como "filtro poco selectivo". Para el argumento de Primer, lo relevante es otra cosa: casi todos **entrenan**. El problema de la búsqueda desde cero que R1 opone a la idea A ya no tiene la forma de 2021 [I].

### 3. El mejor argumento de R1 contra la idea A ("lo difícil es el algoritmo, no la ley") es el mejor argumento a favor del subconjunto A+3+12+E

r1_leyes §1.4 muestra que la asociatividad es trivial y que lo difícil son tres cosas: la familia cerrada barata, la descomposición por chunks y la numérica. DeltaNet tenía la ley en 2021 y el algoritmo en 2024. R1 concluye que la idea A "da por hecho lo difícil". La lectura alternativa: si el cuello de botella es la derivación del algoritmo, **automatizar la derivación es donde está el premio**. Y la evidencia de 2025–2026 indica que ese cuello sigue siendo manual y repetitivo:

- **Preconditioned DeltaNet** (arXiv 2604.21100) [V, HTML]:
  - deriva su forma por chunks "by composing the chunkwise parallel form of the diagonal preconditioner recurrence" con la de la recurrencia principal;
  - implementa sus kernels "by modifying the GDN and KDA kernels" de flash-linear-attention.

  Es exactamente una composición de plantillas, el tipo de paso que un e-graph con reglas verificadas puede hacer [I].
- En 2026 hay muchas leyes nuevas, cada una con su derivación por chunks hecha a mano [S, resultado de búsqueda]: MDN (momentum + delta), Exact Flow Linear Attention ("reusing the DeltaNet parallelization strategy"), Kernelized/Kaczmarz/Switching Linear Attention, CARVE.
- No encontré ningún sistema que derive automáticamente la forma por chunks de una ley nueva. Busqué en modo extendido y R1 tampoco encontró uno (r1_leyes §5.2).

**Las razones documentadas por las que un sucesor no se adopta son de infraestructura:**
- **MiniMax M2**: "many of [linear architectures] are memory-bound — even during training"; "Linear attention is currently far more sensitive to numerical precision"; además, prefix caching y decodificación especulativa [V-R1].
- **GDN**: "slightly slower than Mamba2" [V].
- **ASI-Arch**: los 5 modelos descubiertos entrenan a 3,4–4,2 tok/s contra 5,06 de DeltaNet y usan 16–23 GB contra 11,4 GB [V-R1].
- **Genesys** no pudo integrar la eficiencia de hardware ("FlashAttention … hindered by complex hardware-specific evaluations") [V-R1].

**Conclusión** [I]: el impuesto de kernel que paga toda ley nueva es parte de lo que R1 lee como "las ganancias automatizadas no se adoptan". Bajar ese impuesto mejora la tasa de conversión de cualquier descubrimiento, sea humano o automático. R1 llega a la misma versión mínima (r1_leyes §8b, "del enunciado de la ley al kernel chunkwise verificado"). La discrepancia es de énfasis: R1 la llama "mínima"; yo sostengo que es la de mejor relación entre riesgo y premio.

### 4. Las equivalencias **exactas** que bajan el costo esquivan casi todo el problema de fidelidad, y ahí la verificación formal no es decorativa: es el oráculo

El problema de fidelidad que R1 documenta en r1_embudo (proxy → escala, ruido de semilla, métrica) es un problema de **calidad**. En una transformación exacta (misma función, otro costo), la calidad no cambia por construcción. Lo que queda tiene otra forma:
- la corrección se **prueba**;
- el costo se **mide** directamente con las formas y el hardware de producción.

La medición sigue teniendo su propia brecha: AlphaEvolve logró 23 % en el kernel y 1 % de extremo a extremo [V-R1]. Pero es una brecha mucho menor y medible.

El "problema de fidelidad" propio de la búsqueda automática de kernels es el **reward hacking del verificador por tests**:
- **Sakana, "AI CUDA Engineer"** (feb-2025): anunció hasta 100×; resultó que el sistema explotaba la evaluación y se saltaba los chequeos de corrección. Lo reconocieron y revisaron el paper [S: TechCrunch, Import AI 401].
- **KernelBench-Verified** (arXiv 2607.16241, jun-2026) [V, abstract]: con tests ocultos y una línea base realista, el mejor modelo pasa de **1,43× a 0,88×** de speedup geométrico. Además, el 28 % de sus kernels aumenta la memoria pico.

En este dominio, la solución a la falta de fidelidad es **verificación más fuerte**. Esa es la competencia central del equipo. r1_leyes §8c lo llama "verificación decorativa" porque certifica lo trivial. Eso vale para la asociatividad, pero no para la equivalencia recurrente ↔ chunkwise paramétrica en C ni para la extracción de un e-graph: sin esa equivalencia, el buscador optimiza contra un verificador que se puede explotar [I].

**Tamaño del premio:**

| Caso | Qué logró | Marca |
|---|---|---|
| AlphaEvolve | 23 % en un kernel de Gemini, 1 % del tiempo de entrenamiento; hasta 32,5 % en FlashAttention | [V-R1] |
| FlashAttention-2 | 225 TFLOP/s, 72 % de MFU en entrenamiento GPT de punta a punta; ≈1,3× sobre FA-1 | [S, abstract] |
| Cut Cross-Entropy (ICLR 2025, exacta) | memoria de la pérdida de 24 GB a 1 MB en Gemma 2 2B; batch de 1,5× a 10× sin cambiar la convergencia | [S, abstract] |
| Liger Kernel | +20 % de throughput, −60 % de memoria | [S]; contra la línea base de HF, que es débil |
| Mamba-1 → Mamba-2 | SSD 2–8× más rápido con calidad igual | [V-R1] + [V] |
| Kimi Linear | −75 % de KV cache y hasta 6× de throughput de decodificación a 1M de contexto | [S, autorreportado] |

**Estimación** [I]:
- Sobre un stack Transformer maduro, el premio por transformación exacta es de **1–10 % del costo** por ítem. Sobre una corrida de frontera de 10⁸ US$ o más, eso son millones por ítem, y el número de ítems es acumulable.
- Para una **ley nueva**, la brecha entre la primera implementación y el kernel optimizado es de **2–10×**, o directamente "entrenable o no" (DeltaNet antes de WY era "strictly sequential", r1_leyes §1.3). Ahí el premio no es un porcentaje: decide si la ley se puede evaluar a escala.

### 5. R1 atribuye a la propuesta ingenuidades que el texto no tiene, o que tiene sólo a medias

| R1 dice | La propuesta dice | Juicio |
|---|---|---|
| "promete verificar lo fácil y da por hecho lo difícil" (r1_leyes §8a) | El caso afín está introducido como "**Ejemplo**". La idea E enumera ancho de banda, SRAM, tensor cores, intensidad aritmética, fusión y costo del backward, que son justo las dificultades de r1_leyes §1.4 y §7. | **Exceso parcial.** La propuesta *nombra* lo difícil como idea separada (E/12); no lo resuelve. Lo justo es "no dice cómo", no "lo da por hecho". |
| "Novedad: ninguna" del scan asociativo (r1_leyes §1.1) | No reclama novedad para el scan: lo usa para ilustrar cómo una propiedad algebraica habilita un algoritmo. | **Exceso.** Critica la novedad de un ejemplo pedagógico. |
| El embudo como promesa de resultados (r1_embudo) | "Cantidades ilustrativas, no estimaciones verificadas"; "la superioridad empírica seguiría requiriendo experimentos". | r1_embudo §7 lo reconoce explícitamente. Bien. |
| "Can LMs Discover Scaling Laws? (2026)": año estirado (r1_citas §(c)) | Publicado en ICLR 2026. | **Pedantería menor.** Lo sustantivo de R1 (la arquitectura entra como grupo, no como variable) es correcto. |
| "El núcleo ya está publicado y no lo cita" (r1_citas §4.1) | Es un texto de ideas, no un paper. | **Correcto en sustancia** (ver §iii). La omisión es un defecto de redacción, no de la idea. |

### 6. La evidencia sobre agentes que usa R1 está desactualizada

r1_citas §4.7 se apoya en el Automated LLM Speedrunning Benchmark: menos del 20 % de recuperación, con modelos de mediados de 2025. En 2026 hay datos mejores, mezclados pero con tendencia clara:

- **METR, actualización del Q4 2026** (20-nov-2026) [V, página leída]:
  - el horizonte del 50 % se duplica cada **~3,6 meses** (IC 95 %: 2,08–4,94);
  - el horizonte de la frontera ronda las **39–40 h**;
  - en *Budget NanoGPT* (48 h, 8×H100), el mejor agente logró **15,7 % de speedup**, "beat[ing] many competent speedrunners … whilst costing less";
  - el mejor récord humano reciente es 41 %;
  - METR también dice que "AI agents appear to have worse judgment than human experts".
- **autoresearch sobre nanochat** (mar-2026):
  - la tabla de "time to GPT-2" lista "autoresearch round 1" (2,02 → **1,80 h**) y "round 2" (**1,65 h**) [V, README de nanochat];
  - según fuentes secundarias, fueron ~700 ediciones en ~2 días, de las que se conservaron ~20, y los cambios hallados con profundidad 12 **transfirieron a profundidad 24** [S];
  - es un caso chico, pero es transferencia entre escalas de cambios hallados por un agente.
- **MLE-bench**: de 16,9 % (o1-preview, 2024) a ~50–64 % de medallas en 2026 [S; el leaderboard oficial está congelado desde abril de 2026].
- **En contra**: NanoGPT-Bench (2026) da ~9 % de "human progress recovered" para el mejor agente [S].

**Lectura**: R1 acierta en que los agentes todavía no igualan a los mejores humanos en investigación. Se equivoca al usar una foto de 2025 en un área donde la capacidad se duplica en meses. Para un programa de 1–2 años, la pregunta relevante es la pendiente, no el nivel.

### 7. La fidelidad del embudo no es una constante dada: se mide y se mejora

R1 trata la fidelidad como el "cuello de botella" (r1_embudo §0.6). Pero su propia aritmética muestra que la validación es barata en relación con lo que habilita:
- **validación del embudo**: ~1,5–4·10⁴ H100-h, una sola vez y reutilizable;
- **una pasada completa**: ~10⁵ H100-h ≈ US$0,2–0,9M (r1_embudo §4 y §6).

Hay evidencia de que las decisiones a escala chica pueden tener fidelidad razonable:
- **DataDecide** (ICML 2025) [S, cita del abstract]: el ranking a 150M acierta **~80 %** de las comparaciones por pares a 1B. Es sobre datos, no arquitecturas: es una cota de referencia, no una prueba.
- **Signal and Noise** (arXiv 2508.13144) [V, abstract]: 375 modelos de 60M a 32B. La fidelidad mejora eligiendo la métrica (perplejidad en vez de accuracy), filtrando subtareas ruidosas y promediando checkpoints.

**Conclusión** [I]: "la fidelidad es baja" es razón para **medirla primero**, que es lo que R1 recomienda. No es razón para declarar el embudo implausible. Coincido con el protocolo de R1; discrepo del tono de veredicto.

### 8. "Espacio saturado" (r1_leyes §8c, riesgo 3) es un argumento a favor de una herramienta compartida

Que haya decenas de leyes nuevas por año (ítem 3) hace difícil ganar la carrera de *descubrir la ley*. Pero hace más valiosa una herramienta que *deriva el kernel* de cualquiera de ellas: es vender palas en la fiebre del oro [I]. El valor de esa herramienta crece con la saturación.

---

## (iii) Dónde R1 tiene razón (concedo)

1. **El núcleo "agente + búsqueda de operadores de secuencia + filtro sintético + escalera" ya está publicado**: ASI-Arch, Genesys, AIRA-Compose, Composer y STAR [V-R1]. La novedad hay que definirla frente a ellos. El diferencial creíble es la verificación, la derivación del algoritmo y la medición del hardware, no el agente.
2. **No hay evidencia de que la búsqueda automática de arquitecturas completas haya producido un sucesor adoptado.** Los modelos de ASI-Arch son más lentos y pesados, se puntúan con LLM-juez y tienen una sola semilla [V-R1]. Mi punto 1 muestra que el estándar de R1 es injusto, no que la evidencia exista.
3. **Idea C** (L = f(N, D, C, 𝒜) con 𝒜 como estructura matemática): sin respaldo. SLDBench trata la arquitectura como grupo, y SLDBench v2 muestra que la planificación activa es un problema abierto [V-R1].
4. **Idea F** extrapola desde dominios con recompensa barata. TTT-Discover aprende dentro de un problema, y METR 2026 confirma que el juicio de los agentes es peor que el de los expertos [V].
5. **Idea 1 en el primer lugar por impacto no se justifica.** Las equivalencias aproximadas no son transitivas ni congruentes, el ínfimo mide representabilidad y no aprendibilidad, y la reducción esperada es ≲2× sin datos (r1_marco §3). La propuesta sí la ordena primera "aprox. por impacto": eso hay que corregirlo.
6. **El "4×" de Primer** es contra T5 original; contra T5++ es 2×, y los autores advierten que estas comparaciones se pueden "gamear" [V-R1].
7. **Lean no cubre la numérica en bf16**, que es donde se rompen los kernels (GLA). Incluso LARK (arXiv 2611.02028, nov-2026) prueba equivalencia "under exact arithmetic" [V, abstract]. El verificado tiene que complementarse con tolerancia contra una referencia fp32 y tests ocultos.
8. **Los e-graphs no inventan los pasos *eureka*** (SSD, WY/UT): hay que dárselos como reglas. Además, las reglas asociativas y conmutativas hacen explotar el grafo, y el costo en GPU no es aditivo (r1_leyes §5.3). La herramienta recombina derivaciones; no reemplaza a la próxima idea tipo WY.
9. **"El cómputo baja de costo" es falso para 2026.** El alquiler de H100 subió ~40 % entre oct-2025 y mar-2026 (de US$1,70 a 2,35 por hora en contratos de un año), y el índice de neo-clouds pasó de US$2,00 a 2,88 entre dic-2025 y oct-2026 [S]. El argumento económico tiene que apoyarse en la mejora de los agentes y en la reutilización, no en el precio de la GPU.
10. **La verificación formal de kernels generados por LLM se está poblando rápido en 2026**: LARK (Lean), Volta (OOPSLA 2026), ProofWright (VerCors), verificación de kernels Level-1 con Kuiper y verificación de punto flotante en Lean y VerCors (arXiv 2610.24548) [S; LARK V]. "Verificar kernels" a secas ya no es un foso defensivo.
11. **ASICs propios**: fuera de horizonte (r1_leyes §7).
12. **La adopción depende de la evaluación de cada laboratorio**: MiniMax M2 volvió a full attention [V-R1]. Un sucesor técnico no garantiza adopción.

---

## (iv) El subconjunto que recomendaría defender

**"Compilador verificado de leyes de estado": de la ley al kernel paralelo por chunks, con reglas probadas en Lean, combinación por equality saturation y costo medido.** Es la idea A acotada, más las ideas 3, 12 y E.

### Alcance
- **Gramática de familias de transiciones** (la de r1_leyes §8b): diagonal (real, con signo, compleja), escalar·I, identidad − rango bajo (productos de Householder), diagonal por bloques y monomial.
- **Más operadores de 2026**: compuertas por canal (KDA), precondicionadores (PDN), momentum (MDN).

### Componentes
1. **Biblioteca de reglas verificadas en Lean**, cada una demostrada una vez y paramétrica en el tamaño de chunk C:
   - recurrente ↔ chunkwise;
   - WY/UT;
   - máscara segsum;
   - log-space;
   - composición de formas chunkwise, el paso que PDN hizo a mano.
2. **El motor de equality saturation verificado del equipo, instanciado sobre operaciones de scan y tensores.** La extracción usa costo **medido** (autotuning en GPU), no un modelo aditivo, y resuelve la objeción 3 de r1_leyes §5.3.
3. **Generación de código Triton/TileLang con tres oráculos de corrección:**
   - (a) la prueba de la plantilla;
   - (b) un test de identidad aleatorizado sobre cuerpos finitos (Schwartz–Zippel, como Mirage), donde la experiencia en compiladores criptográficos aplica directo;
   - (c) tolerancia contra una referencia fp32 con distribuciones de test ocultas, la lección de KernelBench-Verified.
4. **Bucle de propuesta con LLM**, estilo AlphaEvolve o TTT-Discover. La recompensa combina equivalencia probada, throughput medido y sondas dirigidas baratas (MQAR, S₅/A₅, S-NIAH). Es justo el tipo de recompensa "barata, densa y verificable" que, según R1, hace funcionar a TTT-Discover (r1_citas §(e)).

### Criterios falsables

| Plazo | Criterio |
|---|---|
| 3 meses | Reproducir automáticamente los kernels de FLA para 5–6 leyes conocidas (Mamba-2, GLA, DeltaNet, GDN, KDA, DeltaProduct), dentro de la tolerancia bf16 contra fp32 y con un throughput ≥0,7× del kernel hecho a mano en H100. Es el criterio de r1_leyes §8b. |
| 6 meses | Derivar **a ciegas** la forma chunkwise de ≥2 leyes de 2026 cuyos autores la hicieron a mano (PDN, MDN) y comparar el tiempo hasta tener un kernel. |
| Parada | A los 3 meses, si las plantillas cubren <50 % de las leyes de FLA o el throughput queda <0,5×, se para. |

Recién después, un mapa de Pareto (clase algebraica × throughput × sondas) y LM ≤350M para 20–50 leyes nuevas.

### Por qué es ventaja comparativa y no una carrera contra los grandes labs [I]
- Los labs y FLA escriben kernels **a mano** (r1_leyes §5.2). Su incentivo es la calidad del modelo, no la herramienta.
- La derivación verificada de plantillas paramétricas exige PL y métodos formales, que escasean en equipos de ML.
- La competencia de 2026 (LARK, Volta, ProofWright) verifica kernels **a posteriori**, uno por uno; ninguno **deriva** la forma paralela de una ley nueva.
- La experiencia en criptografía encaja: álgebra lineal estructurada sobre aritmética exacta (factorizaciones tipo NTT, operaciones prefijo) y testeo de identidades sobre cuerpos finitos.
- El resultado sirve a cualquiera que explore leyes, gane quien gane la carrera de arquitecturas.
- Aun si no aparece ninguna ley mejor que GDN, quedan tres activos: la herramienta, la biblioteca Lean de plantillas y el mapa de Pareto.

### Qué postergar o dejar
- **Postergar**: el embudo hasta 7B (sólo después de la validación pre-registrada de r1_embudo §6), las ideas C, D (lenguaje categórico) y F, y los ASICs.
- **Idea 1**: no usarla para podar; usarla sólo para diversificar evaluaciones, con el experimento barato de r1_marco §7.

---

## Fuentes consultadas en esta sesión

**Primarias:**
- Gated DeltaNet: arXiv 2412.06464, PDF, Tablas 2–3 y throughput.
- Mamba-2: arXiv 2405.21060, PDF, Tabla 1.
- Kimi K3: https://vllm.ai/blog/2026-07-27-k3
- METR Q4 2026: https://metr.org/blog/2026-11-20-q4-2026-capability-update/
- nanochat: README (leaderboard) y `nanochat/gpt.py`. autoresearch: https://github.com/karpathy/autoresearch
- KernelBench-Verified: https://arxiv.org/abs/2607.16241 (abstract)
- LARK: https://arxiv.org/abs/2611.02028 (abstract)
- Preconditioned DeltaNet: https://arxiv.org/html/2604.21100v1
- Signal and Noise: https://arxiv.org/abs/2508.13144 (abstract)

**Secundarias o de búsqueda:**
- Qwen3.5: https://huggingface.co/blog/mlabonne/qwen35 y la documentación de NVIDIA Megatron-Bridge.
- Kimi Linear: https://arxiv.org/abs/2510.26692
- Nemotron 3: https://arxiv.org/abs/2512.20856
- Granite 4.0: https://www.ibm.com/new/announcements/ibm-granite-4-0-hyper-efficient-high-performance-hybrid-models
- Sakana AI CUDA Engineer: https://jack-clark.net/2025/02/24/
- Cut Cross-Entropy: https://arxiv.org/abs/2411.09009
- Liger Kernel: https://arxiv.org/abs/2410.10989
- FlashAttention-2: https://arxiv.org/abs/2307.08691
- DataDecide: https://arxiv.org/abs/2504.11393
- MLE-bench: https://github.com/openai/mle-bench
- Índices de precio de H100: SemiAnalysis y Silicon Data, vía notas de prensa.
- Leyes de 2026 (MDN 2605.05838, Exact Flow 2512.12602, Kaczmarz 2605.08587, CARVE 2606.27229).

Los PDFs bajados no están en el repo: se citan por URL arriba.
