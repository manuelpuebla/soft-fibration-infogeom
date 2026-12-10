# `lxe/inference-optimization` frente al trabajo del Sudoku

Repo leído en el commit `65bb109` (19 commits, 9 y 10/12/2026).
Las rutas citadas son relativas a `techniques/`, salvo las que empiezan con `docs/` o `browser/` (relativas a la raíz del repo).
Las fórmulas de §3.1 que llevan "(nuestro)" y todo §4 son míos; el resto es del repo o de las fuentes que verifiqué.

## 0. En pocas líneas

Catálogo de ingeniería de *serving* de LLM, redactado por un LLM a partir de transcripciones de agentes de código
(Codex, Claude, Antigravity) en proyectos privados. Las cifras tomadas de papers están bien copiadas (10 de 11 fuentes
revisadas); las mediciones propias no se pueden reproducir. Sirven unas 40 de 813 entradas, pero son muy pertinentes:
miden el esquema de E0(b)/E2 (proposer barato, verificador exacto en paralelo, precisión mínima fijada por el costo
de verificar) y dejan ver la diferencia estructural que explica por qué a ellos les funciona y a nosotros no.

## 1. Qué es el repo

**Estructura.** 813 técnicas en 20 categorías: methodology 112, serving-system 72, low-level-gpu 70, gemm-gemv 62,
attention-kernels 61, moe 60, quant-weights 50, multi-gpu 40, launch-fusion 36, **speculative 33**, quant-calibration
32, kv-cache 28, offload-memory 25, model-specific 25, numerics 21, linear-attention-ssm 21, prefill-batching 19,
hardware-os 17, cpu-kernels 15, sampling 14.

`sources/` tiene 5 catálogos con 1.204 referencias. De ellas, 1.098 tienen el título verificado, 82 son "locator" y
24 figuran como "unavailable". Los títulos se bajaron automáticamente de los metadatos públicos (`docs/usage.md:66-68`).

**Formato.** Cada técnica tiene un frontmatter YAML con id, name, category, summary, hardware, models, bottleneck y
related. Tiene también `projects` (proyecto, estado, fecha y resultado) y `lineage` (origen, crédito, confianza y
URLs) (`docs/usage.md:7-11`, `docs/publication.md:24`). El cuerpo sigue una plantilla fija: What it does / How it
works / Why it fits the hardware and the model / Results / Tradeoffs and pitfalls (813/811/812/813/799 archivos).

No hay una sección "what failed": los fracasos quedan en el estado de cada observación y en "pitfalls". De 1.812
observaciones: 1.118 default, 310 rejected, 125 planned, 92 experimental, 87 opt-in, 64 superseded, 11 adopted,
5 reverted. 214 técnicas tienen al menos un rechazo y 32 son sólo planes. Las condiciones de medición (GPU, modelo, batch,
temperatura, prompt) casi siempre están, en tablas.

**Índice y búsqueda.** El Markdown es la fuente. `browser/scripts/build-catalog.mjs:59-61` arma con él un SQLite con
FTS5 (tokenizador porter y unicode61). El ranking es bm25, ponderado así: nombre > resumen > tags > fuentes > cuerpo
(`browser/server.mjs:272`). La búsqueda es léxica, sin vectores (`docs/usage.md:53`).

**De dónde salen los números.** El repo es una "distribution snapshot" de un corpus privado, sin "raw harvest IDs" ni
"transcript locators" (`docs/publication.md:3,7`). Las observaciones vienen de proyectos anónimos (muse-kernel 454,
dsx 277, muse-serving 174, q4x 138, pocket-engine 128, volta 109, qfnx 102) que corrieron agentes: Codex aparece en
199 archivos, Claude en 187, Antigravity en 30. Quedan marcas de anonimización ("the project team" 501 veces, "the test
machine" 489, "[revision omitted]" 358) y restos como "agent summary at transcript L23711"
(`attention-kernels/sparse-indexer-tensor-core-scoring.md:142`). Fechas: 1.040 observaciones en octubre de 2026, 348 en
noviembre, 293 en diciembre. Muchas vienen de concursos con juez ("Muse Spark serving challenge",
`speculative/token-tree-verification.md:88`); las cifras de literatura las copiaron "research passes" de los agentes.
El repo advierte: "Benchmark claims describe reported observations, not independent reproductions" (`docs/usage.md:91`).

**¿Lo escribió un LLM?** Sí. La plantilla es idéntica en los 813 archivos y la prosa es homogénea. Pero no es relleno
inventado: es la reescritura de registros de agentes que sí midieron, y la aritmética interna cierra.

**Verificación (11 fuentes, unos 30 números)**

| # | Qué dice el repo | Fuente | Resultado |
|---|---|---|---|
| 1 | DFlash, Tabla 1 (Qwen3-8B, bloque 16, T=0): 6,54 / 7,87 / 6,50 / 4,24 contra 2,65–3,23 de EAGLE-3 (`speculative/dflash-block-diffusion-drafter.md:177-178`) | arXiv 2602.06036 | ✓ exacto (el 2,65 es LCB) |
| 2 | Híbrido secuencial: aceptación 0,038 con k=2; layer-skip ~0,46 (`speculative/rejected-drafter-alternatives-survey.md:81`) | 2605.01106 | ✓ El 0,038 está en el resumen; el 0,46 cuadra con "LayerSkip 12× más" |
| 3 | HybridSpec: correlación 0,999 con w=16; 4,18 µs por par (8,8 en el 122B); A100, SGLang 0.5.16; 1,30–1,33× con batch 1 y 1,10× con batch 4 (`speculative/cost-model-per-step-draft-length.md:111-112,143`) | 2611.04055 | ✓ todo |
| 4 | Repetir capas sin entrenar empeora (`model-specific/looped-recurrent-depth-inference.md:256-257`) | 2605.23872 | ✓ pero selectivo: el paper muestra que un bucle amortiguado sí mejora (+1,1 a +2,6 pp) |
| 5 | TreeWY: los snapshots no se comparten entre ramas; todavía no hay ganancia de throughput (`speculative/rejected-drafter-alternatives-survey.md:91-92`) | 2608.20961 | ✓ |
| 6 | Concurso GDN MLSys 2026: decode 9,3 µs, prefill 239 µs (`linear-attention-ssm/gdn-tcgen05-tmem-scan-roadmap.md:111-112`) | 2607.16831 | ✓ (9,315 / 239,48) |
| 7 | D-cut: de 1,26× a 1,65× con concurrencia alta (`speculative/cost-model-per-step-draft-length.md:144`) | 2607.14647 | ✓ |
| 8 | vLLM #66612: +9 % a +23 % con c=64–128, Qwen3-8B (ídem:142) | PR | ✓ (+9,0 / +22,8; el PR está abierto y en borrador) |
| 9 | vLLM #47277: MTP1 y MTP2 rinden 0,86× y 0,81× a c=64 (ídem:146) | issue | ✓ |
| 10 | llama.cpp #29823 (Ouro): un KV por pasada (`model-specific/looped-recurrent-depth-inference.md:169-171`) | PR | ✓ |
| 11 | "within 3% of best fixed k"; "un borrador fijo de 7 tokens queda 33 % abajo de no especular a c=256" (`speculative/cost-model-per-step-draft-length.md:145`) | DSpark 2607.05147 + blog de vLLM | ✗ No está en el texto de ninguna de las dos fuentes; quizá se leyó de un gráfico |

Además recalculé 8 cuentas internas (umbrales 95,9/93,8/87,7 %; 0,31/0,26/0,18× en Xolotl; 25/27/40 % del bucle;
3,3 % de NLL; 2,14× de tiempo; 1,7–2,8× de tokens): las 8 cierran.

**Tasa de error.** Una fuente de 11 con una cifra sin respaldo (≈9 %), otra citada de forma selectiva y ninguna
referencia inventada. Justo lo más valioso, las mediciones propias, no se puede verificar: los repos son privados y
los commits están omitidos.

## 2. Técnicas que tocan la profundidad secuencial

**El principio.** Verificar 1+K tokens lee los pesos una sola vez (`speculative/native-mtp-chained-self-speculation.md:122-125`).
Por eso el costo de un paso no crece con las filas hasta que la GEMM pasa a estar limitada por cómputo: unas 96
filas en una RTX 5090 y 256 en una H100 (`speculative/verify-rows-in-weight-bound-regime.md:92-94,103-105`).

| Técnica | Qué reduce | Qué cuesta | Números (condiciones) |
|---|---|---|---|
| MTP nativo encadenado | Llamadas secuenciales al modelo completo | Una capa extra y su KV. Pierde con carga alta. La aceptación cae con la profundidad del borrador: 89 / 68 / 48–51 % (dato de Unsloth, no verificado) | 1,6–3× con 1 stream; 6 borradores rinden menos que 5 (`speculative/native-mtp-chained-self-speculation.md:191-216`) |
| DFlash (difusión por bloques) | También los pasos del borrador: 8–16 tokens en un forward | Un borrador por modelo objetivo; +37,5 % de KV; la ganancia se cae con concurrencia de 8–32 | 4,03 tokens por paso contra 3,12 de MTP y 1,98 de lookup (`speculative/dflash-block-diffusion-drafter.md:115-117,168-170`). La aceptación depende de la entropía: 6,78 contra 4,03. En razonamiento cae ~25 %; con contexto largo, de 4,53 a 2,09 (:172-176) |
| Selector Markov de DFlash2 | Reintroduce, barata, la dependencia izquierda→derecha | Un recorrido secuencial corto | Aceptación de 87,6 a 92,1 %; +16 a +29 % de velocidad (`speculative/dflash-candidate-selector-markov-walk.md:67-72,133-138`) |
| Árbol de tokens | Más tokens aceptados por verificación | 16 nodos de verificación | Gana sólo si sobra cómputo: −12,3 % de tiempo con 1 usuario; descartado con 2–4 usuarios (−5,5 %) (`speculative/token-tree-verification.md:121-122,131,141`) |
| Lookup por n-gramas | Pasos de decodificación, con borrador gratis | Filas de verificación | 2–4× al copiar, ~0 en texto nuevo. A T=1 con expertos en CPU baja de 35,93 a 26,92 tok/s (`methodology/speculation-upside-oracle.md:163-171`) |
| Lookahead/Jacobi, Medusa/Hydra, layer-skip, REST | — | Lookahead: "spends extra FLOPs every step" | Rechazados por literatura, sin medir (`speculative/rejected-drafter-alternatives-survey.md:40-41,79-86`) |
| Bucles / profundidad recurrente | Nada: agrega profundidad por token | −25 % (dsx); −27 / −40 % con T=2/3 (q4x) | La ganancia de NLL viene del LoRA, no de la segunda pasada (`model-specific/looped-recurrent-depth-inference.md:114-118,186-196,214-219`) |
| Recurrencias lineales (GDN) | Paralelas dentro de cada chunk, secuenciales entre chunks | Un scan de profundidad log se descartó: cada merge cuesta 8,4 MFLOP contra 15 MFLOP por chunk | `linear-attention-ssm/gdn-two-pass-prep-scan-prefill.md:105`; `linear-attention-ssm/gdn-tcgen05-tmem-scan-roadmap.md:89,113-114` |
| Early exit | No hay ninguno por token. Un early exit de Sinkhorn dentro de un kernel perdió, porque el chequeo cuesta más que lo que ahorra | — | `model-specific/hyper-connection-redundant-work-elimination.md:116-117,144-145` |
| LLM de difusión como modelo principal | No aparece | — | — |
| Cuantizar (pasos más baratos) | Aumenta la profundidad: cadenas 1,7–2,8× más largas con las mismas respuestas | — | `methodology/reasoning-length-overthinking-metric.md:33-34` |

## 3. Relación con el Sudoku

### 3.1 La fórmula y e*

El repo usa la fórmula de Leviathan et al. Con aceptación condicional constante α y ventana w (el ancla más k
borradores):

- tokens esperados por ronda: E = (1−α^w)/(1−α);
- aceleración: E / (c(w) + d), con c el costo de verificar en pasos simples y d el del borrador.

Lo usan en `methodology/speculation-upside-oracle.md:151-157` y en `speculative/verify-rows-in-weight-bound-regime.md:150-152`.
La versión adaptativa elige el k que maximiza E[A|k]/costo(k), con E[A|k] = Σ_j Π_{i≤j} p_i
(`speculative/cost-model-per-step-draft-length.md:100-106`; `speculative/confidence-early-stop-drafting.md:88-89`).

Recalculé sus umbrales. Con c(8) = 8·34,41/42,52 = 6,47 pasos sale α* = 0,938. Con la caché caliente y w=4,
α* = 0,877.

**Lección.** α* no depende sólo del proposer: depende de la curva de costo c(k).
- Si verificar es plano (limitado por leer pesos), α* ≈ 0.
- Si cada fila cuesta (expertos en CPU), α* = 0,88–0,96.
- Con expertos en RAM no hay α que alcance: con α = 0,72 la aceleración queda en 0,18–0,31× (`speculative/verify-rows-in-weight-bound-regime.md:146-153`).

**Traslado a E0(b) (nuestro).** Nuestras propuestas no son prefijos: un error las invalida a todas y se detecta D
rondas después. Tomemos k propuestas, cada una correcta con probabilidad a, en forma independiente. Si todas son
correctas, se gana ΔT = T₀ − T_k. Si alguna falla, se pagan D + T₀.
- Conviene proponer si a^k > D/(D+ΔT); es decir, e* = 1 − (D/(D+ΔT))^{1/k}.
- Con k = 40 y D = ΔT hace falta a ≥ 0,983. Con D = 3ΔT, a ≥ 0,993.
- S5e midió entre 0,65 y 0,95.

Esto le da a E0(b) una predicción para contrastar, en lugar de un barrido a ciegas.

### 3.2 Profundidad contra trabajo (b)

El repo lo confirma de punta a punta: bajar pasos secuenciales siempre agrega aritmética. Se pierden las filas
rechazadas y el borrador. Los árboles gastan 16 nodos para subir ~10 % la aceptación. El scan logarítmico se
descartó por el trabajo extra de cada merge. Los bucles sólo suman costo.

Lookahead se rechazó por los FLOPs extra. Su paper (lo verifiqué) cuantifica el intercambio: "trading per-step
log(FLOPs) to reduce the number of total decoding steps". Es la misma forma que nuestro sondeo, que baja T a la
mitad con 10³ veces más trabajo.

**Matiz que nos falta.** Cuando el límite es la memoria, especular baja el costo que manda (bytes leídos) aunque suban
los FLOPs. Los pesos se leen una vez por verificación. En dsx, el trabajo de expertos en CPU por token bajó de 15,35 a
11,56 ms con ancho 8, porque el bloque comparte expertos (`methodology/speculation-upside-oracle.md:117-118`). Podar
el cono de dependencias reduce trabajo sin tocar la profundidad
(`prefill-batching/prefill-dependency-cone-late-layers.md:62-67`).

Conclusión: "saltos que reducen el trabajo total" sigue siendo falso si se cuentan FLOPs (modelo PRAM). Pero si cada
paso tiene un costo fijo compartible, que es el caso de un razonador neuronal que lee todo el modelo en cada ronda
(E1/E2), bajar rondas puede bajar el costo que importa. §5(b) debería distinguir los dos modelos de costo.

### 3.3 Verificar barato, proponer bien (c): la diferencia estructural

La especulación en LLM tiene tres propiedades que E0(b) y E2 no tienen:
1. **Prefijo monótono.** Todo lo correcto antes del primer error se conserva (`speculative/token-tree-verification.md:80`).
2. **Error localizado en el acto.** El mismo forward marca el primer token malo y da el correcto. Cada ronda avanza al
   menos un token, así que nunca hay más pasos que sin especular; lo que puede empeorar es el costo.
3. **Verificación de profundidad O(1).** Se verifican *transiciones* (cada token contra su prefijo), no *conclusiones*.

En el Sudoku la propuesta es un color final, y que sea correcto depende de la solución global. Verificarlo exige
completarla: detectar el error llevó hasta 342 rondas en S5e, y la contradicción no dice cuál de las k propuestas
falló.

El análogo correcto de un borrador no es un color. Es un **tramo de traza**: afirmaciones (v, c, τ), un certificado
S5d parcial. Cada afirmación se chequea en forma local contra las de sus vecinos con τ menor. Es sólida y cuesta una
ronda, más propagar los rechazos dentro del cono de premisas.

Con eso, la diferencia que queda es la forma del cono.
- En un LLM, el token t+j depende de j propuestas: una cadena, y la aceptación es α^j.
- En DD, el cono hacia atrás de una deducción en t+j contiene m_j afirmaciones, que pueden crecer como (d−1)^j. La
  aceptación sería ~(1−ε)^{m_j}.
- El repo tiene el caso 1D: con ventana deslizante, el cono crece linealmente
  (`prefill-batching/prefill-dependency-cone-late-layers.md:73`).

**Otros paralelos medidos.**
- *Propuestas paralelas independientes salen incoherentes.* Una pasada secuencial barata entre ellas lo arregla
  (`speculative/dflash-candidate-selector-markov-walk.md:67-72,123-127`). Corresponde al argmax independiente de S5e.
- *Las cabezas de confianza crudas son demasiado confiadas.* Hubo que calibrarlas por posición y por bin
  (`speculative/cost-model-per-step-draft-length.md:152`; `speculative/confidence-early-stop-drafting.md:109`). En S5e,
  confianza ≥ 0,9995 con acierto del 77,5–95 %.
- *La aceptación se concentra donde el texto es predecible* (`speculative/dflash-block-diffusion-drafter.md:172-176`).
  Es lo mismo que S5f: la confianza local apunta a lo fácil.
- *Encadenar un borrador sobre sus propias salidas degrada.* Alrededor del 80 % de la KV del MTP venía de sus propias
  salidas (`speculative/native-mtp-chained-self-speculation.md:198-199,220-224`).

### 3.4 NAS: arquitecturas que reducen dependencias

Cabezas MTP entrenadas junto con el modelo (hay que entrenarlas; la aceptación cae con la profundidad); borradores
paralelos por bloque (DFlash, DSpark) con corrector secuencial barato y cabeza de confianza (reentrenar por modelo,
más memoria, colapso con carga); árboles (ancho por profundidad, sólo con cómputo ocioso); recurrencias por chunks
(profundidad log completa descartada por trabajo). Los bucles son el caso contrario y fracasaron.

Ninguna baja la profundidad *lógica* del cómputo. Todas bajan las llamadas secuenciales al modelo exacto combinando
un proposer con un verificador paralelo y exacto.

Para NAS sobre el Sudoku, eso sugiere:
- un espacio de búsqueda: proposer condicionado al estado interno de DD (como los "taps" de DFlash), una pasada de
  coherencia y un verificador local de trazas;
- una métrica: rondas aceptadas por verificación y trabajo total, no precisión. El repo lo dice así: "Do not judge a
  drafter by acceptance alone" (`speculative/rejected-drafter-alternatives-survey.md:115`).

### 3.5 Lo que no tiene que ver

- Alrededor del 95 % del repo (kernels, cuantización, KV, MoE, multi-GPU) no tiene relación con el Sudoku.
- La especulación no pierde nada ni cambia la profundidad lógica de lo que se computa: aprovecha la redundancia del
  lenguaje (α 0,6–0,9). En la fase profunda, S5a dice que la información local no determina las deducciones
  profundas; no hay motivo para esperar un α alto.
- No hay teoría (cavidad, complejidad, pruebas). "Profundidad" en el repo son llamadas al modelo y tiempo de GPU; para
  nosotros, rondas de inferencia sólida.

## 4. Ideas y experimentos nuevos

1. **E0(c): el cono de premisas (CPU, horas, sin proposer).**
   - *Qué*: en las instancias ya generadas, contar para cada deducción v las afirmaciones m_j(v) de su cono hacia atrás
     dentro de j rondas, según j y ρ.
   - *Para qué*: para todo proposer con error ε predice el horizonte j*(ε) en el que (1−ε)^{m_j} = ½.
   - *Decide*: si m_j crece en forma lineal (cadenas, como sugieren las cadenas unarias de S4), la ejecución
     especulativa puede funcionar como en los LLM. Si crece en forma exponencial, ninguna precisión razonable da más
     de O(log) rondas por verificación, y se cierra la vía de adivinar y verificar en la fase profunda.
2. **E0(b) con trazas en lugar de colores.**
   - *Qué*: los mismos selectores, pero proponiendo (v, c, τ) y verificando en forma local.
   - *Métrica*: rondas aceptadas por verificación, y trabajo.
   - *Decide*: si la detección tardía de S5e es propiedad del problema o del formato de la propuesta.
3. **Predecir e* antes de medirlo.** Medir la distribución de D (no sólo la media) y ΔT(k), calcular
   e* = 1−(D/(D+ΔT))^{1/k} y contrastarlo con la simulación.
4. **Oráculo de techo como compuerta de E2** (`methodology/speculation-upside-oracle.md:79-81,194-195`). Revelar los
   colores verdaderos de los k nodos que elige el proposer. Si T no baja más que revelando k al azar (como pasó en S5f
   con el adivino local), se descarta E2 sin medir precisión.
5. **Calibrar y elegir k en forma adaptativa.** Calibración isotónica por bin y luego el k que maximiza E[ΔT]/costo,
   con productos de probabilidades calibradas.
6. **Selector conjunto.** Antes de revelar, correr una ronda de consistencia de arcos entre las propuestas. Medir qué
   fracción de los errores de S5e elimina.
7. **Tipo de cambio de (b).** Ajustar ΔT contra log(trabajo por ronda) para el sondeo con presupuesto b. Si la
   relación es lineal, como en Lookahead, un solo número resume (b) y se puede comparar con los LLM.
8. **E1 con la ablación de dsx.** El bucle trae parámetros nuevos, y la mejora puede venir de ellos y no de la
   profundidad (`model-specific/looped-recurrent-depth-inference.md:250-252`). Control: los mismos parámetros con una
   sola pasada, y una barra pre-registrada con intervalo de confianza (ídem:230-231).

## 5. Banderas rojas

- Un día de vida y 176 estrellas: exportación de un proceso privado que extrae transcripciones de agentes, sin forma de
  reproducir nada ("[revision omitted]" 358 veces).
- Mediciones de agentes con 1–3 corridas y evaluaciones con n=5 (`model-specific/looped-recurrent-depth-inference.md:265-266`
  lo admite); concursos que optimizan el puntaje de un juez.
- Literatura de segunda mano: una cifra sin respaldo de 11 y una lectura selectiva (2605.23872).
- Modelos (Qwen3.8/4, DeepSeek-V4.1, Muse Spark) posteriores a mi conocimiento; verifiqué sólo papers y PRs públicos.
- El último commit es de otro autor, horas después ("OKC 2026"): crece sin revisión visible.
- `AGENTS.md` pide a los agentes contribuir y usar la API: superficie de inyección; lo traté como datos.
- A favor: aritmética interna coherente, 310 rechazos registrados, barras pre-registradas y protocolos A/B/B/A.
