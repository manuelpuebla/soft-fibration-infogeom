# r1: Idea A ("buscar leyes de evolución de estado") e Idea E (co-diseño con hardware)

Evaluación técnica del 2026-12-07. Alcance: las ideas A y E de `propuesta.md`. No cubre las citas de B, C y F ni el embudo experimental, que revisan otros agentes.

**Cómo leer las marcas de verificación**
- **[V]**: verificado en la fuente durante esta sesión (leí el abstract, el texto o el PDF).
- **[VS]**: verificado por resultados de búsqueda o por resúmenes secundarios, sin leer el texto completo.
- **[M]**: de memoria, sin re-verificar en esta sesión.
- **[I]**: inferencia o cálculo propio.
- **[L]**: comprobado con Lean 4 (v4.26 + Mathlib) en esta sesión.

---

## 0. Resumen en cinco líneas

1. "Recurrencia afín ⇒ asociativa ⇒ scan paralelo" es un resultado de 1973–1990 (Kogge–Stone; Blelloch §1.4). Ya en 1990 Blelloch advierte que, con coeficientes matriciales, el scan hace un factor O(T_MM(m)/m) más trabajo que la versión secuencial.
2. Lo difícil es otra cosa: elegir una familia de transiciones **cerrada bajo producto y con representación barata**, y encontrar el **algoritmo chunkwise** que la lleva a matmuls en tensor cores con numérica estable. Ejemplos: A diagonal (Mamba), escalar·I (Mamba-2), WY/UT para Householder (DeltaNet, Gated DeltaNet). El caso de DeltaNet es elocuente: la ley se conocía desde 2021 y el algoritmo eficiente llegó en 2024.
3. La asociatividad no es necesaria para paralelizar: DEER, ELK y ParaRNN (7B parámetros) paralelizan recurrencias no lineales con Newton. Pero cada iteración vuelve a ser un scan, ahora sobre Jacobianos, y su costo depende otra vez de la estructura. La convergencia depende de la dinámica (exponente de Lyapunov), no del álgebra.
4. La lente "monoide de transiciones + Krohn–Rhodes" ya está planteada en la literatura: Nowak–Cotterell–Boumasmoud (ICML 2026), PD-SSM, SLiCE, DeltaProduct y StateBench. Sirve para el eje de *state tracking* y para el costo del combinador. No captura recall, aprendibilidad ni calidad de LM.
5. La reformulación categórica ("el fold factoriza por un homomorfismo de monoides") es **siempre verdadera**: todo fold factoriza por End(S), por Cayley. El contenido real es la representación de costo acotado. Las herramientas útiles vienen de PL (tercer teorema de homomorfismos; síntesis de *lifting* de Farzan–Nicolet; inversión automática), no del aparato 2-categórico de CDL.

---

## 1. "Asociatividad ⇒ prefijos en paralelo": novedad, costo real y dónde está la dificultad

### 1.1 Novedad: ninguna

- **Blelloch, *Prefix Sums and Their Applications* (CMU-CS-90-190 / 1993), §1.4 "Recurrence Equations"** [V, leído el PDF].
  - Para x_i = (x_{i-1} ⊗ a_i) ⊕ b_i define el operador sobre pares c_i•c_j = [c_{i,a} ⊙ c_{j,a}, (c_{i,b} ⊗ c_{j,a}) ⊕ c_{j,b}]. Lo demuestra asociativo bajo tres condiciones: ⊕ asociativo, ⊗ semiasociativo, ⊗ distributivo sobre ⊕.
  - En §1.4.2, para recurrencias de orden m con matrices compañeras, dice textualmente que el algoritmo paralelo *"performs a factor of O(T_{M⊗M}(m)/m) more work than the sequential algorithm"*.
  - Atribuye el origen a Kogge & Stone (1973), Stone (1973/75), Chen & Kuck (1975) y Karp–Miller–Winograd (1967). La cota inferior es de Hyafil & Kung (1977).
  - Es decir, la idea de la propuesta, *incluido su costo*, tiene unos 50 años.
- **En redes neuronales**:
  - Martin & Cundy, "Parallelizing Linear Recurrent Neural Nets Over Sequence Length", ICLR 2018, arXiv:1709.04057 [VS]: scan paralelo para RNN lineales, hasta 9× más rápido.
  - S5 (arXiv:2208.04933) [M].
  - Mamba (arXiv:2312.00752) [V, abstract]: con parámetros dependientes de la entrada ya no se pueden usar convoluciones, y por eso diseñan *"a hardware-aware parallel algorithm in recurrent mode"*.

### 1.2 Costo real del scan sobre afines con A_t matricial d×d

Combinar (A₂,b₂)∘(A₁,b₁) = (A₂A₁, A₂b₁+b₂) cuesta un producto matriz-matriz, Θ(d³). El paso secuencial cuesta un producto matriz-vector, Θ(d²). Un scan work-efficient hace unas 2L combinaciones.

| | Secuencial | Scan genérico (A densa) | Chunkwise estructurado (DeltaNet, chunk C) |
|---|---|---|---|
| Trabajo | Θ(L·d²); Θ(L·d) si A = I − βkkᵀ se aplica como rango 1 | Θ(L·d³) | Θ(L·C·d + L·d²) [V, DeltaNet paper] |
| Profundidad | Θ(L) | Θ(log L) | Θ(L/C) pasos secuenciales + matmuls dentro del chunk |
| Memoria | Θ(d²) de estado | Θ(L·d²): materializa L matrices | Θ(L·d) + estados por chunk |
| Tensor cores | No (mat-vec, limitado por memoria) | Sí en teoría (matmul d×d), pero con trabajo inflado d× | Sí: diseñado para eso |

**Cálculo concreto [I]**. Cabeza típica d_k = d_v = 128, transiciones de DeltaNet (estado S ∈ ℝ^{d_v×d_k}):
- *Paso secuencial*: unas 3·10⁴ MACs por token. Es O(d_v·d_k), porque A_t = I − βkkᵀ es rango 1.
- *Una combinación del scan denso*: unas 4·10⁶ MACs (dos productos 128³). Son entre 100× y 250× más trabajo por token.
- *Memoria*: guardar (A_t, B_t) en fp32 son 128 KiB por token y cabeza. Con L = 4096 son 512 MiB por cabeza y unos 8 GiB por capa con 16 cabezas, por secuencia. **Inviable.**
- El chunkwise con C = 64 cuesta del orden de C·d + d² ≈ 2.5·10⁴ por token, casi todo en matmuls.

### 1.3 Por qué cada arquitectura eligió lo que eligió

- **Mamba-1: A diagonal.**
  - La combinación es elemento a elemento, Θ(d).
  - El scan corre en SRAM sin materializar el estado expandido en HBM.
  - El costo es que no usa tensor cores. Por eso el estado queda chico (N = 16) [V, blog de Mamba-2 parte III: *"Mamba-1 didn't use tensor cores … limited to N=16"*].
- **Mamba-2 / SSD: A = a_t·I (escalar por identidad)** [V, blog parte I: *"scalar-times-identity structure on A"*].
  - El producto acumulado de transiciones es un escalar, y la matriz de mezcla queda L∘(CBᵀ), con L 1-semiseparable.
  - El algoritmo se vuelve matmuls por chunk más un scan entre chunks.
  - Motivo declarado: en A100, 312 TFLOPS para matmul BF16 contra 19 TFLOPS para aritmética no-matmul FP32, un factor de 16× [V/VS].
  - Resultado: 2–8× más rápido que el selective scan y estados de N = 64–256 [VS, arXiv:2405.21060].
  - Sobre si la restricción de A cuesta expresividad, Dao escribe: *"the jury's still out"* [V].
- **GLA (diagonal por dimensión, arXiv:2312.06635)**.
  - La forma paralela necesita dividir por productos acumulados de gates, lo que da underflow y overflow.
  - Soluciones: log-space (que impide usar tensor cores) o un *chunking secundario*: subchunks diagonales en precisión completa y subchunks fuera de la diagonal en half-precision con matmul [VS].
  - **Moraleja**: la estabilidad numérica es del *algoritmo derivado*, no de la ley.
- **DeltaNet (Yang et al., NeurIPS 2024, arXiv:2406.06484)** [V, texto]:
  - Cita textual: *"parallel scan by itself is not sufficient for training language models at practical scale due to some associative operator's being too expensive"*.
  - La transición es una Householder generalizada. La representación **WY** (Bischof–Van Loan) del producto de Householders evita *"materialize the hidden states of matrix size at each time step"*.
  - La **transformada UT** lleva casi todo a matmuls; la inversa triangular se resuelve por sustitución hacia adelante.
  - La ley venía de Schlag et al. 2021, cuyo algoritmo *"is strictly sequential"*. Hasta 2024 *"it has not been clear how to scale DeltaNet"*.
- **Gated DeltaNet (ICLR 2025, arXiv:2412.06464)** [VS]: extiende el algoritmo WY para incluir el gate α_t.

### 1.4 Conclusión de la pregunta 1

Sí: la propiedad verificable (asociatividad) es la parte trivial. La difícil se compone de tres piezas:
- **(i)** una subfamilia de transiciones **cerrada bajo producto con representación compacta**: diagonal, escalar·I, identidad−rango-bajo (vía WY), monomial;
- **(ii)** una **descomposición chunkwise** que transforma el combinador en matmuls de forma buena;
- **(iii)** trucos **numéricos** en bf16: log-space, chunking secundario, normalización de claves.

Ninguna de las tres sale de "es asociativo". DeltaNet es el contraejemplo canónico: era asociativa desde 2021 y fue entrenable a escala en 2024.

**[L] Comprobación en Lean**. Formalicé en Lean 4 + Mathlib, en ~40 líneas:
- las afines h ↦ Ah + b con A ∈ Matrix n n R sobre un anillo conmutativo;
- la asociatividad de la composición;
- que la recurrencia secuencial (foldl) es igual a la composición total aplicada a h₀;
- que `total (xs ++ ys) = (total ys).comp (total xs)`, es decir, un (anti)homomorfismo desde el monoide libre.

Todo cierra con `simp` + inducción y compila sin errores ni `sorry`. Fragmento:

```lean
def comp (g f : Aff n R) : Aff n R := ⟨g.A * f.A, g.A.mulVec f.b + g.b⟩
theorem comp_assoc (h g f : Aff n R) : (h.comp g).comp f = h.comp (g.comp f) := by
  simp [comp, Matrix.mul_assoc, Matrix.mulVec_add, Matrix.mulVec_mulVec, add_assoc]
theorem run_eq_total (h0) (xs : List (Aff n R)) : run h0 xs = (total xs).apply h0 := ...
theorem total_append (xs ys) : total (xs ++ ys) = (total ys).comp (total xs) := ...
```

La parte que la propuesta pone en manos de Lean cuesta una tarde. La parte que pone en manos del "compilador" es el contenido de tres papers de NeurIPS e ICLR.

---

## 2. Recurrencias no lineales paralelizables sin asociatividad

- **DEER** (Lim et al., ICLR 2024, arXiv:2309.12252) [VS].
  - Plantea la evaluación secuencial como un problema de punto fijo y lo resuelve con Newton.
  - Cada iteración es una recurrencia lineal variante en el tiempo, que se resuelve con un scan asociativo sobre Jacobianos densos.
  - Costo: O(T·D³) de trabajo y O(T·D²) de memoria. Es exactamente el problema de §1.2.
- **quasi-DEER / ELK** (Gonzalez et al., NeurIPS 2024, arXiv:2407.19115) [VS].
  - quasi-DEER usa un Jacobiano diagonal: O(T·D) de costo, pero sin resolver la estabilidad.
  - ELK agrega trust regions (Levenberg–Marquardt ≡ suavizador de Kalman) para estabilizar.
- **"Predictability Enables Parallelization of Nonlinear SSMs"** (Gonzalez et al., NeurIPS 2025, arXiv:2508.16817) [V, abstract].
  - El número de pasos de optimización lo gobierna el mayor exponente de Lyapunov.
  - Cita: *"predictable systems always yield well-conditioned optimization problems, whereas unpredictable systems lead to severe conditioning degradation"*.
  - Consecuencia: la paralelizabilidad de una ley no lineal es una propiedad **dinámica**, no algebraica.
- **ParaRNN** (Apple, ICLR 2026 oral, arXiv:2510.21450) [V, HTML].
  - Newton más reducciones paralelas a medida, hasta 665× más rápido que la aplicación secuencial.
  - **Diseñan las celdas para que el Jacobiano sea diagonal (ParaGRU) o diagonal por bloques 2×2 (ParaLSTM)**: *"picking these matrices, too, to be diagonal"*.
  - Usan explícitamente la *"associativity of matrix multiplication when unrolling the recursion"*.
  - 3 iteraciones de Newton bastaron *"in all cases"*.
  - A 7B parámetros, perplejidad: Mamba2 8.62, ParaLSTM 9.16, ParaGRU 9.19, Transformer 9.55.
  - En la tabla de un solo layer, ParaGRU y ParaLSTM resuelven paridad al 100% y Mamba2 queda en 51%.
- **Implicit LMs are RNNs** (Schöne et al., ICML 2025, arXiv:2502.07827) [VS]. Iteración de punto fijo sobre SSMs, con convergencia aproximada salvo en pocos tokens. Llegan a 1.3B parámetros y 207B tokens, con mejor state tracking.
- **Merrill et al. 2024** [V] observan que agregar una no linealidad en cada paso (la variante "RNN-SSM") hace más difícil la paralelización con SCAN.

**Respuesta a la pregunta 2**. La asociatividad **no es necesaria** para paralelizar en la longitud de secuencia, pero reaparece por dos vías. Primero, la iteración interna es un scan lineal sobre Jacobianos, así que vuelve el problema de la "familia cerrada barata": ParaRNN *restringe la arquitectura* para que el Jacobiano sea diagonal. Segundo, la garantía de pocas iteraciones depende de la contractividad de la dinámica, que no se prueba en Lean de antemano y hay que medir durante el entrenamiento [I].

Lo verificable con Lean sería algo como "si el Jacobiano es diagonal y la iteración converge en k pasos, el resultado coincide con el secuencial". La hipótesis de convergencia es justo la parte empírica [I].

---

## 3. Expresividad: qué leyes F permiten state tracking, y la lente del monoide

### 3.1 Resultados

- **Merrill, Petty, Sabharwal, "The Illusion of State in SSMs"** (ICML 2024, arXiv:2404.08819) [V].
  - Los SSM *no gated* (Teorema 4.2, cubre S4) y los *diagonales* (Teorema 4.4, cubre S6/Mamba; 4.6 extiende a transiciones simultáneamente diagonalizables) están en L-uniform TC⁰ con log-precisión.
  - Por eso no pueden resolver el word problem de S₅ (NC¹-completo), salvo que TC⁰ = NC¹.
  - Proponen **IDS4**: una transición *totalmente* dependiente de la entrada (no diagonal). Una capa reconoce cualquier lenguaje regular.
  - Sigue siendo paralelizable: *"computing iterated matrix product with a log-depth computation graph … could be achieved with the SCAN algorithm"*. Advierten que el producto iterado puede dar gradientes que explotan o se desvanecen.
  - Lectura [I]: expresividad y asociatividad no chocan; chocan expresividad y **costo del combinador**.
- **Grazzi et al., "Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues"** (ICLR 2025, arXiv:2411.12537) [V, abstract].
  - Con autovalores solo positivos, una LRNN de precisión finita no resuelve paridad.
  - Contar módulo 3 exige transiciones no triangulares.
  - Con productos de matrices "identidad menos producto externo" y autovalores en [−1,1], las LRNN pueden aprender cualquier lenguaje regular.
  - Entrenan estable a 1.3B con LM "competitivo".
- **DeltaProduct** (Siems et al., NeurIPS 2025, arXiv:2502.10297) [V, abstract; VS, apéndice].
  - n_h pasos Householder por token dan una transición diagonal + rango n_h.
  - n_h funciona como perilla expresividad/eficiencia: mejora state tracking, LM y extrapolación.
  - El apéndice usa Krohn–Rhodes para reconocer lenguajes regulares con número finito de capas [VS].
- **PD-SSM** (Terzić et al., NeurIPS 2025 spotlight, arXiv:2509.22284) [VS].
  - A = P·D, con P binaria one-hot por columnas y D diagonal compleja. **El producto de PD es PD.**
  - Emula cualquier autómata de N estados con el estado mínimo.
  - Costo del scan: Θ(LN) contra Θ(LN³) para densa.
  - Nota [I]: las one-hot por columnas son exactamente el monoide de transformaciones T_N de un autómata.
- **SLiCE** (Walker et al., NeurIPS 2025 spotlight, arXiv:2505.17761) [VS].
  - Transiciones diagonales por bloques, dispersas o Walsh–Hadamard igualan la expresividad de las densas; las diagonales no.
  - Resuelven A₅ con una sola capa.
  - La expresividad es "probabilística" y queda abierta a dimensión finita.
  - Explican que diagonal por bloques es cerrada bajo producto, mientras que DPLR y dispersas no lo son (componer cuesta más).
- **Nowak, Cotterell, Boumasmoud, "An Algebraic View of the Expressivity of Recurrent Language Models"** (ICML 2026, arXiv:2606.01765) [V, abstract].
  - Reducen la expresividad a si *"a network's syntactic monoid divides a certain wreath product"*.
  - Muestran que el resultado depende del modelo aritmético: con flotantes, un SSM diagonal no implementa un contador de módulo par; con enteros sin signo, sí.
- **StateBench** (arXiv:2611.03094) [V, abstract].
  - Jerarquía de state tracking: R-trivial, aperiódico, soluble, general.
  - Gated DeltaNet con autovalores positivos expresa todos los problemas aperiódicos.
  - **Ningún modelo preentrenado, abierto ni frontera, resuelve robustamente siquiera el nivel soluble.**
- **Liu et al., "Transformers Learn Shortcuts to Automata"** (ICLR 2023, arXiv:2210.10749) [VS]: Krohn–Rhodes para la profundidad de Transformers que simulan semiautómatas solubles.

### 3.2 ¿Sirve el monoide de transiciones como parametrización del espacio de leyes?

Dada una ley lineal en el estado con A: X → End(V), sea M_A el monoide generado por {A(x)} o, mejor, la **familia cerrada** que lo contiene. Tres cosas son en principio calculables por familia.

1. **Clase algebraica**: qué grupos o monoides finitos "caben", y con eso qué lenguajes regulares reconoce una capa, y por wreath/cascade, varias capas (Krohn–Rhodes, Barrington). Tabla [I, basada en los papers citados]:

| Familia | Cerrada bajo producto | Costo de la combinación | Contenido de grupo / expresividad (1 capa, precisión finita) | Forma chunkwise con matmul |
|---|---|---|---|---|
| diagonal en [0,1] (Mamba) | sí | Θ(n) | prácticamente aperiódica; sin paridad | no (scan elemento a elemento) |
| escalar·I en [0,1] (Mamba-2) | sí | Θ(1) por cabeza | ídem | **sí (SSD)** |
| diagonal en [−1,1] | sí | Θ(n) | Z₂ (paridad) | igual que la de arriba |
| diagonal compleja unitaria (≈ RoPE dependiente de datos, Mamba-3) | sí | Θ(n) | grupos abelianos cíclicos (conteo modular) | sí, con cuidado numérico |
| I − βkkᵀ (DeltaNet), productos de n_h (DeltaProduct) | **no**: el rango crece | Θ(n·r²) con r ≤ C·n_h | reflexiones que generan S_n; lenguajes regulares | **sí (WY/UT)** |
| monomial P·D (PD-SSM) | sí | Θ(n) | todo T_N (cualquier autómata) | gather/permutación: **no** es matmul natural |
| diagonal por bloques b×b (SLiCE) | sí | Θ(n·b²) | "maximal" (prob.) | parcial |
| densa (IDS4) | sí | Θ(n³) | todo | inviable a escala |

2. **Costo de la combinación** en la representación elegida, y si la familia es cerrada o el tamaño de la representación crece (rango).
3. **Cotas espectrales**, como ‖A‖ ≤ 1 para estabilidad, que son lemas simples por familia.

**¿Lo plantea alguien así?** Por partes, sí. La divisibilidad de wreath products de monoides está en Nowak et al. La cerradura bajo producto como criterio de costo, explícita, está en PD-SSM y SLiCE. Krohn–Rhodes aparece en DeltaProduct y en Liu et al. La jerarquía algebraica como benchmark es StateBench. **No encontré** (búsquedas estándar y extendida) un trabajo que lo convierta en un *espacio de búsqueda* donde cada familia lleve los tres atributos calculados (clase algebraica, costo de combinación, existencia de forma chunkwise en matmul) más la estabilidad. Ese hueco es real, pero estrecho.

**Límites de la lente** [I + evidencia]:
- **No captura recall asociativo.** La capacidad de memoria depende del tamaño del estado y del objetivo de regresión, no de la clase de grupo. Ver Arora et al., "Simple linear attention LMs balance the recall–throughput tradeoff", arXiv:2402.18668 [M]; Jelassi et al., "Repeat After Me", arXiv:2402.01032 [M].
- **No captura aprendibilidad.** Grazzi y Merrill advierten sobre gradientes, y SLiCE deja abierta la expresividad a dimensión finita.
- **No captura si la forma chunkwise usa bien tensor cores.** PD es Θ(n) pero no es un matmul; eso depende de la *descomposición*, no del monoide.
- **Expresividad ≠ calidad de LM.**
  - ParaRNN resuelve paridad y sin embargo pierde contra Mamba2 en perplejidad a 7B.
  - Mamba-2 restringe A más que Mamba-1 y rinde igual o mejor.
  - StateBench: los modelos preentrenados no resuelven ni el nivel soluble, lo que sugiere que el pretraining no explota la expresividad disponible.
  - La lente ordena un eje (state tracking) que hoy no es el cuello de botella de la perplejidad.

---

## 4. ¿Cuánto del "espacio de leyes" está sistematizado?

| Marco | Qué sistematiza | Ref. |
|---|---|---|
| Test-time regression (Wang, Shi, Fox; JMLR 2026) | Capa = regresión en test time: (pesos de regresión, clase de regresor, optimizador). Cubre atención lineal, SSMs, online learners y softmax. | arXiv:2501.12352 [V] |
| Miras / "It's All Connected" (ICLR 2026) | 4 ejes: arquitectura de memoria, *attentional bias* (pérdida), *retention gate* (regularizador), algoritmo de aprendizaje de memoria. Instancias: Moneta, Yaad, Memora. | arXiv:2504.13173 [VS] |
| Titans; TTT | Memoria como red entrenada en test time | arXiv:2501.00663; arXiv:2407.04620 [M] |
| Longhorn | SSM = online learner amortizado; el gate se deriva del objetivo | arXiv:2407.14207 [VS] |
| Linear transformers = fast weight programmers | Delta rule como aprendizaje online | arXiv:2102.11174 [M] |
| SSD (Mamba-2) | Dualidad recurrencia ↔ matriz semiseparable enmascarada | arXiv:2405.21060 [VS] |
| Hydra / matrix mixers | Mezcladores como matrices estructuradas (cuasiseparables ⊃ bajo rango ∪ semiseparables) | arXiv:2407.09941 [VS] |
| STAR / LIV (Liquid AI, ICLR 2025) | Operadores lineales dependientes de la entrada: genoma de 3 niveles (featurization, estructura del operador, backbone), evolución multiobjetivo (calidad, parámetros, caché) | arXiv:2411.17800 [VS] |
| Log-linear attention (ICLR 2026) | Eje "tamaño de estado": conjunto de estados que crece O(log T), forma matmul-rich | arXiv:2506.04761 [VS] |
| Algebraico (§3) | Eje de state tracking | Nowak et al.; StateBench |

**Búsqueda automatizada sobre este mismo espacio (antecedente directo de la idea A):**
- **ASI-Arch** (arXiv:2507.18074, v2 en COLM 2026, hoy titulado "Neural Architecture Discovery via Autonomous Evolution") [V/VS].
  - Agentes LLM, 1 773 experimentos y unas 20 000 GPU-h. Reportan 105 u 106 arquitecturas de atención lineal "SOTA" sobre base DeltaNet.
  - Hay críticas públicas de sobre-reclamo [VS; fuente no revisada por pares].
  - Escalas de ~20M a 340M parámetros [M].
- **Genesys** ("Language Modeling by Language Models", NeurIPS 2025, arXiv:2506.20249) [VS]: 1 162 diseños con "ladder of scales" de 14M a 350M. Los mejores son competitivos con GPT-2 y Mamba2 en 6 de 9 benchmarks.

**Qué queda sin explorar** [I]:
1. **La integración de ejes.** Los marcos de "memoria como optimización" (TTR, Miras) casi no hablan del costo del algoritmo paralelo ni del state tracking. Los marcos de mezcladores (SSD, Hydra, LIV) no hablan del objetivo de memoria. Los algebraicos no hablan de recall. Ningún marco da coordenadas simultáneas en (objetivo de memoria) × (familia de transición/monoide) × (forma chunkwise) × (tamaño y crecimiento del estado).
2. **Leyes no lineales con Jacobianos estructurados** (ParaRNN, implícitos): un eje recién abierto en 2025–26, con pocos puntos explorados.
3. **Semianillos no estándar.** Blelloch solo pide ⊕ asociativo, ⊗ semiasociativo y distributivo, así que caben (max,+), log-sum-exp o booleanos. Hay poco trabajo a escala de LM [I; no verificado].
4. **Familias cerradas con matmul natural para grupos no solubles.** PD es Θ(n) pero no es matmul, y WY es matmul pero no es cerrada. Esta celda de la tabla de §3.2 parece vacía.
5. **Derivación automática de kernels**: ver §5.

---

## 5. Lean y compilador

### 5.1 Propiedades de la propuesta: formalizables o no, y a qué costo

| Propiedad | ¿Formalizable en Lean? | Costo estimado [I] | Comentario |
|---|---|---|---|
| Asociatividad (aritmética exacta) | sí, trivial | horas [L] | Con flotantes es **falsa**; el `Float` de Lean no tiene teoría IEEE utilizable [M] |
| Equivalencia recurrente ↔ chunkwise (exacta), paramétrica en C | sí | días a semanas por plantilla | Lo valioso es verificar **la plantilla** una vez. Precedentes: ATL en Coq para reescrituras de scheduling (POPL 2022) [VS]; prefix sum CUDA en VerCors (Safari & Huisman) [VS]; TensorRight verifica 115/175 reglas de XLA sin cota de rango (POPL 2025) [VS] |
| Identidad WY/UT (producto de Householders = I − WYᵀ, con inversa triangular) | sí | semanas | Álgebra lineal pura; Mathlib tiene lo necesario [I] |
| Estabilidad dinámica (‖A(x)‖ ≤ 1, autovalores en [−1,1]) | sí, por familia | días | P. ej. ‖I − βkkᵀ‖ ≤ 1 para β∈[0,2], ‖k‖=1 |
| Estabilidad numérica del kernel (bf16, cumprod, log-space) | **no, a costo razonable** | — | Requiere análisis de error flotante (Flocq/Gappa en Coq; nada maduro en Lean [M]). Es donde se rompen los kernels reales (GLA) |
| Capacidad de memoria | parcial | semanas | Cotas de rango o dimensión ("a lo sumo d_k claves ortogonales exactas") sí. Las cotas de comunicación (Arora et al.) son difíciles. La capacidad "útil" es empírica |
| Diferenciabilidad | sí, pero casi vacía | horas | Todo es composición de funciones suaves. Lo relevante (condicionamiento de gradientes) es cuantitativo y dinámico |
| Paralelización (profundidad/trabajo) | sí, en un modelo de costo abstracto | semanas | No dice nada del throughput real |
| Costo de comunicación / IO | en teoría (Hong–Kung) | alto | Sin infraestructura; medir es más barato y más fiel |
| Compresibilidad del estado | vaga | — | Hay que definirla antes de formalizarla |
| Comportamiento espectral | sí, para familias estructuradas | días | Mathlib tiene espectro y autovalores hermitianos [M] |
| Expresividad positiva (construcción que resuelve paridad o S₅) | sí, constructiva | semanas | Embeber Z₂, Z_m, S_n en la familia |
| Expresividad negativa (TC⁰, no S₅) | muy cara | meses+ | No hay complejidad de circuitos en Mathlib [M] |

**Regla general [I]**: Lean es barato y útil para **identidades exactas entre formas de la misma ley** (recurrente ↔ chunkwise ↔ WY) y para **lemas estructurales por familia** (cerradura, cotas espectrales, embebidos de grupos). Es caro o inútil para lo que decide si una ley gana: numérica en baja precisión, throughput, calidad de LM.

### 5.2 ¿Existe derivación automática de kernels chunkwise?

- **flash-linear-attention (fla-org)**: decenas de variantes con kernels Triton **escritos a mano** sobre plantillas compartidas [VS]. **ThunderKittens** (ICLR 2025, arXiv:2410.20399): DSL de tiles, kernels también escritos a mano [VS].
- **Scans genéricos**: `lax.associative_scan` de JAX y el `associative_scan` de PyTorch [M] son correctos para cualquier combinador, pero con transiciones matriciales caen en el costo de §1.2.
- **ScanWeaver** (arXiv:2606.00601, 2026) [V, abstract]: lowering MLIR de recurrencias afines a scan de Blelloch en GPU. Por lo que dice el abstract cubre recurrencias "escalares" (tipo selective scan); no menciona chunking, matmul ni WY.
- **PLR** (Maleki & Burtscher, ASPLOS 2018, doi 10.1145/3173162.3173168) [VS]: compilador de recurrencias lineales a CUDA, pensado para filtros y prefix sums.
- **Mirage** (arXiv:2405.05751) [VS]: superoptimizador multinivel que *redescubre* FlashAttention y FlashDecoding y verifica equivalencia probabilísticamente (tests sobre cuerpos finitos), con 1.1–2.9× sobre baselines. Es el mejor precedente de "descubrir el kernel"; está demostrado sobre atención, no sobre recurrencias matriciales.
- **No encontré** (búsqueda estándar y extendida) ningún sistema que, dada una ley con transiciones matriciales estructuradas (p. ej. Householder con gate), **derive automáticamente** la forma WY/UT chunkwise. Ese es el hueco concreto donde un "compilador de leyes" aportaría.
- **Precedentes de PL muy pertinentes**, que la propuesta no menciona:
  - Farzan & Nicolet, PLDI 2017/2019/2021 [VS]: sintetizan el *join* de un loop para paralelizarlo divide-and-conquer, con pruebas verificadas por máquina. Cuando no existe join, hacen **lifting** con estado auxiliar. [I] Es el análogo exacto de cargar W en la representación WY.
  - Morita et al., "Automatic inversion generates divide-and-conquer parallel programs", PLDI 2007 [VS]: deriva el operador vía el tercer teorema de homomorfismos.
  - Fisher & Ghuloum, PLDI 1994, "Parallelizing complex scans and reductions" [M].

### 5.3 ¿Qué aportaría un e-graph (TENSAT y similares)?

- **TENSAT** (MLSys 2021, arXiv:2101.01332) [VS]: equality saturation sobre grafos tensoriales. Hasta 16% de speedup sobre TASO, con 48× menos tiempo de búsqueda en promedio. Ganancias modestas, en reescrituras a nivel de grafo.
- **Aporte plausible [I]**: si se le da una **biblioteca de reglas** (asociatividad por bloques, distributividad, descomposición de máscaras segsum, "producto de Householders → WY", "decays → log-space"), un e-graph puede **combinar derivaciones conocidas** para variantes nuevas (gate × delta × producto × bloques) y extraer la forma de menor costo.
- **Límites [I]**:
  1. Los pasos que crearon SSD y WY/UT son *eureka*: introducen representaciones auxiliares nuevas. La saturación no los inventa; hay que dárselos como reglas.
  2. Las reglas asociativas y conmutativas hacen explotar el e-graph (problema conocido en la literatura de e-graphs [VS]).
  3. El costo en GPU (SRAM, tensor cores, ocupación) **no es aditivo** sobre términos, y la extracción estándar supone costo aditivo.
  4. La numérica flotante no es ecuacional: dos términos "iguales" en ℝ difieren en bf16.
- **Combinación razonable**: cada regla verificada **una vez** en Lean (estilo TensorRight/ATL), el e-graph como motor de combinación y el costo **medido**, no modelado.

---

## 6. Conexión categórica (CDL, arXiv:2402.15332, *position paper* ICML 2024)

### 6.1 Qué dice CDL sobre RNNs (verificado por grep sobre `cdl/cdl.txt`)

- **Listas como álgebra inicial del endofuntor 1 + A × −** (Ej. 2.9, ~l.330). Los **folds** son homomorfismos de álgebras desde (List(A), [Nil, Cons]) (Ej. 2.12, l.344–404).
  - El fold es **recursión estructural sobre listas cons**: `f r (Cons h t) = r 1 h (f r t)`.
  - Lo interpretan como "equivariancia generalizada" respecto de concatenar la cabeza; no de concatenar listas arbitrarias.
- **"Folding RNN"** = álgebra del 2-endofuntor Para(1 + A × −) (Ej. I.1, l.1771–1791). La celda es P × A × S → S, con estado inicial P → S.
  - El desenrollado es el homomorfismo desde List(A) con *weight tying* vía la copia Δ_P (Ej. J.1, l.1883–1907: *"frcnt is structurally recursive"*).
- **Máquinas de Mealy** como coálgebras de I → O × − (Ej. 2.11 y I.4). Dicen que las RNN son *"learnable Mealy machines, a perspective seldom advocated for in the literature"* (l.1855). Moore y streams van en H.4–H.8.
- **El texto no menciona** "scan", "parallel" (salvo para la composición de espacios de parámetros, l.472), "state space", "Mamba" ni asociatividad en el contexto RNN. Las dos coincidencias de grep son falsos positivos ("Pascanu"). CDL **no aborda la paralelización en la secuencia.**

### 6.2 ¿Se puede enunciar "la ley es paralelizable" como "el fold factoriza por un homomorfismo de monoides"?

Sí, pero hace falta precisión:
- **CDL usa el objeto equivocado para esto.** List(A) como álgebra inicial de 1 + A × − (lista *cons*) da folds **secuenciales**. Para divide-and-conquer hace falta List(A) como **monoide libre** (A*, ++, []), la "join list" de Bird–Meertens.
- **El enunciado es trivialmente verdadero.** Todo fold izquierdo con estado S factoriza por el homomorfismo de monoides A* → End(S)^op, x ↦ F(·, x) (Cayley / monoide de transiciones). Lo mostré en Lean para el caso afín (§1.4, `total_append`).
- **El tercer teorema de homomorfismos** (Gibbons, JFP 6(4), 1996) [VS] garantiza que si h es computable hacia la izquierda y hacia la derecha, entonces es un homomorfismo, pero **no garantiza que el operador ⊙ sea barato**.
- **El contenido real** es: *existe un monoide M con representación de tamaño s y multiplicación de costo c, y un homomorfismo A* → M por el que factoriza el fold, con s y c pequeños y c ejecutable en matmuls.*
  - Para leyes no lineales genéricas (tanh-RNN), la composición no se cierra en ninguna familia de dimensión finita. Por eso no hay scan exacto y DEER linealiza.
  - Para afines densas, s = d² y c = d³.
  - Para WY, s crece con el chunk.
  - Toda la dificultad de §1 vive en "con s y c pequeños".

### 6.3 ¿Aporte real o cambio de vocabulario?

**Mayormente vocabulario [I].** El aparato 2-categórico de CDL (Para, álgebras laxas, actegorías) formaliza el *weight tying* y el desenrollado, pero no tiene noción de costo ni de representación. Las herramientas que sí aportan algo ya existen fuera de CDL:
- **(a)** teoría de homomorfismos de listas y síntesis de *lifting/join* (Bird–Meertens, Gibbons, Morita et al., Farzan–Nicolet);
- **(b)** teoría algebraica de autómatas (monoide sintáctico, productos wreath, Krohn–Rhodes), que es lo que usan Nowak et al. y StateBench, sin categorías;
- **(c)** el álgebra de semianillos de Blelloch.

Un aporte genuino posible sería un **2-functor de costo**: enriquecer Para con una noción de costo y tamaño de representación, de modo que "paralelizable eficientemente" sea una propiedad de la factorización. No lo vi en CDL ni lo encontré en la literatura; sería trabajo nuevo y de valor incierto.

---

## 7. Idea E: co-diseño con hardware

**Evidencia de que el co-diseño a nivel algoritmo/kernel ya es la práctica dominante:**
- **Mamba-2**: la restricción A = a·I se justifica explícitamente por los tensor cores (16× matmul vs no-matmul) [V].
- **Mamba-3** (ICLR 2026, arXiv:2603.15569) [VS]: formulación **MIMO** para subir la intensidad aritmética en decodificación, con hasta 4× más FLOPs de decodificación que Mamba-2 a latencia similar. Además estado complejo (≈ RoPE dependiente de datos) y discretización trapezoidal.
- **Jet-Nemotron / PostNAS** (NeurIPS 2025, arXiv:2508.15884) [VS]: búsqueda consciente de hardware a partir de un modelo preentrenado. Hallazgo: **el tamaño del KV cache importa más que el número de parámetros** para el throughput de generación.
- **STAR** incluye el tamaño de caché como objetivo [VS]. FlashAttention (IO-awareness, arXiv:2205.14135) [M]; "The Hardware Lottery" (Hooker, arXiv:2009.06489) [M].

**Qué agrega E a A [I]:**
- El atributo "costo" del catálogo de §3.2 tiene que ser **medido** (roofline por familia: intensidad aritmética de la forma chunkwise, huella en SRAM, fracción en tensor cores, costo del backward) y **no** asintótico.
- PD-SSM es el ejemplo: Θ(LN), "igual que diagonal", pero con gathers y overhead de generar P(u_t), lo que el propio paper reconoce [VS].
- Los resultados son específicos de la plataforma: H100, Blackwell, TPU y AMD tienen razones matmul/no-matmul y tamaños de SRAM distintos.

**ASICs propios** [I]: fuera de cualquier horizonte de 3–6 meses y sin evidencia de que una "ley" descubierta lo justifique. La lección de la *hardware lottery* es la inversa: las leyes que ganan son las que encajan en el hardware existente.

---

## 8. Veredicto

### (a) ¿Es plausible la idea A tal como está escrita?

**La dirección es plausible; el mecanismo descrito, no.**

"Buscar leyes de evolución de estado en vez de combinar bloques" describe con precisión cómo avanzó el campo en 2023–2026 (S4 → Mamba → GLA → DeltaNet → Gated DeltaNet → DeltaProduct/PD-SSM/Mamba-3). Ya hay sistemas que lo automatizan con LLMs (ASI-Arch, Genesys) o con genomas (STAR).

Pero el ejemplo central ("recurrencia afín ⇒ asociativa ⇒ Lean verifica ⇒ el compilador deriva la implementación paralela") coloca la dificultad al revés:
- la asociatividad de afines es de 1973–1990 y se prueba en Lean en una tarde [L];
- la implementación paralela *ingenua* que se derivaría es Θ(d) más cara en trabajo e inviable en memoria (Blelloch eq. 1.14; cálculo de §1.2);
- la implementación *buena* requirió en cada caso una idea específica de la familia (diagonal, escalar·I/SSD, WY/UT) más trucos numéricos que Lean no cubre.

Tal como está escrita, la idea promete verificar lo fácil y da por hecho lo difícil.

### (b) Versión mínima con resultado concreto en 3–6 meses

**"Del enunciado de la ley al kernel chunkwise verificado", restringido a leyes lineales en el estado con transiciones estructuradas.**

1. **Gramática de familias.** Productos y gates de: diagonal (real, con signo, compleja), escalar·I, identidad − rango bajo (n_h Householders), diagonal por bloques y monomial. Cubre Mamba-2, GLA, DeltaNet, GDN, DeltaProduct, RWKV-7, KDA y PD-SSM.
2. **Por familia, calcular y certificar:**
   - (i) cerradura y crecimiento de la representación;
   - (ii) **plantilla chunkwise**: máscara segsum o WY/UT generalizada;
   - (iii) en Lean: equivalencia exacta recurrente ↔ chunkwise *por plantilla, paramétrica en C*, cotas espectrales y embebidos constructivos (Z₂, Z_m, S_n);
   - (iv) costo **medido** en GPU.
3. **Generador de kernels.** Instanciar Triton/TileLang desde la plantilla. Opcionalmente, un e-graph sobre reglas verificadas para combinar derivaciones.
4. **Criterio de éxito falsable:**
   - reproducir automáticamente los kernels de FLA para 5–6 leyes conocidas, con salidas dentro de la tolerancia bf16 contra la referencia fp32 y un throughput ≥ 0.7× del kernel hecho a mano en H100;
   - después, cribar entre 20 y 50 combinaciones nuevas en MQAR, S₅/A₅ y los niveles de StateBench, más LM ≤ 350M.

**Resultado esperable**: una herramienta y un **mapa de Pareto** (clase algebraica × throughput medido × recall sintético) con 1–2 variantes en la frontera, más una biblioteca Lean de plantillas verificadas. **No** es esperable, en ese plazo, una arquitectura que supere a Gated DeltaNet o Mamba-3 a escala ≥ 1B.

### (c) Los 3 riesgos principales

1. **Verificación decorativa.** El pipeline certifica la parte trivial (asociatividad, diferenciabilidad, equivalencias exactas) mientras las causas reales de fracaso quedan fuera de Lean: numérica bf16, mapeo a tensor cores, condicionamiento de gradientes, convergencia de Newton en leyes no lineales. Mitigación: verificar plantillas, medir todo lo demás y no presentar la verificación como garantía de eficiencia.
2. **Las propiedades calculables no predicen la calidad a escala.** La expresividad algebraica es el atributo más limpio de calcular y el peor correlacionado con la perplejidad:
   - ParaRNN resuelve paridad y pierde contra Mamba2 a 7B;
   - Mamba-2 restringe A y no pierde;
   - StateBench: los modelos preentrenados no usan la expresividad disponible.

   Un buscador que optimice lo calculable puede converger a leyes "expresivas" e irrelevantes.
3. **Espacio saturado y competencia directa.** Los ejes principales ya están sistematizados (TTR, Miras, SSD/Hydra, LIV, la lente algebraica) y explorados por búsqueda automatizada (ASI-Arch con 1 773 experimentos; Genesys con 1 162 diseños), con ganancias reales modestas y disputadas. Equipos con kernels propios (FLA, Mamba, NVIDIA) iteran en meses. El margen está en la **automatización de la derivación del kernel** (§5.2), no en "descubrir leyes". Y validar cualquier ley nueva exige corridas ≥ 1B parámetros, fuera de un presupuesto exploratorio.

---

## Referencias (con estado de verificación)

**Scan y recurrencias**
- Blelloch, *Prefix Sums and Their Applications*, CMU-CS-90-190 — https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf [V]
- Kogge & Stone 1973, IEEE TC; Hyafil & Kung 1977, JACM [V, vía la bibliografía de Blelloch]
- Martin & Cundy, ICLR 2018 — arXiv:1709.04057 [VS]
- Mamba — arXiv:2312.00752 [V, abstract]
- Mamba-2 / SSD — arXiv:2405.21060 [VS]; blog https://tridao.me/blog/2024/mamba2-part1-model/ y https://tridao.me/blog/2024/mamba2-part3-algorithm/ [V]
- GLA — arXiv:2312.06635 [VS]
- DeltaNet paralelo (WY/UT) — arXiv:2406.06484 [V]
- Gated DeltaNet — arXiv:2412.06464 [VS]
- Log-linear attention — arXiv:2506.04761 [VS]
- Mamba-3 — arXiv:2603.15569 [VS]

**No lineal**
- DEER — arXiv:2309.12252 [VS]
- quasi-DEER / ELK — arXiv:2407.19115 [VS]
- Predictability ⇒ parallelization — arXiv:2508.16817 [V, abstract]
- ParaRNN — arXiv:2510.21450 [V, HTML]
- Implicit LMs are RNNs — arXiv:2502.07827 [VS]

**Expresividad**
- Illusion of State — arXiv:2404.08819 [V]
- Negative eigenvalues — arXiv:2411.12537 [V, abstract]
- DeltaProduct — arXiv:2502.10297 [V, abstract]
- PD-SSM — arXiv:2509.22284 [VS]
- SLiCE — arXiv:2505.17761 [VS]
- Algebraic view (Nowak, Cotterell, Boumasmoud) — arXiv:2606.01765 [V, abstract]
- StateBench — arXiv:2611.03094 [V, abstract]
- Shortcuts to automata — arXiv:2210.10749 [VS]
- Arora et al. recall–throughput — arXiv:2402.18668 [M]
- Repeat After Me — arXiv:2402.01032 [M]

**Marcos y búsqueda automática**
- Test-time regression — arXiv:2501.12352 (JMLR v27) [V]
- Miras — arXiv:2504.13173 [VS]
- Titans — arXiv:2501.00663 [M]
- TTT — arXiv:2407.04620 [M]
- Longhorn — arXiv:2407.14207 [VS]
- Fast weight programmers — arXiv:2102.11174 [M]
- Hydra — arXiv:2407.09941 [VS]
- STAR — arXiv:2411.17800 [VS]
- ASI-Arch — arXiv:2507.18074 [V/VS]
- Genesys — arXiv:2506.20249 [VS]
- Jet-Nemotron — arXiv:2508.15884 [VS]

**Compiladores y verificación**
- TENSAT — arXiv:2101.01332 [VS]
- Mirage — arXiv:2405.05751 [VS]
- ThunderKittens — arXiv:2410.20399 [VS]
- ScanWeaver — arXiv:2606.00601 [V, abstract]
- PLR, ASPLOS 2018 — doi:10.1145/3173162.3173168 [VS]
- ATL (Coq), POPL 2022 — doi:10.1145/3498717 [VS]
- TensorRight, POPL 2025 — arXiv:2511.17838 [VS]
- Safari & Huisman, prefix sum CUDA en VerCors [VS]
- Farzan & Nicolet, PLDI 2017 — https://www.cs.toronto.edu/~azadeh/resources/papers/pldi17.pdf; PLDI 2019 — arXiv:1904.01031; PLDI 2021 [VS]
- Morita et al., PLDI 2007 — doi:10.1145/1250734.1250752 [VS]
- Gibbons, "The Third Homomorphism Theorem", JFP 6(4) 1996 [VS]

**Categorías**
- CDL — arXiv:2402.15332 [V, grep y lectura de fragmentos de `cdl/cdl.txt`]

**Lean**
- Snippet de afines, asociatividad y factorización por el monoide libre, compilado en el entorno Lean v4.26 + Mathlib de `SuperTensor-lean` vía lean-lsp `run_code`, sin errores [L]. No se escribió ningún archivo `.lean` en disco.
