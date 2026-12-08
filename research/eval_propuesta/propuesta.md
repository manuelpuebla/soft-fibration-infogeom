# Propuesta a evaluar (texto recibido, verbatim en lo esencial)

Para construir un sistema automatizado de pretraining que invente arquitecturas mejores que las actuales, combinaría varias técnicas de matemática, búsqueda, compilación y aprendizaje automático.

La clave es que no queremos simplemente automatizar el Neural Architecture Search (NAS) tradicional. Queremos automatizar el proceso intelectual que llevó al descubrimiento de Transformers, Mamba, DeltaNet o FlashAttention: formular una estructura matemática, descubrir propiedades interesantes, encontrar una implementación eficiente y comprobar experimentalmente si funciona.

La idea de [un investigador del equipo] sobre equivalencias aproximadas sería una de las piezas. Pero hay otras que pueden generar mejoras igualmente importantes.

## 1. Las 14 ideas que exploraría (ordenadas aprox. por impacto)

| Idea | Qué permite |
|---|---|
| 1. Simetrías y equivalencias aproximadas | Eliminar regiones redundantes del espacio de búsqueda. (La propuesta del investigador: fibraciones suaves / geometría de la información / CDL.) |
| 2. Síntesis de programas matemáticos | Inventar nuevas operaciones, en lugar de combinar capas existentes. |
| 3. E-graphs y equality saturation | Representar compactamente expresiones equivalentes y encontrar implementaciones más eficientes. |
| 4. Scaling laws automáticas | Predecir qué arquitecturas funcionarán mejor a gran escala sin entrenarlas completamente. |
| 5. Mechanistic Architecture Design | Evaluar capacidades cognitivas aisladas mediante problemas sintéticos baratos. |
| 6. Zero-cost proxies | Estimar propiedades de una arquitectura antes de entrenarla. |
| 7. Geometría diferencial | Explorar espacios continuos de arquitecturas mediante optimización. |
| 8. Teoría de categorías | Componer estructuras matemáticas y generar nuevas familias de arquitecturas. |
| 9. Active learning bayesiano | Elegir el experimento que genere mayor información por dólar invertido. |
| 10. Quality-diversity algorithms | Mantener familias diversas de arquitecturas prometedoras y evitar óptimos locales. |
| 11. Library learning | Descubrir abstracciones matemáticas reutilizables automáticamente. |
| 12. Hardware-aware mathematical search | Buscar simultáneamente la matemática y su implementación óptima en GPU. |
| 13. Counterexample-guided synthesis | Diseñar experimentos que revelen específicamente dónde falla cada arquitectura. |
| 14. Reinforcement learning del investigador | Entrenar al propio agente para que aprenda a descubrir mejores arquitecturas. |

## 2. Las ideas que considera más potentes

**A. No buscar arquitecturas: buscar leyes matemáticas.** En vez de combinar Transformers, Mamba y convoluciones, que la IA proponga leyes de evolución de estados $h_t=F_\theta(h_{t-1},x_t)$ con propiedades deseables: asociatividad, estabilidad numérica, capacidad de memoria, diferenciabilidad, paralelización, bajo costo de comunicación, compresibilidad del estado, buen comportamiento espectral. Ejemplo: si descubre una recurrencia afín $h_t=A_th_{t-1}+b_t$, puede usar la composición asociativa de transformaciones afines para calcular prefijos en paralelo. Lean podría verificar esa propiedad y el compilador derivar una implementación paralela. Esto permite descubrir una arquitectura y su algoritmo de ejecución conjuntamente. Cita: Google ya demostró parte del potencial de buscar a nivel de primitivas matemáticas con **Primer**, que reportó reducciones de hasta 4× en costo de entrenamiento en determinadas configuraciones.

**B. Diseñar experimentos que no requieran pretraining completo.** Problemas sintéticos que aíslan propiedades: associative recall, selective copying, state tracking, graph traversal, algorithmic induction, sequence compression, length extrapolation, hierarchical composition. Antecedente: **Mechanistic Design and Scaling of Hybrid Architectures** — "entrenaron más de 500 modelos de entre 70M y 7B parámetros y encontraron correlaciones entre ciertas pruebas sintéticas y el comportamiento de las arquitecturas a escala". Ir un paso más allá: que la IA invente nuevos experimentos sintéticos para distinguir arquitecturas que los benchmarks existentes no diferencian.

**C. Descubrir automáticamente las scaling laws.** La arquitectura que gana con 50M parámetros no necesariamente gana con 50B. La IA debería descubrir $L=f(N,D,C,\mathcal A)$. Cita dos papers de 2026: **"Can Language Models Discover Scaling Laws?"** (agentes que descubren automáticamente leyes de escalamiento) y **"SLDBench v2: Active Scaling Law Discovery"** (agentes que además deciden qué experimentos comprar; "sus resultados muestran que esta planificación todavía es un problema abierto").

**D. Que el sistema invente su propio lenguaje matemático.** Primitivas → abstracciones descubiertas (atención, recurrencias, memoria) → composición → abstracciones de orden superior. Antecedente: **DreamCoder** (aprende bibliotecas de abstracciones y mejora su estrategia de síntesis). Versión propia con teoría de categorías, geometría diferencial y pruebas en Lean.

**E. Buscar la arquitectura y el hardware simultáneamente.** No alcanza con minimizar FLOPs: ancho de banda, SRAM/registros, Tensor Cores, intensidad aritmética, kernel fusion, comunicación entre GPUs, costo del backward, energía. Incluso usar los resultados para diseñar ASICs propios.

**F. Entrenar al propio investigador.** Un LLM que se entrena continuamente con los resultados (qué estructuras funcionan, qué hipótesis explorar, qué experimentos son informativos, qué optimizaciones funcionan en cada hardware). Antecedente: **"Learning to Discover at Test Time"** (2026), que "utiliza reinforcement learning durante el proceso de descubrimiento y reporta nuevos resultados en matemática, algoritmos y kernels GPU".

## 3. Organización

Agente investigador → motor matemático (Lean, categorías, e-graphs) → motor geométrico (simetrías, divergencias, equivalencias) → compilador y optimizador GPU → embudo experimental: 100.000 candidatos matemáticos → 10.000 (análisis estático y proxies) → 1.000 (experimentos sintéticos) → 100 (pretraining pequeño) → 10 (scaling laws) → 1 (pretraining a gran escala) → base de conocimiento (resultados, teoremas, fracasos, abstracciones) → retroalimentación del agente. ("Cantidades ilustrativas, no estimaciones verificadas.") Lean verificaría propiedades matemáticas y transformaciones formalizables; la superioridad empírica seguiría requiriendo experimentos.

## 4. Disciplinas

Teoría de representaciones (simetrías e invariantes); geometría de la información (equivalencias funcionales aproximadas); teoría de categorías (composición); sistemas dinámicos (recurrencias y estabilidad); teoría espectral (memoria y propagación); teoría de la información (compresión, expresividad); program synthesis; optimal experimental design; compiladores y arquitectura de computadoras; métodos formales.

## 5. Ventaja competitiva

"Síntesis matemática + geometría de la información + verificación formal + scaling laws + generación automática de kernels GPU + aprendizaje continuo del investigador." Cada investigación produciría cuatro activos acumulativos: nuevas arquitecturas, nuevos teoremas, nuevas implementaciones eficientes y un investigador artificial mejor entrenado. "La ambición no debería ser construir un modelo mejor que el Transformer. Debería ser construir una máquina que descubra continuamente los sucesores del Transformer."
