# Monoides, CDL y fibraciones para diseñar token mixers: conclusiones (8-dic-2026)

**Pregunta.** Se pidió estudiar dos cosas, con propuestas de agentes y revisores adversariales:
- la viabilidad técnica y la corrección matemática de lo que dejó el protocolo de originalidad corregido (`../originalidad/RESPUESTA_CORREGIDA.md`): monoides compactos fuera de lo afín, menor costo a expresividad fija, el paso 0 y las piezas del protocolo;
- qué implica el uso de monoides en CDL para el diseño de arquitecturas de LLM, y si las ideas de Velarde (fibraciones) ayudan.

**Material** (en esta carpeta):
- tres propuestas: `p1/` (viabilidad y corrección), `p2/` (CDL y monoides) y `p3/` (fibraciones y autómatas);
- tres críticas adversariales sobre las tres juntas: `crit_mat/`, `crit_arte/` y `crit_viab/`, con scripts y salidas.

Faltan, a propósito, los textos extraídos de los PDF de los papers.

**Convenciones.** Las citas que verifiqué yo en el abstract van con ✓; las demás son lectura de los revisores. Nada de esto se aplicó a DECISION.md ni a la nota: los cambios que siguen son propuestas.

## Respuesta corta

1. **CDL no propone los monoides como vía de diseño; los menciona.**
   - Aparecen en el Ej. 1.3 (p. 3), la Obs. 2.7 (p. 4) y ejemplos del apéndice (D.8, E.7, F.4–F.5). El G.10 trata el dual, los comonoides.
   - La vía que desarrollan es otra: endofuntores, mónadas libres y Para con álgebras laxas.
   - No hay ningún ejemplo de capa para un monoide no invertible, y el paper no habla de scans, atención, tokens ni LLMs. El revisor de matemática cotejó las citas contra el PDF.
2. **Para secuencias, el encuadre de monoides no restringe el diseño: lo define.**
   - Toda recurrencia es el único morfismo desde el A*-conjunto libre (Rem. 2.13).
   - Entre representaciones genéricas sólo conmutan los escalares (Burnside y Schur).
   - Por eso la receta de GDL ("resolver la restricción de equivarianza y obtener el patrón de pesos") no se traslada. Lo que se diseña es la elección del monoide de transiciones y de su representación: teoría de autómatas y álgebra lineal numérica.
   - Valor como guía de diseño: **BAJO**. Como lista de chequeos de homomorfismo: **MEDIO**.
3. **Velarde se conecta con los monoides por un resultado conocido.** Un DFA es una opfibración sobre el bouquet del alfabeto. El balanced coloring sobre el grafo invertido, con coloreo inicial igual a la salida, da Myhill–Nerode. Eso ya está en Boldi–Vigna: "el autómata determinista mínimo es la base mínima de opfibración". El monoide de transiciones de la base mínima, podada, es el sintáctico.
   - La versión lineal (bisimulación lineal, rango de Hankel) es **estrictamente más fuerte** que las particiones.
   - De ahí sale una cota de optimalidad **correcta**, en un modelo restringido (ver §3).
   - Para diseñar token mixers el aporte es **BAJO**; como diagnóstico, **MEDIO-BAJO**.
4. **Fuera de lo afín: matemáticamente tiene sentido, técnicamente NO-GO.** Sólo tiene sentido en aritmética exacta (Lindley = monoide bicíclico, que no embebe en matrices), o como robustez a ruido de peor caso (2609.32447). En la primera lectura, en precisión finita todo colapsa a lineal. Ningún candidato pasa a la vez las tres compuertas: forma por chunks con GEMM, deduplicación decidible y algo que importe para la métrica.
5. **Menor costo a expresividad fija: dentro de lo afín, GO condicionado.**
   - Hay un candidato concreto: PD-SSM con forma por chunks jerárquica. Pero ya existe Flash PD-SSM ✓ (2605.19150).
   - Para justificar el kernel faltan tres cosas: el costo de generar P, el backward y una métrica del jefe que premie seguir estado.
6. **Protocolo.**
   - El paso 0 (fijar el modelo de cómputo) es correcto y resuelve todas las contradicciones que aparecieron.
   - El test de indescomponibilidad implementado **no es sano sobre ℝ**.
   - g(k) sale del puntaje.
   - El Lean congelado funciona, verificado dos veces con control negativo.
   - Las pruebas diferenciales del código ejecutado están justificadas por T1.

## 1. Qué dice CDL y qué implica para LLMs

| Afirmación | Veredicto de las críticas | Implicación |
|---|---|---|
| Ubicación de los monoides en CDL (Ej. 1.3, Obs. 2.7, D.8, E.7, F.4–F.5; G.10 = comonoides) | CORRECTA (citas cotejadas) | Los monoides son una observación, no la vía central |
| La equivarianza desde el A*-libre es vacía; entre representaciones genéricas sólo hay escalares | CORRECTA (hipótesis: alfabeto ≥ 2, transiciones que generan M_d, ℝ o ℂ) | No hay "pesos compartidos por equivarianza" para token mixers |
| En una categoría cartesiana el comonoide de G.10 es único (copiar) | CORRECTA (lema estándar; Fox caracteriza las cartesianas) | G.10 no dice qué atar ni cuánto cuesta; eso lo pone Fisher (P2.3 de la nota) |
| T1: la robustez de un algoritmo por chunks depende de si usa inversos, no de si trabaja en log-espacio | CORREGIDA | Ver abajo |

**T1, en su versión corregida.**
- Lo que se rompe es restar sumas acumuladas: pierde por cancelación (×600) y da NaN con compuertas exactamente 0.
  - Es lo que hace el scan en log-espacio de 2311.06281, el que usa minGRU. Según el revisor de arte previo, la resta está en el cuerpo del paper; el abstract no la menciona.
- El `segsum` de Mamba-2 y el chunking secundario de GLA son robustos.
- El umbral del algoritmo que divide por productos acumulados no es una constante del formato: vale ≈ 88,7 − ln(escala de K y V).
- El NaN con μ = 30 era un artefacto: se tomaba el log de una compuerta que ya había hecho underflow.
- Conecta con el NaN con compuertas 0 que encontró la revisión del compilador (B2): T1 explica el mecanismo.

**Arte previo.**
- O'Neill ✓ (2501.02931): Para(Vect), mónada libre y codificaciones posicionales como acciones de monoide, sólo con mapas lineales.
- La compresión del estado de Mamba-2 por truncación balanceada, con el rango asignado por el espectro de Hankel ✓ (2610.36617): el estado baja a la mitad con +0,3 de perplejidad.
- Los tokenizadores como homomorfismos (ICLR 2025, 2407.11606; sin verificar por mí).

**Qué decirle al jefe.** CDL es un lenguaje, no un generador. Coincide con la evaluación del 8-dic (`../../eval_propuesta/README.md`): verificar la asociatividad es trivial, y la implementación eficiente pidió una idea por familia.

## 2. Viabilidad técnica y corrección de lo que dejó el protocolo

| Pieza | Corrección matemática | Viabilidad | Decisión propuesta |
|---|---|---|---|
| Fuera de lo afín | CORRECTA en aritmética exacta. Lindley sobre ℕ es el bicíclico; el tropical 2×2 lo contiene y no embebe en ningún M_n(K). Con horizonte T hace falta dimensión lineal ≥ ⌊T/2⌋−1; con estado saturado en H, el rango es H+1. En precisión finita todo monoide es finito, así que lineal. NFSM es un submonoide de T_d. | Pierde el GEMM; la deduplicación tropical en dimensión no acotada es indecidible (Krob). Arte previo: max-plus rindió peor en LM (Rational Recurrences, 2018); Lie-SSMs ✓ (2610.00329) ya cubre Heisenberg, S₅ y 2I. | **NO-GO** para buscar con agentes. Reabrir sólo si la métrica premia la robustez η. |
| Menor costo a expresividad fija | CORRECTA dentro de lo afín. PD-SSM tiene formas por chunks exactas con GEMM, sin inversos ni log, genéricas (toda recurrencia lineal da una matriz semiseparable). **No** tiene forma de un nivel tipo DLR. | La de dos niveles falla la dominancia GEMM si se respeta el tile m₀ = 16 (27–29 % no-GEMM). La jerárquica con C = 512 la cumple en conteo (0,43–0,68), a 4,8× las operaciones del secuencial. Falta el costo de generar P (según el paper de PD-SSM, la diagonal es 7× más rápida en A100) y el backward (∂L/∂P denso, término d³). El modelo κ no es un dato: κ ∈ [3, 30] cambia el signo. Flash PD-SSM ✓ ya entrena hasta 3B a la velocidad de los SSM usuales y con menos memoria que DeltaNet. | **GO condicionado**, como ítem nuevo 0f. Censo en CPU con P y backward (2 días); después, la métrica del jefe; recién pasado 0b, Triton forward y backward contra Flash PD-SSM, GLA y DeltaProduct en H100. |
| Paso 0: fijar el modelo de cómputo | CORRECTO. Cada contradicción de las dos rondas se resolvió fijando capas, lectura, cuerpo y precisión. | Sin costo | GO |
| Deduplicar por conjugación | Tuplas: polinomial. Familias: decidible por Tarski pero inabordable. Decide conjugación de conjuntos de generadores, no de monoides. | Testigo del agente más invariantes | GO dentro de 0e |
| Indescomponible respecto de ⊕ | **El test implementado es FALSO sobre ℝ**: diag(A, A) sale "indescomponible" en el 29 % de los casos, también conjugada. Además deja pasar cascadas (un acople ε triangular es apilar dos capas). | Corregir: decidir sobre ℂ o exigir que C/rad C sea de división; semisimplificar, con regla de cascada, m ≥ d muestras y tolerancia fijada antes | GO con un banco de control de 20 leyes transformadas; parar si da > 10 % de falsos "nuevos" |
| ⊗ | Sólo hay test sano para familias conexas (dimensión del álgebra de Lie) | Para grupos finitos hacen falta algoritmos de grupos | Condicionado |
| g(k) | Correcto como definición, pero no separa β∈(0,1) de β∈(0,2) y premia lo caro. La tricotomía de crecimiento vale sólo en monoides cancelativos. | — | Fuera del puntaje; sólo como descriptor de costo. **El problema de la señal rala vuelve a quedar abierto.** |
| Lean congelado | Instrumento verificado dos veces con imports puntuales: `1 = 2` falla, `colMon_mul` pasa y el mutante falla | Lo caro son los teoremas de chunks. El enunciado tiene que salir del mismo IR que el generador de código. | GO (ya está en 0a) |
| Pruebas diferenciales del código ejecutado | — | T1 muestra por qué hacen falta: álgebra igual, numérica distinta | GO dentro de 0c |

## 3. Velarde, Hankel y fibraciones suaves

- **A2.** El balanced coloring sobre el grafo invertido, con coloreo inicial igual a la salida, da Myhill–Nerode: probado y 2000/2000 numérico. Es re-derivación de Boldi–Vigna.
  - El Alg. 1 literal colapsa todo a una clase.
  - Sin invertir el grafo coincide en 869/2000.
  - Los estados inalcanzables agrandan la base.
  - Con un NFA sale una bisimulación con conteos.
- **Particiones ⊊ lineal.** [#a mod 4 ∈ {0,1}] tiene rango de Hankel 3 y DFA mínimo de 4. Las fibraciones de Velarde son la bisimulación lineal con matrices 0/1 (Boreale 2009).
- **B4: la "optimalidad demostrable" retirada en la ronda anterior se rescata en un modelo preciso.**
  - Hipótesis: una capa, lectura lineal, aritmética exacta, f = φ∘π con φ inyectiva y valores en K.
  - Enunciado: d ≥ rank H_f ≥ d_min^K(G), y la cota se alcanza.
  - Cada contraejemplo anterior viola una hipótesis: tiene varias capas o lectura no lineal. Por ejemplo, 2I con lectura cuadrática da rango 3.
  - Probablemente es folklore, vía la fórmula de Frobenius rank[f(gh)] = Σ_ρ d_ρ · rank f̂(ρ).
- **B5: cota de destilación por la cola de Hankel** (Eckart–Young sobre un bloque; versión KL, justa en el peor caso).
  - Vale sólo con lectura lineal antes de normalizar: GLA y GDN aplican RMSNorm y compuerta.
  - La versión KL es vacía con 5·10⁴ clases.
  - Hay competidor: 2610.36617 ✓, que asigna estado por el espectro de Hankel en Mamba-2. No verifiqué en el abstract que Priming (2605.08301) use Hankel, aunque el revisor lo cita.
- **Fibración suave como compresión de estados: NO-GO.**
  - A igual dimensión y con ruido, la truncación espectral le gana a la **partición óptima** desde r = 3 (2–9×). En r = 2 empatan.
  - Los 10³× del piloto eran contra una heurística.
  - La dirección es un teorema: las particiones son un caso particular de las proyecciones lineales.
  - **No afecta los resultados del repo**, que miden recuperación de la partición (ARI), no compresión.
- **Novedad de las fibraciones suaves, acotada.**
  - Banerjee et al. (JMLR 2005) ya da la información de Bregman como costo de una partición, y la biyección familias exponenciales ↔ Bregman, que es elegir la divergencia según el ruido.
  - Arte previo que falta citar: quasifibrations (2111.06999, de la misma línea que Velarde), ε-particiones equitativas, lumping aproximado y métricas de bisimulación.
  - Queda propio la aplicación a la fusión de estados y la lectura como 2-celda (laxitud cuantitativa).
- **HilbNets ↔ RNN.** La correspondencia es real al nivel del grupo generado:
  - identidad ↔ atención lineal;
  - circulante ↔ diagonal unitaria abeliana;
  - productos de Householder ↔ DeltaNet y DeltaProduct, sólo con β = 2.

  La "holonomía" de una RNN es el monoide generado por sus transiciones. Medir holonomía de cabezas ya se hizo: 2603.00824 ✓ fija el gauge con un árbol generador y la mide en Llama-3.2-3B; 2610.37656 ✓ usa lazos de Wilson. Valor: **BAJO**.
- **Código de Velarde.**
  - La p. 21 define a la vez ξ (con ε = 0,1) y Λ = media de |d|. El código usa Λ con *average linkage* y umbral 0,3 (`external/FibrationSymm-GDL/src/plots/plot_mlp_fibrations_gral.py:55`).
  - "Sincronía ⇒ árboles de entrada isomorfos" es falsa como lógica: las ReLU inactivas son un contraejemplo. El 40–60 % de la p. 8 es inactividad por muestra, no ReLU muertas.
  - El repo no ejecuta ese código: ningún número cambia.

## 4. Cambios propuestos (no aplicados)

**A DECISION.md** (el orden no cambia: embudo primero; 0a–0d como están):
- **0c:** sumar tres chequeos, por 1–2 días sin GPU:
  - la invariancia al tamaño de chunk, con L no múltiplo de C;
  - la auditoría "sin inversos", con el scan en log-espacio con compuertas exactamente 0 como caso;
  - el condicionamiento del producto prefijo.
- **0f nuevo (PD-SSM por chunks):** censo en CPU, después la compuerta de la métrica, y H100 sólo después de 0b, contra Flash PD-SSM.
  - Parada: κ = 4 da > 1 en d = 128, o el backward cuesta > 3× el forward, o en H100 queda más de 1,5× por encima de GLA o más lento que DeltaProduct con n_h = 2.
  - Si la métrica no premia seguir estado, se archiva sin escribir el kernel.
- **Marco, hipótesis (c) opcional y pre-registrada:** la cola de Hankel por cabeza, antes de normalizar, predice el error de destilación local hacia un mezclador recurrente de dimensión d.
  - Éxito: ρ ≥ 0,6 sobre ≥ 48 cabezas.
  - Sólo si el catálogo de sustitutos incluye mezcladores recurrentes.
  - Costo: +2 días y +1–2 H100-h.
- **§4, lo descartado:** agregar fuera de lo afín con agentes, g(k) como recompensa, la fibración suave como compresión de estados y CDL como generador.

**Al piloto 0e:**
- Sólo dentro de lo afín.
- Compuerta temprana: si el mapa de ~40 leyes (~3 días) no deja ninguna celda abierta compatible con la dominancia GEMM, se cierra antes de las 100 propuestas.
- Deduplicación corregida (sobre ℂ, semisimplificación, regla de cascada y banco de 20 leyes).
- g(k) fuera del puntaje.
- Enumeración de control con plantillas × familias ({SSD, GLA de dos niveles, WY/UT} × familias del archivo). P1 sacó la forma de dos niveles de PD-SSM en una tarde, aplicando el chunking secundario de GLA.
- Si la novedad es sólo el algoritmo de una familia conocida, va a 0f y no al embudo.

**Versión mínima que vale hacer:** una semana-persona sin GPU. Incluye los chequeos de 0c, el filtro de deduplicación con su banco, la enumeración con plantillas para 0e y el censo completo de PD-SSM. Cero H100 hasta tener la métrica del jefe.

## 5. Relación con la investigación anterior y con las notas del 7 y 8 de diciembre

- **Nota puente v2.0–v2.3** (`../../puente_gdl_cdl.md`):
  - §1.2 dice que la identificación de las fibraciones con lo que CDL deja afuera de GDL es nuestra. Ahora hay un puente publicado más directo: en Boldi–Vigna, fibraciones (opfibraciones) = autómatas. P1.A (la fibración como homomorfismo de álgebras de ℕ×−) se extiende a acciones de A*, y la base mínima tiene como monoide al sintáctico. Vale agregarlo, atribuido.
  - §1.3, §4.3, P2.3 y P5.6: el comonoide de G.10 es único en el caso cartesiano. Lo que tiene costo es elegir qué copiar, y eso lo pone Fisher. P5.6 sigue ABIERTA (T3 no se corrió; NO-GO por ahora).
  - §1.4, App. B de HilbNets: medir holonomía de cabezas ya está hecho (2603.00824), y en un DAG causal hay que decir sobre qué ciclos se mide.
  - §3.5, P1.1b: sacar "recurrentes" de la lista. Un estado continuo no induce una partición útil, y a igual dimensión la compresión lineal le gana a las particiones.
  - Tesis de §1.5: intacta como recuperación (ARI). Como compresión hay que acotarla a proyecciones polidiagonales. H7.1, H7.6 y H7.7 no cambian.
- **`teoremas-candidatos.md`, T5 (≈ l. 178):** lo operativo de Velarde es *average linkage* con umbral, el mismo algoritmo que `run_kepsilon.py`. La novedad se reduce a la divergencia. Falta citar ε-particiones equitativas, lumping aproximado y métricas de bisimulación; la auditoría del 9-jun ya pedía distinguirse de las quasifibrations.
- **H7.8c y la docstring de `src/run_attn_prune.py`:** "las cabezas forman fibras" son *clusters* de perfiles. Inferir la fibra a partir de la similitud es la recíproca del Teo. 3, que es falsa.
- **Evaluación de la propuesta del jefe (8-dic)** (`../../eval_propuesta/README.md`):
  - Se confirma "una idea por familia": Flash PD-SSM es otra.
  - El criterio a 6 meses del compilador ("derivar a ciegas la forma por chunks de leyes de 2026 que sus autores derivaron a mano") tiene ahora un caso de prueba: P1 re-derivó una forma de PD-SSM combinando plantillas conocidas. Es exactamente lo que un e-graph puede hacer, y también el límite que la evaluación ya señalaba ("los e-graphs recombinan derivaciones conocidas").
- **Pilotos y DECISION.md (8-dic):**
  - El orden no cambia.
  - Hay que corregir `compilador/INFORME.md` (líneas ≈ 138 y 263): no es que las monomiales "no tengan forma por chunks", sino que no tienen forma de un nivel.
  - T1 explica el NaN de la revisión B2 y alimenta 0c.
  - La hipótesis de Hankel encaja en el marco, que ya estaba como tercer camino mínimo.
- **Protocolo de originalidad (hoy, `../originalidad/`):**
  - "Fuera de lo afín" pasa a NO-GO.
  - La "optimalidad demostrable" se rescata en parte (B4), en un modelo restringido.
  - Se suman competidores: Flash PD-SSM, Lie-SSMs, O'Neill y 2610.36617.
  - La línea sobre monomiales de `RESPUESTA_CORREGIDA.md` quedó corregida.

## 6. Qué acepté de las críticas y qué no

**Acepté:**
- Todas las correcciones matemáticas: el test ⊕ sobre ℝ, el alcance de E1, Lindley en precisión finita, PD-SSM (un nivel vs. jerárquica), T1, d_C (la igualdad es falsa: vale sólo si la realización mínima tiene sus M_a en la clase C), D1 y el piloto 3.
- Los cambios de viabilidad, como propuesta. No apliqué nada a DECISION.md.
- El arte previo, con las salvedades de abajo.

**Con salvedades:**
- **Flash PD-SSM.** Del abstract verifiqué los 3B, la velocidad igual a la de los SSM usuales y la memoria menor que DeltaNet y GDN. Lo de "tres fases por chunk, sin GEMM dentro del chunk" y "≤ 6 % de DeltaNet" viene del apéndice según el revisor; no lo verifiqué.
- **Priming (2605.08301).** El abstract no menciona Hankel. La asignación por Hankel que verifiqué está en 2610.36617.
- **2311.06281.** El abstract no menciona log-espacio ni estabilidad numérica; la resta de log-productos acumulados está en el cuerpo, según el revisor.
- **2610.37656.** Lo de "la atención estándar es el límite plano" no está en el abstract.

**Rechacé:** nada de fondo.

## 7. Citas verificadas por mí en el abstract

2605.19150 (Flash PD-SSM), 2610.36617, 2610.00329 (Lie-SSMs), 2603.00824, 2610.37656, 2501.02931, 2609.32447, 2603.01959, 2603.03612, 2509.22284 y 2610.28887. Las de la ronda anterior están en `../originalidad/`.
