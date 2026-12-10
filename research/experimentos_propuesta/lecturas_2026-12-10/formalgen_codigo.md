# FormalGen (arXiv:2611.41809): auditoría del código

Repo: `github.com/lamm-mit/FormalGen` @ `84c9d2a` (1-dic-2026). Las rutas de abajo son relativas a la raíz del repo. Mis scripts están en
`scripts/formalgen_codigo/` (junto a este informe). La versión anterior del repo es el commit `4e5fe71`
(`old_4e5fe71` abajo; se obtiene con `git checkout 4e5fe71`). No compilé Lean: hace falta Mathlib v4.12.0 (`lean/lakefile.lean:6-7`),
no hay ninguna compilada en la máquina y bajarla son GB. El análisis de los `.lean` es estático. Sí corrí,
sin red ni LLM, mis propios evaluadores y los dos benchmarks del repo.

## Resumen

- **El 2,46 vs 2,45 se reproduce exactamente** a partir de `point.json` y `solver/*.dat`. Pero la rigidez
  **no depende del ángulo de flexión del girasol**: es la comparación de un laminado en dos ángulos fijados a mano
  (53,13° y 0°). La parte "girasol" sólo aporta una cota de factibilidad.
- **Los números del grafo (100 conexiones, 97 %, ×4, ×27) no se pueden recomputar**: el repo trae 2 de los 32
  mecanismos y no trae el código que busca estados, rankea ni enumera cadenas. Por aritmética, el 97 % coincide con
  la fracción de pares que descarta la criba (1 − 1.013/33.631 = 97,0 %), porque los positivos se buscaron sólo
  dentro de esa criba.
- **Lean**: no hay `sorry`, `axiom` ni `native_decide`, y hay auditoría de axiomas: está limpio. De los 246
  teoremas del ejemplo, el 71 % son igualdades de vectores de dimensiones constantes o leyes categóricas por `rfl`.
  Lo sustantivo son 11 lemas de preservación de dominio, una igualdad "composición = referencia" y lemas
  auxiliares: álgebra real con hipótesis.
- **La teoría de categorías es real pero degenerada**: composición de funciones en `Type`, familias indexadas
  `Discrete P ⥤ Type` y `RelCat` con *guards*, que se reducen a conjunciones. La única categoría con contenido
  (`Dyn.lean`) no la usa ningún certificado archivado.
- **"Cadena certificada por reutilización de pruebas"** encadena implicaciones (reglas de Hoare). Que Lean la
  acepte está garantizado por construcción.

## 1. Mapa del repo

| Parte | Qué hay | Frente al paper |
|---|---|---|
| `formalgen/` (≈4.400 líneas de Python) | `composition.py` (agentes vía OpenAI Responses, `MODEL="gpt-6-astra"`, :16), `prompts.py` (9 prompts), `verification.py` + `lean_static.py` (generan los enunciados Lean desde JSON, compilan y auditan axiomas), `leangen.py` (ODE → `Dyn`), `discovery.py` (chequeos estructurales de ediciones), `simulation.py`/`testing.py` (CalculiX/JAX escritos por el LLM), `supervisor.py`, `diagram.py` | Está el código de los agentes y los prompts. No hay algoritmo genético: ni población, ni fitness, ni selección. Las "mutaciones" son ediciones JSON que propone el LLM y que `discovery.check_diagram_edit` (:54-147) sólo valida estructuralmente |
| `lean/` | `Prelude`, `Static.lean` (49 líneas), `Dyn.lean` (150), `DynTest.lean` (66) | Es la base categórica. Ningún certificado archivado la importa |
| `examples/` | 1 mutación (`sunflower_bamboo`: candidato, referencia, certificado de 2.276 líneas, 6 `.dat` de CalculiX, `evidence.json`) y 2 padres (`plant_phototropism`, `bamboo_radial_gradient`) | Faltan los otros 30 mecanismos. La versión `4e5fe71` traía 9 composiciones y 5 mutaciones más (las del benchmark de fallas del SI §4.2), pero el commit `f0ff19f` ("update repo") las borró junto con `tests/` (−79.845 líneas) |
| `benchmark/` | `connection_screen.py` (tipado + Z3), `mutation_benchmark.py` (inyección de fallas), `interfaces/` con **2 mecanismos** (`models.json`) y un caso de ejemplo | Faltan los datos de 32 mecanismos y 295 objetos, la búsqueda de estados factibles (220), los chequeos Lean e intervalares de esos estados, el ranking y bootstrap y la enumeración de cadenas (×4/×27) |
| `corpus/` | DOIs y títulos (1.360 + 863 filas) | No están los PDF ni las referencias físicas o matemáticas generadas |
| FEM | Sólo 6 archivos de reacciones (`.dat`, 14 líneas cada uno) | No están los `.inp` de CalculiX del resultado publicado (`live.json` genera mallas nuevas), ni el modelo JAX, ni las corridas de cuerpo entero |
| Figuras y logs | PNG/GIF ilustrativos | No hay scripts de figuras del paper (`render_figures.py` se borró), ni logs de corridas, tokens o intentos (`results/` está en `.gitignore`) |

## 2. Auditoría de los Lean

**Higiene.** Hay 0 `sorry`, `axiom`, `admit` (el *grep* sólo encuentra nombres como `admitted_…`), `native_decide`,
`opaque` y `unsafe` en los 4 certificados actuales y en los 29 `.lean` de `4e5fe71`. `audit_certificate`
rechaza esos tokens (`verification.py:107`), agrega `#print axioms` a cada declaración y admite sólo
`{propext, Classical.choice, Quot.sound}` (`lean_static.py:32`). El agente reparador no puede tocar enunciados ni
usar `def`, `axiom`, `native_decide`, etc. (`lean_static.py:34-39`). Es un protocolo bien hecho.

**Composición de los 246 teoremas de `examples/sunflower_bamboo/certificate.lean`** (clasificados con
`scripts/formalgen_codigo/classify.py`):

| Tipo | n | Contenido |
|---|---|---|
| `units_*` | 139 | Igualdades entre vectores constantes `Fin 6 → ℚ` (exponentes SI), por `fin_cases <;> norm_num`. 25 son literalmente `X = X`, p. ej. `units_0 : 0 = 0` (:1321) y `units_1` (:1325) |
| `identity_O*`, `left/right_identity_map_*`, `composition_associative` | 35 | `:= hx` y `rfl` sobre `∘` en `Type` (:1943-1988) |
| `nonempty_O*` | 12 | Un testigo racional (:1285) y 11 que lo encadenan con `preserves_map` (:1288-1320) |
| `defined_*` | 12 | Denominadores no nulos. 5 son sólo literales, p. ej. `defined_map_3 : (2:ℝ) ≠ 0` (:960). 2 enuncian **`True`**: `defined_map_0` (:545) y `defined_map_10` (:1243), que el generador emite cuando no hay guardas (`lean_static.py:327`) |
| `preserves_map_*` | 11 | Valid_src ∧ ValidParameters → Valid_dst(map x) |
| `candidate_equals_reference` | 1 | Igualdad de registros de 55 campos (:1877) |
| `repair_*` | 36 | Lemas auxiliares del agente: desigualdades y álgebra real |

El 71 % (174/246) es contabilidad de dimensiones o leyes por `rfl`. El 20 % (48) tiene contenido. El patrón se
repite en los 9 certificados borrados (`old_4e5fe71`): las dimensiones son 23-49 % de cada archivo y siempre hay
un solo `candidate_equals_reference`.

**Enunciados representativos:**

1. `sunflower_bamboo/certificate.lean:545` `theorem defined_map_0 … (hp : ValidParameters p) (hx : ValidO1 p x) : True`.
2. `:1321` `theorem units_0 : ((0 : Fin 6 → ℚ)) = ((0 : Fin 6 → ℚ))`.
3. `:1988` `theorem composition_associative … (h ∘ g) ∘ f = h ∘ (g ∘ f) := rfl`.
4. `:879-883` `preserves_map_0 … : ValidO2 p (map_0 p x)`, probado con `assumption | rfl | ring`: el dominio de
   O2 contiene las ecuaciones de grafo que `map_0` calcula (`x.c6 = p.c0 * x.c0`, …, :521).
5. `:1877` `candidate_equals_reference (p) (x) (hp) (hx) : Candidate p x = FrozenReference p x`. Es una prueba
   real de unas 60 líneas (integrales polinomiales cerradas, `sqrt`) que compone 11 mapas.
6. `:519` `ValidParameters` incluye como **hipótesis** `Q12 = ν_m·Q22`, una segunda igualdad de acoplamiento de
   Poisson rotado y `625(Q11−ν²Q22) > [módulo rotado a 53°]`, es decir E_L(0°) > E_L(53°). A partir de ahí,
   `preserves_map_10` (:1254) prueba `B_g_A > B_g_D`, que está codificado como conjunción de `ValidO12`
   (`x.c48 > x.c47`, :531). La "afirmación de comportamiento" es entonces una monotonía: B es afín en el módulo
   exterior con coeficiente geométrico positivo.
7. `plant_phototropism/certificate.lean:148` `assembled_iff_external : Components p h y ↔ External p h y`,
   que se obtiene desplegando definiciones. El testigo de no vacuidad (:220-225, :264) es la solución nula: luz
   alineada, sin crecimiento y sin flexión.
8. `plant_phototropism/certificate.lean:802-819`: dimensiones como `ℤ×ℤ×ℤ` por `decide`, incluida
   `theorem tip_angle_output : scalar=scalar := rfl` (:819).
9. `bamboo_radial_gradient/static_supplement/radial_certificate.lean:15` (integral polinomial ponderada) y :149
   `efficiency_strict_gain : 1 < rigidity/matched` con `0<a, 0<b, 0<Ei, 0<d`. Es el resultado de Wegst ("el
   gradiente radial aumenta la rigidez frente a un tubo homogéneo de igual módulo medio") como teorema
   universal. Es el teorema con más contenido de todo el repo, aunque sigue siendo cálculo elemental.
10. `lean/DynTest.lean:54` `reject_constant_map`, y `plant_phototropism:242-252` (`deleted_delay_rejected`, …):
   controles negativos genuinos.

**¿Las "leyes" son funciones o números?** Son funciones reales con parámetros universalmente cuantificados y
con hipótesis: no son constantes. Los números (2,46) no aparecen en Lean. Las hipótesis, en cambio, son de filo
de navaja: dos **igualdades** entre constantes del material ("matched coupling") que sólo se cumplen en un
conjunto de medida cero. `point.json` las satisface exactamente (lo verifiqué: residuo 0,0), y `evidence.json:661`
admite: *"The composition certifies the wall law at 53.13 and 0 degrees only. Matched coupling holds only at
these two states."*

**¿Verdadero por construcción?** No es vacío: hay testigos `nonempty` para cada objeto. Pero los dominios de los
objetos intermedios son en gran parte los **grafos** de los mapas: el ~40 % de las conjunciones de `ValidO3…O12`
son igualdades (`scripts/formalgen_codigo/valid_conj.py`). Por eso `preserves_map` comprueba sobre todo que el agente que
compone escribió la misma fórmula que el agente de referencia, módulo `ring`. Es un chequeo de consistencia
entre dos salidas del mismo LLM (`gpt-6-astra`), no de física.

**"Cadena certificada por reutilización de pruebas".** El código no está en el repo. Según el paper
(main.tex:448) y el SI §5.1 (ec. 11), la prueba de la cadena es la composición de los `preserves_map` de cada
ley, del mismo modo que `nonempty_O(k+1) := ⟨p, map_k p x, hp, preserves_map_k p x hp hx⟩` (:1288-1320). La
pertenencia del estado transferido al dominio del receptor en cada unión entre mecanismos se toma **como
hipótesis**, y se agrega un estado factible hallado numéricamente. No es un teorema nuevo sobre el
comportamiento compuesto: es aplicar modus ponens en cadena. "Lean aceptó 794/794" y "5.920/26.930/98.127" (SI)
es un 100 % garantizado de antemano. La cifra con algo de información es "las tácticas por defecto, sin los lemas
locales, probaron 268/794" (y 122/233 mapas en el SI §4.4).

## 3. La "teoría de categorías" en el código

- **Certificados estáticos** (todos los archivados): los objetos son `structure Ok` con campos reales y un
  predicado `ValidOk`, y los morfismos son funciones totales sobre esos registros. Las leyes de categoría son
  `rfl` sobre `∘` (:1956-1988), cosa que el SI §5.2 reconoce ("Lean proves both laws by definitional reduction").
  El verificador actual (esquema v2) agrega un envoltorio `family_* : StaticFamily Parameters`
  (`verification.py:233-250`), con `StaticFamily P := Discrete P ⥤ Type` (`lean/Static.lean:28`), que es la
  categoría de familias de conjuntos indexadas por parámetros; las estructuras monoidal y simétrica vienen por
  `inferInstance` (:64-65). Es categoría de verdad, pero degenerada: composición puntual de funciones. Los
  certificados archivados son v1 (`manifest.json`) y no la usan (0 apariciones de `family`).
- **Fototropismo** (`representation: history_relations`): usa `RelCat` de Mathlib, pero cada ley es un
  `guard P := b=a ∧ P a` (:665) sobre un único estado global `History`. Por `guard_comp` (:667), la composición
  `arrows` (:678) es la **conjunción** de las leyes. El propio registro lo dice: *"All guard arrows constrain one
  shared history. The diagram order is relational composition, not temporal sequencing."* El *feedback* es
  `∃ s, r (a,s) (b,s)`. El verificador actual no soporta esta representación (`verification.py` sólo acepta
  `static_maps`/`continuous_chain`), así que este certificado se escribió fuera del pipeline.
- **`lean/Dyn.lean`**: aquí sí hay contenido. Los objetos son sistemas ẋ=f(x,e) con dominio, y los morfismos son
  mapas diferenciables que conmutan con el campo vectorial (`commutes`, :23-24). `DynMorC.sim` (:27-32)
  transporta trayectorias por la regla de la cadena, hay instancia `Category` (:97-103) y se prueban tensor e
  intercambio (:139-148). Pero **ningún ejemplo del repo la importa** (sólo `old_4e5fe71/…hydraulic_composition.lean`).
- **"Compatibilidad de interfaz y dominio"** (`connection_screen.py`): (i) la firma de cada campo,
  s(x) = (etiqueta normalizada, vector de exponentes SI, portador escalar/historia/evento), tiene que coincidir;
  (ii) todos los inputs del receptor tienen que quedar cubiertos; (iii) las partes lineales de ambos dominios,
  identificando los campos cableados, tienen que ser satisfacibles juntas en Z3 `QF_LRA` (:297), descartando las
  no lineales. Es coincidencia de tipos más factibilidad lineal: no se construye ningún morfismo ni hay
  functorialidad.

## 4. Reproducibilidad de los números

| Afirmación | ¿Se puede desde el repo? | Resultado |
|---|---|---|
| 2,46 predicho | Sí (`reference.json:3368-3369` + `point.json`) | B(53°)=6.049,03 y B(0°)=14.882,38 N·m², **razón 2,4603**. La candidata de 11 mapas da lo mismo en los 55 campos |
| 2,45 simulado | Sí (`solver/*fine.dat` × 0,04) | 6.090,25 y 14.903,38 → **2,4471**, con errores de 0,68 % y 0,14 % (el paper dice 0,7 % y 0,2 %) |
| Dependencia en la flexión | Sí | Con Θ_A = 0,2, 0,5 y 1,0 sólo cambia `x` (recorrido de la fibra); B_g_A y B_g_D quedan idénticos. Los ángulos están fijos en `map_1` (:533: `3/5, 4/5, 1, 0`) |
| 100 conexiones, 97 % | **No**: hay 2 mecanismos y falta la búsqueda de estados y el ranking | Corrí `connection_screen.py` sobre los datos incluidos: 2 mecanismos, 23 objetos, 6 propuestas KG, **0 enlaces composicionales**, 0 propuestas girasol→bambú (el paper dice 44). Aritmética: 1−455/15.166 = 97,0 % ≈ 1−1.013/33.631. Los 220 positivos se buscaron sólo entre los 1.013 que pasaron la criba (main.tex:290; SI: "the search returned no state for 793"), y dentro de ese grupo todos tienen cobertura completa, o sea empates y orden aleatorio. El orden aleatorio predice el puesto 100·1.013/220 ≈ **460** (reportado: 455), y para el KG al azar ≈ **15.287** (reportado: 15.166). El 97 % mide la tasa de descarte de una criba de condiciones necesarias contra un ranking que rinde como el azar |
| ×4 (58→234), ×27 (175→4.766) | **No** (faltan datos y código) | Las cuentas son coherentes (4,03 y 27,2). Interpretación mía, no verificable: las leyes crecen ∝ n y las cadenas de dos mecanismos ∝ pares de mecanismos ~n², con (32·31)/(8·7) = 17,7 para la media; la mediana sale más alta por asimetría. Es combinatoria de conteo, no una medida del valor de las pruebas |
| 30 variantes con fallas (5/28) | **No** (los 5 diseños se borraron en `f0ff19f`) | Corrí `mutation_benchmark.py` sobre el único caso incluido (girasol–bambú, que no es uno de los 5 del paper): las 6 fallas las detecta el chequeo de dominios y **las 6 conservan B_A > B_D**; sólo el control "feature off" la pierde. La afirmación de comportamiento discrimina poco |
| 246 teoremas, 11 mapas | Sí (conteo) | Coincide |

## 5. Relación con el Sudoku

- **E3 (V(ℓ|L))**: no sirve como herramienta. No toca Mathlib, no mide pass@k y no ablaciona lemas uno por uno.
  Su "reutilización" (×27) es contar usos combinatorios, es decir, justo la línea de base ingenua contra la que
  E3 quiere correlacionar. Lo más cercano a E3 está en el paper y no en el repo: 794 cadenas con lemas contra
  268 sin ellos con un presupuesto fijo de heartbeats, y la perturbación ×1,01 de un mapa para ver qué pruebas
  se rompen (SI §4.3, 190/195). Es una ablación de la biblioteca entera sobre una clase trivial (encadenar
  implicaciones), útil sólo como ejemplo de diseño.
- **S5d (certificar el verificador/DD)**: no hay nada reutilizable de dominio, porque todo es aritmética real
  sobre registros y no hay grafos, CSP ni rondas. Sí vale copiar el **protocolo**: enunciados generados desde
  una especificación con hash y congelados, un agente que sólo repara cuerpos de prueba con lista de tokens
  prohibidos (`lean_static.py:34-39`), auditoría con `#print axioms` y controles negativos. `DynMorC.sim` (un
  morfismo de sistemas dinámicos transporta trayectorias) es el análogo continuo de nuestro resultado S2 (los
  cubrimientos preservan los tiempos de DD), pero no se traslada a DD síncrona discreta.
- **¿Mide proponer contra verificar?** **No.** `composition.ask` guarda las respuestas completas, uso incluido,
  pero los logs no están publicados. El paper sólo da intentos (11/8/2 de 21) e intervenciones del supervisor;
  no da tokens ni tiempos de Lean o de FEM. Cualitativamente confirma nuestro problema (c): una candidata **pasó
  Lean y falló FEM por 53,8 %**, y el paso físico que hace falta, rotar fibras adheridas de 53° a 0°, **falló**
  en su propia simulación JAX (`evidence.json:564-590`: ángulos finales de 16-18°, tensión de matriz de
  107,9 MPa contra 7,9 MPa de resistencia; el paper lo reconoce en main.tex:256). Lean certifica la consistencia
  algebraica de lo propuesto, no que lo propuesto sea correcto.

## 6. Banderas rojas

1. **El titular girasol→bambú no usa al girasol**: la razón 2,46 es independiente de Θ_A y compara dos ángulos
   prescritos. El mecanismo de reorientación falló en simulación (comunicado en el cuerpo del paper, no en el
   abstract).
2. **El 97 % es circular por diseño**: los positivos se definen dentro de la criba que encabeza el ranking.
   455 y 15.166 están a ~1 % de lo que da un orden aleatorio.
3. **Los datos de la evaluación principal no están**: 32 mecanismos y 295 objetos, la búsqueda de estados, el
   ranking, el bootstrap, la enumeración de cadenas, los logs de corridas y los `.inp` de FEM. El repo se
   **podó** el 1-dic (`f0ff19f`: −80 mil líneas, se borraron 14 casos y la carpeta `tests/`) y la versión
   anterior tampoco tenía los 32.
4. **El recuento de teoremas está inflado**: 71 % son dimensiones constantes o `rfl`, hay 2 enunciados `True` y
   5 que son literales del tipo `(2:ℝ) ≠ 0`. "246 theorems" funciona como métrica de marketing.
5. **"Category-theoretic models"** son funciones sobre registros con leyes por `rfl`, o conjunciones de *guards*
   en `RelCat`. La categoría con contenido (`Dyn`) no se usa en ningún ejemplo.
6. **Proof reuse ×27**: es combinatoria de conteo. La aceptación del 100 % es tautológica (encadenar
   implicaciones) y en cada unión el dominio se asume como hipótesis.
7. **Hipótesis de filo de navaja**: dos igualdades entre constantes del material, satisfechas exactamente por
   un testigo racional fabricado a medida. Un material real no las cumpliría.
8. **Independencia entre referencia y candidata**: es procedimental (se ocultan fórmulas), no epistémica, porque
   ambas las escribe el mismo LLM a partir de los mismos PDF.
9. **No pude compilar**: "compila" descansa en registros JSON del propio repo. Hay mezcla de `le_div_iff₀` y
   `lt_div_iff` en `radial_certificate.lean:143,153` que conviene revisar contra Mathlib v4.12 (no confirmado).
10. **Lo positivo**: la auditoría de axiomas, los enunciados congelados, los controles negativos, los testigos de
   no vacuidad y que el abstract dice "between prescribed orientations". Las limitaciones están reconocidas en
   `evidence.json` y en el SI.
