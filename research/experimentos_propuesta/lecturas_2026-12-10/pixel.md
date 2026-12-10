# Pixel (`Summer110622/Pixel`): auditoría y relación con la línea del Sudoku

10/12/2026. Repo leído en el commit `9c9b829`. Verificación propia sin torch en `scripts/pixel/pixel_verif.py` (salida en `scripts/pixel/pixel_verif_salida.txt`, se corre con `python3 -I`). No se ejecutó código del repo ni se compiló `formal/`.

## 0. En cinco líneas

- Es un transformer causal chico que lee 3 bytes por posición y los predice con tres cabezas de 256 clases. Los números del paper y del README cuadran con los JSON, y estos con una corrida de CI que existe.
- Lo que no dicen: el piso de Bayes de la tarea es **0,200 bits/byte**. Byte (0,220) y BPE (0,211) ya están en el piso, así que la comparación sólo mide cuánto le sobra a RGB.
- Hay tres factores confundidos: la entrada de RGB es un escalar por byte y no una tabla de embeddings; el cómputo por oración difiere 3,5×; y la copia del sufijo queda desalineada respecto de las tripletas.
- Con el Sudoku hay un vínculo real, pero acotado: la penalidad de predecir en paralelo es exactamente la correlación total (8,41 bits por oración). Y la misma copia, sin incertidumbre, cuesta distinto según la representación. Lo demás es analogía.
- El Lean es un conteo de cardinales sin contenido. Hay señales fuertes de que el repo lo generó un agente.

## 1. Qué hace realmente

**Codec.** Toma los bytes UTF-8, los rellena con ceros hasta un múltiplo de 3 y los agrupa en tripletas (`pixel/encoding.py:12-16`). No comprime nada. Sin la longitud, `"A"` y `"A\0"` dan los mismos píxeles (verificado en `pixel_verif_salida.txt` §1). "RGB" es sólo un nombre: no hay procesamiento visual.

**Entrada.** `nn.Linear(3, h)` se aplica a los bytes llevados a [−1, 1] (`modeling_pixel.py:82,134`). Cada byte entra como una **intensidad escalar**: `'c'` y `'d'` difieren en 0,0078. Las líneas de base, en cambio, usan `nn.Embedding` (`experiments/compare_training.py:29`).

**Salida.** Tres cabezas de 256 clases. La de verde recibe `h + E_r[R]` y la de azul `h + E_r[R] + E_g[G]` (`modeling_pixel.py:153-158`). Entonces `logit_G = W_g·h + W_g·E_r[R]`: el condicionamiento es **aditivo**, un producto de expertos con una tabla de rango ≤ h que no depende del contexto. Es un "decodificador local" degenerado frente al de MEGABYTE, que es un transformer chico.

**Generación.** `_draw_pixel` hace **un solo pase del transformer por tripleta** (`modeling_pixel.py:211`) y luego tres pasos baratos: cabeza R, búsqueda en tabla, cabeza G, búsqueda, cabeza B (`:213-217`). No hay caché KV.

- La cadena de decisiones sigue teniendo N bytes, porque G depende del R muestreado.
- Lo que baja a N/3 son los pases caros. Dos de cada tres eslabones se vuelven baratos.

**Historia, según `git log -p`.**
- **8/12** (`103e8f5`…`a9c0a1a`): cabezas independientes. La pérdida es una entropía cruzada sobre los tres canales y la generación muestrea los tres a la vez (`a9c0a1a:pixel/modeling_pixel.py:35-38,47`). El paper describe esta versión (`paper/pixel.tex:35-39`).
- **10/12, `25bf1a9`–`7b68fc4`**: se agregan `condition_r/g`, pero el entrenamiento condiciona en los canales del píxel **actual** t, que ya están en la entrada (`7b68fc4:pixel/modeling_pixel.py:110-113`), mientras el generador condiciona en el objetivo t+1. El README de ese commit lo admite. Resultado: 0,657 bits/byte, 12,5 % de sufijos.
- **`c6e582d`**: lo corrige. Condiciona en `labels[:,1:]` (`modeling_pixel.py:177-180`). Resultado: 0,412 y 41,1 %.

## 2. Auditoría de los resultados

### 2.1 Los números cuadran

| Fuente | RGB (bits/byte, sufijo) | Byte | BPE | JSON |
|---|---|---|---|---|
| Paper (8/12, paralelo) | 0,752 · 21,4 % (15/19/7) | 0,222 · 100 % | 0,210 · 100 % | `training_comparison.json` ✓ |
| README, revisión intermedia | 0,657 · 12,5 % (13/0/11) | — | — | `7b68fc4:…/conditional_rgb_benchmark.json` ✓ |
| README (10/12, condicional) | 0,412 · 41,1 % (3/36/40) | 0,220 · 100 % | 0,211 · 100 % | `conditional_rgb_comparison.json` ✓ |

- Las corridas RGB de `conditional_rgb_benchmark.json` coinciden con las de la comparación hasta ~5e-8.
- La corrida de Actions `48540745136` existe y salió *success* sobre `153e8b9` (consultado con la API de GitHub).
- Mi reimplementación reproduce la partición exacta: la línea de base por posición da 1,1537 bits/byte, igual que `heldout_metrics.json`. También reproduce exactamente los conteos de parámetros de las dos versiones: 150.528/150.644/150.515 y 118.272/118.132/118.261.

**El paper quedó desactualizado.** Está fijado al snapshot `96b6df6` (`pixel.tex:12`) y la ablación que propone en `pixel.tex:106` es justamente la que se hizo el 10/12, pero no la reporta. Además el `.tex` se editó en `7b68fc4` sin recompilar: el PDF es de `b059b0c` y todavía trae la figura que el `.tex` ya sacó.

### 2.2 Lo que falta: el piso

Cada oración tiene 9 bits de incertidumbre: color, animal y objeto, 8 opciones cada uno; lo demás es plantilla o copia. Eso da un piso de **9/45 = 0,200 bits/byte**. Calculé además el piso de Bayes de cada factorización, con el modelo que generaliza (uniforme sobre las 512 oraciones):

| Factorización | Piso (bits/byte) |
|---|---|
| Cadena (byte, BPE o RGB condicional exacto) | 0,200 |
| RGB con cabezas independientes | **0,387**: la correlación total es 8,41 bits por oración, en los píxeles 2, 4 y 8 (`pixel_verif_salida.txt` §3) |

Lectura:
- **El modelo paralelo (0,752) estaba muy lejos de su propio piso (0,387).** Casi todo su déficit era de aprendizaje, no de factorización.
- **El condicional (0,412) quedó casi en el piso del paralelo.** En el paso 275 las tres semillas dan 0,399, 0,403 y 0,409. Una hipótesis, no verificada: el condicionamiento aditivo apenas se está usando. Se decide descomponiendo la pérdida por píxel.

### 2.3 ¿Es justa la comparación con parámetros igualados?

**Iguales:** las oraciones, los minilotes (`compare_training.py:209-212`), las 300 actualizaciones, los bytes puntuados 4–48 (`:72-78`) y los parámetros (±0,086 %).

**Distintos:**
- **Cómputo por oración.** Con los anchos de FFN 128/314/280 da 1,87 M MAC en RGB, 2,95 M en BPE y 6,52 M en byte (3,5× más que RGB).
- **Posiciones:** 16, 23 y 48.
- **Pases secuenciales para el sufijo:** 2, 3 y 6.
- **Codificación de entrada:** escalar contra tabla. El paper lo admite (`pixel.tex:104`); el README no.
- **Uso de los parámetros:** RGB gasta 82 mil de sus 150 mil en cabezas y tablas de condicionamiento.
- **Convergencia:** ninguno convergió de manera comparable. Byte y BPE llegan al 100 % del sufijo en los pasos 125–200 y no vuelven a bajar. RGB oscila: en la semilla 7 el sufijo pasa por 17, 23, 16, 20 y 3; la media es 18,8 % en el paso 250 y 41,1 % en el 300. El 0,752 del paper también depende de un pico final de la semilla 27 (0,681 → 0,898); en el paso 275 la media era 0,675.

**Un indicio de que la entrada escalar es un cuello de botella.** La versión intermedia mal condicionada no tenía información nueva y aun así bajó de 0,752 a 0,657. Sólo le agregaba al cabezal una tabla categórica de los bytes actuales. Es evidencia débil, porque la arquitectura también cambió.

### 2.4 ¿Permite concluir algo general?

No.
- Hay una sola plantilla de 48 bytes y la meta es una copia.
- Las "combinaciones no vistas" lo son sólo como tripla: **todo par (color, animal), (animal, objeto) y (color, objeto) del test aparece en el entrenamiento** (64/64 cada uno, §2 del script).
- Un factor estructural que nadie menciona: la copia del animal está **alineada** (desplazamiento 21 ≡ 0 mod 3), pero la del objeto, que es justamente el sufijo evaluado, está **desalineada** (23 ≡ 2 mod 3). En RGB hay que mover canales: px7.B → px15.G y px8.RGB → px15.B, px16.R, px16.G (§5 del script). En byte y en BPE es una copia por cabeza de inducción.
- Nuestro `DECISION.md` ya dejó en NO-GO las tareas sintéticas como ranker (ρ entre −0,24 y 0,21 contra TinyStories).

### 2.5 Lean

`formal/Pixel.lean:13-29` tiene cuatro teoremas:
- `card (Fin 256)³ = 256³ = 16.777.216`;
- `card (Fin n → RGB) = (256³)ⁿ = 2^(24n)`.

Se prueban con `norm_num`, `simp` y `pow_mul`, sin `sorry` ni `axiom`. El workflow `checks`, que corre `lean-action` con caché de Mathlib, salió verde en `9c9b829`. No lo compilé, porque requiere la caché de Mathlib v4.19.

Son triviales y no dicen nada del modelo, de la pérdida ni del codec. El propio docstring lo reconoce (`:3-7`). La única propiedad formal con contenido, la ida y vuelta `decode ∘ encode = id` con la longitud, no está.

## 3. Relación con el Sudoku

**H1. "Empaquetar reduce la profundidad nominal": real a medias.**
- Lo que baja es la cantidad de **pases caros** (N/3), no el largo de la cadena de dependencias, que sigue siendo N.
- Es una redistribución del trabajo entre eslabones. Entra en el problema (b) en sentido amplio, pero sin la obstrucción del Sudoku: la regla de la cadena permite que un decodificador local barato sea exacto, y el costo aparece como capacidad de ese decodificador.
- El comparador relevante es **BPE**: baja las posiciones 2,1× (48 → 23, cada palabra un token, verificado) sin perder nada. Fusiona tramos sin ramificación, lo mismo que la compresión de cadenas unarias de S4. En los dos casos la ganancia está acotada por cuánto de la cadena no ramifica.
- RGB corta a ciegas y lo paga. La lección para E4: un cambio de representación ayuda si está **alineado con la estructura de dependencias**; un agrupamiento que la ignora no.

**Vínculo real con (a) + (d).** Es la copia desalineada. Con el prefijo, el sufijo tiene **0 bits** de incertidumbre, pero en byte y BPE la operación es primitiva y en RGB exige mover canales. Es la misma información con distinto costo de cómputo según la representación. El enunciado es el mismo que el nuestro, sobre otro objeto: no hay DD ni rondas.

**H2. "Predecir en paralelo variables dependientes falla."**
- *La parte real es un teorema:* el mejor predictor de producto de marginales pierde exactamente la correlación total, KL(p‖∏p_c) = TC. Acá son 8,41 bits por oración. Es el "no hay almuerzo gratis" (c) en su forma **estadística**.
- *Lo que no sostiene la hipótesis:*
  - el paralelo estaba a 0,37 bits/byte de su piso;
  - el salto de 0,752 a 0,412 mezcla +28 % de parámetros, el cambio de arquitectura y una versión intermedia que mejoró sin la dependencia;
  - el sufijo es determinista dado el prefijo (TC = 0 ahí), así que las cabezas paralelas no explican que falle.
- *Frente a S5a:* S5a trata de dependencia **computacional** con H = 0: colores forzados, y el obstáculo es propagar. En DD, los nodos que se fijan en una misma ronda están determinados por el estado anterior, tienen TC = 0 entre sí y por eso pueden decidirse en paralelo. El análogo de Pixel en el Sudoku es el **proposer** que adivina varios colores no forzados a la vez (E0b/E2), no S5a. Con S5a la relación es sólo analogía.
- Tampoco es (b) en miniatura. La corrección no le agregó profundidad al modelo caro: le agregó una cadena local barata, como la decodificación jerárquica de MEGABYTE.

**H3. NAS y Lean.**
- Pixel es una instancia pobre de una familia conocida: MEGABYTE, BLT con parches por entropía, predicción multi-token, traducción no autorregresiva (su "problema de multimodalidad" es exactamente lo que pasa con las cabezas paralelas) y decodificación especulativa.
- Toca la pregunta del jefe (bajar pasos secuenciales caros), pero no aporta nada nuevo ni ordena arquitecturas. El veredicto de §3.6 queda igual.
- Lean: sin relación de fondo. Es el patrón de "Lean decorativo"; lo útil sería certificar una vez el codec y el evaluador de la regla de la cadena (`benchmark_conditional_rgb.py:32-42`, que hoy lo chequea numéricamente con tolerancia 1e-5), en línea con S5.

**Lo que no tiene que ver:** no hay razonamiento, transición de fase, dureza por instancia ni pistas. El "color" es cosmético y el modelo es de juguete.

## 4. Ideas nuevas

**P1. Pisos de Bayes por factorización, como filtro previo a NAS.**
- *Qué:* en tareas sintéticas de distribución conocida, calcular el piso exacto de cada factorización (cadena, parche independiente, condicional aditivo) antes de entrenar, y medir cada modelo contra el suyo.
- *Cómo:* `pixel_verif.py` §3 ya lo hace en segundos para Pixel.
- *Qué decide:* si el modelo está en su piso, conviene buscar factorización; si está lejos, codificación u optimización. Para el Sudoku hay que hacerlo con la medida "forzado en r rondas" y no con Shannon, porque H = 0 (S3).

**P2. Copia con desplazamiento mod 3: el costo de un paso con H = 0 según la representación.**
- *Qué:* rellenar la plantilla con 0, 1 o 2 bytes para que el desplazamiento de la copia sea ≡ 0, 1 o 2, y entrenar RGB y byte.
- *Cómo:* medir la precisión del sufijo y la pérdida por byte en cada desplazamiento, con 3 semillas, en CPU y en menos de una hora.
- *Qué decide:* si RGB acierta casi siempre con desplazamiento 0, falla con 1 y 2, y byte no cambia, tenemos un ejemplo limpio de (d) con la información fija. Antes incluso, se puede comparar la pérdida del segundo animal (copia alineada) con la del segundo objeto (desalineada), que ya está dentro de su tarea.
- *Para nosotros:* es la plantilla de E4 (¿cambia T al reescribir el Sudoku como hipergrafo?).

**P3. La decodificación especulativa como segundo dominio para E0b.**
- *Qué:* en un LM, verificar k tokens propuestos cuesta un pase, y un error se detecta en el acto. La profundidad neta es ≈ T/E[aceptados], con E[aceptados] = (1−α^{k+1})/(1−α).
- *Contraste:* en el Sudoku un error puede tardar hasta 342 rondas en detectarse (S5e).
- *Cómo:* recalcular e* con los datos de S5e, modelando la latencia de detección.
- *Qué decide:* si lo que domina e* es la **no localidad del verificador** o la precisión del proposer. Si es lo primero, mejorar el proposer (E2) no alcanza.

## 5. Banderas rojas

1. **Generado por un agente, casi seguro.**
   - La rama se llama `codex/pixel-core-refactor-2026-12`.
   - Hay 16 commits en ~1 minuto, uno por archivo y con mensajes repetidos (`fb851dc`…`48f7f57`).
   - El repo, el paper, el Lean y la comparación se hicieron en ~40 minutos el 8/12 (17:59–18:35). El PR #4, que incluye un commit de +1.137 líneas, tomó 40 minutos.
   - Hay una rama JEPA sin resultados, con todos sus commits en ~1 minuto (`ac5713d`…`2cc9b7a`).
   - El código es muy pulido (validaciones, tests, un cargador de checkpoints legados de 135 líneas sin checkpoints publicados) alrededor de un experimento débil.
2. **"Teorema de capacidad"** con formalización en Lean para un conteo de cardinales.
3. **Cifras titulares tomadas del último checkpoint**, en curvas muy volátiles (sufijo 18,8 % → 41,1 % entre los pasos 250 y 300).
4. **No se reporta el piso de 0,200**, y "parámetros igualados" esconde 3,5× de cómputo y una entrada distinta.
5. **"Combinaciones no vistas"**, cuando todos los pares están vistos.
6. **Paper desactualizado y PDF desincronizado** con el `.tex`.
7. **88 estrellas en 2 días** para este contenido. No pude verificar su origen.

En su favor: el texto es prudente y explicita sus límites (`README.md:82,96-102`; `pixel.tex:104-108`). La inflación está en el encuadre ("framework", "RGB pixel-color LM", compatibilidad con HF), no en las frases.
