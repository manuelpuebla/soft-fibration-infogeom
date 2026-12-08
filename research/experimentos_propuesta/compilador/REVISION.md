# Revisión adversarial del piloto "compilador verificado de leyes de estado"

Fecha: 8-dic-2026. Objeto: `INFORME.md` (veredicto del agente: **GO CON CAMBIOS**) y el código de esta carpeta. Mandato: falsar, no confirmar.

Entorno: Apple M1 compartida con otro piloto pesado. `venv_np2` (Python 3.14.3, torch 2.15.0, NumPy 2.5.5), `OMP_NUM_THREADS=2`, `torch.set_num_threads(2)`. No modifiqué ningún archivo del agente: mis scripts están en `revision/` y reutilizan `derivador.py` y `familias.py` por import o con `runpy`.

Cómputo usado: unos 3 minutos de CPU en total.
- **Memoria**: dos picos pasaron el tope de 3 GB.
  - `rep_cost.py` llegó a 3.17 GiB de RSS durante el scan denso con d = 128.
  - La compilación Lean con Mathlib completo (`lake env lean --stdin`) llegó a 5.0 GB de RSS, en su mayoría `.olean` mapeados desde archivo.
  - Ninguno de los dos se repitió.
- **MPS**: no lo corrí, para no competir por la GPU.

---

## 0. Veredicto en una línea

**El GO CON CAMBIOS no se sigue de la evidencia tal como está escrito.** Las cuatro razones que da el informe para "no es NO-GO" (§5) caen o no dicen nada sobre el programa (§3). Lo que sí deja el piloto es un hueco angosto (numérica y certificación de formas por chunks) que justifica **una etapa 0 de 3 semanas con compuertas de parada**. No justifica comprometer ahora 2 personas × 6 meses y 300–800 H100-h. Mi veredicto: **GO CON CAMBIOS mayores**, que equivale a NO-GO al programa tal como está presupuestado y a GO a la etapa 0 (§5).

---

## 1. Números reproducidos (informe contra mi corrida)

### 1.1 Equivalencia (subconjunto: 6 de 13 leyes, las 270 corridas de esas leyes)

Comando: `revision/rep_equiv.py`. Ejecuta `run_equiv.py` sin cambios, con `FAMILIAS` reducido en memoria. Pico de RSS: 1.35 GB; 22 s.

| Ley | fp64 informe / mío | fp32 (seq) informe / mío | bf16e (seq) informe / mío |
|---|---|---|---|
| escalar (SSD) | 8.9e-16 / 8.88e-16 | 4.0e-7 (1.8e-7) / 4.01e-7 (1.80e-7) | 4.5e-3 (3.8e-3) / 4.47e-3 (3.81e-3) |
| DeltaNet β∈(0,2) | 3.6e-15 / 3.63e-15 | 5.7e-7 (3.8e-7) / 5.68e-7 (3.78e-7) | 6.6e-3 (5.7e-3) / 6.61e-3 (5.75e-3) |
| KDA | 9.2e-16 / 9.23e-16 | 3.7e-7 (1.8e-7) / 3.65e-7 (1.82e-7) | 6.3e-3 (4.4e-3) / 6.32e-3 (4.40e-3) |
| DeltaProduct n_h=2 | 3.8e-15 / 3.80e-15 | 7.6e-7 (4.6e-7) / 7.56e-7 (4.56e-7) | 5.4e-3 (4.2e-3) / 5.45e-3 (4.15e-3) |
| DPLR (RWKV-7) | 9.1e-16 / 9.13e-16 | 3.4e-7 (1.6e-7) / 3.40e-7 (1.64e-7) | 4.4e-3 (3.9e-3) / 4.38e-3 (3.86e-3) |
| rotación+escalar (ℂ) | 2.5e-15 / 2.53e-15 | 7.9e-7 (2.3e-7) / 7.90e-7 (2.34e-7) | 4.9e-3 (4.7e-3) / 4.85e-3 (4.74e-3) |
| **corridas que pasan** | | **270/270** (las mismas filas de `results_equiv.txt`, idénticas) | |

### 1.2 Gradientes

`rep_script.py run_grad.py`: el archivo de salida es **idéntico byte a byte** a `results_grad.txt`. El peor caso es 1.5e-15 (rotación).

### 1.3 Genérico contra "a mano" (CPU; `run_hand.py` sin cambios, 15 pares intercalados)

| Comparación | Informe (rango sobre 4 configuraciones) | Mío |
|---|---|---|
| escalar: genérico / SSD a mano | 0.83–1.06× | 0.81–0.93× |
| DeltaNet: genérico con R9 / a mano | 0.92–1.08× | 0.98–1.09× |
| DeltaNet: genérico sin R9 / a mano | 0.65–0.69× | 0.65–0.73× |
| DeltaProduct: fold / expand | 0.51–0.57× | 0.51–0.63× |

Se reproduce dentro del ruido. Pero el cociente con R9 ≈ 1 no informa nada: ver I1.

### 1.4 Costo con d = 128 (CPU, fp32, L = 2048, C = 64; `revision/rep_cost.py` replica la medición de `run_cost.py`)

| Ley / método | kFLOP/token informe / mío | Memoria informe / mío | t (ms) informe / mío |
|---|---|---|---|
| DeltaNet, secuencial | 131 / 131 | 0.1 / 0.1 MiB | 283 / 150.5 |
| DeltaNet, scan denso | 16 757 / 16 757 | 1024 / 1024 MiB | 732 / 763.6 |
| DeltaNet, chunk R9 | 164 / 164 | 9 / 9 MiB | 12.3 / 5.8 |
| DeltaNet, chunk sin R9 | 262 / 262 | 12 / 12 MiB | 19.6 / 9.6 |
| DeltaNet, a mano | 164 / 164 | n/c | 13.6 / 6.9 |
| escalar, scan denso | 16 757 / 16 757 | 1024 / 1024 MiB | **2101** / 764.1 |
| escalar, chunk | 98 / 98 | 5 / 5 MiB | 16.6 / 3.8 |
| escalar, SSD a mano | 98 / 98 | n/c | 13.6 / 4.6 |
| DeltaProduct, fold | 623 / 623 | 22 / 22 MiB | 34.4 / 23.9 |
| DeltaProduct, expand | 459 / 459 | 20 / 20 MiB | 16.4 / 12.2 |
| DeltaProduct, scan denso | 25 145 / (omitido: memoria) | | 1090 / — |

- **FLOPs y memoria**: idénticos.
- **Tiempos**: no son reproducibles. El scan denso escalar tardó 2101 ms en el informe, contra 732 ms del de DeltaNet, con los mismos FLOPs: es ruido de 3×.
- **Cociente scan/plantilla**: en mi corrida da 132× (DeltaNet) y 201× (escalar), contra el "30–127×" del informe. El número robusto es el de FLOPs, 102–171×.

### 1.5 Lean: **no se reproduce** (ver B1)

`dlr_mul` y `lift`, tal como figuran en el apéndice, **no compilan** con Mathlib completo. El fragmento de chunks escalar sí compila, con axiomas estándar. Detalle en `revision/lean_verificacion.txt`.

### 1.6 Decaimiento

No re-corrí `run_decay.py`. Analicé su CSV y corrí un barrido denso propio (I3).

---

## 2. Hallazgos

### BLOQUEANTES

**B1. La evidencia Lean [L] es nula: la herramienta "aprueba" teoremas falsos, y 2 de los 3 fragmentos no compilan.**

- **La herramienta no verifica con `import Mathlib`.** Con `import Mathlib` completo, `lean_run_code` devuelve `{"success":true,"diagnostics":[]}` incluso para `theorem falso : (1:ℕ) = 2 := by simp` y para un `#guard_msgs` con mensaje falso.
  - Sin Mathlib detecta el error y muestra `#print axioms`: `'falso2' depends on axioms: [sorryAx]`.
  - Con un import puntual (`Mathlib.Data.Matrix.Basic`) también detecta el error.
  - El síntoma estaba en el informe (INFORME.md:239: "La herramienta no muestra la salida de `#print axioms`") y no se investigó.
- **Los fragmentos fallan.** Con Mathlib completo por `stdin` (proyecto `SuperTensor-lean`, Lean v4.26.0, sin crear archivos `.lean`), `dlr_mul` y `lift` dan `error: unsolved goals`.
  - Con imports puntuales: `'dlr_mul' depends on axioms: [propext, sorryAx, …]`.
  - Causa: con `open Matrix`, `mul_sub`/`sub_mul` resuelven al lema raíz, que exige un anillo (matrices cuadradas), y los productos U·Wᵀ son rectangulares.
- **Reparación**, con los mismos enunciados: `Matrix.sub_mul`, `Matrix.mul_sub` y `Pi.mul_def`. Después de eso, los dos teoremas dependen sólo de `[propext, Classical.choice, Quot.sound]`.
- **Fragmento 2** (`chunk_form`, `chunkStates_eq`, `chunkwise_eq_recurrent`): compila sin cambios, con axiomas estándar.
- **Por qué es bloqueante.** La matemática es fácil y quedó reparada. Pero la etapa B del programa usa como métrica "ausencia de `sorry`; `#print axioms`", medida con un instrumento que aprueba `1 = 2`. En un programa cuyo diferencial es "verificado", el canal de verificación tiene que tener un **control negativo obligatorio**: un teorema falso debe fallar en cada corrida. Las marcas [L] del informe hay que retirarlas o corregirlas antes de circularlo.

**B2. La plantilla devuelve NaN en silencio para leyes que el canonicalizador acepta, y el teorema Lean certifica otro algoritmo.**

Corrí `revision/adversarial.py` (A1–A4). En todos los casos el secuencial en la misma precisión da error ≤ 2.3e-7.

| Caso (no probado por el piloto) | Resultado de la plantilla |
|---|---|
| A2: compuerta exactamente 0 (reset) en escalar, GDN y GLA | **61–62 % de salidas no finitas, en fp64 y fp32, con la bajada factorizada y también con la "estable" (pares/segsum)** |
| A3: compuerta e^-120 (representable en fp64, 0 en fp32) | fp64: 1e-14, bien; fp32: 61–62 % no finitas |
| A4: autovalores negativos en la compuerta, a ∈ (−1,1) (escalar, GDN, GLA, KDA) | **99–100 % no finitas en fp64 y fp32, con todas las bajadas** |
| A1: L = 1000, C = 64 (L no es múltiplo de C) | `AssertionError (1000, 64)` (derivador.py:490) |

- **Causa**: la plantilla calcula `lg = torch.log(can.D)` (derivador.py:498) y convierte los productos en exp de diferencias de logaritmos (derivador.py:458, 464, 468). Eso exige D > 0 estricto. Ni el IR ni el canonicalizador registran esa condición, y no se lanza `NotInClass`: sale NaN.
- **Contradice dos afirmaciones del informe**:
  - "La bajada por pares y la máscara segsum no fallan nunca" (INFORME.md:178);
  - "la numérica es tan buena como la del secuencial", que es la razón 2 de "por qué no es NO-GO" (INFORME.md:297).
- **Choque con Lean.** `chunkwise_eq_recurrent` vale sobre cualquier `CommRing` usando ∏, así que vale para a = 0 y para a < 0. El código ejecuta otro algoritmo (log-espacio) que falla exactamente ahí. "Certificar las plantillas" no significa nada mientras el enunciado no sea el del algoritmo ejecutado, con sus condiciones laterales.
- **Plausibilidad de los casos**:
  - a ∈ (−1,1) es la extensión "autovalores negativos" de Mamba/GLA, la misma idea que el piloto sí probó para DeltaNet (β∈(0,2)).
  - FLA recibe las compuertas en log-espacio, así que no tiene el problema de a = 0 ni el de underflow.

### IMPORTANTES

**I1. "La especialización automática alcanza a los kernels a mano" (0.83–1.08×) es una tautología.**

- **Qué medí (A8).** Con `TorchDispatchMode` registré las llamadas a matmul y `solve_triangular`:
  - `chunk_generic` con R9 sobre DeltaNet y `deltanet_hand` hacen **las mismas 36 llamadas, con las mismas formas** (ninguna diferencia en el multiconjunto);
  - la salida es **idéntica bit a bit** (|o_g − o_h|max = 0.0).
- **Qué significa.** R9 reescribe la plantilla hasta el algoritmo de Yang et al. 2024 que el propio agente escribió "a mano" (derivador.py:685–707). El cociente ≈ 1 es el mismo programa medido dos veces. No dice nada sobre H100, ni contra FLA, ni sobre si la "especialización" vale algo.
- **El ×1.5 "de R9"** compara la plantilla contra una versión deliberadamente sin especializar.
- **La predicción de C2** ("el piloto predice 1.4–2.0×") supone que esa versión sin especializar equivale al DPLR genérico de FLA, y eso nadie lo midió.

**I2. Los casos difíciles del sistema UT superan las tolerancias pre-registradas (A5).**

Ley: DeltaNet con β ≈ 2 y claves correlacionadas (k₀ + 0.05·ruido). Error global, plantilla contra secuencial en la misma precisión:

| d_k, C | fp32 (tol 1e-5) | bf16e (tol 2e-2) |
|---|---|---|
| 64, 64, β = 2 | **1.6e-5** / 1.8e-6 (×9.1) | **6.8e-2** / 1.8e-2 (×3.8) |
| 64, 64, β ∈ U(1.9, 2) | 8.3e-6 / 1.1e-6 (×7.9) | **4.1e-2** / 7.8e-3 (×5.2) |
| 64, 128, β = 2 | **3.2e-5** / 1.8e-6 (×17.9) | **4.6e-2** / 1.8e-2 |
| 16, 128, β = 2 | **3.8e-5** / 3.6e-6 (×10.7) | 9.0e-2 / 7.3e-2 |

- **El secuencial pasa donde la plantilla falla.** Por ejemplo, en bf16e con d_k = 64, C = 64 y β ∈ (1.9, 2), el secuencial da 7.8e-3 y la plantilla 4.1e-2.
- **No es condicionamiento de (I+M)⁻¹**: su máximo es ≤ 2. Parece cancelación en los pseudo-valores V − W·Sᵀ.
- **Es una propiedad del algoritmo WY/UT, no un bug de la plantilla**: el kernel a mano ejecuta las mismas operaciones (I1).
- **Qué falsa.** El "1×–3.5× del error del secuencial" (INFORME.md:170) vale sólo para la distribución de prueba benigna: β = sigmoid ∈ (0,1) (×2 en la variante), claves aleatorias normalizadas y λ = 0.2 (familias.py:13–31). "540/540" es cierto sobre esa distribución y nada más.

**I3. La predicción "429/432" no discrimina.**

Analicé `results_decay.csv` e hice un barrido denso (A6).

- **Composición de las 432.**
  - 270 son de bajadas estables, con predicción trivial ("no falla"): 270/270.
  - Las 162 factorizadas son en realidad **54 pruebas independientes**: las 3 leyes diagonales comparten α (`seed=7`, run_decay.py:33) y dan el mismo Λ_max y el mismo veredicto en 54 de 54 celdas.
  - fp32 y bf16e se comportan igual: el exp se calcula en fp32 antes de redondear.
- **La grilla no tiene puntos cerca del umbral.**
  - fp32: nada entre Λ = 78.9 y 95.0, alrededor de 88.7.
  - fp16: el punto más cercano por encima del umbral, 11.88, **se predijo mal** (las 3 "no acertadas" son ese único punto repetido 3 veces). Cerca del margen el predictor acertó 0 de 1 casos independientes.
- **No es circular** en el sentido de "calibrado sobre los mismos datos": 88.72 = ln(máx. fp32) sale de primeros principios. **Pero en fp32 es una tautología.**
  - El código calcula `torch.exp(-LX)` antes de multiplicar por la clave (derivador.py:464). La "predicción" dice entonces que exp(x) desborda si x > 88.72.
  - El barrido denso lo confirma: el umbral es exactamente 88.6 < Λ ≤ 88.8 para c = |k₀| ∈ {1, 0.125, 0.01}.
  - Por eso la "explicación a posteriori" del informe (INFORME.md:183, "lo que desborda es |k_i|·e^Λ") **es falsa en fp32**.
- **En fp16e el umbral depende de los datos.** Falla desde Λ = 11.5 con c = 1, desde 14 con c = 0.125 y desde 16 con c = 0.01. El predictor 11.09 acierta 9 de 14 con c = 0.01. Además, el error crece 10× antes de fallar (5e-4 → 5e-3 con c = 1), así que no es plano.

**I4. La "derivación" es instanciar una plantilla DPLR escrita a mano, y el 9/13 tiene un denominador elegido.**

- **Lo que es genérico es genuino.** `canonicalize` despacha por tipo de átomo, no por nombre de ley, y cada ley ocupa 1 a 3 líneas (familias.py:41–65). En ese sentido "sin código propio" es cierto.
- **Pero lo que hace el trabajo es la plantilla** (derivador.py:479–554), que el agente escribió una vez con la idea WY/UT. Es la misma forma que `fla/ops/generalized_delta_rule/{dplr,iplr}`, que ya existe (el agente lo admite).
- **"9 de 13" no mide cobertura.** Dice que 9 leyes elegidas son instancias DPLR, cosa conocida.
  - En estructura son 7 casos: DeltaNet y DeltaNet β∈(0,2) son la misma ley.
  - La "combinación nueva" (Gated DeltaProduct diag) es DPLR por R4 y correría igual con el DPLR de FLA y expansión temporal.
  - Las 4 leyes difíciles se agregaron para marcar el borde.
- **R8 y R6 codifican identidades que los papers respectivos ya escriben.** R8: exp(−c kkᵀ) = I − ((1 − e^{−c‖k‖²})/‖k‖²) kkᵀ. R6: SSM complejo ≡ rotación.
- **Dos especificaciones no se contrastaron con su paper**: KDA ("de memoria") y EFLA ("no verificada").
- **Conclusión**: no hay evidencia de que el sistema derive algo que no se supiera al escribir la regla. El agente lo reconoce en INFORME.md:96–99, pero el resumen (INFORME.md:22–25) lo presenta como cobertura.

**I5. Novedad: el reencuadre sobrevive sólo en parte (detalle en §4).**

- **FlexLinearAttention (ICLR 2026)** ya compila variantes de atención lineal a kernels Triton por chunks.
  - Iguala a FLA en Gated DeltaNet forward en H100.
  - Elige automáticamente el esquema paralelo.
  - Pide al usuario las tres fases por chunk: no deriva la forma.
- **Mirage** ya verifica equivalencias de programas tensoriales con pruebas aleatorias sobre cuerpos finitos. Eso es el "plan B Schwartz–Zippel" de la etapa B.
- **Verificación de kernels GPU en Lean**: es un área activa en 2026 (ver §4).

### MENORES

- **M1. El segsum "estable" del piloto es el ingenuo.**
  - Calcula seg = Λ_t − Λ_s restando sumas acumuladas (derivador.py:458 y 468 para la bajada por pares). La referencia mínima de SSD distingue `segsum_unstable` ("Naive segment sum calculation") de `segsum` ("More stable segment sum calculation").
  - Medido (`revision/segsum_estable.py`, escalar, C = 64, fp32): con λ = 3, piloto 2.7e-6, segsum estable 3.1e-7, secuencial 1.5e-7. Con λ = 8: 3.4e-6, 3.7e-7 y 1.7e-7.
  - "El error es plano en todo el barrido" (INFORME.md:184) vale en bf16 y fp16, donde domina el redondeo. En fp32 el propio `results_decay.txt` muestra que crece de 2.9e-7 a 4.9e-6 (×17).
  - En el sentido opuesto, esto apoya la tesis del agente de que la numérica no es ecuacional: el piloto no enumeró ni la opción correcta.
- **M2. R9 se dispara por identidad de objeto Python**, no por igualdad simbólica: `id(at.w)` y `id(wr.k)` (derivador.py:280, 384, 431). Con `K = k.clone()`, `W = k * 1.0` o `K = k/‖k‖` (con k ya normalizada), R9 no se dispara (A7) y se cae al camino 0.65–0.73×. Un compilador real necesita un IR de términos con *hash-consing* o e-graph.
- **M3. Métrica y tolerancias.**
  - El error normalizado por el máximo global esconde errores por posición entre 10 y 30 veces mayores en bf16e: 4–13 % por posición contra 0.4–0.6 % global (A9). Le pasa lo mismo al secuencial, así que la comparación se mantiene, pero 2e-2 es laxo sobre la métrica global.
  - El margen de las tolerancias sobre lo observado es ×1000 en fp64, ×20 en fp32 y ×4 en bf16.
  - El "pre-registro" no es verificable: no hay commit, y los archivos se escribieron entre las 08:55 y las 08:57.
- **M4. El test de gradientes aporta poco.**
  - Si dos funciones coinciden idénticamente, sus gradientes por autodiff también.
  - Corre en fp64 con L = 128, d_k = 16 y entradas benignas, sin backward en fp32 ni decaimiento fuerte.
- **M5. Costo.**
  - El scan denso es un hombre de paja: nadie lo propone, y su desventaja es aritmética.
  - Los tiempos absolutos no se reproducen (§1.4). Hay que citar cocientes de FLOPs, no de tiempo.
- **M6. Lean, fragmento 2.**
  - El `example` de no vacuidad es sobre `hseq`, no sobre el teorema. No hace daño: el teorema no tiene hipótesis.
  - La "máscara segsum" no está modelada: el enunciado usa ∏, no exp(Λ_t − Λ_s). Ver B2.

---

## 3. ¿Se sigue el veredicto de la evidencia?

| Razón del informe para "no es NO-GO" (§5) | Estado tras la revisión |
|---|---|
| 1. "La derivación por familia desaparece dentro de DLR" | Cierto, pero es el DPLR genérico de FLA, que ya existe (I4). No es un argumento para invertir. |
| 2. "La numérica es tan buena como la del secuencial" | **Falso fuera de la distribución benigna**: NaN silencioso con compuertas 0, negativas o con underflow (B2); ×8–18 y tolerancias violadas con β ≈ 2 y claves correlacionadas (I2); segsum ingenuo (M1). |
| 3. "La especialización automática alcanza a los kernels a mano" | **Tautológico**: el mismo programa, bit a bit (I1). |
| 4. "La forma por chunks importa frente al scan ingenuo" | Cierto y ya sabido (la evaluación previa estimaba 100–250×). No discrimina nada. |

Las dos razones para "no es GO a secas" son correctas y se quedan cortas:
- FlexLA ya cubre la generación de kernels a velocidad FLA;
- lo no medido (H100, backward, bf16) sigue siendo lo que decide.

Lo que el piloto sí muestra, casi sin proponérselo, es que **la elección numérica es sutil y nadie la automatiza**: dominio de las compuertas, segsum estable o ingenuo, cancelación en UT, umbral de la factorizada dependiente de los datos. Ése es el único hueco con evidencia directa.

---

## 4. Novedad: búsqueda (sólo términos técnicos y títulos)

| Trabajo | Qué hace | Qué le quita al reencuadre |
|---|---|---|
| FLA `generalized_delta_rule/{dplr,iplr}` ([README](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/generalized_delta_rule)) | Kernels genéricos para S_t = S_{t−1}(D_t + a_t b_tᵀ) + v_t k_tᵀ | La plantilla DLR del piloto (ya lo había notado el agente) |
| *FlexLinearAttention: Compiling a Unified Abstraction into Scalable Kernels for Linear Attention* (ICLR 2026; [actas](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d029c97ee0db162c60f2ebc9cb93387e-Abstract-Conference.html); [resumen secundario](https://en.papernotes.org/ICLR2026/llm_efficiency/flexlinearattention_compiling_a_unified_abstraction_into_scalable_kernels_for_li/)) | DSL → Triton por chunks, con fases `chunk_mode`/`decay_mode`/`merge_mode` escritas por el usuario. Reporta 1.01–4.9× sobre FLA en H100 (GDN 23.13 → 22.99 ms). Elige el esquema paralelo según forma y hardware. Sólo forward. Inversa triangular con kernel escrito a mano. | Gran parte de "especializar hasta la velocidad de un kernel dedicado". Le queda al piloto: derivar la forma (FlexLA la pide) y las especializaciones algebraicas tipo R9. |
| *Parallelizing complex scans and reductions* (PLDI 1994; [PDF](https://static.aminer.org/pdf/20170130/pdfs/pldi/ouvrqimgy57rdti1ghtsjn89ovlzqxfk.pdf)) | Paraleliza bucles buscando una forma cerrada para la composición del cuerpo del bucle | "Reglas de cierre" y R7 (scan compacto) son ese programa clásico. "Ampliar la clase por cierre" no es nuevo como método. |
| *Mirage: A Multi-Level Superoptimizer for Tensor Programs* ([arXiv 2405.05751](https://arxiv.org/abs/2405.05751v3)) | Verifica equivalencias con pruebas aleatorias sobre cuerpos finitos (PIT generalizado) | El "plan B Schwartz–Zippel" de la etapa B: hay que reutilizarlo, no presentarlo como aporte |
| *Proving LLM-Generated GPU Kernels Correct and Safe: Floating-Point Verification in Lean and VerCors* ([arXiv 2610.24548](https://arxiv.org/abs/2610.24548)); *Formalizing PTX in Lean to Prove GPU Kernel Correctness* ([arXiv 2611.04447](https://arxiv.org/pdf/2611.04447)); *LARK* ([arXiv 2611.02028](https://arxiv.org/pdf/2611.02028)); TensorLean (sólo fuentes secundarias, [nota](https://www.marktechpost.com/2026/11/21/columbia-certik-tensorlean-formal-verification-gpu-kernels/)) | Verificación en Lean de kernels GPU, incluido FlashAttention, y de bloques sobre punto flotante | "Lean sólo prueba en aritmética exacta" (premisa de la evaluación) ya no es del todo cierto. "Certificar" tiene competencia en el nivel kernel. De los tres arXiv leí sólo el resumen de 2610.24548; los otros dos, sólo el resultado de búsqueda. |
| *Test-time regression: a unifying framework for designing sequence models with associative memory* ([arXiv 2501.12352](https://arxiv.org/abs/2501.12352), JMLR 2026) | Unifica el espacio de diseño en tres elecciones (pesos, clase de regresores, optimizador) | No deriva kernels ni formas por chunks: no ocupa el hueco. Sirve como lenguaje de especificación. |
| *A Unifying Framework for Parallelizing Sequential Models with Linear Dynamical Systems* ([arXiv 2509.21716](https://arxiv.org/abs/2509.21716)); *The Canonical Parallel Form…* ([arXiv 2609.28724](https://arxiv.org/abs/2609.28724)) | Métodos de punto fijo vistos como LDS; paralelización de bucles por dependencias | No tocan formas por chunks de recurrencias lineales. No son arte previo directo. |
| Referencia mínima de SSD, `segsum` contra `segsum_unstable` ([código](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/ssd_minimal.py)) | Variante estable del segsum | M1 |

No encontré ninguna herramienta que **derive** la forma por chunks de una ley arbitraria. La búsqueda extendida lo confirma: las leyes de 2026 siguen derivándose a mano. Ejemplos: *MDN: Parallelizing Stepwise Momentum for Delta Linear Attention* ([2605.05838](https://arxiv.org/pdf/2605.05838)), *Preconditioned DeltaNet* ([2604.21100](https://arxiv.org/html/2604.21100v1)), *Triadic Linear Attention* ([2609.36529](https://arxiv.org/pdf/2609.36529)).

**Qué queda de los cuatro aportes del reencuadre:**

| Aporte | Situación |
|---|---|
| Especializar hasta la velocidad dedicada | En buena parte ocupado (FlexLA, DPLR de FLA). Su valor depende de una medición que nadie hizo: DPLR genérico contra kernels dedicados en H100. |
| Elegir la bajada numérica | **Sobrevive.** Es el más nuevo, pero el piloto no lo hace bien (I3, M1, I2). |
| Certificar las plantillas | Sobrevive angosto. Sin enlace al código ejecutado (B2), no certifica nada útil. |
| Ampliar la clase por reglas de cierre | Programa clásico. Sobrevive como pregunta de investigación, con el "eureka" humano como cuello de botella demostrado. |

---

## 5. Veredicto y cambios al programa

**Veredicto: GO CON CAMBIOS mayores.** Es decir, **NO-GO** a comprometer ahora 2 personas × 6 meses y 300–800 H100-h, y **GO** a una etapa 0 con compuertas.

**Etapa 0 (semanas 1–3; 1 persona; ≤ 20 H100-h). Decide si sigue el resto.**

- **0a. Instrumento Lean.**
  - Compilar con `lake env lean` sobre un Mathlib fijado (o un `lean_run_code` con imports puntuales).
  - Control negativo en cada corrida: un teorema falso tiene que fallar.
  - Capturar la salida de `#print axioms`.
  - Ya dejé reparados R4 y L-lift (`revision/lean_verificacion.txt`).
- **0b. Medición decisiva en H100 (≤ 10 H100-h).**
  - `chunk_dplr_delta_rule` de FLA (genérico) contra los kernels dedicados de FLA (delta rule, gated delta rule, GLA, simple GLA, KDA).
  - Forward + backward, bf16, L ∈ {2k, 8k, 32k}, d = 128, 16 cabezas. Si el código de FlexLA es público, correrlo también.
  - **Compuerta**: si el DPLR genérico rinde ≥ 0.85× del dedicado en ≥ 4 de 5 leyes, se eliminan C1 y C2: la especialización no tiene mercado.
- **0c. Suite numérica adversa contra los kernels de FLA**:
  - compuertas 0, negativas o con underflow;
  - β ≈ 2 con claves correlacionadas;
  - C ≥ d_k;
  - L que no sea múltiplo de C;
  - barridos densos de Λ con magnitudes de clave controladas (`revision/adversarial.py` sirve de base).
  - **Compuerta**: si FLA ya maneja todo, por ejemplo con compuertas en log-espacio y chunking secundario, el ángulo numérico se achica a documentar. Si falla, ése es el objetivo del programa.
- **0d. Arreglar el IR del piloto.**
  - Compuertas en log-espacio, como FLA.
  - Condiciones laterales explícitas: D > 0, y D < 0 por la vía compleja o `NotInClass`.
  - Relleno para L arbitrario.
  - Segsum estable.
  - Igualdad simbólica (no `id()`) para R9.

**Si la etapa 0 pasa (meses 1–6):**

- **B (Lean), con dos condiciones:**
  1. El teorema es el del algoritmo que se ejecuta: log-espacio, condiciones laterales y sistema UT con r ≥ 1.
  2. Hay un enlace al código: extracción, o un chequeo independiente del kernel emitido contra la especificación (PIT tipo Mirage, o un verificador de kernels en Lean).
  - Sin (2), "verificado" es decorativo.
- **Numérica**: un predictor de rango que use magnitudes de los datos (no sólo Λ). Se valida con barridos densos fuera de la grilla de calibración y se pre-registra en un commit con fecha.
- **C1 y C2, sólo si 0b mostró una brecha ≥ 1.2×.**
- **E (prueba a ciegas)**: mantenerla, con al menos una ley fuera de DLR elegida por un tercero. Candidatos con derivación a mano publicada: momentum delta (2605.05838), DeltaNet precondicionado (2604.21100), atención lineal triádica (2609.36529).
- **Eliminar F** (mapa de Pareto, 200–500 H100-h). Reintroduce el problema de fidelidad del embudo que la evaluación previa marcó como cuello de botella, y no prueba nada del compilador.

**Costo revisado:**

| Fase | Personas | H100-h |
|---|---|---|
| Etapa 0 | 1 persona × 3 semanas | ≤ 20 |
| Resto, si pasa la etapa 0 | 1 persona fija; una 2.ª sólo si 0b o 0c dan una compuerta positiva para kernels | 60–250 (C sólo si se habilita; E ~50; sin F) |
| **Techo total** | **≤ 1.5–2 personas × 6 meses** | **≤ 270**, contra 300–800 |

---

## 6. Reproducir esta revisión

```bash
cd /Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/compilador/revision
export OMP_NUM_THREADS=2
PY=/private/tmp/claude-501/s/407049703035/scratchpad/venv_np2/bin/python
$PY rep_equiv.py rep_equiv.csv                 # 6 leyes, 270 corridas, ~22 s, pico 1.35 GB
$PY rep_script.py run_grad.py rep_grad.txt     # ~3 s; diff con ../results_grad.txt = vacío
$PY rep_script.py run_hand.py rep_hand.txt     # ~27 s
$PY rep_cost.py rep_cost.csv                   # ~16 s, pico 3.2 GB (scan denso d=128)
$PY adversarial.py A1 A2 A3 A4 A7 A8           # ~3 s
$PY adversarial.py A5 A6 A9                    # ~6 s
$PY segsum_estable.py                          # ~2 s
```

| Archivo en `revision/` | Contenido |
|---|---|
| `rep_*.{csv,txt}`, `log_rep_*.txt` | Reproducciones (con `/usr/bin/time -l`) |
| `adversarial.py`, `log_adv1.txt`, `log_adv2.txt` | A1–A9 |
| `segsum_estable.py`, `log_segsum.txt` | M1 |
| `lean_verificacion.txt` | Control negativo de la herramienta, salida con Mathlib completo, reparación y axiomas |
