# Compilador verificado de leyes de estado: piloto y programa de experimentos

Fecha: 8-dic-2026. Máquina: Apple M1, CPU con 2 hilos y MPS, sin CUDA ni Triton. Python de `venv_np2` (torch 2.15, NumPy 2.5.5).

**Marcas**

| Marca | Significa |
|---|---|
| **[M]** | medido en esta máquina por los scripts de esta carpeta |
| **[L]** | comprobado con Lean 4 + Mathlib (`lean_run_code`) |
| **[V]** | verificado en la fuente en esta sesión |
| **[R]** | tomado de la evaluación (`../../eval_propuesta/`) |
| **[E]** | estimación propia |
| **[I]** | inferencia |

---

## 0. Resumen

**Pregunta.** ¿Se puede derivar la forma por chunks de una familia de leyes a partir de su descripción algebraica, sin escribirla a mano para cada familia?

**Dentro de la clase "diagonal menos rango bajo" (DLR), sí, y es mecánico** [M].
- Un canonicalizador con 6 reglas de cierre (R1–R5 y R9) y **una sola plantilla por chunks** cubren 9 de las 13 leyes probadas. Cada ley se escribe en 1 a 3 líneas.
- Las 9 incluyen Mamba-2/SSD, GLA, DeltaNet, Gated DeltaNet, KDA, DeltaProduct, RWKV-7 y una combinación nueva que no está en FLA.
- Dos leyes más necesitaron una regla nueva de unas 20 líneas, pero no una plantilla nueva: la exponencial de rango 1 (tipo EFLA) y la rotación (tipo Mamba-3).
- La ley monomial (PD-SSM) necesitó otra regla de cierre y otro *lowering*: un scan compacto, sin forma matricial por chunks de un nivel. *(Corrección del 8-dic, tarde: tiene formas exactas de dos niveles y jerárquicas con GEMM, y ya existe Flash PD-SSM, arXiv:2605.19150; ver `../monoides/CONCLUSIONES.md` §2.)*
- La rotación × Householder no quedó cubierta.

**Numérica** [M].
- Las 540 corridas cubiertas están dentro de la tolerancia pre-registrada en fp64, fp32 y bf16 emulado (CPU). También lo están las 20 combinaciones ley × modo de MPS (fp32 y bf16 nativo).
- Los gradientes por autodiff a través de la plantilla coinciden con los de la recurrencia, con error ≤ 1.5e-15.

**Lo que no es automático** [M]. Lo que decide el costo y la estabilidad:
- la **especialización**: sin la regla R9, la plantilla corre a 0.65–0.69× del kernel a mano; con R9, a 0.83–1.08×;
- la **política de sub-pasos**: en DeltaProduct, "fold" corre a 0.51–0.57× de "expand";
- la **bajada del decaimiento**: la versión factorizada desborda cuando Λ > 88 (fp32/bf16) o Λ > 11 (fp16), mientras que la versión estable cuesta entre 4 y 15 veces más en CPU.

**Hecho que cambia la lectura del hueco** [V]. flash-linear-attention ya tiene kernels **genéricos escritos a mano** para la misma forma canónica (`fla/ops/generalized_delta_rule/{iplr,dplr}`): S_t = S_{t−1}(D_t + a_t b_tᵀ) + v_t k_tᵀ.

**Veredicto: GO CON CAMBIOS.** El valor no está en "derivar la forma por chunks" dentro de DLR, que ya es una plantilla. Está en cuatro cosas:
- especializar automáticamente hasta la velocidad de un kernel dedicado;
- elegir la bajada numérica;
- certificar las plantillas;
- extender la clase con reglas de cierre nuevas.

---

## 1. El piloto

Código: `derivador.py` (motor) y `familias.py` (especificación de cada ley). Convención de estado fila: S ∈ ℝ^{dv×dk}, S_t = S_{t−1} A_t + B_t, o_t = S_t q_t.

### 1.1 Representación algebraica (IR)

| Átomo | Transición | Uso |
|---|---|---|
| `Scal(a)` | a·I | Mamba-2/SSD, compuerta de GDN |
| `Diag(g)` | Diag(g) | GLA, compuerta de KDA |
| `ILR(u,w)` | I − u wᵀ | DeltaNet (u = βk, w = k) |
| `DLR(d,U,W)` | Diag(d) − U Wᵀ | forma canónica; RWKV-7 |
| `ExpR1(c,k)` | exp(−c k kᵀ) | tipo EFLA |
| `Rot(θ)` | rotaciones 2×2 por pares de canales | tipo Mamba-3 |
| `Perm(idx)` | permutación (con `Diag`: monomial) | PD-SSM |

Una ley es una lista de sub-pasos `Step([átomos], Write(v,k))`. DeltaProduct, por ejemplo, son dos sub-pasos. La lectura se hace tras el último sub-paso.

### 1.2 Reglas de reescritura

| Regla | Contenido |
|---|---|
| R1–R3 | Scal, Diag e ILR → DLR |
| **R4** | **Cierre WY**: (D₁−U₁W₁ᵀ)(D₂−U₂W₂ᵀ) = D₁D₂ − [U₁, D₁U₂−U₁(W₁ᵀU₂)]·[D₂W₁, W₂]ᵀ. El rango es aditivo. |
| R5 | Plegado de escritura: (VKᵀ)(D−UWᵀ) = V(DK − W(UᵀK))ᵀ |
| R6 | Realificación: Rot, Scal y Diag constante por pares sobre ℝ^{2m} equivalen a Diag sobre ℂ^m. Sólo vale si todos los átomos son ℂ-lineales. |
| R7 | Cierre monomial: (P₁D₁)(P₂D₂) = (P₁P₂)(P₂ᵀD₁P₂·D₂), y de ahí al scan compacto |
| R8 | exp(−c k kᵀ) = I − ((1−e^{−c‖k‖²})/‖k‖²) k kᵀ |
| **R9** | **Fusión W ≡ K**: cuando la clave de escritura es simbólicamente la misma que W, (I+M)⁻¹M = I − (I+M)⁻¹. Da pseudo-valores V−Z y una sola forma bilineal. |
| **L-lift** | **Levantamiento**: S(D−UWᵀ) + VKᵀ = S·D + [V, −SU][K, W]ᵀ. Z = SU se obtiene de un sistema triangular unitario: la transformada UT, derivada. |
| L-dec | Bajada del decaimiento según la propiedad simbólica de D: identidad → nada; escalar → máscara *segsum* C×C (estable); diagonal → factorizada (matmul, puede desbordar) o por pares (C×C×dk, estable) |

### 1.3 La plantilla única (clase DLR)

Por chunk, con S₀ el estado entrante, γ_t el producto acumulado de D y Λ = log γ:

```
(I + M) Z = Ũ S₀ᵀ + N V                       M[(t),(s)] = U_tᵀ Diag(γ_{t-1}/γ_s) W_s,  s<t
o_t = S₀(γ_t ⊙ q_t) + Σ_{s≤t} (V_s K_sᵀ − Z_s W_sᵀ) Diag(γ_t/γ_s) q_t
S_C = S₀ Diag(γ_C) + Σ_s (V_s K_sᵀ − Z_s W_sᵀ) Diag(γ_C/γ_s)
```

Los casos particulares **no son código aparte**: son ramas simbólicas de esta misma fórmula.
- Con r = 0 desaparece el sistema triangular, y queda la forma de GLA o SSD.
- Si D es la identidad, no hay decaimiento.
- Si D es escalar, el decaimiento es una máscara segsum.
- Si W ≡ K, se aplica R9.

**Para no sobrevender:**
- Esta plantilla la escribí yo, una vez, usando la idea WY/UT conocida. La máquina no la descubrió.
- Lo automático es la instanciación: reglas → forma canónica → ramas de la plantilla.
- Las reglas se diseñaron conociendo estas familias. La única ley fuera de muestra es la combinación "Gated DeltaProduct diag", y es una recombinación.

| Componente (líneas de código sin comentarios, por AST) | LOC |
|---|---|
| Reglas R1–R5, R8, R9 (canonicalizador) | 144 |
| R6 (realificación) | 21 |
| Plantilla DLR por chunks | 98 |
| R7 + scan compacto | 40 |
| **Código por familia** (`familias.py`) | **1–3 por ley** |
| Kernels "a mano" de comparación: SSD y DeltaNet WY/UT | 21 y 22 |

### 1.4 Referencias y *baselines*

- **Referencia de corrección**: `ref_sequential`. Interpreta el IR como matrices densas d×d en fp64 y aplica los sub-pasos uno por uno. Para la exponencial de rango 1 usa `torch.linalg.matrix_exp`, así que no comparte código con las reglas.
- **(a) Secuencial**: `seq_struct` aplica cada átomo factorizado, con O(dv·dk·r) por paso, en un bucle Python.
- **(b) Scan ingenuo**: `scan_dense` es un scan asociativo *work-efficient* sobre los pares (A_t, B_t) densos.
- **A mano**: reimplementaciones propias en PyTorch de SSD (Mamba-2) y de DeltaNet WY/UT (Yang et al. 2024). **No son** los kernels Triton de FLA.
- **bf16e**: emula un tensor core. Los operandos de cada matmul se redondean a bf16 y la acumulación es en fp32. Compuertas, *solve* y estado van en fp32.
- **bf16 en MPS**: es nativo. Matmuls y salidas en bf16.

---

## 2. Resultados

### 2.1 Cobertura: qué hizo el derivador genérico y qué no (la evidencia clave) [M]

| Ley | ¿En FLA? | Ruta | Reglas que dispararon | r / r_w | ¿Caso especial? |
|---|---|---|---|---|---|
| escalar (Mamba-2/SSD) | sí | chunk DLR | R1, L-dec:escalar | 0/1 | no |
| diagonal (GLA) | sí | chunk DLR | R2, L-dec:diagonal | 0/1 | no; la elección de bajada depende de los datos (§2.3) |
| DeltaNet | sí | chunk DLR | R3, L-lift, R9 | 1/1 | no |
| DeltaNet, β∈(0,2) (autovalores negativos) | sí | chunk DLR | R3, L-lift, R9 | 1/1 | no |
| Gated DeltaNet | sí | chunk DLR | R1, R3, R4, L-lift, R9 | 1/1 | no |
| KDA = Diag(α)(I−βkkᵀ) (forma según nuestra lectura de Kimi Linear, de memoria) | sí | chunk DLR | R2, R3, R4, L-lift, R9 | 1/1 | no |
| DeltaProduct n_h=2 | sí | chunk DLR | fold: R3, R4, R5, L-lift; expand: R3, L-lift, R9 | 2/2 o 1/1 | no, pero la **política** cambia el costo 1.8× (§2.4) |
| DPLR (RWKV-7) | sí (dplr) | chunk DLR | L-lift | 1/1 | no |
| **Gated DeltaProduct diag (combinación nueva)** | no | chunk DLR | R2, R3, R4, R5, L-lift (R9 con expand) | 2/2 | **no: salió sin código nuevo** |
| exp rango 1 (tipo EFLA; nuestra lectura, no verificada contra el paper) | — | chunk DLR | **R8**, R3, L-lift, R9 | 1/1 | **regla nueva de átomo** (normalización), no plantilla nueva |
| rotación+escalar (tipo Mamba-3) | — | chunk DLR sobre ℂ | **R6**, R1, R2, R4 | 0/1 | **regla nueva** (cambio de anillo); la misma plantilla corre en complejos |
| monomial (PD-SSM) | no | **scan compacto** | **R7** | — | **regla de cierre nueva + lowering nuevo**. No encontramos forma por chunks **de un nivel** con matmul: los productos por pares de permutaciones distintas no se factorizan. *(8-dic: hay formas exactas de dos niveles y jerárquicas; ver `../monoides/`.)* |
| rotación × Householder (no ℂ-lineal) | — | **NO CUBIERTA** | — | — | haría falta generalizar la ranura D de "diagonal" a "bloques 2×2" (un álgebra cerrada); no implementado |

**Conteo.** 9 de 13 leyes con las reglas base, 2 con una regla de átomo nueva, 1 con un lowering nuevo y 1 sin cubrir.

### 2.2 Equivalencia numérica contra la recurrencia densa en fp64 [M]

Error = max|o − o_ref| / max|o_ref|. Cada celda es el peor caso sobre:
- L ∈ {256, 1024, 2048};
- C ∈ {16, 32, 64};
- las estrategias de bajada y las políticas de sub-pasos.

Configuración: dk = dv = 64, N = 2 cabezas, log-decaimiento por paso ~ U(0, 0.2).

Tolerancias **pre-registradas**: fp64 ≤ 1e-12, fp32 ≤ 1e-5, bf16 ≤ 2e-2. La columna "seq" es el error de la recurrencia secuencial factorizada en la misma precisión, como piso de referencia.

| Ley | fp64 | fp32 (seq) | bf16e (seq) | MPS fp32 | MPS bf16 nativo |
|---|---|---|---|---|---|
| escalar (Mamba-2/SSD) | 8.9e-16 | 4.0e-7 (1.8e-7) | 4.5e-3 (3.8e-3) | 4.0e-7 | 5.9e-3 |
| diagonal (GLA) | 6.8e-16 | 3.2e-7 (2.0e-7) | 4.2e-3 (3.8e-3) | 2.8e-7 | 6.4e-3 |
| DeltaNet | 3.1e-15 | 4.7e-7 (4.4e-7) | 4.5e-3 (4.1e-3) | 4.2e-7 | 6.9e-3 |
| DeltaNet β∈(0,2) | 3.6e-15 | 5.7e-7 (3.8e-7) | 6.6e-3 (5.7e-3) | 4.8e-7 | 8.9e-3 |
| Gated DeltaNet | 1.1e-15 | 5.1e-7 (1.8e-7) | 5.0e-3 (3.4e-3) | 4.2e-7 | 9.3e-3 |
| KDA | 9.2e-16 | 3.7e-7 (1.8e-7) | 6.3e-3 (4.4e-3) | 3.2e-7 | 7.3e-3 |
| DeltaProduct n_h=2 | 3.8e-15 | 7.6e-7 (4.6e-7) | 5.4e-3 (4.2e-3) | 5.3e-7 | 9.5e-3 |
| DPLR (RWKV-7) | 9.1e-16 | 3.4e-7 (1.6e-7) | 4.4e-3 (3.9e-3) | 2.9e-7 | 7.7e-3 |
| Gated DeltaProduct diag (nueva) | 1.2e-15 | 5.5e-7 (1.8e-7) | 4.7e-3 (3.9e-3) | 2.9e-7 | 7.7e-3 |
| exp rango 1 (tipo EFLA) | 9.2e-15 | 5.2e-7 (4.3e-7) | 4.7e-3 (3.9e-3) | 4.2e-7 | 6.8e-3 |
| rotación+escalar (ℂ) | 2.5e-15 | 7.9e-7 (2.3e-7) | 4.9e-3 (4.7e-3) | — | — |
| monomial (scan compacto, fp32 interno) | 3.9e-16 | 1.7e-7 (1.7e-7) | (sin emulación bf16) | — | — |

- **Resultado**: 540 de 540 corridas de las leyes cubiertas pasan, y también las 20 combinaciones ley × modo de MPS. Las 27 restantes, de 567, son de la ley no cubierta.
- En fp32 y bf16, la forma por chunks queda entre 1× y 3.5× del error del secuencial en la misma precisión (peor caso contra peor caso).

**Gradientes** (`run_grad.py`, fp64, L = 128) [M]. El autodiff a través de la plantilla coincide con el de la recurrencia en las 10 leyes cubiertas por chunks, con error ≤ 1.5e-15 (criterio ≤ 1e-10). Esto prueba que el gradiente es correcto, **no que sea eficiente**: un backward rápido como el de FLA necesita su propia forma por chunks (§4, etapa C).

### 2.3 Dónde se rompe la bajada factorizada del decaimiento [M]

Barrido: λ ∈ {0.05 … 8} (log-decaimiento por paso ~ U(0, λ)), C ∈ {16, 64}, modos fp32, bf16e y fp16e, L = 512, 5 leyes (`results_decay.txt`).

- **Predicción pre-registrada**: la bajada factorizada falla (salida no finita o err > 1e-2) si y sólo si el log-decaimiento acumulado en un chunk, Λ_max, supera log(máximo finito del dtype). Eso es 88.7 en fp32 y bf16, y 11.1 en fp16. La bajada por pares y la máscara segsum no fallan nunca.
- **Resultado**: la predicción **acierta en 429 de 432 configuraciones**.
  - Factorizada en fp32 y bf16: falla desde Λ_max = 95 (C = 16) y desde 118 (C = 64). Es exacta hasta Λ_max = 79.
  - En fp16: falla desde Λ_max = 17.8 (C = 16) y 19.7 (C = 64).
  - Las 3 configuraciones no acertadas son de fp16 con Λ_max = 11.9, justo sobre el umbral. No fallan, pero el error se duplica: 1.3e-3 contra 6e-4.
  - Explicación *a posteriori*: lo que desborda es |k_i|·e^Λ, no e^Λ solo. Con |k_i| ≈ 1/√64, el umbral se corre en ln 8 ≈ 2.
- **Bajada por pares y segsum**: el error es plano en todo el barrido, incluso con Λ_max = 316.
- **Precio de la estabilidad** (CPU, §2.4): la bajada por pares es entre 4 y 15 veces más lenta y usa entre 6 y 27 veces más memoria de intermedios que la factorizada.

**Consecuencia.** La elección de la bajada depende del rango de los datos, no de la ley. Una prueba en aritmética exacta no la decide. Es lo que GLA resolvió a mano con *chunking* secundario [R].

### 2.4 Costo [M]

CPU con 2 hilos, fp32, N = 2 cabezas, L = 2048, C = 64 (`results_cost_cpu.txt`).
- Los FLOPs son de matmul, contados con `torch.utils.flop_counter`, más el *solve* triangular analítico. Para el secuencial se usa una fórmula analítica.
- La memoria son los bytes de los intermedios que retiene cada implementación, contados a partir de sus formas.
- Los tiempos son medianas. **Hay ruido**, porque otros dos pilotos corrían a la vez: diferencias menores a ~1.3× no son significativas en la tabla general.

**d = 128** (por token y cabeza; los tiempos son de la corrida completa):

| Ley | Método | kFLOP/token | Memoria interm. | t (ms) |
|---|---|---|---|---|
| DeltaNet | secuencial (bucle Python) | 131 | 0.1 MiB (estado) | 283 |
| | scan denso d×d | 16 757 | 1024 MiB | 732 |
| | **chunk genérico (R9)** | **164** | 9 MiB | **12.3** |
| | chunk genérico sin R9 | 262 | 12 MiB | 19.6 |
| | a mano WY/UT | 164 | n/c | 13.6 |
| escalar (SSD) | scan denso d×d | 16 757 | 1024 MiB | 2101 |
| | **chunk genérico** | 98 | 5 MiB | 16.6 |
| | a mano SSD | 98 | n/c | 13.6 |
| KDA | scan denso d×d | 20 951 | 1024 MiB | 976 |
| | chunk genérico (factorizado) | 164 | 9 MiB | 22.4 |
| | chunk genérico (por pares) | 164* | 137 MiB | 209 |
| DeltaProduct n_h=2 | scan denso | 25 145 | 1024 MiB | 1090 |
| | chunk genérico, fold | 623 | 22 MiB | 34.4 |
| | **chunk genérico, expand** | 459 | 20 MiB | 16.4 |
| DPLR (RWKV-7) | scan denso | 16 790 | 1024 MiB | 974 |
| | chunk genérico | 262 | 12 MiB | 29.8 |

\* La bajada por pares hace los productos elemento a elemento C×C×dk, que el contador no registra; el tiempo los refleja.

- **Scan ingenuo contra plantilla.** El scan denso hace entre **40 y 170 veces más FLOPs** (d = 128) y usa entre 50 y 200 veces más memoria: L·d² por cabeza. En tiempo es entre 30 y 127 veces más lento en CPU (d = 128) y entre 25 y 49 veces en MPS. Con d = 16 la ventaja baja a 3–7×. Esto coincide con la estimación de 100–250× de r1 §1.2 [R].
- **Genérico contra a mano** (`run_hand.py`): 15 pares intercalados, mediana y rango intercuartil (IQR). Es el análogo en CPU del criterio de "≥ 0.7×".

| Comparación | N=2, d=64 | N=2, d=128 | N=8, d=64 | N=8, d=128 |
|---|---|---|---|---|
| escalar: genérico / a mano (SSD) | 0.83× [0.71–0.91] | 0.96× [0.73–1.07] | 0.94× [0.72–1.16] | 1.06× [0.82–1.29] |
| DeltaNet: genérico con R9 / a mano | 1.00× [0.90–1.05] | 0.92× [0.84–0.98] | 1.08× [0.98–1.24] | 1.06× [0.95–1.32] |
| **DeltaNet: genérico sin R9 / a mano** | **0.65×** [0.62–0.77] | **0.69×** [0.63–0.74] | **0.69×** [0.65–0.72] | **0.68×** [0.63–0.86] |
| **DeltaProduct: fold / expand** | **0.54×** [0.50–0.63] | **0.51×** [0.49–0.59] | **0.56×** [0.51–0.61] | **0.57×** [0.54–0.61] |

**Lectura.**
- La plantilla genérica **sin especializar** queda por debajo del umbral de 0.7×.
- Con la regla R9 empata con el kernel a mano: hace los mismos FLOPs, 164k por token.
- La regla de cierre "natural" (R4 + R5, política fold) es la peor opción para DeltaProduct. Pierde R9, porque K deja de ser W. Expandir el tiempo, que según recordamos es lo que hace el paper de DeltaProduct, es entre 1.75 y 1.96 veces más rápido [M].
- **Hace falta elegir por costo medido.** Esto apoya el componente "costo medido, no modelado" de r2 §(iv) [R].

**MPS** (`results_cost_mps.txt`). Con N = 2, MPS está limitado por el lanzamiento de kernels, y **bf16 no fue más rápido que fp32**: por ejemplo, 36 ms contra 27 ms en DeltaNet con d = 128. **Ni la CPU ni MPS predicen el throughput en H100.**

### 2.5 Lean [L]

Compilaron sin errores ni `sorry`, con Lean 4 + Mathlib vía `lean_run_code`. La herramienta no muestra la salida de `#print axioms`. Los fragmentos están en el apéndice.

1. `dlr_mul`: **la regla R4** (cierre WY) para matrices sobre cualquier anillo conmutativo, con rango aditivo vía `fromCols`. Prueba de 3 líneas.
2. `lift`: **el levantamiento L-lift**. Prueba de 3 líneas.
3. `chunkwise_eq_recurrent`: **equivalencia recurrente ↔ por chunks para la familia escalar**, paramétrica en C. El estado vive en cualquier R-módulo, así que cubre el estado matricial de SSD. La forma es "inter" (producto de decaimientos aplicado al estado de frontera, que se calcula sólo con los resúmenes de chunk) más "intra" (máscara segsum). Tiene `example` de no vacuidad. Unas 40 líneas, unos 15 minutos.

**No hecho**: el teorema de la plantilla DLR con el sistema UT (r ≥ 1), que es el núcleo de DeltaNet. Es la etapa B del programa.

---

## 3. ¿Es viable "derivar automáticamente"?

1. **Dentro de DLR, la derivación por familia desaparece.**
   - Una plantilla más reglas de cierre produce la forma por chunks de 9 leyes sin código por ley, con la misma precisión que el secuencial [M].
   - Pero esa plantilla **ya existe a mano**: es el DPLR/IPLR genérico de FLA [V].
   - Por eso el hueco que señaló la evaluación ("en 2026 la forma WY se sigue derivando a mano") es **más angosto** de lo que se dijo. Una ley nueva que cae en DLR, como la tipo EFLA según nuestra lectura (una DeltaNet con β efectivo (1−e^{−β‖k‖²})/‖k‖²), ya tiene forma por chunks genérica.
   - Lo que esos autores hacen a mano es, plausiblemente, **especializar** para ganar velocidad [I].
2. **Lo que sí aporta un compilador está en las decisiones que el piloto midió como costosas.**
   - Las reglas de especialización: R9, con un factor de ×1.5.
   - La política de canonicalización: fold contra expand, ×1.8.
   - La bajada numérica según el rango de los datos: factorizada contra por pares, entre ×4 y ×15 de costo.
   - Ninguna de las tres se decide en aritmética exacta. Son decisiones de costo y de rango, y hay que medirlas.
3. **Fuera de DLR, cada clase nueva pide un "eureka".**
   - Fue el caso de R6 (cambio de anillo), R7 (cierre monomial) y la generalización de D a bloques, que no está hecha.
   - En el caso monomial, además, no hay forma por chunks de un nivel con matmul (sí de dos niveles o jerárquica: corrección del 8-dic en `../monoides/CONCLUSIONES.md`).
   - Esto confirma el límite 1 de r1 §5.3 [R]: los e-graphs recombinan, no inventan representaciones.

---

## 4. Programa de experimentos (3 y 6 meses)

Criterios de éxito y de parada **fijados de antemano**. "Sin GPU" quiere decir CPU o Lean. Los costos son estimaciones [E].

| Etapa | Plazo | ¿GPU? | Hipótesis falsable | Métrica | Éxito | Parada | Costo [E] |
|---|---|---|---|---|---|---|---|
| **A. Emisión de código** | mes 0–1 | **no** (Triton en modo intérprete, `TRITON_INTERPRET=1`, en Linux con CPU; no hay ruedas para macOS) | La plantilla DLR con R1–R9 se emite como **un** kernel Triton parametrizado (forward) que reproduce las 9 leyes del piloto sin código por ley | cobertura; err fp32 contra la referencia densa | 9/9 con err ≤ 1e-5 | más de 2 leyes exigen código Triton fuera de las ramas simbólicas | 1 persona-mes; 0 GPU-h |
| **B. Biblioteca Lean** | mes 1–3 | **no** | El teorema de la plantilla DLR (sistema UT, paramétrico en C y r, D diagonal) cierra en Lean/Mathlib | semanas-persona; líneas; ausencia de `sorry`; `#print axioms` | cierra en ≤ 4 semanas y ≤ 1500 líneas | 4 semanas sin cerrar el lema UT. Plan B: oráculo Schwartz–Zippel sobre 𝔽_p, aplicable porque todas las reglas son identidades polinomiales (la inversa de I+M es Σ(−M)^k, con M nilpotente) | 1 persona × 2 meses; 0 GPU-h |
| **C1. Velocidad (criterio de 3 meses)** | mes 2–3 | **sí, NVIDIA (H100)** | Los kernels generados (fwd + bwd) para Mamba-2, GLA, DeltaNet, GDN, KDA, DeltaProduct y RWKV-7 alcanzan ≥ 0.7× del throughput de los kernels **dedicados** de FLA | tokens/s en bf16 con L ∈ {2k, 8k, 32k}, d = 128 y 16 cabezas; err bf16 contra fp32 en tests **ocultos**, con decaimientos fuertes incluidos | ≥ 0.7× en al menos 5 de 7, dentro de tolerancia | < 0.5× en más de 3 de 7, o un bwd que exige código por ley | 2 personas × 2 meses; 50–150 H100-h de autotuning y benchmarks |
| **C2. Valor de especializar** | mes 2–3 | **sí** | Las reglas de especialización (R9, política de sub-pasos, bajada) dan ≥ 1.2× sobre la plantilla sin especializar (equivalente al DPLR genérico de FLA). El piloto predice 1.4–2.0× [M en CPU]. | cociente de throughput especializado / genérico, y FLA-DPLR / FLA-dedicado | ≥ 1.2× en al menos 3 leyes | < 1.1×: la especialización no aporta y el proyecto se reduce a verificación | incluido en C1 |
| **C3. Backward** | mes 2–3 | **sí** | El backward sale de la misma plantilla: DLR es cerrada bajo transposición, (D−UWᵀ)ᵀ = D−WUᵀ, y dS corre en tiempo inverso; a eso se suman los gradientes de los precomputados por chunk | err contra autodiff en fp64 (el piloto: ≤ 1.5e-15 con autodiff ingenuo [M]); velocidad del bwd | err ≤ 1e-10 y ≥ 0.6× del bwd de FLA | el bwd exige una derivación a mano por ley | incluido en C1 |
| **D. Ampliar la clase** | mes 3–5 | **no** | Generalizar la ranura D de "diagonal" a "álgebra chica ⊗ I" (bloques 2×2, Kronecker G⊗I_d) basta para cubrir rotación × Householder (hoy no cubierta) y una ley con momentum (estado [S, M]) **sin plantilla nueva** | err en fp64; FLOPs/token frente a la ley DLR más cercana | fp64 ≤ 1e-12 con FLOPs ≤ 2× | cada ley pide su propia plantilla: la derivación no escala fuera de DLR | 1 persona × 2 meses; 0 GPU-h |
| **E. Prueba a ciegas (criterio de 6 meses)** | mes 4–6 | mixto | Dadas ≥ 2 leyes de 2026 con derivación a mano publicada, elegidas por un tercero y **con la derivación sellada**, el sistema produce la forma por chunks correcta y un kernel. **Pre-registro**: al menos una debe caer **fuera** de la clase DLR del piloto; si caen dentro, salen gratis y el test no discrimina. | corrección en fp64; throughput contra el kernel de los autores; tiempo hasta tener el kernel | correcta, ≥ 0.7× y menos de 1 semana | ninguna correcta, o sólo las que están dentro de DLR | 1 persona-mes; ~50 H100-h |
| **F. Mapa de Pareto** (sólo si C pasa) | mes 5–6 | **sí** | Entre 20 y 50 combinaciones nuevas (como "Gated DeltaProduct diag") dan 1–2 puntos en la frontera clase algebraica × throughput × sondas (MQAR, S₅/A₅) | frontera de Pareto; LM ≤ 350M | 1–2 variantes en la frontera, confirmadas con 3 semillas | ninguna fuera del ruido de semilla | 200–500 H100-h |

**Totales [E]**: unas 2 personas × 6 meses y entre 300 y 800 H100-h. Las etapas A, B y D (lo algebraico, la verificación y la numérica en CPU) no necesitan GPU. C, E (el kernel) y F requieren GPU NVIDIA.

**Ya hecho por este piloto (sin GPU)**:
- cobertura y equivalencia de la clase DLR;
- la predicción del umbral de la bajada factorizada;
- el costo de la especialización en CPU;
- R4, L-lift y el teorema de chunks escalar en Lean.

---

## 5. Veredicto: **GO CON CAMBIOS**

**Por qué no es NO-GO** [M]:
- la derivación por familia efectivamente desaparece dentro de una clase que contiene a todas las leyes de FLA probadas;
- la numérica es tan buena como la del secuencial;
- la especialización automática alcanza a los kernels a mano (en CPU);
- el costo frente al scan ingenuo confirma que la forma por chunks es lo que importa.

**Por qué no es GO a secas**:
- el hueco declarado ya está parcialmente cubierto por el DPLR/IPLR genérico de FLA [V];
- lo que el piloto no midió (tiling en GPU, backward eficiente, bf16 en tensor cores) es lo que decide.

**Cambios**:
1. Reformular el aporte. No es "derivar la forma por chunks", sino:
   - **especializar automáticamente** hasta la velocidad de un kernel dedicado;
   - **elegir la bajada numérica** según el rango de los datos;
   - **certificar** las plantillas;
   - **ampliar la clase** con reglas de cierre nuevas.
2. Criterio a 3 meses: fwd + bwd en H100 contra los kernels **dedicados** de FLA y contra **su DPLR genérico** (etapas C1 y C2). Reproducir las salidas no alcanza: el piloto lo hace en una tarde.
3. Criterio a 6 meses: la prueba a ciegas con al menos una ley **fuera** de DLR, pre-registrado.

**Los 3 riesgos principales**:
1. **El cuello está en lo no medido.**
   - El tiling en SRAM, el backward y bf16 en tensor cores deciden el throughput, y la CPU y MPS no lo predicen: en MPS, bf16 ni siquiera fue más rápido.
   - Si en H100 el DPLR genérico de FLA ya está a ≥ 0.9× de los dedicados, la especialización automática aporta poco (C2 lo decide).
2. **La numérica no es ecuacional.**
   - La bajada correcta depende de Λ_max y de la escala de las claves, no de la ley: hubo 3 fallos de predicción en el margen.
   - Lean no lo cubre. Hacen falta tests ocultos con decaimientos fuertes y una regla de selección por rango.
3. **Fuera de DLR, cada clase nueva es un "eureka".**
   - Hicieron falta R6, R7 y una plantilla de bloques, que no se implementó. En el caso monomial no hay forma de un nivel con matmul; las de dos niveles o jerárquicas existen, pero falta medir si son rápidas (`../monoides/`).
   - Una prueba "a ciegas" puede salir positiva sólo porque la ley cae dentro de la clase: de ahí el pre-registro de E.

---

## 6. Reproducir

```bash
cd /Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/compilador
export OMP_NUM_THREADS=2
PY=/private/tmp/claude-501/s/407049703035/scratchpad/venv_np2/bin/python
$PY run_equiv.py results_equiv.csv          # equivalencia CPU, 567 corridas, ~1 min, pico ~2.4 GB
$PY run_decay.py results_decay.csv          # barrido de decaimiento + predicción, ~30 s
$PY run_cost.py cpu results_cost_cpu.csv    # tiempos/FLOPs/memoria CPU, ~2 min, pico ~3.3 GB (scan denso d=128)
$PY run_cost.py mps results_cost_mps.csv    # tiempos MPS fp32/bf16, ~2 min
$PY run_grad.py results_grad.txt            # gradientes fp64, ~5 s
$PY run_hand.py results_hand_cpu.txt        # genérico vs a mano, 15 pares intercalados, ~25 s
$PY run_equiv_mps.py results_equiv_mps.txt  # equivalencia MPS fp32/bf16 nativo, ~25 s
```

- Cada `results_*.csv` tiene un `.txt` hermano con el resumen. Los `log_*.txt` registran el progreso, el tiempo real y la memoria máxima (`/usr/bin/time -l`).
- **Cómputo total del piloto [M]**: unos 6 minutos de reloj, todo con 2 hilos.
- El venv está en el scratchpad de la sesión, que puede borrarse. Para recrearlo: Python 3.14, torch 2.15, NumPy ≥ 2.3.

| Archivo | Contenido |
|---|---|
| `derivador.py` | IR, referencia densa, reglas, plantilla, scans, kernels a mano |
| `familias.py` | las 13 leyes y el generador de entradas |
| `results_equiv.{csv,txt}`, `results_equiv_mps.txt` | §2.2 |
| `results_grad.txt` | gradientes (§2.2) |
| `results_decay.{csv,txt}` | §2.3 |
| `results_cost_{cpu,mps}.{csv,txt}`, `results_hand_cpu.txt` | §2.4 |

---

## Apéndice: fragmentos Lean [L]

Compilan con `lean_run_code`. No se crearon archivos `.lean`: hay un *hook* que lo bloquea.

```lean
import Mathlib
open Matrix

/-- R4 (cierre WY): rango aditivo. -/
theorem dlr_mul {R : Type*} [CommRing R] {n r₁ r₂ : Type*} [Fintype n] [Fintype r₁] [Fintype r₂] [DecidableEq n]
    (d₁ d₂ : n → R) (U₁ W₁ : Matrix n r₁ R) (U₂ W₂ : Matrix n r₂ R) :
    (diagonal d₁ - U₁ * W₁ᵀ) * (diagonal d₂ - U₂ * W₂ᵀ)
      = diagonal (d₁ * d₂)
        - fromCols U₁ (diagonal d₁ * U₂ - U₁ * (W₁ᵀ * U₂)) * (fromCols (diagonal d₂ * W₁) W₂)ᵀ := by
  rw [transpose_fromCols, fromCols_mul_fromRows]
  simp only [sub_mul, mul_sub, transpose_mul, diagonal_transpose, diagonal_mul_diagonal, Matrix.mul_assoc]
  abel

/-- L-lift: la parte I − UWᵀ se vuelve una escritura dependiente del estado, Z = S U. -/
theorem lift {R : Type*} [CommRing R] {n m r₁ r₂ : Type*} [Fintype n] [Fintype r₁] [Fintype r₂] [DecidableEq n]
    (S : Matrix m n R) (d : n → R) (U W : Matrix n r₁ R) (V : Matrix m r₂ R) (K : Matrix n r₂ R) :
    S * (diagonal d - U * Wᵀ) + V * Kᵀ = S * diagonal d + fromCols V (-(S * U)) * (fromCols K W)ᵀ := by
  rw [transpose_fromCols, fromCols_mul_fromRows]
  simp only [mul_sub, Matrix.mul_assoc, Matrix.neg_mul]
  abel
```

```lean
import Mathlib
open Finset
variable {R M : Type*} [CommRing R] [AddCommGroup M] [Module R M]

def hseq (a : ℕ → R) (b : ℕ → M) (h0 : M) : ℕ → M
  | 0 => h0
  | t + 1 => a t • hseq a b h0 t + b t

theorem chunk_form (a : ℕ → R) (b : ℕ → M) (h0 : M) (t0 t : ℕ) :
    hseq a b h0 (t0 + t) = (∏ i ∈ Ico t0 (t0 + t), a i) • hseq a b h0 t0
      + ∑ s ∈ Ico t0 (t0 + t), (∏ i ∈ Ico (s + 1) (t0 + t), a i) • b s := by
  induction t with
  | zero => simp
  | succ t ih =>
    have e : t0 + (t + 1) = (t0 + t) + 1 := by omega
    rw [e, hseq, ih, prod_Ico_succ_top (by omega : t0 ≤ t0 + t),
        sum_Ico_succ_top (by omega : t0 ≤ t0 + t), Ico_self, prod_empty, one_smul]
    have hs : ∀ s ∈ Ico t0 (t0 + t),
        (∏ i ∈ Ico (s + 1) (t0 + t + 1), a i) • b s
          = a (t0 + t) • ((∏ i ∈ Ico (s + 1) (t0 + t), a i) • b s) := by
      intro s hs
      rw [mem_Ico] at hs
      rw [prod_Ico_succ_top (by omega : s + 1 ≤ t0 + t), mul_comm, mul_smul]
    rw [sum_congr rfl hs, ← smul_sum, smul_add, ← mul_smul, mul_comm (a (t0 + t))]
    abel

def chunkStates (a : ℕ → R) (b : ℕ → M) (h0 : M) (C : ℕ) : ℕ → M
  | 0 => h0
  | c + 1 => (∏ i ∈ Ico (c * C) (c * C + C), a i) • chunkStates a b h0 C c
      + ∑ s ∈ Ico (c * C) (c * C + C), (∏ i ∈ Ico (s + 1) (c * C + C), a i) • b s

theorem chunkStates_eq (a : ℕ → R) (b : ℕ → M) (h0 : M) (C : ℕ) :
    ∀ c, chunkStates a b h0 C c = hseq a b h0 (c * C)
  | 0 => by simp [chunkStates, hseq]
  | c + 1 => by rw [chunkStates, chunkStates_eq a b h0 C c, Nat.succ_mul, chunk_form]

theorem chunkwise_eq_recurrent (a : ℕ → R) (b : ℕ → M) (h0 : M) (C c j : ℕ) :
    hseq a b h0 (c * C + j)
      = (∏ i ∈ Ico (c * C) (c * C + j), a i) • chunkStates a b h0 C c
        + ∑ s ∈ Ico (c * C) (c * C + j), (∏ i ∈ Ico (s + 1) (c * C + j), a i) • b s := by
  rw [chunkStates_eq, chunk_form]

example : hseq (fun _ => (2 : ℤ)) (fun t => (t : ℤ)) 1 3 = 12 := by decide
```
