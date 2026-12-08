# Validar el embudo antes de construirlo: programa a escala real y piloto de juguete

8 de diciembre de 2026.

Es la continuación de la evaluación en `../../eval_propuesta/`: `README.md`; `r1_embudo.md` §0, §1.6, §2.5, §6 y §7; y las correcciones de `r2_hechos.md` §3. Aquella evaluación concluyó que el cuello de botella del embudo (10⁵ candidatos → 1 pretraining) es la **fidelidad**, no el cómputo, y recomendó validar el embudo con arquitecturas conocidas antes de confiar en él. Este informe:
1. propone el programa a 3 y 6 meses que haría esa validación;
2. lo ensaya de punta a punta en un piloto de juguete en un M1;
3. da un veredicto.

**Marcas de evidencia:**
- **[M]** medido en este piloto, en esta máquina, hoy;
- **[E]** estimado, con los supuestos explícitos;
- **[B]** bibliografía tal como la verificaron `r1_embudo` y `r2_hechos` (no se re-verificó acá).

---

## 0. Resumen

**Veredicto: GO CON CAMBIOS** para el camino "validar el embudo con arquitecturas conocidas antes de construirlo". Y **no-go, por ahora, para usar las etapas baratas como ranker** de un embudo de 10⁵ candidatos.

| Qué | Resultado |
|---|---|
| Costo del programa [E] | 1,5–2,4·10⁴ H100-h a 3 meses (escalera chica + referencia a 1.3B/100B para 20 arquitecturas); 3,9–6,3·10⁴ acumulado a 6 meses (+ 7B para 4 arquitecturas + curvas + prueba ciega) |
| Sintéticas → perplejidad [M] | ρ entre −0,24 y 0,21. Más de la mitad de los pares resueltos se invierten (14/25 a tamaño S). Un corte del top-50 % por MQAR, por copia selectiva o por el agregado **habría eliminado a las dos mejores arquitecturas en LM** |
| Ruido en sintéticas [M] | Bimodal por transiciones de fase: atención en MQAR da 0,22 / 0,89 / 0,20 según la semilla. ICC de MQAR = 0,75 |
| Ruido en LM [M] | σ_semilla = 0,37 % de la loss a tamaño S y 0,29 % a tamaño L. Para resolver brechas de 0,5 % hacen falta ~3–5 semillas por brazo; para 0,3 %, 8–13 |
| LR común frente a LR propio [M] | El LR común costó 0,14–0,20 nats (12–18 σ). La brecha Mamba–GDN pasó de 6 σ a 0,4 σ al ajustar el LR. Ajustar 3 de 8 arquitecturas reordenó 2 de 28 pares |
| Chico → grande [M] | ρ = 0,98: 27 de 28 pares se conservan; la única inversión es un par que el tamaño chico no resolvía. Con 2 semillas, el top-1 (Mamba frente a Hyena, 0,3 % de la loss) no se resuelve a ninguno de los dos tamaños. Es una escalera trivial (×2 parámetros): cota optimista |
| Corte temprano dentro de la misma escala [M] | ρ = 0,95–0,98 y 0 pares resueltos invertidos: la etapa más fiel del piloto |
| Cómputo del piloto | 57,5 min de reloj para el piloto principal (110 corridas) [M] + ~14 min de benchmarks y calibración (20 corridas) [E: estimado de los relojes] ≈ 72 min. Dos procesos de 1 hilo en MPS |

El piloto **no** dice qué arquitectura es mejor: son modelos de 0,1–1 M de parámetros con 1–1,5 M de tokens. Dice que, aun en el caso más barato y controlado, aparecen los tres modos de falla que el programa tiene que atrapar:
- un proxy que no predice;
- ruido que no se ve con una semilla;
- un protocolo de LR que pesa más que las brechas.

---

## 1. Programa de experimentos a escala real (3 y 6 meses)

**Objetivo.** Medir cuánto conserva cada etapa del embudo el ranking de arquitecturas conocidas frente a una referencia a escala, con el mismo pipeline que usaría el sistema, antes de construirlo. Cada etapa sale con una etiqueta decidida por reglas escritas antes de ver los datos:
- **ordena**;
- **filtra** (sólo aprobado/reprobado);
- **se elimina**.

### 1.1 Reglas comunes (pre-registradas en la semana 0, con hash del documento)

- **Conjunto**: 20 arquitecturas conocidas (como en `r1_embudo` §6):
  - clases distintas: Transformer++ con y sin qk-norm, Mamba, Mamba-2, GLA, RetNet, DeltaNet, Gated DeltaNet, Hyena, RWKV-7, Based;
  - híbridos: GDN + atención 3:1, SWA + SSM;
  - controles negativos: Performer, un modelo con parámetros compartidos;
  - 4–6 vecinos cercanos: variantes de compuerta o normalización de GDN, para emular el régimen real de búsqueda.

  Las implementaciones se congelan (flash-linear-attention en un commit fijo).
- **Receta fija**: tokenizador, datos (una muestra fija de FineWeb-Edu o DCLM), contexto 4k, schedule, batch.
  - Se igualan los parámetros no-embedding y se reportan los FLOPs por token.
  - **El largo del schedule se fija por etapa.** En el piloto, con los mismos ~500 pasos, Mamba en copia selectiva quedó en 0,06 con un schedule de 488 pasos y llegó a 0,30 con uno de 2 000.
- **Métrica objetivo, fijada antes de A1**:
  - bits por byte en held-out;
  - un panel de capacidades con métricas continuas: recall en contexto (phonebook o MQAR sobre texto real), RULER-NIAH a 4k, MMLU 5-shot como probabilidad de la respuesta correcta, y una tarea multi-hop.

  El análisis se hace por métrica, nunca sobre un promedio.
- **Estadísticos** (los de `analyze.py`):
  - precisión de a pares, global y **entre pares resueltos** (brecha en la referencia > 2 SE);
  - supervivencia del top-k (¿el top-3 real sobrevive al corte?);
  - Spearman y Kendall con dos IC por bootstrap: sobre arquitecturas (generalidad) y sobre semillas (ruido de medición);
  - **ρ test-retest de cada etapa** (entre semillas), que es el techo de cualquier correlación con esa etapa.
- **Semillas, según el σ medido en A1**: n por brazo = ⌈2(2σ/brecha)²⌉ para la brecha mínima que se quiere resolver. Mínimo 2 en toda etapa que ordene. Un candidato a < 3 SE del líder recibe semillas hasta resolverse (tope 5). Antes de promover un ganador se re-entrena con semillas nuevas (maldición del ganador).
- **LR por arquitectura, obligatorio en toda etapa que ordene.**
  - Barrido ×2, extendido hasta que el óptimo sea interior.
  - Transferencia a escalas mayores por regla: μP derivado si existe; si no, una ley de potencia en 2–3 tamaños.
  - La receta común se corre igual, para medir cuánto cambia el ranking.
  - Mismo esfuerzo de ajuste para todas: en el piloto, ajustar sólo a algunas reordenó pares.

### 1.2 Etapas, hipótesis y criterios

Los costos [E] salen de `program_costs.py`:
- 6·N·D FLOP;
- H100 SXM a 989 TFLOP/s BF16 denso;
- MFU de 25–40 % (0,5–2 % para los modelos sintéticos, que no llenan una GPU);
- sin margen operativo (sumar 15–25 %).

| Etapa | Hipótesis | Métrica | Éxito (fijado antes) | Parada o cambio (fijado antes) | H100-h [E] |
|---|---|---|---|---|---|
| **A1 Ruido** (sem. 2–4). 2 arq. × 5 semillas a 125M/2.5B y 350M/7B | El desvío entre semillas es chico frente a las brechas relevantes | σ_semilla de bpb (absoluto y relativo); ICC; ρ test-retest | σ relativo ≤ 0,3 % a 350M (con 2–3 semillas se resuelven brechas ≥ 1 %) | σ relativo > 0,5 %: subir semillas (con la fórmula de §1.1) o tokens, y re-presupuestar A3–A4 antes de seguir | 120–190 |
| **A2 Sintéticas** (sem. 2–8). 20 arq. × ~10 tareas (MAD, MQAR, copia selectiva, state tracking, phonebook) × ≥3 semillas (≥5 en tareas con transición de fase) × 3 LR. **Entrenadas hasta saturar, o a ≥2 presupuestos**, con 2–3 niveles de dificultad | Alguna tarea, o el agregado, ordena las 20 como la referencia: (a) en bpb; (b) en la capacidad que dice medir | Fracción de semillas que resuelven y pasos hasta resolver (no la exactitud media); pares resueltos; ρ con sus IC; recall@3 conservando la mitad; ρ test-retest | **Ordena**: ≥ 80 % de pares resueltos correctos, ρ ≥ 0,7 con el extremo inferior del IC > 0,3 y recall@3 ≥ 0,9. **Filtra**: el umbral de aprobación conserva el top-3 real y descarta ≥ 30 % | Una tarea con ρ test-retest < 0,8 se descarta sin mirar su correlación. Si el IC sobre arquitecturas incluye 0 para todas las tareas y el agregado, la etapa se elimina como ranker | 150–610 |
| **A3 Escalera chica** (sem. 4–10). 60M/1.2B y 125M/2.5B con 4+ LR por arquitectura; 350M/7B con el LR transferido y las semillas que dicte A1. Evaluación también a mitad del entrenamiento | El ranking a 350M (y a mitad de entrenamiento) predice el de 1.3B. Con LR común el ranking cambia poco | Pares resueltos; recall@3 conservando el tercio superior; ρ con sus IC; pares invertidos LR común frente a LR propio; arrepentimiento del LR común en σ | **Ordena**: ≥ 85 % de pares correctos con brecha ≥ 0,5 % y recall@3 ≥ 0,9. **Basta el LR común** si invierte ≤ 10 % de los pares resueltos y el arrepentimiento es ≤ 1 σ | Con < 70 % de pares correctos de 350M a 1.3B, la escala chica no ordena arquitecturas modernas: el ranking mínimo pasa a ser 1.3B (×10 de costo por candidato). Con un LR común fuera de criterio, el barrido es obligatorio en el embudo (×4 en esa etapa) | 540–870 |
| **A4 Referencia** (sem. 6–12). 20 arq. a 1.3B/100B; 2.ª semilla para las 6 mejores y para todo par a < 3 SE | — (referencia de A2 y A3) | bpb y el panel | — | Si σ no resuelve el orden de las 6 mejores con 2 semillas, una 3.ª antes de evaluar A2 y A3 (+~50 % de A4b) | 1,4–2,3·10⁴ |
| **B1 7B** (meses 4–6). 4 arq. a 7B/150B: las 2 mejores a 1.3B, un híbrido y un vecino cercano | El ranking a 1.3B se sostiene a 7B, en bpb y en el panel | Pares invertidos con brecha a 1.3B ≥ 1 %; dirección de las brechas del panel | Ninguna inversión con brecha ≥ 1 % a 1.3B | Con una inversión así, el "1" del embudo tiene que ser ≥ 7B con línea base propia: se re-presupuesta con 4,4–7·10³ H100-h por finalista | 1,8–2,8·10⁴ |
| **B2 Curvas** (meses 4–5). 180M y 760M + las corridas de A3; L(N) por arquitectura | La brecha extrapolada a 1.3B (y a 7B en las 4 de B1) está calibrada | Error de la brecha predicha contra la observada; cobertura del IC del multiplicador de cómputo | Error ≤ 0,5 % de la loss y cobertura ≥ 80 % | Con cobertura < 50 %, las curvas describen pero no deciden | 1,0–1,6·10³ |
| **B3 Prueba ciega** (meses 5–6). El embudo validado, con umbrales congelados, sobre 6 variantes nuevas que nadie usó para calibrar | El embudo elige bien fuera de las 20 conocidas | ¿El top-2 del embudo contiene el top-1 real a 1.3B (3 semillas)?; pares resueltos | Contiene el top-1 y hay ≥ 80 % de pares resueltos correctos | Si falla, el embudo no generaliza a candidatos nuevos: queda como herramienta de diagnóstico, no de descubrimiento | 5,6–9,0·10³ |

**Totales [E]**:
- a 3 meses (A1–A4): **1,5–2,4·10⁴ H100-h**;
- a 6 meses, acumulado: **3,9–6,3·10⁴ H100-h**.

El 7B se lleva cerca de la mitad. Es el orden de la corrección de `r2_hechos` (3,4–4,8·10⁴ con el subconjunto a 7B) más la prueba ciega. Una corrida de 1.3B/100B cuesta 550–880 H100-h; una de 7B/150B, 4,4–7,1·10³.

### 1.3 Hitos

- **Mes 3**:
  - **Go** al embudo automático si A3 *ordena*, o si A2 *filtra* (recall@3 = 1) y A3 ordena al menos al nivel de DataDecide (~80 % de pares; ancla de datos, no de arquitecturas [B]).
  - **No-go** si ni A2 ni A3 ordenan ni filtran. Queda "todo candidato a 1.3B": 10–20 candidatos por cada 10⁴ H100-h, un programa curado por personas y no un embudo de 10⁵.
- **Mes 6**:
  - si pasan B1 y B3, se construye el embudo sólo con las etapas aprobadas y sus umbrales;
  - si falla B1, el punto final es ≥ 7B con línea base;
  - si falla B3, no sirve para candidatos nuevos.

### 1.4 Ensayo de las reglas de decisión sobre el piloto (en seco, a escala de juguete)

| Regla | Piloto | Decisión que tomaría |
|---|---|---|
| A2: ρ test-retest ≥ 0,8 | MQAR 0,77; copia selectiva 0,88; paridad 0,87 | MQAR se descarta antes de correlacionar |
| A2: ordena | ρ ∈ [−0,24; 0,21]; 11–16 de 25–27 pares resueltos invertidos | **Se elimina como ranker** |
| A2: filtra | Conservando la mitad, el top-3 de LM sobrevive en un 33–67 % | **Tampoco filtra** |
| A3: ordena (S → L) | 96 % de pares; 1 inversión, en un par no resuelto a S; top-3 conservado | Ordena (pero ver límites: escalera ×2) |
| A3: basta el LR común | Arrepentimiento de 12–18 σ; 2/28 pares reordenados por ajuste desigual | **Barrido por arquitectura obligatorio** |

---

## 2. Piloto a escala de juguete

### 2.1 Qué es y qué no es

Es un **ensayo de la metodología**: los mismos estadísticos que pide el programa, corridos de punta a punta sobre 8 mezcladores conocidos con un esqueleto común.

**No es** un resultado sobre LMs reales:
- los modelos tienen 0,1–1,05 M de parámetros;
- se entrenan con 1–1,5 M de tokens, muy lejos de cualquier régimen compute-optimal;
- el corpus es TinyStories;
- el tamaño "grande" es sólo 2× el chico.

Los rankings de abajo **no dicen qué arquitectura es mejor**.

### 2.2 Diseño

| Elemento | Valor |
|---|---|
| Mezcladores (8) | `attn`: atención softmax causal con RoPE. `linattn`: atención lineal con φ = elu+1 y normalización. `gla`: compuerta diagonal por canal de clave (τ = 16, dk = D/2, norma + compuerta de salida). `deltanet`: regla delta (conv corta, q/k L2, β sigmoide). `gdn`: Gated DeltaNet (decaimiento escalar por cabeza dependiente del dato + compuerta de salida). `mamba`: Mamba-1 simplificado (expansión 1, N = 8, Δ selectivo, conv corta, salida·silu(z)). `hyena`: Hyena-lite de orden 2 (filtro largo implícito por FFT + compuertas multiplicativas). `retnet`: retención multiescala con decaimiento fijo por cabeza, RoPE y compuerta swish |
| Formas | Paralela cuadrática: attn, linattn, retnet. Exacta por chunks: gla (factorización e^{±b} en chunks de 32), deltanet/gdn (forma WY/UT con `solve_triangular`), mamba (scan en log-espacio en chunks de 16). FFT: hyena |
| Pruebas | `mixers.selftest()`: cada forma por chunks contra su recurrencia secuencial en float64, con error ≤ 2·10⁻¹⁴; además, un test de causalidad del modelo completo. En fp32, con decaimientos extremos, el error relativo es ≤ 1,1·10⁻⁶ |
| Esqueleto | Pre-norm RMSNorm, mezclador + SwiGLU, embeddings atados. El ancho del SwiGLU se ajusta para que cada capa tenga 12·D² parámetros no-embedding: las 8 quedan dentro de ±1,5 %. Init 1/√fan_in de PyTorch; proyecciones al residuo /√(2L); embedding N(0, 1/D) |
| Optimización | AdamW (0,9; 0,95), wd 0,1 sobre matrices, clip 1, warmup del 10 % y coseno hasta el 10 %. **Diseño pareado**: con la misma semilla, todas las arquitecturas ven los mismos datos en el mismo orden |
| Sintéticas | D = 64, L = 2, 2 cabezas (~0,1 M no-emb), 1 M de tokens (976 pasos de 1 024 tokens), LR común 3·10⁻³, 3 semillas. Tareas: **MQAR** (T = 32; 8 pares de 32 claves × 32 valores; azar 1/32); **copia selectiva** (T = 64; 8 datos de 16 colores entre 56 posiciones de ruido, luego 8 marcadores; azar 1/16); **paridad del prefijo** (T = 32; azar 0,5). Exactitud sobre 2 048 secuencias fijas, al 50 % y al 100 % del entrenamiento |
| LM | TinyStoriesV2-GPT4-valid (22,5 MB) del hub de HF, en la caché de HF. Separado por historias: 90 % entrenamiento (24 867 historias, 5,42 M tokens) y 10 % validación. BPE byte-level de 2 048 entradas, entrenado sobre la parte de entrenamiento (3,66 bytes/token). T = 256, B = 8, 1,5 M de tokens (732 pasos). Loss de validación sobre 131 k tokens fijos, al 50 % y al 100 % |
| Tamaños LM | **S**: D = 128, L = 2 (0,39 M no-emb; 0,66 M en total). **L**: D = 128, L = 4 (0,79 M no-emb; 1,05 M en total). LR común 2·10⁻³ en ambos (mismo ancho) |
| Semillas | Sintéticas: 3. LM S: 2. LM L: 2 |
| Barrido de LR | Tamaño S, semilla 0: attn {2, 4, 8, 16}·10⁻³; gdn {2, 4, 8}·10⁻³; mamba {2, 4}·10⁻³ |
| Máquina | Apple M1, MPS, dos trabajadores de 1 hilo con cola dinámica. La GPU se compartió con otros dos pilotos |

### 2.3 Resultados [M]

Tablas generadas por `analyze.py` (copiadas de `results/tables.md`). En las sintéticas, la métrica es la exactitud (más alto es mejor); en LM, la loss de validación en nats/token (más bajo es mejor). "Resuelto" significa que la brecha supera 2 SE de la diferencia, con la varianza entre semillas pooled.

#### Resultados por arquitectura (media ± desvío entre semillas; sintéticas: exactitud; LM: loss de validación)

| arch | mqar | selcopy | parity | lmS | lmL |
|---|---|---|---|---|---|
| mamba | 0.334 ± 0.020 | 0.173 ± 0.125 | 0.776 ± 0.041 | 2.9823 ± 0.0157 | 2.8623 ± 0.0180 |
| hyena | 0.388 ± 0.006 | 0.578 ± 0.010 | 0.781 ± 0.028 | 2.9903 ± 0.0024 | 2.8713 ± 0.0032 |
| gdn | 0.879 ± 0.207 | 0.851 ± 0.197 | 0.971 ± 0.015 | 3.0477 ± 0.0086 | 2.9473 ± 0.0067 |
| attn | 0.438 ± 0.389 | 0.924 ± 0.021 | 0.653 ± 0.057 | 3.0615 ± 0.0100 | 3.0020 ± 0.0085 |
| gla | 0.372 ± 0.002 | 0.383 ± 0.036 | 0.687 ± 0.060 | 3.1400 ± 0.0033 | 3.0462 ± 0.0037 |
| retnet | 0.746 ± 0.052 | 0.801 ± 0.034 | 0.820 ± 0.081 | 3.2437 ± 0.0022 | 3.1416 ± 0.0024 |
| deltanet | 1.000 ± 0.000 | 0.956 ± 0.038 | 0.967 ± 0.011 | 3.2353 ± 0.0253 | 3.1889 ± 0.0063 |
| linattn | 0.214 ± 0.005 | 0.361 ± 0.002 | 0.562 ± 0.006 | 3.4995 ± 0.0018 | 3.4042 ± 0.0106 |

#### Rangos (1 = mejor; @mid = al 50 % del entrenamiento; syn_mean = promedio de z por tarea)

| arch | mqar | selcopy | parity | syn_mean | lmS@mid | lmS | lmL@mid | lmL |
|---|---|---|---|---|---|---|---|---|
| mamba | 7 | 8 | 5 | 7 | 2 | 1 | 2 | 1 |
| hyena | 5 | 5 | 4 | 5 | 1 | 2 | 1 | 2 |
| gdn | 2 | 3 | 1 | 2 | 3 | 3 | 3 | 3 |
| attn | 4 | 2 | 7 | 4 | 4 | 4 | 4 | 4 |
| gla | 6 | 6 | 6 | 6 | 5 | 5 | 5 | 5 |
| retnet | 3 | 4 | 3 | 3 | 6 | 7 | 6 | 6 |
| deltanet | 1 | 1 | 2 | 1 | 7 | 6 | 7 | 7 |
| linattn | 8 | 7 | 8 | 8 | 8 | 8 | 8 | 8 |

#### Señal contra ruido por condición

| cond | n_seed | mean_raw | sd_seed | sd_between_arch_means | var_ratio_arch_over_seed | ICC | test_retest_rho | frac_pairs_resolved_2se | median_adjacent_gap_over_sd | p |
|---|---|---|---|---|---|---|---|---|---|---|
| lmL | 2 | 3.06 | 0.00882 | 0.182 | 426 | 0.998 | 0.976 | 0.964 | 6.19 | 7.5e-11 |
| lmL@mid | 2 | 3.39 | 0.00488 | 0.174 | 1.27e+03 | 0.999 | 0.976 | 0.964 | 14.3 | 9.6e-13 |
| lmS | 2 | 3.15 | 0.0116 | 0.173 | 221 | 0.995 | 0.952 | 0.893 | 4.93 | 1e-09 |
| lmS@mid | 2 | 3.45 | 0.00737 | 0.155 | 442 | 0.998 | 0.952 | 0.893 | 9.3 | 6.5e-11 |
| mqar | 3 | 0.546 | 0.157 | 0.288 | 3.01 | 0.751 | 0.77 | 0.536 | 0.766 | 7.9e-05 |
| mqar@mid | 3 | 0.409 | 0.115 | 0.324 | 7.6 | 0.884 | 0.889 | 0.607 | 1.3 | 2.5e-07 |
| parity | 3 | 0.777 | 0.045 | 0.144 | 9.88 | 0.908 | 0.865 | 0.821 | 0.86 | 4.1e-08 |
| parity@mid | 3 | 0.698 | 0.0343 | 0.125 | 13 | 0.928 | 0.913 | 0.75 | 0.394 | 5.8e-09 |
| selcopy | 3 | 0.628 | 0.0857 | 0.297 | 11.6 | 0.921 | 0.881 | 0.786 | 0.86 | 1.3e-08 |
| selcopy@mid | 3 | 0.499 | 0.0882 | 0.22 | 5.88 | 0.855 | 0.786 | 0.679 | 0.532 | 1.4e-06 |
| syn_mean | 3 | 2.78e-17 | 0.26 | 0.863 | 10.7 | 0.914 | 0.889 | 0.857 | 1.56 | 2.4e-08 |

#### Concordancia proxy → objetivo (rho de Spearman [IC 95 % bootstrap sobre arquitecturas] [IC 95 % bootstrap sobre semillas])

| proxy | target | rho [IC arq] [IC sem] | kendall | pair_acc | pares ok/inv (de 28) | inv. entre resueltos | top2_in_keep4 | top3_in_keep4 | proxy_top | target_top |
|---|---|---|---|---|---|---|---|---|---|---|
| mqar | lmS | -0.05 [-0.92, 0.75] [-0.14, 0.10] | -0.0714 | 0.464 | 13/15 | 14/25 | 0 | 0.333 | deltanet | mamba |
| selcopy | lmS | -0.17 [-0.92, 0.78] [-0.33, 0.00] | -0.143 | 0.429 | 12/16 | 14/25 | 0 | 0.333 | deltanet | mamba |
| parity | lmS | 0.21 [-0.65, 0.85] [0.10, 0.50] | 0.143 | 0.571 | 16/12 | 11/25 | 0.5 | 0.667 | gdn | mamba |
| syn_mean | lmS | -0.05 [-0.92, 0.76] [-0.10, 0.12] | -0.0714 | 0.464 | 13/15 | 14/25 | 0 | 0.333 | deltanet | mamba |
| mqar | lmL | -0.10 [-0.97, 0.75] [-0.17, 0.05] | -0.143 | 0.429 | 12/16 | 15/27 | 0 | 0.333 | deltanet | mamba |
| selcopy | lmL | -0.24 [-1.00, 0.73] [-0.31, -0.05] | -0.214 | 0.393 | 11/17 | 16/27 | 0 | 0.333 | deltanet | mamba |
| parity | lmL | 0.19 [-0.80, 0.85] [0.10, 0.43] | 0.0714 | 0.536 | 15/13 | 12/27 | 0.5 | 0.667 | gdn | mamba |
| syn_mean | lmL | -0.10 [-0.97, 0.75] [-0.10, 0.10] | -0.143 | 0.429 | 12/16 | 15/27 | 0 | 0.333 | deltanet | mamba |
| lmS | lmL | 0.98 [0.73, 1.00] [0.95, 1.00] | 0.929 | 0.964 | 27/1 | 1/27 | 1 | 1 | mamba | mamba |
| lmS@mid | lmS | 0.95 [0.62, 1.00] [0.93, 1.00] | 0.857 | 0.929 | 26/2 | 0/25 | 1 | 1 | hyena | mamba |
| lmL@mid | lmL | 0.98 [0.80, 1.00] [0.98, 1.00] | 0.929 | 0.964 | 27/1 | 0/27 | 1 | 1 | hyena | mamba |
| lmS@mid | lmL | 0.98 [0.73, 1.00] [0.93, 1.00] | 0.929 | 0.964 | 27/1 | 0/27 | 1 | 1 | hyena | mamba |
| mqar@mid | mqar | 0.95 [0.62, 1.00] [0.76, 0.98] | 0.857 | 0.929 | 26/2 | 0/15 | 1 | 1 | deltanet | deltanet |
| selcopy@mid | selcopy | 0.95 [0.62, 1.00] [0.78, 1.00] | 0.857 | 0.929 | 26/2 | 0/22 | 1 | 1 | attn | deltanet |
| parity@mid | parity | 0.93 [0.42, 1.00] [0.88, 1.00] | 0.857 | 0.929 | 26/2 | 0/23 | 1 | 0.667 | gdn | gdn |

#### Barrido de LR (tamaño S, semilla 0; loss de validación)

| arch | lr=0.002 | lr=0.004 | lr=0.008 | lr=0.016 | best_lr | regret_shared | best_is_interior |
|---|---|---|---|---|---|---|---|
| attn | 3.05 | 2.94 | 2.89 | 3.04 | 8e-03 | 0.16 | 1 |
| gdn | 3.04 | 2.89 | 2.84 | nan | 8e-03 | 0.204 | 0 |
| mamba | 2.97 | 2.83 | nan | nan | 4e-03 | 0.139 | 0 |

#### Ranking a tamaño S (semilla 0) con LR común frente a LR propio para las 3 barridas (pares invertidos: 2 de 28)

| arch | loss_lr_comun | loss_lr_propio | rango_comun | rango_propio |
|---|---|---|---|---|
| mamba | 2.9712 | 2.8327 | 1 | 1 |
| hyena | 2.9886 | 2.9886 | 2 | 4 |
| gdn | 3.0416 | 2.8372 | 3 | 2 |
| attn | 3.0545 | 2.8948 | 4 | 3 |
| gla | 3.1377 | 3.1377 | 5 | 5 |
| deltanet | 3.2174 | 3.2174 | 6 | 6 |
| retnet | 3.2422 | 3.2422 | 7 | 7 |
| linattn | 3.5008 | 3.5008 | 8 | 8 |

#### Semillas por brazo para resolver una brecha a 2 SE con el ruido medido (n = ⌈2(2σ/brecha)²⌉)

| cond | sd_seed | sd_seed_rel | gap_rel | gap_nats | seeds_per_arm_2se |
|---|---|---|---|---|---|
| lmS | 0.0116 | 0.0037 | 0.003 | 0.00945 | 13 |
| lmS | 0.0116 | 0.0037 | 0.005 | 0.0158 | 5 |
| lmS | 0.0116 | 0.0037 | 0.010 | 0.0315 | 2 |
| lmS | 0.0116 | 0.0037 | 0.020 | 0.063 | 1 |
| lmL | 0.00882 | 0.0029 | 0.003 | 0.00917 | 8 |
| lmL | 0.00882 | 0.0029 | 0.005 | 0.0153 | 3 |
| lmL | 0.00882 | 0.0029 | 0.010 | 0.0306 | 1 |
| lmL | 0.00882 | 0.0029 | 0.020 | 0.0612 | 1 |

Cómo leer las columnas:
- `var_ratio_arch_over_seed`: componente de varianza entre arquitecturas sobre varianza entre semillas (ANOVA de un factor).
- `ICC`: correlación intraclase ICC(1).
- `test_retest_rho`: Spearman medio entre los rankings de semillas distintas.
- `frac_pairs_resolved_2se`: fracción de los 28 pares cuya brecha supera 2 SE.
- `median_adjacent_gap_over_sd`: mediana de la brecha entre vecinos del ranking, en desvíos de semilla.
- `p`: test F de "todas las arquitecturas iguales".
- `syn_mean` es un promedio de puntajes z, así que su media es 0 por construcción.
- `inv. entre resueltos`: pares invertidos entre los que el objetivo resuelve a 2 SE.
- `top2_in_keep4`: fracción del top-2 del objetivo que sobrevive a conservar el top-4 del proxy.
- En la tabla de semillas rige además el mínimo de 2.

Los bits por byte (`bpb_end` en `results/runs.csv`) van de 1,12 (mamba, L) a 1,38 (linattn, S).

### 2.4 Lecturas

**L1. Las sintéticas no predijeron la perplejidad: ρ ≈ 0 y más de la mitad de los pares resueltos invertidos.**
- Resultados de cada tarea:
  - MQAR: ρ = −0,05 (S) y −0,10 (L);
  - copia selectiva: −0,17 y −0,24;
  - paridad: 0,21 y 0,19;
  - agregado: −0,05 y −0,10.
- Se invierten 14 de 25 pares resueltos a tamaño S, más que el 50 % que daría el azar.
- El top sintético (deltanet) es 6.º–7.º en LM. Las dos mejores en LM (mamba y hyena) quedan en la mitad baja de MQAR, de copia selectiva y del agregado: **un corte del top-50 % por cualquiera de esas tres reglas las habría eliminado**.
- El IC por semillas es angosto (MQAR→S: [−0,14; 0,10]), así que no es ruido de medición: en este régimen las tareas miden otra cosa.
- El IC sobre arquitecturas es enorme ([−0,92; 0,75]): con 8 arquitecturas no hay conclusión general.

La lección no es que "las sintéticas no sirven", sino que **su validez depende del régimen**:
- con 1,5 M de tokens de TinyStories, la loss la domina el modelado local y el recall pesa poco;
- a presupuesto fijo, las sintéticas miden *velocidad de aprendizaje* de un mecanismo.

Es la advertencia de MAD ("more noise" entre clases) y de Zoology (recall resuelto perfecto por modelos que perdían en el Pile) [B], reproducida en miniatura. Por eso el programa valida cada tarea por separado contra bpb y contra la capacidad que dice medir.

**L2. Las sintéticas a presupuesto fijo tienen transiciones de fase: el ruido de semilla es bimodal.**
- Atención en MQAR: 0,22 / 0,89 / 0,20.
- GDN en MQAR: 0,64 / 1,00 / 1,00.
- Mamba en copia selectiva: 0,06 / 0,31 / 0,15.

Según la semilla, atención sale 7.ª, 3.ª u 8.ª de 8 en MQAR. La razón entre la varianza de las arquitecturas y la de las semillas es 3 en MQAR, 10–12 en las otras sintéticas y 220–430 en la loss de LM.

En la calibración (1 semilla, anecdótico, `results/calib_runs.csv`) aparecieron dos efectos más:
- cambiar sólo el init (de N(0; 0,02) a fan-in) movió GDN en MQAR de 0,47 a 0,08 (con 16 pares, T = 64);
- con los mismos ~500 pasos y el mismo batch, Mamba en copia selectiva quedó en 0,06 con un schedule de 488 pasos y llegó a 0,30 con uno de 2 000 (en la corrida de depuración, que además usa otra semilla de datos).

**L3. La señal contra ruido en LM es alta entre clases y baja entre las mejores.**
- σ_semilla = 0,0116 nats (0,37 %) a tamaño S y 0,0088 (0,29 %) a tamaño L. Se estima con 8 grados de libertad: el IC 95 % es ≈ [0,68; 1,9]×.
- ICC = 0,995–0,998, porque las brechas entre clases de juguete (hasta 17 % de la loss) son ~20× las de arquitecturas modernas a escala [B: 0,3–0,8 %].
- Entre las 4 mejores, las brechas son de 0,008–0,08 nats. **Mamba contra Hyena (0,008 a S y 0,009 a L, ~0,3 %) no se resuelve a ningún tamaño con 2 semillas**: el ganador del piloto no está determinado.
- Semillas por brazo para resolver a 2 SE: ~5 (S) o ~3 (L) para brechas de 0,5 %, y 13 u 8 para 0,3 %.

**L4. El LR común pesó más que el ruido y más que muchas brechas.**
- El LR común (2·10⁻³), elegido a priori como receta razonable, quedó 4× por debajo del óptimo de atención (8·10⁻³, interior: a 1,6·10⁻² empeora).
- Arrepentimiento del LR común:
  - atención: 0,160 nats (14 σ);
  - GDN: ≥ 0,204 (≥ 17,6 σ; óptimo en el borde);
  - Mamba: ≥ 0,139 (≥ 12 σ; sólo 2 puntos).
- Entre las tres barridas no cambia el orden (mamba < gdn < attn), pero las brechas sí:
  - **Mamba–GDN: 0,070 (6 σ) con LR común y 0,004 (0,4 σ) con su mejor LR probado**;
  - GDN–attn: 0,013 (1,1 σ) y 0,058 (5 σ).
- Si se ajusta el LR sólo a esas tres y no a las otras cinco, **2 de 28 pares se reordenan**: Hyena cae del 2.º al 4.º puesto sin que cambie nada de Hyena.

Es la versión de juguete de Melis et al. y de Wen et al. [B]: el esfuerzo de ajuste es parte del tratamiento.

**L5. De chico a grande (S → L) se conservó casi todo, pero es una escalera trivial.**
- ρ = 0,98 [0,73; 1,00]; 27 de 28 pares; top-3 conservado.
- La única inversión (deltanet–retnet) es un par que S no resolvía (0,008 < 2 SE = 0,023).
- La brecha GDN–attn crece de 0,014 (no resuelta) a 0,055 (resuelta).

Pero L es S con el doble de capas, el mismo ancho y los mismos tokens, y las clases están muy separadas. Es una **cota optimista** que no dice nada sobre 350M → 1.3B entre arquitecturas modernas (para eso está A3).

**L6. El corte temprano dentro de la misma escala fue la etapa más fiel.**
- A la mitad del entrenamiento, el ranking predice el final con ρ = 0,95 (S) y 0,98 (L) y 0 pares resueltos invertidos.
- La mitad del entrenamiento de S predice L final con ρ = 0,98.
- En las sintéticas, mitad → final: ρ = 0,93–0,95.

Es successive halving de juguete: en el embudo conviene que las etapas baratas sean **versiones cortas del mismo pretraining** antes que tareas distintas.

### 2.5 Límites del piloto

- **Escala y régimen**:
  - 0,1–1,05 M de parámetros y 1–1,5 M de tokens: un régimen muy previo al asintótico, donde el ranking mezcla velocidad de optimización con capacidad;
  - las brechas entre clases son ~20× las de arquitecturas modernas: la señal contra ruido "global" es optimista y sólo los pares cercanos se parecen al régimen real.
- **S → L no es una escalera real**: ×2 en parámetros (de 2 a 4 capas), mismo ancho, mismos tokens.
- **Implementaciones simplificadas**:
  - Mamba con expansión 1, N = 8 y log-decaimiento por paso recortado en −4;
  - GLA recortado en −1;
  - Hyena-lite;
  - RetNet sin xPos;
  - sin kernels optimizados, así que no se mide throughput.

  Una versión simplificada puede quedar en otro puesto que la oficial.
- **LR**: corridas principales con LR común; barrido de 3 arquitecturas, a tamaño S, con 1 semilla. GDN tiene el óptimo en el borde y Mamba sólo 2 puntos. Las sintéticas no se barrieron (MAD sí lo hace [B]).
- **Semillas**: 3 en las sintéticas y 2 en LM. El σ de LM tiene 8 grados de libertad. La 3.ª semilla de LM S se cortó por presupuesto (§2.6).
- **Tareas**:
  - un nivel de dificultad y presupuesto fijo;
  - la paridad a T = 32 la "resuelven" deltanet y gdn (0,97): es un efecto de longitud finita, no state tracking general (con β ∈ (0,1) no hay autovalores negativos);
  - no se midió recall *dentro* del LM, así que L1 sólo habla de perplejidad.
- **Forking paths**: después de ver corridas de calibración de 1 semilla se cambiaron la dificultad de las tareas y el init. Durante la corrida se cambió el tamaño L, se cortó una semilla y se extendió el barrido (§2.6). Un programa real lo prohíbe con pre-registro; acá queda documentado.
- **Datos**: TinyStories es lenguaje simple; con texto web o código el ranking podría cambiar.
- **Máquina**: GPU compartida con otros dos pilotos. Los tiempos por corrida no miden la eficiencia de las arquitecturas, y MPS no es bit a bit determinista.

### 2.6 Cómputo y cambios durante la corrida [M]

- **Antes del piloto principal (~14 min, estimado de los relojes)**:
  - benchmarks de CPU contra MPS y del tamaño por paso;
  - pruebas de los núcleos;
  - tokenización;
  - dos rondas de calibración de sintéticas (20 corridas, 531 s de proceso, en `results/calib_runs.csv`);
  - una corrida de depuración de Mamba (2 000 pasos, que verificó que aprende copia selectiva: 0,70 a los 1 750 pasos).
- **Piloto principal**: 09:07:01–10:04:33 = **57,5 min de reloj**; 110 corridas; 6 785 s de proceso en dos procesos concurrentes.
- **Total ≈ 72 min.**
- **Cambios durante la corrida, por presupuesto** (la GPU compartida hizo las corridas ~2× más lentas que en los benchmarks):
  1. el tamaño L pasó de D = 160, L = 4 a D = 128, L = 4, antes de empezar esa fase;
  2. LM S quedó en 2 semillas: la 3.ª se cortó;
  3. el barrido de LR quedó en {2, 4, 8}·10⁻³ (sin 1·10⁻³), sin el 8·10⁻³ de Mamba;
  4. se agregó attn a 1,6·10⁻² cuando su óptimo cayó en el borde.

  El reparto pasó de estático a una cola dinámica.

---

## 3. Veredicto del camino

**GO CON CAMBIOS** para "validar el embudo con arquitecturas conocidas antes de construirlo".

**Por qué go:**
- Es barato frente a lo que protege: 1,5–2,4·10⁴ H100-h a 3 meses, contra ≥ 10⁵ de una pasada del embudo.
- Da decisiones binarias pre-registradas por etapa.
- El piloto mostró que la metodología se implementa de punta a punta y que **detecta** los modos de falla que motivaron la recomendación, en miniatura (§1.4):
  - una etapa sintética que no predice;
  - un protocolo de LR que mueve las brechas más que el ruido;
  - ruido bimodal que una semilla no ve.

**Por qué "con cambios":**
- Tal como estaba planteado (`r1_embudo` §6), el programa habría medido mal dos etapas: las sintéticas a presupuesto fijo y el ranking con LR común.

**Lo que el piloto NO apoya:**
- La expectativa de que las etapas baratas *ordenen* arquitecturas. El prior razonable después del piloto, sumado a la bibliografía, es que las sintéticas terminen como filtro o eliminadas, y que la escalera chica ordene entre clases separadas pero no entre vecinos.
- Por eso el embudo de 10⁵ candidatos es **no-go como ranker** hasta que A2 y A3 demuestren lo contrario.

### 3.1 Qué cambió en el diseño a escala por el piloto

1. **Sintéticas hasta saturar, medidas como "fracción de semillas que resuelve" y "pasos hasta resolver"**, con ≥5 semillas en las tareas con transición de fase. Filtro previo: ρ test-retest ≥ 0,8 (MQAR no lo pasó: 0,77).
2. **Validar cada sintética contra la capacidad que dice medir y contra bpb, por separado.** En el piloto fueron ortogonales a la perplejidad.
3. **LR por arquitectura obligatorio en las etapas que ordenan**, con la grilla extendida hasta un óptimo interior y el mismo esfuerzo para todas. El schedule se fija por etapa.
4. **Semillas según el σ que mida A1**: n = ⌈2(2σ/brecha)²⌉. Con el σ relativo del piloto (0,3–0,4 %), una brecha de 0,5 % pide 3–5 semillas y una de 0,3 % pide 8–13. Si a escala el σ resulta parecido, A4 necesita ≥3 semillas en los pares cercanos.
5. **Etapas baratas como versiones cortas del mismo pretraining** (corte a mitad del entrenamiento, successive halving), que fueron lo más fiel del piloto, y evaluación a mitad del entrenamiento en A3.
6. **Potencia**: con 8 arquitecturas el IC de ρ sobre arquitecturas va de −0,9 a 0,8. A escala, ≥20 arquitecturas, y decisiones basadas en pares resueltos y supervivencia del top-k, no en ρ.

### 3.2 Los tres riesgos principales

1. **La fidelidad medida no transfiere a candidatos nuevos.**
   - El programa calibra con arquitecturas conocidas; el embudo existe para las que no se les parecen.
   - El piloto muestra que la validez de una etapa depende del régimen.
   - Mitigación: la prueba ciega B3, con umbrales congelados. Si falla, el embudo es un diagnóstico, no un descubridor.
2. **El protocolo pesa más que la arquitectura.**
   - En el piloto, el LR común costó 12–18 σ y un cambio de init movió una sintética de 0,47 a 0,08.
   - A escala, μP no transfiere a SSM ni a GDN sin derivación propia [B].
   - Hay dos riesgos:
     - medir la receta y no la arquitectura;
     - que el barrido por arquitectura multiplique ×4–×8 el costo de las etapas que ordenan y haga inviable el volumen de candidatos.
3. **La referencia o la métrica objetivo no son las que importan.**
   - 1.3B/100B puede no predecir 7B con ≥1T tokens: la brecha de MMLU de NVIDIA bajó de ~15 a ~1,4 puntos entre 1,1T y 3,5T [B].
   - bpb y capacidades pueden ordenar distinto.
   - Si la métrica y la escala objetivo no se fijan antes de A1, el programa valida contra el blanco equivocado. Y el 7B se lleva cerca de la mitad del presupuesto a 6 meses.

---

## 4. Qué está medido y qué está estimado

| Afirmación | Marca |
|---|---|
| Todas las cifras de §2.3–§2.4, §1.4 y la tabla del §0 sobre el piloto | [M], en esta máquina, 8-dic-2026 |
| σ relativo "a escala", número de semillas necesarias a escala | [E]: se extrapola el σ del juguete; A1 lo mide |
| Costos del programa (§1.2) | [E]: `program_costs.py`, con 6ND, MFU 25–40 % (0,5–2 % en sintéticas) y sin margen operativo |
| Umbrales de éxito y parada | [E]: elegidos, no derivados. El 85 % de pares no tiene ancla empírica en arquitecturas (`r2_hechos` §3.6) |
| Brechas entre arquitecturas modernas (0,3–0,8 %), MAD, Zoology, NVIDIA, μP | [B], vía `r1_embudo` y `r2_hechos` |

## 5. Reproducción

Todo corre con el Python de `venv_np2`. Los datos van a la caché de HF y al scratchpad, nunca al repo.

```bash
PY=/private/tmp/claude-501/s/407049703035/scratchpad/venv_np2/bin/python
cd /Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/embudo

# 0. núcleos: formas por chunks contra la recurrencia secuencial (float64) y causalidad (~2 s)
OMP_NUM_THREADS=2 $PY mixers.py

# 1. datos: baja TinyStoriesV2-GPT4-valid.txt a la caché de HF, entrena el BPE y tokeniza
#    en el scratchpad (~10 s); la ruta se cambia con EMBUDO_SCRATCH
OMP_NUM_THREADS=2 $PY data.py

# 2. piloto: dos trabajadores de 1 hilo con cola dinámica sobre MPS (~60 min en un M1
#    compartido). Reanudable: saltea lo que ya está en results/runs.csv
./run_pilot.sh                     # = syn,lmS,lr,lmL ; o p. ej. ./run_pilot.sh lmL
                                   # (para re-correr todo, mover antes results/runs.csv)

# 3. análisis y costos del programa (corren también al final de run_pilot.sh)
$PY analyze.py                     # results/*.csv + results/tables.md
$PY program_costs.py               # results/program_costs.csv
```

Para regenerar sólo las tablas, basta el paso 3 sobre `results/runs.csv`. La semilla fija el init y el orden de los datos. MPS no es bit a bit determinista: al repetir, puede variar el cuarto decimal de la loss.

## 6. Archivos

| Archivo | Contenido |
|---|---|
| `mixers.py` | Los 8 mezcladores, los núcleos por chunks, el esqueleto con parámetros igualados y `selftest()` |
| `data.py` | Generadores de MQAR, copia selectiva y paridad; preparación de TinyStories (BPE de 2 048) |
| `train.py` | Una corrida = (tarea, arquitectura, tamaño, semilla, LR). Planes `syn`, `lmS`, `lr`, `lmL`, `calib`; modo `--worker` (cola dinámica) o `--shard` |
| `analyze.py` | Señal contra ruido, concordancias con dos IC, pares S→L, LR, semillas necesarias |
| `program_costs.py` | Costos [E] del programa |
| `run_pilot.sh` | Corre todo |
| `results/runs.csv` | Las 110 corridas del piloto (una fila por corrida: métricas al 50 % y al 100 %, bpb, parámetros, tiempo) |
| `results/calib_runs.csv` | Las 20 corridas de calibración (configuraciones anteriores; no entran al análisis) |
| `results/summary_by_arch.csv`, `snr.csv`, `concordance.csv`, `pairs_S_to_L.csv`, `lr_sensitivity.csv`, `lr_rank_effect.csv`, `seeds_needed.csv`, `program_costs.csv`, `tables.md` | Salidas del análisis |
| `logs/` | Registros de la corrida (`syn_*`, `lmS_*`: reparto estático; `worker_*`: cola dinámica; `orchestrate.log`: el traspaso) |
