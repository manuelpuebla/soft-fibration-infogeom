# Experimentos para avanzar con la propuesta: decisión

8 de diciembre de 2026. Contexto: `../eval_propuesta/README.md` (la evaluación de la propuesta) y `ENTORNO.md` (el entorno de los pilotos).

**Cómo se decidió.** Cada camino tuvo un piloto medido en un M1 y una revisión adversarial independiente. La revisión reprodujo los números con otro entorno y atacó la metodología, el código y la novedad. Lo que sigue es la síntesis; el detalle está en cada `INFORME.md` (piloto) y `REVISION.md` (revisión).

| Camino | Piloto | Revisión | Decisión |
|---|---|---|---|
| **Embudo**: validar la fidelidad de las etapas baratas con arquitecturas conocidas | GO con cambios; NO-GO a usar sintéticas como ranker | GO con cambios; dos bloqueantes en el programa | **1.º GO: fase 0 con checkpoints públicos** |
| **Compilador**: ley de estado → forma por chunks → kernel, verificado | GO con cambios | NO-GO a 2 personas × 6 meses; GO a una etapa 0 | **2.º GO acotado: etapa 0 de 3 semanas** |
| **Marco**: costos de sustitución anclados y distancia funcional | GO con cambios | NO-GO para el embudo; GO a un solo experimento de conversión | **3.º GO mínimo, fuera del embudo** |

---

## 1. Embudo: el camino que más informa a la propuesta

**Medido en el piloto** (8 mezcladores verificados contra su recurrencia, 110 corridas):
- Las sintéticas (MQAR, copia selectiva, paridad) no predicen la pérdida en TinyStories: ρ entre −0,24 y 0,21. Cortando por la mitad superior en sintéticas se eliminaban las dos mejores.
- La receta pesa más que la arquitectura: un LR común cuesta entre 6 y 26 σ, más que todas las brechas del top-4.
- El ruido de semilla en sintéticas es bimodal; en LM, σ ≈ 0,3 % de la pérdida.

**Corregido por la revisión:**
- El negativo de las sintéticas es real *en este régimen*, pero ese régimen es justamente uno en el que no deberían predecir. Es un *prior*, no una medición a escala.
- "El corte a mitad del entrenamiento es la etapa más fiel" no se sostiene: su ρ es la misma que hay entre dos semillas, y elige mal al ganador en los dos tamaños.
- El costo del programa original estaba subestimado 1,7–2× (2,6–4,7·10⁴ H100-h a 3 meses).

**Decisión: fase 0 (mes 1, ~1,7–3,2·10³ H100-h).** Ya existen checkpoints públicos que responden primero las mismas preguntas, por unas diez veces menos que reentrenar:
- 8 arquitecturas a 1,3B y 2,7B entrenadas con 100B tokens de SlimPajama;
- escaleras de 130M a 2,8B sobre el Pile (Mamba, Mamba-2, Pythia, RWKV-7);
- semillas de Pythia hasta 410M.

Con ellos:
1. Medir si las sintéticas, entrenadas hasta saturar, con LR por arquitectura y ≥ 5 semillas, **filtran** sobre las 8 referencias.
2. Medir si una escalera chica, de 60M a 350M, ordena lo que pasa a 1,3B y 2,7B.
3. Replicar 2 checkpoints en el pipeline propio, para medir cuánto pesa el código y la receta.

**Compuerta al mes 1**, con umbrales congelados antes: si una etapa no filtra sobre las referencias públicas, sale del embudo como ranker. Recién después se entrena, a 1,3B, sólo lo que falta en público (10–12 arquitecturas, no 20, con chequeo de LR).

## 2. Compilador: sobrevive un hueco angosto

**Se reproduce:**
- equivalencia bit a bit en 6 leyes;
- gradientes;
- el scan ingenuo d×d hace entre 40 y 170 veces más FLOPs con d = 128.

**No se sostiene:**
- **Lean.** Dos de los tres fragmentos no compilaban. El piloto los dio por buenos porque `lean_run_code` con `import Mathlib` completo acepta cualquier cosa, incluso `1 = 2` (lo comprobé). El revisor los reparó.
- **NaN silenciosos.** Con compuertas 0, negativas o con underflow, la plantilla da entre 61 y 100 % de salidas no finitas. El derivador acepta esas leyes sin avisar.
- **Velocidad.** El "0,83–1,08× contra el kernel a mano" es una tautología: los dos hacen las mismas 36 operaciones.
- **Tolerancias.** Con β ≈ 2 y claves correlacionadas se rompen.
- **El "429/432".** No discrimina: casi todas las configuraciones son de predicción trivial.

**Novedad:**
- flash-linear-attention ya tiene kernels genéricos DPLR/IPLR.
- *FlexLinearAttention* (ICLR 2026) ya compila atención lineal a kernels Triton por chunks.
- Las "reglas de cierre" son un programa de compilación de 1994.
- Sí: nadie deriva automáticamente la forma por chunks; las leyes de 2026 se siguen derivando a mano.

Lo que sobrevive es sobre todo **elegir automáticamente el método numérico según los datos**, y certificar plantillas si hay un enlace real al código ejecutado.

**Decisión: etapa 0 (3 semanas, 1 persona, ≤ 20 H100-h), con compuertas.**
- **0b.** El DPLR genérico de FLA contra sus kernels dedicados, en H100, forward + backward. Si el genérico rinde ≥ 0,85× en 4 de 5 leyes, la especialización no tiene mercado.
- **0c.** La suite numérica adversa contra FLA. Si FLA ya lo maneja todo, el ángulo numérico se achica a documentar; si falla, ése es el objetivo del programa.
- **0a, 0d.** Instrumento Lean confiable (compilar con `lake`, control negativo, `#print axioms`) y arreglo del IR.

Si pasa: como mucho 1,5–2 personas × 6 meses y ≤ 270 H100-h, sin el mapa de Pareto (que reintroduce el problema de fidelidad del embudo).

## 3. Marco (geometría de la información): no entra en el embudo

**E1** compara 25 modelos con el mismo tokenizador: semillas de Pythia, Mamba-130m y RWKV-4-169m, sobre un texto que ninguno vio.
- La arquitectura se distingue de la semilla (R ≈ 1,2, robusto con bootstrap jerárquico).
- Descontando el piso de semilla y la diferencia de pérdida, lo propio de la arquitectura es del 1 al 26 %, según cómo se ajuste. La cifra depende del ajuste y extrapola fuera del rango calibrado.
- La única firma localizada, que RWKV-4 copia peor, replica Zoology y la detecta igual la pérdida por sonda.
- KL, Hellinger y JS son intercambiables; Aitchison falla.

**E3-lite** sustituye bloques de GPT-2 sin entrenar y elige con un MIP tipo Puzzle.
- La suma de costos aislados ordena bien (ρ = 0,93). La interacción es local: +32 % entre bloques adyacentes, +1 % a distancia ≥ 5.
- **Hellinger contra KL es un exponente, no una geometría.** Con KL chica, KL ≈ 4H². Eso cambia la elección en 1 de 7 presupuestos.
- **La cota telescópica es un teorema** (desigualdad triangular más Minkowski): se cumple por definición. Además, para calcular su último término hay que construir el modelo compuesto, que ya da el costo exacto, así que no sirve para elegir.
- **El MIP elige justo donde el modelo de costos más se equivoca:** costo real 1,6–3,4× el predicho.

**Lo único que la geometría aporta, medido por la revisión.** Los términos cruzados de Fisher, G_cd = Cov(log p_c/p₀, log p_d/p₀), es decir P2.5 de la nota:
- Se calculan con las corridas aisladas, sin medir ningún par.
- Predicen la interacción tan bien como una regla ajustada con 120 pares medidos (Spearman 0,70 contra 0,67).
- A escala de Puzzle es la diferencia entre O(n) y O(n²) evaluaciones.

Pero:
- es técnica conocida en cuantización (CLADO) y en poda (Combinatorial Brain Surgeon);
- sólo vale en el régimen local: sin guardas el MIP elige peor que Puzzle;
- no se probó después de destilar los bloques, que es lo que hace Puzzle de verdad.

**Decisión:**
- **NO-GO para el embudo de pre-entrenamiento.** Ningún número sugiere que el marco reduzca evaluaciones del embudo. Medir novedad o diversidad por la distribución de salida da casi lo mismo que mirar la pérdida.
- **GO a un solo experimento de conversión tipo Puzzle**, parado en la semana 2 con ~10 H100-h. Usa un padre de 0,4–1B con bloques destilados localmente. Las hipótesis, pre-registradas:
  - (a) Fisher predice la interacción en ≥ 100 pares;
  - (b) la regla con Fisher y guardas le gana, después de GKD, a Puzzle y a la re-puntuación iterativa (SLEB).
  - Si (a) falla o (b) no le gana a SLEB, se cierra.

## 4. Qué se descarta

- Las sintéticas como ranker, hasta que la fase 0 diga otra cosa.
- Una referencia de 20 arquitecturas a 1,3B con un LR transferido sin chequear.
- El compromiso grande en el compilador antes de la medición 0b en H100.
- Hellinger, Aitchison y la cota telescópica como aportes del marco al embudo.
- La distancia funcional en texto genérico como medida de novedad.

## 5. Herramientas que fallaron (y afectan a otros proyectos)

- **NumPy 1.26.4 con Python 3.14** sobrescribe arrays locales de 256 KiB o más. Afectó dos resultados de `gdl_info` (H7.8 y H7.6b), ya corregidos; ver `../bitacora.md`.
- **`lean_run_code` con `import Mathlib` completo** devuelve `success` para teoremas falsos. Hay que usar imports puntuales o `lake env lean`, con un control negativo.
- **`bmm` en MPS** es impreciso con un vocabulario de 50 277: arruinó una primera corrida de E1. Se corrigió calculando en CPU.

## 6. Primer mes, en concreto

| Semana | Embudo | Compilador | Marco |
|---|---|---|---|
| 0 | Fijar la métrica, la escala objetivo y los umbrales; confirmar los datos de los checkpoints | Instrumento Lean confiable; pedir H100 | Pre-registrar (a) y (b) |
| 1–2 | Evaluar los checkpoints públicos; sintéticas a saturación con LR por arquitectura | 0b (DPLR contra dedicados) y 0c (suite adversa) | Destilación local y medición de (a): **parada** |
| 3–4 | Escalera chica; replicar 2 checkpoints | Arreglo del IR; compuerta | (b), sólo si (a) pasa |
| Fin del mes | **Compuerta**: qué etapas quedan en el embudo | **Compuerta**: sigue o se cierra | Se cierra o queda como estimador de interacciones para conversión |

Cómputo del mes: ~1,7–3,2·10³ H100-h, casi todo del embudo; compilador ≤ 20 y marco ~10.

## 7. Pendiente de decisión (8-dic, tarde)

Dos estudios posteriores, con propuestas y revisiones adversariales. Proponen cambios que **no** se aplicaron a este documento:

- `originalidad/`: el protocolo para que agentes propongan leyes verificables. `RESPUESTA_CORREGIDA.md` es la versión corregida; al lado están las tres críticas.
- `monoides/`: monoides de CDL, fibraciones de Velarde y autómatas. `CONCLUSIONES.md` §4 propone:
  - tres chequeos más en 0c (invariancia al tamaño de chunk, auditoría "sin inversos", condicionamiento del producto prefijo);
  - un ítem 0f para PD-SSM por chunks, condicionado a la métrica y posterior a 0b;
  - una hipótesis (c) de Hankel en el marco;
  - 0e sólo dentro de lo afín, con una compuerta temprana.

  El orden de este documento no cambia.
