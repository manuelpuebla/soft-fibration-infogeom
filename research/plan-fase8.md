# Plan Fase 8 — El gradiente informacional: usar la geometría como *operador*, no solo como *distancia*

**Estado: PLANIFICACIÓN — en discusión. NADA testeado todavía.** Este doc fija el marco y las avenidas falsables; las decisiones de diseño abiertas (§8) hay que cerrarlas *antes* de correr el primer experimento.

---

## 0. Tesis de la fase

Las Fases 1–7 fueron **descriptivas**: establecimos que las fibras suaves existen, que la geometría que las detecta la dicta el ruido, y —el hallazgo más fuerte— que el ruido de la atención **es** info-geométrico (medible, $\beta\approx0.77$, consistente entre arquitecturas). La Fase 8 es **operacional**: si la geometría es informacional, dejemos de solo *medirla* y empecemos a *operar* con ella. La geometría de la información no es solo un catálogo de distancias (KL, Fisher–Rao): trae una **conexión** y por lo tanto un **gradiente** (el *natural gradient* de Amari), un **transporte paralelo** y unas **geodésicas**. La pregunta madre de la fase:

> **Ahora que medimos que la geometría es informacional, ¿el gradiente (y la agregación, el transporte, el flujo) *informacionales* mejoran lo que sus versiones euclídeas hacen hoy en LLMs?**

Es, explícitamente, el lugar donde la info-geometría **compite con / corrige** el mundo del gradiente euclídeo —el toolkit estándar de LLMs (importancia de cabezas, pruning, atribución, optimización)—. No buscamos reemplazarlo: buscamos ver si **corregirlo informacionalmente** (medir la sensibilidad en la métrica correcta) gana algo.

---

## 1. De dónde venimos, y el caveat de los DOS manifolds

Insumo de la Fase 7 / auditoría: la atención responde a perturbaciones de forma multiplicativa (Fisher-like), no euclídea; las cabezas forman fibras suaves; el over-smoothing es colapso de fibras; el cúbico $\|T\|$ modula la tensión ($\rho=0.771$ en sintético). Todo eso es *descriptivo*. La Fase 8 lo vuelve *prescriptivo*.

**El caveat más importante (a no perder de vista nunca):** hay **dos geometrías de Fisher distintas** en juego, y mezclarlas es la trampa central.

- **M1 — el manifold de los parámetros.** La Fisher de la distribución de salida del modelo $p_\theta(y\mid x)$. Acá vive el natural gradient *de optimización* (K-FAC, Shampoo). Es donde uno corregiría un *score de importancia* o un *paso de entrenamiento*.
- **M2 — el símplex de las filas de atención.** La Fisher–Rao sobre las distribuciones softmax. Es **donde nosotros medimos** ($\beta$, $\|T\|$, las fibras).

Algunas avenidas viven en M1 (H8.1 importancia), otras en M2 (H8.2/H8.3/H8.4/H8.5 operan sobre distribuciones). Cada hipótesis debe declarar **en qué manifold opera** y por qué eso es lo correcto. Conflar M1 y M2 ("medimos la geometría de la atención ⇒ usemos esa geometría en el gradiente de los parámetros") es un salto **no** justificado; parte del trabajo de la fase es tender el puente con cuidado o reconocer que son cosas distintas.

---

## 2. Avenidas (H8.1–H8.5)

Formato: **pregunta falsable · manifold · experimento e infra · baseline · gana si / muere si · costo · biblio · cross-link a teoremas.**

### H8.1 — Importancia/poda de cabezas *informacional* (el puente directo)
- **Pregunta.** ¿Un score de importancia de cabezas medido en la métrica de Fisher (natural-gradient / Gauss–Newton) poda mejor, a igual nº de cabezas, que el score euclídeo de gradiente (Michel)?
- **Manifold.** M1 (sensibilidad de la loss), con la opción de un score híbrido que pese por la geometría M2 de las filas.
- **Experimento / infra.** Un modelo (distilbert/bert) + una tarea con métrica (perplejidad MLM, o una downstream chica con accuracy). Computar (i) el score de Michel ($\approx|\partial L/\partial\,\text{mask}|$, forward+backward), (ii) una versión corregida por Fisher (Fisher empírica / diagonal / K-FAC-style sobre la contribución de cada cabeza). Podar top-$k$ por cada criterio, comparar retención de la métrica. Test estadístico pareado (muchos inputs/seeds), reportando binomial/IC —aprendimos en la auditoría a no vender direccional como significativo.
- **Baseline.** Michel (gradiente euclídeo), Voita (gates $L_0$, si es viable), random, y norma-de-activación/magnitud.
- **Gana si.** El score Fisher-corregido retiene la métrica **significativamente** mejor que el euclídeo a igual #cabezas. **Muere si.** Empata o pierde (resultado igual de valioso: diría que la corrección informacional no aporta sobre el gradiente crudo).
- **Costo.** Medio (necesita backprop para los scores + una aproximación de Fisher; la diagonal/empírica es barata).
- **Biblio.** Amari (natural gradient, 1998); Martens–Grosse (K-FAC, 2015); Michel et al. 2019; Voita et al. 2019; Molchanov et al. (pruning vía Taylor).
- **Cross-link.** **T3** — la corrección de Fisher *es* "la geometría apareada" aplicada al gradiente; un win acá es evidencia directa de la cota cúbica/optimalidad.

### H8.2 — Agregación geometría-matcheada
- **Pregunta.** Reemplazar la media aritmética con que el transformer agrega los *values* por un centroide apareado a la geometría (e-centroide / media de Fisher), ¿cambia la separabilidad de fibras o la robustez?
- **Manifold.** M2 (pero con una sutileza, abajo).
- **Sutileza de diseño (a discutir, §8).** La salida de atención $\sum_i a_i v_i$ es una media **aritmética** de los *values* $v_i$, que **no son distribuciones** (son vectores arbitrarios). El centroide e/Fisher aplica a las *distribuciones* (los pesos $a_i$, que sí están en el símplex), no a los values. Así que esta avenida tiene dos encarnaciones honestas: **(b1)** quedarse en nuestro pipeline sintético/controlado (donde los objetos agregados *son* distribuciones y ya tenemos los centroides e/m/Fisher — `run_alpha`, `run_duality`) y hacer ahí la pregunta operacional; **(b2)** una "atención distribucional" donde lo que se agrega son distribuciones (entre cabezas/capas), no value-vectors. Empezar por (b1).
- **Baseline.** Agregación aritmética estándar.
- **Gana si.** El centroide apareado mejora una métrica de separación/recuperación o la robustez al ruido. **Muere si.** Igual.
- **Costo.** Bajo en (b1, sintético); alto en (b2, real: cambiar la agregación rompe pesos pre-entrenados → fine-tune o setup sintético primero).
- **Biblio.** Nielsen (centroides); nuestros `run_alpha`/`run_duality`; la línea OT/Wasserstein de agregación (WWL, OT-GNN) como agregación competidora.
- **Cross-link.** **T1/T3** (dualidad del centroide).

### H8.3 — `‖T‖` (cúbico de Amari) como diagnóstico de curvatura/salud
- **Pregunta.** ¿`‖T‖` computado sobre la atención predice *dónde* el natural gradient ayuda (H8.1), *dónde* la poda es segura, y *dónde* el over-smoothing pega más fuerte (H8.5)?
- **Manifold.** M2.
- **Experimento / infra.** Portar el estimador de `‖T‖` de sintético (`run_cubic`, donde ya correlaciona $\rho=0.771$ con la tensión) a las filas de atención reales (vía el gap $e/m$ / momentos de tercer orden por capa/cabeza). Correlacionar `‖T‖` local con: (i) la ganancia de nat-grad sobre euclídeo, (ii) el daño de podar esa cabeza, (iii) la tasa de colapso por capa.
- **Baseline.** Sin diagnóstico (predicción al azar).
- **Gana si.** Correlación significativa entre `‖T‖` y al menos una de las tres cantidades. **Muere si.** Nula.
- **Costo.** Bajo–medio (es medición + correlación; barato y sin labels).
- **Biblio.** Amari (tensor de Amari–Chentsov); nuestro `run_cubic`.
- **Cross-link.** **T3** (`‖T‖` *es* el coeficiente de la cota del mismatch). Es el diagnóstico que **aterriza** T3 con un número medible.

### H8.4 — Transporte paralelo / interpretabilidad *(la más exploratoria)*
- **Pregunta.** ¿El transporte paralelo (de las conexiones duales) da una noción útil de "la misma cabeza/distribución a través de capas" mejor que la comparación naive (L2/coseno)?
- **Manifold.** M2.
- **Experimento / infra.** Implementar transporte ($e$- o $m$-transport / Levi-Civita de Fisher) sobre el símplex; definir una tarea de "correspondencia de cabezas entre capas"; comparar el matching transportado contra el naive. **El cuello de botella es la métrica de éxito** (es la avenida más blanda): hace falta una señal-verdad (p. ej. efecto de ablación, o función conocida de la cabeza) contra la cual validar.
- **Baseline.** Comparación euclídea/coseno; métodos existentes de circuit-tracing.
- **Gana si.** Identifica equivalencias cross-capa que la euclídea no, validadas contra la señal-verdad. **Muere si.** No aporta sobre lo existente.
- **Costo.** Medio–alto; diseño de la métrica es lo difícil.
- **Biblio.** Amari–Nagaoka (transporte, conexiones duales); literatura de interpretabilidad mecanística / circuit-tracing (para definir baseline y ground truth).
- **Cross-link.** Conceptual (más suelto).

### H8.5 — Flujo natural vs euclídeo / over-smoothing
- **Pregunta.** ¿La dinámica de message-passing bajo *natural-gradient flow* (flujo en la métrica de Fisher) colapsa más lento —menos over-smoothing— que bajo flujo euclídeo?
- **Manifold.** M2.
- **Experimento / infra.** Modelar la dinámica capa-a-capa como un flujo de gradiente; medir la tasa de colapso (energía de Dirichlet / coseno medio inter-token) bajo flujo euclídeo vs natural. Empezar sintético (`run_oversmoothing`, `run_sync`) y después real (`run_attn2`, el 0.08→0.59 que ya medimos).
- **Baseline.** Flujo euclídeo estándar.
- **Gana si.** El flujo natural tiene tasa de colapso medible-mente menor. **Muere si.** Igual.
- **Costo.** Medio (simulación + medición).
- **Biblio.** Amari (nat-grad); Rusch–Bronstein (survey de over-smoothing / energía de Dirichlet); Dong et al. (rank collapse); nuestros `run_oversmoothing`/`run_sync`.
- **Cross-link.** **T4** (sincronía robusta) y la relectura del over-smoothing.

---

## 3. Orden de ataque / DAG

```
   H8.3  (medir ‖T‖ en atención: barato, alimenta a las demás)
     |
     v
   H8.1  (poda informacional vs Michel) ---- el primer experimento real
     |        \
     v         v
   H8.5      H8.2(b1 sintético)
 (flujo)    (agregación)
                       \
                        v
                      H8.2(b2 real) / H8.4  (caras/costosas/exploratorias, al final)
```

- **Primero H8.1** (es el puente directo, baseline clarísimo, lo más "vendible" si gana) — pero **H8.3 lo precede o lo acompaña**, porque medir `‖T‖` es barato y te da el diagnóstico que explica *por qué* H8.1 gana o pierde.
- **Después H8.5 y H8.2(b1)** (dinámica y agregación en setting controlado).
- **H8.2(b2 real) y H8.4 al final** (requieren cirugía del modelo o diseño de métrica difuso).

---

## 4. Riesgos transversales

- **El natural gradient es caro** (invertir Fisher). Casi todo el valor práctico depende de si las **aproximaciones baratas** (diagonal, empírica, K-FAC) preservan el beneficio. Plan B: si la versión exacta gana pero la barata no, el resultado es "interesante pero no práctico" — hay que decirlo.
- **Baselines fuertes.** Michel/Voita están probados. La vara para "ganamos" es alta y honesta: significancia estadística, no direccional (lección de la auditoría).
- **M1 vs M2.** Riesgo conceptual recurrente; cada experimento declara su manifold.
- **Cirugía sobre pesos pre-entrenados** (H8.2 real): cambiar la agregación invalida el entrenamiento → o fine-tune o sintético-primero.
- **Métrica de éxito difusa** (H8.4): puede no haber un ground truth limpio; mantenerla exploratoria y de baja prioridad.

---

## 5. Bibliografía nueva a estudiar (por avenida)

*(Marcar `[B]` lo que ya está en `biblioteca/`; lo demás, a bajar e indexar con study-biblio cuando arranquemos.)*

- **Núcleo (todas):** S. Amari, *Natural Gradient Works Efficiently in Learning*, Neural Computation 10(2) 1998. Amari–Nagaoka, *Methods of Information Geometry* (transporte, conexiones duales) — la base de M1/M2.
- **H8.1:** Martens & Grosse, *Optimizing Neural Networks with Kronecker-factored Approximate Curvature* (K-FAC), ICML 2015; Michel, Levy, Neubig 2019 `[B-pendiente]`; Voita et al. 2019; Molchanov et al., *Pruning CNNs for Resource Efficient Inference* (Taylor importance), ICLR 2017.
- **H8.2:** Nielsen–Sun (centroides en el símplex) `[B]`; WWL (Togninalli 2019) / OT-GNN — agregación competidora.
- **H8.3:** Amari (cúbico) `[B parcial]`; nuestro `run_cubic`.
- **H8.4:** Amari–Nagaoka (transporte paralelo); literatura de circuit-tracing / interpretabilidad mecanística (a elegir el baseline).
- **H8.5:** Rusch, Bronstein, Mishra, *A Survey on Oversmoothing in GNNs* (arXiv:2303.10993); Dong et al. (rank collapse, ICML 2021) `[B]`.

---

## 6. Criterio de cierre de la fase

La fase es un **éxito** si:
- **(fuerte)** al menos una avenida —idealmente **H8.1**— bate su baseline con **significancia estadística**; o
- **(igual de válido)** produce un **negativo limpio e informativo** (p. ej. "la corrección informacional del gradiente no aporta sobre Michel, y `‖T‖` explica por qué"): eso *cierra* una pregunta abierta del campo, que es valioso.

La fase **fracasa** solo si quedan resultados direccionales-no-significativos sin diagnóstico (el error que la auditoría nos marcó en pruning) — eso no se reporta como hallazgo.

---

## 7. Cross-link con el documento de teoremas

Esta fase es el **motor experimental** de `teoremas-candidatos.md` (su §10 "anclaje empírico"):

| Avenida | Aterriza | Qué hipótesis del teorema verifica |
|---|---|---|
| **H8.1 + H8.3** | **T3** (dualidad óptima + cota cúbica) | que la geometría apareada *mejora* algo medible, y que `‖T‖` es el coeficiente |
| **H8.5** | **T4** (sincronía robusta) | que la geometría informacional cambia la tasa de colapso (dinámica) |
| **H8.2** | **T1/T3** (centroide/dualidad) | que el centroide apareado separa mejor |

Es decir: `plan-fase8.md` (experimento) y `teoremas-candidatos.md` (teoría) son **dos pistas acopladas**. Un win en H8.1/H8.3 no es solo un mejor pruner: es la evidencia que hace que T3 deje de ser circular (§1.5 del doc de teoremas).

---

## 8. Preguntas de diseño abiertas (CERRAR antes de testear — seguimos discutiendo)

Esto es lo que falta decidir, y lo que quiero discutir antes de correr nada:

1. **¿Qué Fisher para H8.1?** ¿La empírica de la salida del modelo (M1, estilo K-FAC), o una sensibilidad pesada por la Fisher–Rao de las filas (M2 → M1)? Hay un salto conceptual a justificar acá; es *la* decisión de la avenida.
2. **¿Qué tarea/métrica?** ¿Perplejidad MLM (barato, sin labels) o una downstream con accuracy (más convincente, más caro)? Define cuán fuerte es la evidencia.
3. **¿Cómo definimos `‖T‖` sobre softmax rows reales?** El estimador sintético de `run_cubic` no es directamente portable; hay que elegir (momentos de tercer orden, gap $e/m$, o curvatura local de la entropía).
4. **H8.2: ¿(b1) sintético o (b2) real primero?** (b2) requiere fine-tune; ¿vale el costo, o (b1) ya responde la pregunta conceptual?
5. **¿Modelos y escala?** Seguimos con distilbert/bert/gpt2 (consistencia con Fase 7) o subimos a algo más grande para que el pruning sea relevante a la práctica.
6. **¿Aproximación de natural gradient aceptable?** Diagonal vs K-FAC vs exacto-en-juguete: ¿qué nivel de aproximación cuenta como "el natural gradient" para nuestras conclusiones?

*Ninguna de estas se cierra acá. Las dejo listadas para la discusión.*
