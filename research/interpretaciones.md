# Interpretaciones — el ancla conceptual

> Documento para **volver a leer**. No es cronológico (eso es `bitacora.md`) ni resultados por fase (eso es `resultados-*.md`) ni índice (eso es `REGISTRO.md`). Es la **síntesis conceptual** del proyecto, pensada para retención.

> **Revisión 2026-06-09:** incorpora la auditoría externa (`research/auditoria-externa-2026-06-09.md`); ver caveats en §3, §5 y §6.

---

## 1. El papel de K (la cantidad de fibras)

**K = número de fibras = número de clases de equivalencia = número de clusters.** *No* es el tamaño de cada fibra (los tamaños varían: una de 7, una de 2, singletons…). K es la **cardinalidad de la partición**.

**Tres regímenes según de dónde viene K:**
1. **Fibración exacta (grafo limpio):** K lo da la **topología**, determinista — lo computás con el balanced coloring (la partición equitativa más gruesa). Es un **dato**, no un hiperparámetro.
2. **Fibración suave (tolerancia ε):** K = K(ε) es una **elección de resolución**. La exacta es la más fina de la torre K(ε) (K máximo); aflojar ε **baja** K. **K y ε son duales.**
3. **Transformer / atención blanda:** **NO hay K topológico** (no hay isomorfismo discreto de in-trees). K es **emergente y dependiente de la resolución** → hay que *estimarlo o elegirlo*. Es el **régimen difícil** (sin oráculo).

---

## 2. Velarde vs nosotros — settings, ventajas, límites

|  | **Velarde / WL** | **Nosotros (info-geom)** |
|---|---|---|
| matching | **discreto, exacto** (iso combinatorio de in-trees, hash de multisets) | **continuo, aproximado** (divergencia a tolerancia ε) |
| insumo | **solo estructura** (no necesita features) | **features distribucionales** (las distribuciones *son* la señal; el grafo denoisa) |
| origen de K | topología (exacto) | resolución (suave) |
| **ventajas** | exacto, combinatorio, sin features, da el **grafo base canónico** (compresión exacta) | maneja **ruido**, features reales (softmax), **aproximación graduada**, aplica a transformers |
| **límites** | **frágil al ruido de topología**; binario (igual/distinto); necesita grafo discreto | **régimen-dependiente** (la geometría ayuda solo en un nicho); necesita features; **K/ε difícil de elegir** |
| cuándo usar | grafo limpio, sin features | features ruidosas, grafo incierto, **transformers** |

**Son complementarios:** estructura-discreta (Velarde) vs feature-continua (nosotros). Misma simetría (la fibración), dos instrumentos para insumos distintos.

---

## 3. LLMs / transformers — qué es relevante para nuestra investigación

Un transformer es message-passing sobre un grafo **completo, blando, aprendido** (la atención). Mapeo de lo nuestro:

- **Filas de atención = softmax = símplex** → exactamente nuestro objeto (Fase 2).
- **Cabezas / tokens redundantes = fibras suaves** → compresión = *head pruning* / reducción de redundancia.
- **Over-smoothing = representation collapse / anisotropía** de transformers profundos → F5-c (es geometría-agnóstico; el centroide no lo cura).
- **Profundidad (n.º de capas) = multi-resolución** → cada capa refina; jerarquía K(ε) ≈ profundidad (H7.2).
- **Temperatura del softmax** (el escalado 1/√dₖ) **= concentración de las distribuciones = ‖T‖** (H6.5): atención plana → centro del símplex (‖T‖ chico, e≈m); atención peaked → borde (‖T‖ grande, tensión fuerte).
- **NO hay K oráculo** → régimen difícil (H6.6 + datos reales: L2 gana). **La aplicación a LLMs hereda el caveat, no la ventaja.**
- **Geometría apareada según crudo vs agregado.** Perfiles *agregados* (suaves) → **L2**; filas *crudas* (picudas) → info-geometría, con **Bhattacharyya/Hellinger (≡ Fisher–Rao para ranking)** apenas por delante de KL (0.245 contra 0.232 y L2 0.195). *Corregido el 8-dic-2026:* antes decíamos "no KL, que explota en soportes casi disjuntos" y una ventaja de 5× sobre L2 (0.245 contra 0.053); era un artefacto de un bug de NumPy 1.26.4 con Python 3.14 (ver `bitacora.md`). *Atención:* la ventaja sobre kNN crudo es de una **tarea diagnóstica** (predecir cabeza-de-origen, 72 clases); Fisher–Rao y Hellinger son monótonas del mismo coeficiente $\sum\sqrt{p_iq_i}$ → kNN **idéntico** (0.245=0.245, forzado), el `arccos` caro de Fisher–Rao no aporta nada sobre Hellinger. En *downstream real* (contenido-vs-función por cabeza) todas las geometrías **empatan cerca del baseline** (L2 0.744, KL 0.725, Fisher 0.745, baseline 0.728).

*Caveat de dos espacios (no confundir):* las **filas de atención** viven en el símplex (ahí detectamos fibras suaves); la **agregación de values** es un promedio ponderado en espacio euclídeo (ahí vive la tensión del centroide, fijada a "aritmética" por construcción del transformer — nuestro hallazgo sugiere que *otra* agregación separaría distinto).

---

## 4. La interpretación central: K, centroide y ratio son tres caras de UN objeto

> **K mueve el balance interior/exterior por *resolución*; el centroide lo mueve por *geometría*; y el ratio de Bregman codifica los dos.** K está en relación con la tensión interior-exterior *vía el ratio*. No son cosas separadas — son **tres caras del mismo objeto**: la descomposición interior/exterior de la fibración.

- **interior** = `within` = dispersión *intra*-fibra (fidelidad: bajo = fiel a la verdad).
- **exterior** = `between` = separación *inter*-fibra (separabilidad: alto = fibras distinguibles).
- El pegamento es la **ANOVA de Bregman**: $D_{\text{total}} = D_{\text{within}} + D_{\text{between}}$, con **$D_{\text{total}}$ fijo**.

---

## 5. El enunciado-candidato (cuatro formulaciones equivalentes)

*La misma afirmación desde cuatro ángulos, para que quede.*

**(F1) Geométrica — superficie de trade-off.**
La fibración suave = **elegir un punto en una superficie de trade-off sobre `(K, geometría-de-agregación)`**. La ANOVA de Bregman ($within+between=total$, fijo) es la *ecuación* de la superficie; *compresión* y *separabilidad* son sus dos esquinas en tensión.

**(F2) Contabilidad de información — ANOVA.**
Toda fibración **reparte una "información total" fija entre interior (within) y exterior (between)**. **K reparte por resolución; el centroide reparte por geometría.** El ratio `between/within` es *cuánto exterior compraste por unidad de interior*.

**(F3) Dos palancas, una moneda.**
**K y el centroide no son hiperparámetros independientes: son las dos coordenadas del mismo objeto** (la descomposición interior/exterior), y el **ratio de Bregman es su altura**. Mover cualquiera de los dos mueve la misma tensión.

**(F4) Objetivos en tensión — operacional.**
Si querés **comprimir** (el grafo base de Velarde) → K chico + centroide **fiel** (interior preservado). Si querés **discriminar/recuperar** fibras → centroide que **afila** (exterior maximizado). **No podés maximizar ambos** porque $within + between$ es fijo.

**Corolario del sustrato.**
En un **grafo**, la topología te fija **una** coordenada (K-exacto); te queda elegir la geometría. En un **transformer**, la atención blanda **no fija ninguna** — elegís las dos, en el régimen donde la geometría ayuda menos.

**Letra chica (importante para no engañarse).**
- El ratio crudo `between/within` es **monótono en K** (0 a K=1, →∞ a K=n) → **no sirve para *elegir* K** (siempre dice "más fibras = mejor"); por eso la selección K/ε es difícil y el CH-de-Bregman falló.
- El ratio **predice la recuperación *a K fijo*** (H6.3, variando el centroide), **no a través de resoluciones**. Es buen predictor *dentro* de una resolución, no *entre* resoluciones.
- *Letra chica del +0.976 (revisión):* ese ratio es la **generalización de Bregman del índice de Caliński–Harabasz (1974)**, y el Spearman +0.976 es un **vínculo mecanístico**, no un hallazgo independiente: el ratio se evalúa sobre las **fibras-verdad** y la ARI sobre el clustering de *esos mismos* embeddings (n=10, grilla de α). Su valor es interpretativo (el ratio *es* la altura de la superficie), no predictivo-sorpresa. El enunciado-candidato correspondiente es T1 en `consolidado-investigacion.md` §8.

---

## 6. La dualidad COMPLETA: la geometría correcta = la del ruido (agregación *y* clustering)

Resultado unificador (Fase 6 + Fase 7/H7.7): **la geometría que gana es la que matchea la geometría del ruido — en las DOS etapas.**

- **Centroide / agregación** (H6.2, dualidad e/m): el centroide insesgado es la **MLE del ruido** (ruido m-flat→aritmético, e-flat→geométrico).
- **Divergencia / clustering** (H7.7): la divergencia que recupera mejor es la **apareada al ruido** (ruido `additive` euclídeo→**L2**; `logit`/`dirichlet` info-geométrico→**KL**). En *el mismo* grafo real (les_mis K=52), el ganador cambia con el modelo de ruido — pero **σ también cambia por columna** (additive σ=0.05; logit σ=0.3; dirichlet σ=0.3): cada familia de ruido vive en otro sistema de coordenadas. El *flip cualitativo* es **robusto a σ** y ahora **reproducible** (`src/run_real_multinoise.py` → `results/real_multinoise.csv`).

> **Caveat de circularidad (revisión).** En sintético la dualidad es en gran parte un **diccionario de consistencia, no un descubrimiento**: el ruido `logit` se inyecta sumando un Gaussiano en las coordenadas log (e-flat) y luego gana **KL**, que es la divergencia de *esa misma* estructura → recuperás en la geometría que inyectaste (Gauss/MLE re-enunciado). Lo **no-circular** e informativo: la fila **`dirichlet`** (que es m-flat en masa pero, por sus muestras picudas/de borde, gana KL por **efecto de frontera/picudez**, no por matchear la familia generadora) y la **medición de la geometría del ruido en datos reales** (atención β=0.77, GRN), donde "qué geometría tiene el ruido" es empírico.

**Corrección que esto trae:** muchos de nuestros "negativos" (H2 no transfiere, L2 gana en datos reales, H6.6) estaban **confundidos por usar ruido `additive`** (euclídeo-natural → favorece L2). Con ruido *apareado* (logit/dirichlet), la info-geometría **sí** gana, también en grafos reales. **El eje de la frontera de fase no es K, ni d/K, ni el sesgo de fibras — es: ¿la geometría (centroide + divergencia) matchea la del ruido?**

Para LLMs: el "ruido" de la atención es el de la dinámica de entrenamiento / softmax — su geometría (¿e-flat? ¿euclídea?) determinaría qué geometría conviene. Pregunta abierta, medible.

---

*Conexión con la comunidad:* el `within/between` fijo es la ANOVA de Bregman (Banerjee 2005); el balance K↔geometría toca el **graph coarsening** (resolución) y la teoría de **synchrony subspaces** de Golubitsky–Stewart (K = nivel de sincronía); el competidor **OT/Wasserstein** mueve el mismo balance con otra geometría. Ver `REGISTRO.md` §2 y `plan-fase7.md`.
