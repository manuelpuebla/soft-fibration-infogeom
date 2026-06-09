# Plan — Fase 5 (estructural): la dualidad del centroide a nivel recuperación

**Estado:** plan. **Depende de:** Fases 1–4 cerradas (ver `resultados.md`, `bitacora.md`).
**Idea en una frase:** hacer que el grafo sea *esencial* (pooling intra-fibra) para que el **centroide de agregación** del message-passing se vuelva operativo, y testear si la **dualidad e/m** que confirmamos en estimación aislada se traduce en una ventaja de **recuperación** de la fibración.

---

## 0. Por qué esta fase (el problema que arrastramos)

En Fase 4 el mejor resultado estaba en `n_rounds=0` (clusterizar features per-fibra, **sin grafo**), y usar el grafo *empeoraba* (over-smoothing) porque los in-vecinos de un nodo están en **otras** fibras → agregar **homogeneiza entre fibras**. Resultado: H2 (la *divergencia* importa) se probó de forma grafo-trivial, y la dualidad del *centroide* se confirmó **aislada** (sin grafo, `run_duality.py`). Fase 5 articula las dos piezas.

**El cambio estructural, quirúrgico:** in-vecinos cross-fibra → **intra-fibra**. Con eso, "suavizar = homogeneizar" (Fase 4) se convierte en "suavizar = **denoisar dentro de la fibra**" (Fase 5), y el centroide pasa a ser el estimador que hace ese denoising.

---

## 1. Pregunta central

> Cuando el grafo/message-passing es **esencial** para recuperar la fibración, ¿aparear el centroide de agregación a la geometría del ruido (la elección **MLE**, confirmada en estimación) recupera la fibración **mejor** que desaparearlo, y mejor que el baseline euclídeo?

Es la **novedad** del proyecto: pasar de "KL > L2 clusterizando distribuciones" (conocido — Banerjee 2005) a "**la geometría correcta de la agregación en message-passing mejora la fibración**".

## 2. Las tres sub-preguntas (en detalle)

### (a) ¿Hay un régimen donde el grafo *gana*? — el grafo se vuelve esencial
A ruido alto, `n_rounds=0` (clusterizar crudo) fracasaba en Fase 4 (ARI ~0.3–0.5 a σ=0.5–0.7) porque un solo nodo es poco confiable. Con **pooling intra-fibra de multiplicidad $m$**, cada nodo recibe $m$ observaciones ruidosas *independientes de su misma señal de fibra*; el message-passing las promedia y **denoisa**.

- **Predicción:** existe un régimen (σ alto, $m\ge 2$, $T\ge 1$) donde `ARI(T≥1) ≫ ARI(T=0)` — el grafo **rescata** la recuperación que el clustering crudo no logra. Si esto no ocurre, el grafo no aporta y la fibración estructural no agrega valor sobre el clustering.
- **Cómo lo medimos:** ARI vs σ a `T=0` (baseline Fase 4) contra `T=T*` con `m` variado; la *brecha* `ARI(T*) − ARI(0)` como función de σ y $m$.

### (b) ¿La dualidad e/m se traduce de *estimación* a *recuperación*? — el corazón
En estimación aislada (`run_duality.py`) el centroide **apareado** al ruido es insesgado (error→0 con el tamaño de muestra) y el **desapareado** tiene **piso de sesgo**. La pregunta: dentro del lazo del grafo, ¿ese piso de sesgo se **inyecta en el espacio de embeddings**, se **propaga** ronda a ronda, y **degrada el clustering** final?

- **Predicción:** `ARI(centroide apareado) > ARI(desapareado)`, con la brecha **creciendo con σ y con $T$** (más rondas = más acumulación de sesgo del desapareado). El embedding del desapareado se **estanca lejos** de la señal verdadera de la fibra; el del apareado **converge** a ella.
- **Cómo lo medimos:** el knob apareado/desapareado/L2 (§4) + la **métrica de sesgo propagado** ronda a ronda (§5): ver el piso de sesgo *acumulándose* en el desapareado mientras el apareado baja a 0.

### (c) Profundidad, multiplicidad y over-smoothing — la dinámica
El message-passing tiene dos efectos opuestos: **denoisar** (promediar in-vecinos intra-fibra, mejora con $T$ y $m$) y **over-smooth** (homogeneizar entre fibras vía las aristas cross-fibra, empeora con $T$). Hay un $T^\*$ óptimo.

- **Predicción:** (i) la recuperación sube con $m$ (más muestras por ronda → denoising más rápido, brecha de la dualidad más marcada — es el análogo del $\sim 1/n$ de estimación). (ii) ARI vs $T$ tiene forma de **campana** (denoising luego over-smoothing). (iii) La **geometría correcta corre el trade-off a favor**: pico de ARI más alto y/o a $T$ mayor (el centroide apareado, al ser insesgado, tolera más rondas antes de degradarse). Si (iii) se da, es un resultado con interés propio: **la info-geometría correcta mitiga el over-smoothing**.
- **Cómo lo medimos:** curvas ARI vs $T$ por centroide y por $m$; ubicación y altura del pico.

---

## 3. Construcción del grafo (pooling intra-fibra)

- Base $B$: dirigida **fibración-mínima aleatoria** (como antes) **+ self-loop de multiplicidad $m$ en cada nodo**. Un self-loop $b\to b$ de mult. $m$ → en el lift, cada copia de $b$ recibe $m$ in-aristas desde $m$ copias al azar de *su propia fibra* (= $m$ muestras ruidosas de la señal de la fibra) **además** de las in-aristas cross-fibra de los otros predecesores de $b$.
- **Sigue siendo una fibración legítima** (self-loop de mult. $m$ en la base; el coloreo exacto debe seguir dando las fibras plantadas — **a verificar con test**). Self-loops uniformes en todos los nodos no rompen la minimalidad (aportan lo mismo a cada firma).
- **Barremos $m \in \{0,1,2,4,8,16\}$** (`m=0` = sin pooling intra-fibra = el lift de Fase 4, como control donde el grafo *no* debería ayudar).

## 4. Los dos settings de ruido (ambos se corren)

- **S1 — ruido una vez (estimación con grafo).** Features per-fibra + ruido **una vez** en las features iniciales (estilo Fase 2). El message-passing agrega/denoisa **sin** inyectar ruido nuevo. El piso de sesgo del desapareado aparece porque el centroide es un estimador sesgado de la media de fibra a partir de las muestras fijas.
- **S2 — ruido por ronda (GNN ruidosa).** En **cada** ronda se corrompe la agregación con ruido fresco (capa de message-passing ruidosa). Más fiel a una GNN real y hace que el sesgo del desapareado **se acumule** ronda a ronda. Es el setting donde (b) y (c) deberían verse más nítidos.

Ambos reutilizan los modelos de ruido `logit`/`dirichlet` de `features.add_noise`.

## 5. El knob (condiciones experimentales)

Mapa apareado/desapareado **por modelo de ruido** (de la dualidad confirmada):

| ruido | flatness | **apareado** (insesgado) | **desapareado** (sesgado) |
|---|---|---|---|
| `dirichlet` | η / m-flat | **aritmético (m)** | geométrico (e) |
| `logit` | θ / e-flat | **geométrico (e)** | aritmético (m) |

- **Para aislar la agregación**, en el contraste apareado vs desapareado se **fija el clustering** en KL (simetrizada) y se varía solo el **centroide de agregación**. → requiere **desacoplar** `agg_centroid` de `cluster_div` (hoy `soft_coloring` los acopla vía `get_method`).
- **Baseline:** `euclidean` = agregación aritmética + clustering L2.
- **Referencia:** `fisher_rao` (centroide Fréchet + clustering Fisher-Rao).

**Barridos:** σ ∈ {0.15, 0.3, 0.5, 0.7} · $T$ ∈ {0,1,2,3,4,6} · $m$ ∈ {0,1,2,4,8,16} · ruido ∈ {logit, dirichlet} · setting ∈ {S1, S2} · ≥25 semillas. (Barremos un eje por vez fijando los demás en un punto razonable para mantener el costo acotado.)

## 6. Métricas

- **Recuperación:** ARI/NMI vs fibras plantadas (`metrics.recovery_scores`, K oráculo; ε como secundario).
- **Sesgo propagado (nueva):** en cada ronda $t$, para cada fibra, divergencia (simetrizada) entre el embedding de la fibra (media de los embeddings de sus nodos) y la **señal verdadera** `fiber_dist`. Track `bias_t` vs $t$. → *ver* el piso de sesgo acumulándose en el desapareado mientras el apareado baja a 0. Es la evidencia directa de (b).
- **Curva de profundidad:** ARI vs $T$ por centroide y por $m$ (para (c): forma de campana, pico).

## 7. Tareas (construir / reutilizar) y orden topológico

1. **[construir]** `graphgen`: `add_self_loops(B, m)` (MultiDiGraph) + extender `lift` para iterar sobre in-aristas (respetar multiplicidad). **Test:** el coloreo exacto recupera las fibras plantadas con self-loops; minimalidad preservada. *(FUNDACIONAL — de-riskear primero.)*
2. **[construir]** message-passing desacoplado: variante que toma `agg_centroid` y `cluster_div` por separado, con opción `round_noise` (None=S1, (σ,model)=S2). **Test:** S1 sin ruido → recuperación exacta; desacople correcto.
3. **[construir]** `metrics.embedding_bias_by_round(...)` → sesgo por ronda. **Test:** sin ruido → 0; crece con σ.
4. **[construir]** `run_structural.py`: runner del barrido (knob × σ × T × m × ruido × setting), guarda `results/structural.csv`, `results/bias_by_round.csv`. **[reutilizar]** divergences, features, metrics.recovery_scores, clustering.
5. **[construir]** plots: ARI vs $T$ por centroide; `bias_t` vs ronda (apareado vs desapareado); ARI vs $m$; brecha `ARI(T*)−ARI(0)` vs σ.
6. **Análisis + cierre:** actualizar `bitacora.md` y escribir `resultados-fase5.md` con veredicto de (a)/(b)/(c).

## 8. Predicciones falsables (resumen)

| sub-pregunta | predicción | qué la falsaría |
|---|---|---|
| (a) grafo esencial | `ARI(T≥1, m≥2) ≫ ARI(T=0)` a σ alto | el grafo no rescata (brecha ≈ 0) |
| (b) dualidad→recuperación | `ARI(apareado) > ARI(desapareado)`, brecha ↑ con σ,T; sesgo del desapareado se acumula | sin brecha de recuperación / sesgo no se propaga |
| (c) profundidad | ARI vs T en campana; apareado con pico más alto / a mayor T; mejora con m | sin campana, o la geometría no corre el trade-off |

## 9. Implicancias posibles

- **Si (b) se sostiene:** la contribución — una **prescripción principiada para la agregación en GDL basado en fibraciones** ("elegí el centroide = MLE de tu ruido"), con evidencia a nivel **recuperación**. Habilita datos reales (Velarde QM9/BRCA) y un enunciado candidato a Lean.
- **Si (b) no se sostiene:** acota el alcance — la divergencia importa para recuperación pero el centroide solo para compresión/estimación. Resultado igualmente publicable (un límite claro de la info-geometría en GDL).
- **Si (c)(iii) se da:** la geometría correcta **mitiga over-smoothing** — interés propio, conecta con un problema caliente de GDL.
- **Puente D1∩D2:** la consistencia de los representantes de fibra a lo largo del grafo es el **$H^1$ del "haz estadístico"** (stalks Hessianos); si el desapareo rompe el pegado de secciones y eso se ve como caída de ARI, es un puente empírico hacia la dirección de **haces**.

## 10. Amenazas a la validez / a vigilar

- **Self-loops y minimalidad:** verificar que el coloreo exacto sigue dando las fibras plantadas (test del paso 1).
- **Expresividad de mean-aggregation:** *no* intentamos fibración estructural desde features uniformes (muro tipo GIN: promediar idénticos no separa). Por eso el diseño es **denoising** (señal per-fibra + ruido alto), donde el grafo es esencial sin pelear con la expresividad. La versión estructural-pura queda como dirección posterior.
- **Escala del sesgo logit:** el piso de sesgo del desapareado puede ser chico para logit a σ/$m$ moderados → usar σ alto y $m$ grande para que la dualidad se vea.
- **Confound del clustering:** fijar clustering=KL en el contraste de centroides; reportar también el método acoplado como secundario.

## 11. Criterio de éxito

Reclamamos la contribución **sii (b) se sostiene**: el centroide **apareado** recupera significativamente mejor que el **desapareado** en el régimen grafo-esencial (σ alto, $m\ge2$, $T\ge1$), en al menos un modelo de ruido, **con el mecanismo de acumulación de sesgo visible** en `bias_t`. (a) y (c) contextualizan; el núcleo es (b).
