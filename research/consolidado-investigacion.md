---
title: "Fibraciones suaves: la superficie de trade-off fidelidad--separabilidad"
subtitle: "Dos palancas (resolución y geometría), la dualidad con el ruido, y aplicaciones a GDL y LLMs --- Nota de investigación interna (programa D2)"
author: "Manuel Puebla"
date: "9 de junio de 2026"
lang: es
geometry: margin=2.5cm
fontsize: 11pt
toc: true
toc-depth: 2
---

# 0. Resumen ejecutivo

Esta nota consolida un programa experimental que extiende la idea de **simetrías de fibración en Geometric Deep Learning** (Velarde, Parra, Boldi, Makse, *arXiv:2408.15894*) con una **lente de geometría de la información** (Bregman/KL, Fisher--Rao y la familia $\alpha$ sobre el símplex de probabilidad). La pregunta madre fue: *¿detecta mejor las fibras (aproximadas, "suaves") de un grafo una geometría informacional que la euclídea ingenua?*

La respuesta, tras siete fases de experimentos (83 tests de infraestructura, $\sim$ 20 experimentos), **no** es "usá la geometría tal". Es **estructural**:

> **Una fibración suave es la elección de un punto en una superficie de trade-off.** La superficie tiene una **estructura** fija --- la tensión **fidelidad$\leftrightarrow$separabilidad**, gobernada por la ANOVA de Bregman ($within+between=total$, constante) --- y dos **palancas** de control: la **resolución $K$** y la **geometría** (centroide y divergencia). Una palanca tiene una **regla de selección limpia** (*la geometría correcta es la que matchea el ruido* --- la **dualidad**); la otra es un **problema variacional abierto** (elegir $K$). Y la "geometría de la información" **no es monolítica**: Bregman/KL para ruido $e$-flat; la rama de solapamiento (Fisher--Rao/Hellinger) apenas por delante de KL en distribuciones *picudas*; L2 para ruido additive o señales agregadas.

Dos aportes concretos se desprenden:

1. **A la idea de Velarde / GDL** (§4): convertimos la fibración *exacta* en una fibración **suave/distribucional**, mostramos que es **robusta donde la exacta es quebradiza**, y la validamos en **las mismas redes biológicas** de Makse.

2. **Al contexto de LLMs / atención** (§5): el **ruido de la atención es multiplicativo** (medible: pendiente $\beta\approx0.77$, consistente entre arquitecturas), las **cabezas son fibras suaves con redundancia podable** (efecto direccional, no concluyente), el over-smoothing es un colapso real, y en atención cruda la info-geometría le gana a L2 por poco: Hellinger ($\equiv$ Fisher--Rao para ranking) 0.245, KL 0.232, L2 0.195. Hasta el 8-dic-2026 decíamos que KL era patológico; era un artefacto de un bug de NumPy (§5.4).

---

## 0.1 Qué es nuestro y qué viene de la literatura

**Ningún ingrediente del marco es una propuesta nuestra; todos son de la literatura.** La ANOVA de Bregman ($within+between=total$) es la *Bregman information* de Banerjee et al. (2005); el cociente $between/within$ como predictor de recuperación es la generalización del índice de **Caliński--Harabasz** (1974); la dualidad $e/m$ del centroide $=$ MLE es geometría de la información clásica (Amari; Nielsen); "$K$ emerge por transiciones de fase al bajar la temperatura" es el *deterministic annealing* de **Rose** (1990/1998); Fisher--Rao vs KL sobre el símplex ya está estudiado (Nielsen--Sun, 2018); la redundancia/podabilidad de cabezas (Michel 2019; Voita 2019) y el *rank collapse* de transformers (Dong 2021) son resultados establecidos.

**Nuestra contribución es empírica y combinatoria, no de ingredientes:** descubrir *cuáles* de estas piezas, y *en qué combinación y contexto*, clarifican el panorama de las **fibraciones suaves** --- en particular (i) montar la relajación de la fibración de Velarde sobre una **divergencia informacional a tolerancia $\varepsilon$** (eje distinto del de las *quasifibraciones* de Makse et al., 2021, que relajan el error *combinatorio* de aristas, no una divergencia); (ii) mostrar que bajo incertidumbre topológica conviene confiar en features; y (iii) medir la geometría del ruido en sustratos reales (GRN, atención). Las referencias completas, con el estatus *conocido / extensión / en tensión* de cada claim, están en el §10.C.

> **Nota de revisión (2026-06-09).** Esta versión incorpora una auditoría externa (`research/auditoria-externa-2026-06-09.md`). Cambios materiales: (a) la "dualidad" se reencuadra como **diccionario de consistencia** (en sintético, recuperás en la geometría en que inyectaste el ruido --- §1.3); (b) "Fisher--Rao gana en crudo" se corrige a **Bhattacharyya/Hellinger** (idénticos a Fisher--Rao para kNN), y la ventaja $5\times$ se acota a una tarea diagnóstica (§5); (c) el null euclídeo de $\beta$ se reporta correctamente ($\approx0$, no $0.21$); (d) la poda se reporta con su test binomial (direccional, $p=0.10$); (e) la tabla "decisiva" de la frontera de fase ahora es **reproducible** (`src/run_real_multinoise.py`).

---

# 1. La tesis central: la fibración suave como superficie de trade-off

Recuperar una fibración suave **no** se reduce a elegir una geometría. Es **ubicarse en una superficie**: hay un objeto fundamental (la tensión, §1.1) y dos perillas que lo mueven (§1.2). De las dos, una sabemos resolverla (§1.3) y la otra queda abierta (§1.4); el diagrama de fases es el mapa de todo (§1.5).

## 1.1 La estructura: la tensión fidelidad$\leftrightarrow$separabilidad

Toda partición en fibras reparte una **"información total" fija** entre dos términos, pegados por la **ANOVA de Bregman**:
$$ D_{\text{total}} \;=\; D_{\text{within}} \;+\; D_{\text{between}}, \qquad D_{\text{total}}\ \text{constante.} $$

- $D_{\text{within}}$ = **interior** = dispersión *intra*-fibra = **fidelidad** (bajo $=$ fiel a la verdad, buena compresión).
- $D_{\text{between}}$ = **exterior** = separación *inter*-fibra = **separabilidad** (alto $=$ fibras distinguibles, buena recuperación).

Como la suma es constante, **comprimir y separar tiran en direcciones opuestas**: no se pueden maximizar ambos. El cociente $D_{\text{between}}/D_{\text{within}}$ es la **"altura"** de la superficie --- la generalización de Bregman del índice de Caliński--Harabasz --- y a resolución fija **predice la recuperación** (ARI) con Spearman $+0.976$ (H6.3). *Caveat:* el ratio se evalúa sobre las fibras-verdad y la ARI sobre el clustering de *esos mismos* embeddings, así que la correlación (sobre $n=10$ puntos de la grilla de $\alpha$) es un **vínculo mecanístico esperable**, no un hallazgo independiente; su valor es interpretativo (el ratio *es* la altura), no predictivo-sorpresa. La amplitud de la tensión está modulada por el tensor cúbico de Amari--Chentsov $\|T\|$ (atención plana $\to$ centro del símplex, $\|T\|$ chico, $e\approx m$; atención picuda $\to$ borde, $\|T\|$ grande, tensión fuerte). **Esta tensión es el objeto fundamental** --- todo lo demás es *cómo te movés sobre ella*. (Observado de forma contra-intuitiva en F5-b: un centroide *menos sesgado* puede recuperar *peor*.)

## 1.2 Las dos palancas: resolución $K$ y geometría

Uno se mueve sobre la superficie con **dos controles**, y **ambos mueven la misma tensión**:

- **Resolución $K$** (cuántas fibras). Más fino (mayor $K$) compra más *between* pero también fragmenta el *within*. Es la coordenada de *resolución*.
- **Geometría** (qué centroide agrega, qué divergencia clusteriza). Es la coordenada de *geometría*.

**$K$ y la geometría no son hiperparámetros independientes: son las dos coordenadas del mismo objeto** (la descomposición interior/exterior), y el ratio de Bregman es su altura. Si querés **comprimir** (el grafo base canónico de Velarde) $\to$ $K$ chico $+$ centroide *fiel*; si querés **recuperar/discriminar** $\to$ centroide que *afila* el exterior. No podés ambos, porque $within+between$ es fijo.

## 1.3 La palanca geometría: la dualidad geometría$=$ruido (la mitad *resuelta*)

Esta palanca **tiene una regla de selección**: *elegí la geometría que matchea el ruido que perturba las features* --- en las **dos** etapas (agregación y clustering). Es la **dualidad**, y se resume en un diccionario:

| Estructura del ruido / dato | Centroide apareado | Divergencia apareada |
|---|---|---|
| **additive** (euclídeo, $m$-flat) | aritmético | **L2** |
| **logit / exponential** ($e$-flat) | geométrico | **KL** (Bregman) |
| **dirichlet** (frontera del símplex) | aritmético | **KL** |
| **transporte** (corrimiento de masa) | baricentro de Wasserstein | **Fisher--Rao** ($\approx$ OT) |
| **picuda / cruda** | --- | **Bhattacharyya/Hellinger** ($\equiv$ Fisher--Rao; KL falla) |
| **agregada / suave** | aritmético | **L2** |

La info-geometría **no es monolítica**: la rama **dualmente plana (KL/Bregman)** captura el ruido $e$-flat pero **explota en soportes casi disjuntos** (distribuciones picudas, por $\log(p/q)$); la rama de **solapamiento** ($\sum\sqrt{p_iq_i}$, el coeficiente de Bhattacharyya --- del que **Hellinger y Fisher--Rao son funciones monótonas, por lo que dan el mismo ranking/kNN**) es **acotada y robusta** ahí. En la atención (§5) la distinción resultó menor de lo que creímos: con el cálculo correcto KL y Hellinger casi empatan (corregido el 8-dic-2026: bug de NumPy 1.26.4 con Python 3.14; ver `bitacora.md`). **Esta es la mitad resuelta del cuadro.**

> **Caveat de circularidad (importante).** En los experimentos *sintéticos*, la dualidad es en gran parte **un diccionario de consistencia, no un descubrimiento**: el ruido `logit` se genera sumando un Gaussiano en las coordenadas $\log p$ ($e$-flat) y luego gana KL, que es la divergencia de *esa misma* estructura --- recuperás mejor en la geometría en que inyectaste el ruido (esto es Gauss/MLE re-enunciado). La fila **`dirichlet`** es la excepción **no-circular** e informativa: dirichlet es $m$-flat en masa (su MLE es el centroide aritmético), pero como sus muestras son **picudas/cerca del borde**, gana **KL** por un efecto de *frontera/picudez*, no por matchear la familia generadora. La evidencia que *sí* escapa a la circularidad es la **medición de la geometría del ruido en datos reales** (atención: $\beta\approx0.77$, §5; GRN, §4) --- ahí "qué geometría tiene el ruido" es una pregunta empírica, no una consecuencia de cómo lo parametrizamos.

## 1.4 La palanca resolución: $K$ como $K(\varepsilon)$ y problema variacional (la mitad *abierta*)

$K$ aparece en **tres regímenes** según de dónde viene: (i) **fibración exacta** --- $K$ lo da la topología (balanced coloring), es un *dato*; (ii) **fibración suave** --- $K=K(\varepsilon)$ es una *elección de resolución* ($K$ y $\varepsilon$ son duales; la exacta es la más fina de la torre); (iii) **transformer** --- **no hay $K$ topológico**, $K$ es emergente y hay que *estimarlo* (el régimen difícil).

La formalización natural: $K(\varepsilon)$ es la **curva rate--distortion** (la distorsión $=$ el $D_{\text{within}}$ a resolución $K$); cada **meseta** de $K(\varepsilon)$ es un *código estable*. Es la lente del **Information Bottleneck / deterministic annealing**: al bajar la "temperatura" $\beta$, **$K$ emerge por transiciones de fase** --- *eso* es nuestro diagrama de fases del lado de la resolución.

**Pero esta palanca queda *abierta*.** El cociente crudo $D_{\text{between}}/D_{\text{within}}$ es **monótono en $K$** ($0$ en $K=1$, $\to\infty$ en $K=n$): **no puede auto-seleccionar $K$** (siempre dice "más fibras, mejor"). Por eso la selección no supervisada **falla** (CH-de-Bregman, persistencia del dendrograma; H7.2): la jerarquía $K(\varepsilon)$ existe y KL marca el $K$ topológico como meseta, pero *recuperar* $K$ sin oráculo es poco confiable. **Status honesto:** el marco variacional (rate--distortion / IB / annealing) está *planteado*; su **implementación** (annealing real, $K$ emergiendo por transición de fase) **no se desarrolló experimentalmente** --- es el principal pendiente teórico-experimental (§9).

## 1.5 El diagrama de fases: el mapa de la superficie

El **diagrama de fases** es el mapa de *dónde gana cada geometría* sobre la superficie. Su hallazgo central (H7.7): **el eje de la frontera no es $K$, ni $d/K$, ni el sesgo de tamaños --- es el ruido.** Es decir, la frontera la dicta la **palanca geometría** (§1.3), confirmado empíricamente. Las **transiciones de fase** en el sentido de annealing (§1.4) son la estructura de la **palanca resolución**. Las dos lecturas del "diagrama de fases" --- geometría-vs-ruido y $K$-por-annealing --- son las dos palancas vistas como mapa.

---

# 2. De dónde venimos: la idea de Velarde y nuestra pregunta

**Velarde et al.** observan que muchas GNN sobre grafos sin simetría *global* exhiben **simetrías locales de fibración**: nodos con el mismo *input tree* (árbol de vecinos entrantes) quedan **sincronizados** bajo cualquier message-passing admisible (su **Teorema 3** --- una instancia del teorema de sincronía de coupled-cell de Golubitsky--Stewart). La **fibración mínima** se obtiene por *balanced coloring* (1-WL sobre vecinos entrantes): una compresión *exacta* del grafo.

**Nuestra pregunta:** el coloreo balanceado usa **igualdad exacta** de los multiconjuntos de vecinos. Pero las features reales (filas de atención, perfiles de expresión) son **distribuciones ruidosas**: la igualdad exacta es frágil. *¿Y si reemplazamos la igualdad L2 por una divergencia informacional, y la contracción de fibras por una proyección $e$/$m$?* Esto convierte la fibración exacta en una **fibración suave** --- y la pregunta de *qué geometría* la detecta mejor resultó ser la pregunta de la superficie de trade-off (§1).

| | **Velarde (exacto)** | **Nosotros (suave/distribucional)** |
|---|---|---|
| Criterio de fibra | igualdad exacta de vecindarios | cercanía bajo divergencia |
| Insumo | solo estructura | distribuciones (la señal) $+$ grafo (denoisa) |
| Origen de $K$ | topología (exacto, un dato) | resolución $K(\varepsilon)$ (a elegir) |
| Robustez | quebradiza a aristas | inmune vía features (§4) |
| Geometría | una (L2 implícita) | una **palanca** (la del ruido) |

---

# 3. La evidencia

Cada bloque abre con la pregunta que lo motivó, y mapea a la tesis: la estructura (§3a), las dos palancas (§3b geometría, §3c resolución), y la realidad del sustrato (§3d).

## 3a. La estructura --- la tensión y su mecanismo

*Pregunta:* ¿qué cantidad gobierna la tensión entre comprimir (fidelidad) y recuperar (separabilidad)?

- **ANOVA de Bregman:** $D_{\text{total}}=D_{\text{within}}+D_{\text{between}}$ (exacto para el centroide aritmético). El cociente **between/within** es el índice de separabilidad.
- **H6.3:** ese cociente **predice la recuperación** (ARI), Spearman $+0.976$ (generaliza Caliński--Harabasz; es un vínculo *mecanístico*, no una predicción independiente --- §1.1).
- **Tensión fidelidad$\leftrightarrow$separabilidad (F5-b):** un centroide *menos sesgado* puede recuperar *peor*; comprimir y separar tiran opuesto, modulados por el cúbico $\|T\|$ (H6.5).

![La frontera fidelidad$\leftrightarrow$separabilidad (H6.1): un centroide menos sesgado comprime mejor pero separa peor.](../results/fig_pareto.png){width=68%}

![El cociente de Bregman (between/within) predice la recuperación, universal entre modelos de ruido (H6.3, Spearman $+0.976$).](../results/fig_bregman_anova.png){width=68%}

## 3b. La palanca geometría --- el diccionario geometría$\leftrightarrow$ruido

*Pregunta:* ¿qué decide si gana la info-geometría o la euclídea: el número de fibras, el apiñamiento, el algoritmo... o el ruido?

- **H2:** con $K$ oráculo y ruido apareado, la info-geometría **supera** a L2 (ventaja pareada, fracción de aciertos $\to 1$).
- **Dualidad $e$/$m$ (H6.2):** el centroide *insesgado* es la **MLE del ruido** ($m$-flat $\to$ aritmético; $e$-flat $\to$ geométrico).
- **H7.7 (el ganador lo fija el ruido):** sobre *el mismo* grafo real (*les misérables*, $K=52$, $K$ oráculo), el ganador depende del **modelo de ruido**: additive $\to$ L2 ($0.40$ vs $0.23$, $\sigma=0.05$); **logit $\to$ KL** ($1.00$ vs $0.94$, $\sigma=0.3$); dirichlet $\to$ KL ($0.46$ vs $0.14$, $\sigma=0.3$). **Cada columna usa su propio $\sigma$** (cada familia de ruido vive en otro sistema de coordenadas); el *flip cualitativo* es **robusto a $\sigma$** (verificado a dos $\sigma$ por modelo, en *les misérables* y *karate*). Ni $K$, ni $d/K$, ni el sesgo colapsan la frontera. *(Reproducible: `src/run_real_multinoise.py` $\to$ `results/real_multinoise.csv`; aplica el caveat de circularidad de §1.3.)*
- **H7.3:** Optimal Transport gana solo bajo transporte y **marginalmente sobre Fisher--Rao** (que para ranking $\equiv$ Bhattacharyya/Hellinger); en señales intercambiables es el *peor*. **OT no aporta** sobre la info-geometría barata *en nuestros regímenes de ruido* --- pero hay una línea activa (Wasserstein-WL, OT-GNN, WHNN 2025) que reporta ganancias de OT en otros; la comparación cabeza-a-cabeza queda pendiente (§9).

## 3c. La palanca resolución --- $K(\varepsilon)$ y por qué elegir $K$ es difícil

*Pregunta:* ¿$K$ se puede elegir solo, como solución de un problema variacional?

- **H7.2:** la jerarquía $K(\varepsilon)$ existe y **KL marca el $K$ topológico como meseta** (Fig 3); es la curva rate--distortion.
- **Pero la selección no supervisada es poco confiable:** el ratio es monótono en $K$ (no auto-selecciona); persistencia y CH-de-Bregman fallan. La palanca **resolución** queda como problema abierto (§1.4, §9).

![La jerarquía $K(\varepsilon)$ (H7.2): KL (rojo) marca el $K$ topológico como meseta; L2 (gris) no. Es la curva rate--distortion; elegir $K$ sobre ella es el problema variacional abierto.](../results/fig_kepsilon.png){width=68%}

## 3d. La fibración es real y rica

*Pregunta:* ¿la fibración (y la superficie) son artefacto de juguete, o aparecen en el sustrato real?

- **H7.6a (redes de regulación génica reales, dataset de Makse):**

  | red | $n$ | $K$ | $K/n$ | mayor fibra | % nodos en fibras |
  |---|---|---|---|---|---|
  | *E. coli* | 879 | 307 | 0.35 | 151 | 74% |
  | levadura | 4562 | 1440 | 0.32 | 429 | 83% |
  | *B. subtilis* | 1812 | 209 | 0.12 | 338 | 96% |

  Fibración **pervasiva y no-trivial** (no pendant-twins): colapsa la red 3--9$\times$. Coincide con Morone--Makse (PNAS 2020).
- **H7.6c:** el **signo** (activación/represión) *afina* la partición: *E. coli* $307\to405$; *B. subtilis* $209\to299$.
- **H7.8c:** en un transformer, los perfiles de atención de las cabezas forman **clusters estables** (ARI $0.93$). Son "fibras suaves" en el sentido operativo del programa, no fibraciones de grafo: inferir una fibración a partir de la similitud sería la recíproca del Teorema 3 de Velarde, que es falsa *(corr. 8-dic-2026)*.

---

# 4. Aporte 1 --- a la idea de Velarde / Geometric Deep Learning

**Qué le sumamos a la fibración de Velarde:**

1. **La capa distribucional.** Pasamos del coloreo *exacto* a una **fibración suave** sobre features distribucionales, con la geometría como una palanca. Aplicable a datos ruidosos reales.

2. **Robustez bajo ruido de topología (H7.1) --- el argumento más fuerte.** Las redes reales son *incompletas* (quasifibraciones). Medimos la recuperación de la fibración *limpia* al perturbar aristas:

   | rewiring | coloreo **exacto** | suave (features) |
   |---|---|---|
   | 5% | 0.22 | **0.92** |
   | 50% | 0.01 | **0.92** |

   El coloreo exacto es **catastróficamente quebradizo**; el suave por features es **inmune**. *Bajo incertidumbre estructural, hay que confiar en las features.* En *E. coli* el cruce es más tardío (las fibras grandes resisten el rewiring), un matiz régimen-dependiente.

   ![Bajo rewiring de aristas, el coloreo exacto colapsa mientras el suave por features permanece inmune (H7.1).](../results/fig_topo.png){width=72%}

3. **La superficie transfiere al sustrato biológico (H7.6b):** sobre topología GRN real, additive $\to$ L2, logit/dirichlet $\to$ KL.

4. **Validación en el terreno de Makse:** usamos *sus* redes y reproducimos la riqueza de fibración, sumando la capa geométrica que su trabajo no tematiza.

**En una línea:** Velarde describe *qué es* la fibración exacta; nosotros caracterizamos la **superficie de fibraciones suaves** sobre la que vive cuando hay ruido, y mostramos que una de sus palancas se elige por el ruido.

---

# 5. Aporte 2 --- al contexto de LLMs y atención

Cada fila de atención es un softmax: una distribución en el símplex. Esto hace de la atención un **laboratorio natural** para la fibración info-geométrica. Sobre transformers reales (distilbert, bert-base, gpt2):

1. **El "ruido" de la atención es multiplicativo, no euclídeo (H7.8b) --- el hallazgo clave.** La variabilidad de una fila bajo perturbación del input se mide con la pendiente $\beta$ de $\log(\text{std})$ vs $\log(\text{media})$. **Calibración honesta** (`src/run_attn_beta_null.py`): el null euclídeo *verdadero* (ruido aditivo sin renormalizar) es $\beta\approx0.00$; proyectarlo al símplex (clip$+$renormalizar) **infla** el ancla additive a $\beta=0.21$; el ruido $e$-flat da $\beta=0.90$. En la atención real $\beta=0.77$ (por capa $0.70$--$0.88$, $\pm0.15$; distilbert $0.77$, bert-base $0.76$, gpt2 $0.62$) --- **muy por encima incluso del ancla proyectada conservadora** $\Rightarrow$ el ruido es **multiplicativo**, la geometría apareada es info-geométrica. *Caveat:* $\beta\approx0.77$ es **sub-lognormal**: como $\beta$ es la pendiente de la std (no de la varianza), un ruido lognormal puro da $\beta{=}1$ y uno de Poisson $\beta{=}0.5$, y $0.77$ queda entre ambos (super-Poisson). Así que "multiplicativo" $\neq$ "lognormal puro"; la identificación fina con "$e$-flat" queda por afinar (§9). *Lo robusto: la geometría del ruido es medible en casos reales y no es euclídea.*

2. **Las cabezas tienen redundancia agrupable y podable (H7.8c + pruning) --- efecto direccional.** El clustering de cabezas por su perfil de offset es **estable** entre mitades de textos (ARI $0.93$ con L2 --- es *estabilidad de clustering*, no ARI contra fibras-verdad, que aquí no existen). Conservar una cabeza por grupo (18 de 72) preserva la salida MLM **mejor que podar al azar la misma cantidad**, pero el efecto es **modesto y no significativo**: KL $3.36$ vs $3.82\pm1.84$, gana en $19/30$ textos (binomial $p=0.10$; `src/run_attn_prune.py`). Sugiere redundancia comprimible (conexión con head-pruning: Michel 2019; Voita 2019), sin establecerla con fuerza.

3. **El over-smoothing es un colapso real (H7.8d).** La similitud coseno media entre tokens crece con la profundidad: $0.08 \to 0.59$ (capas $0\to5$). Es el *representation collapse / anisotropía* conocido de transformers profundos (Ethayarajh 2019; *rank collapse*, Dong et al. 2021), reencuadrado como colapso hacia una fibra gruesa --- nuestro F5-c en un transformer real.

4. **La geometría apareada depende de crudo vs agregado** (corregido el 8-dic-2026: bug de NumPy 1.26.4 con Python 3.14; ver `bitacora.md`). Perfiles *agregados* (suaves) $\to$ **L2** (H7.8c); filas *crudas* (picudas) $\to$ la rama de solapamiento. kNN sobre filas crudas, **tarea diagnóstica** (predecir cabeza-de-origen, 72 clases):

   | geometría | L2 | KL | Fisher--Rao | Hellinger |
   |---|---|---|---|---|
   | accuracy | 0.195 | 0.232 | **0.245** | **0.245** |

   Dos lecturas honestas: **(a)** **KL no es patológico en crudo.** Hasta el 8-dic-2026 esta tabla decía L2 0.053 y KL 0.014 (el azar, $1/72$); era un artefacto del bug de NumPy 1.26.4 con Python 3.14 (ver `bitacora.md`). Con el cálculo correcto la info-geometría gana a L2 por $1.26\times$, no $5\times$, y Hellinger supera a KL por poco. **(b)** La ventaja es de **Bhattacharyya/Hellinger**, no de Fisher--Rao: ambas son funciones monótonas del coeficiente $\sum\sqrt{p_iq_i}$, así que dan **kNN idéntico** ($0.245=0.245$ es forzado, no coincidencia); Fisher--Rao (con su `arccos` caro) **no aporta nada** sobre el Hellinger barato aquí. **Acotación:** esta ventaja es de una *tarea artificial*; en una tarea *downstream real* (contenido-vs-función por cabeza) todas las geometrías **empatan cerca del baseline** (L2 $0.744$, KL $0.725$, Fisher $0.745$, baseline $0.728$). Falta una tarea donde la geometría *cambie el número* (§9).

**En una línea:** la atención *es* un campo de distribuciones con estructura de fibración; en crudo conviene la info-geometría (Hellinger, con KL cerca) y en agregado L2, con ventajas chicas --- la palanca geometría, otra vez, fijada por la estructura del dato.

---

# 6. Higiene científica: lo que corregimos

La fortaleza del programa está en haber **falsado nuestras propias conclusiones** cuando los parámetros las cambiaban:

- **"H2 no transfiere a datos reales / L2 gana" $\to$ artefacto del ruido additive.** Con ruido apareado (logit/dirichlet) KL gana en el mismo grafo real (§3b). La inversión era del *ruido*, no del régimen de fibras.
- **"L2 más $\varepsilon$-robusto sin $K$ oráculo" (H6.6) $\to$ mismo artefacto.** Re-verificado: additive $\to$ L2, pero **logit $\to$ KL** ($7.1\times$ vs $4.5\times$), dirichlet $\to$ KL ($9.6\times$ vs $8.3\times$).
- **"El L2 gana a $K$ alto por el algoritmo" (H7.4) $\to$ refutado.** El ranking es idéntico bajo agglomerative y Bregman/Fisher $k$-means.
- **"OT vence a la info-geometría" $\to$ no.** Gana marginal y solo en su nicho; no aporta y es caro.

Estas correcciones **refuerzan** la tesis: todas se explican por la misma palanca (la geometría correcta es la del ruido) y eliminan los contraejemplos aparentes.

**Correcciones de la revisión 2026-06-09 (auditoría externa).** Una segunda capa de higiene, hacia *abajo* (atenuar lo sobre-vendido):

- **La dualidad sintética es un diccionario de consistencia, no un descubrimiento** (§1.3): en `logit` recuperás en la geometría en que inyectaste el ruido. Lo no-circular es la fila `dirichlet` (efecto de borde) y la medición en datos reales.
- **"Fisher--Rao gana $5\times$ en crudo" $\to$ Bhattacharyya/Hellinger** (§5.4): Fisher--Rao y Hellinger son monótonas del mismo coeficiente $\Rightarrow$ kNN idéntico; y el $5\times$ es de una tarea diagnóstica (en downstream real las geometrías empatan).
- **El null de $\beta$ estaba contaminado** (§5.1): el null euclídeo verdadero es $\beta\approx0$, no $0.21$ (la proyección al símplex lo infla). La conclusión "multiplicativo" se sostiene; "lognormal/$e$-flat puro" no ($\beta\approx0.77$ es sub-lognormal).
- **La poda es direccional, no significativa** (§5.2): $19/30$, binomial $p=0.10$.
- **La frontera de fase "decisiva" ahora es reproducible** (§3b): `src/run_real_multinoise.py` genera la tabla les_mis multi-ruido (antes solo estaba en la bitácora), con $\sigma$ explícito por columna y el flip verificado robusto a $\sigma$.
- **"Coincide con Morone--Makse PNAS 2020"** (§4) está *afirmado, no demostrado*: el coloreo reproduce nuestros propios números exactamente, pero falta cotejar contra la Tabla 1 / SI del paper.

---

# 7. Linaje de preguntas

La riqueza del programa está en cómo se afinaron las preguntas:

1. *¿Una divergencia de Bregman detecta fibras mejor que la igualdad L2?* $\to$ sí, con ruido apareado (H2).
2. *¿Qué centroide comprime sin sesgar?* $\to$ la MLE del ruido; dualidad $e$/$m$ (H6.2).
3. *¿Comprimir y recuperar son lo mismo?* $\to$ no: la tensión fidelidad$\leftrightarrow$separabilidad (F5-b), gobernada por el ratio de Bregman (H6.3). **[la estructura]**
4. *¿$K$ se puede elegir solo, como problema variacional?* $\to$ $K(\varepsilon)$ es rate--distortion, pero el ratio es monótono en $K$: selección difícil (H7.2). **[la palanca abierta]**
5. *¿Transfiere a datos reales?* $\to$ aparentemente no... $\to$ era el ruido (H7.7). **[la palanca resuelta]**
6. *¿Nuestros negativos son del algoritmo / topología / geometrías competidoras?* $\to$ no, no, no (H7.4, H7.1, H7.3).
7. *¿La sincronización da un $K$ más robusto?* $\to$ observar la dinámica en el tiempo denoisa (H7.5).
8. *¿Vale en el sustrato real --- biología y transformers?* $\to$ sí (H7.6, H7.8).
9. *¿Qué geometría tiene el ruido de la atención?* $\to$ multiplicativa ($\beta\approx0.77$); en crudo, info-geometría por poco (Hellinger 0.245, KL 0.232, L2 0.195; H7.8b, downstream).

Tabla maestra completa (18 hipótesis) en `REGISTRO.md` (Apéndice A).

---

# 8. Teoremas que la evidencia sugiere

La fenomenología de §3--§5 sugiere seis enunciados demostrables. Los clasifico por **madurez**: `[CITAR+COROLARIO]` = el núcleo ya es teorema y lo nuestro es un corolario; `[NUEVO-ALCANZABLE]` = enunciado nuevo con demostración plausible; `[NUEVO-AMBICIOSO]` = el blanco fuerte/publicable. Para cada uno: enunciado, lemas probables y fuentes a estudiar. El **grafo de dependencias lógicas** está al final (§8.7).

## 8.1 T1 `[CITAR+COROLARIO]` --- ANOVA de Bregman y no-seleccionabilidad de $K$
**Enunciado.** Para $\{x_i\}\subset\Delta^{d-1}$ particionado en fibras con centroides aritméticos $\mu_f$ y global $\bar x$, y cualquier divergencia de Bregman $D_\varphi$:
$$\tfrac1n\textstyle\sum_i D_\varphi(x_i,\bar x)=\tfrac1n\sum_f\sum_{i\in F_f}D_\varphi(x_i,\mu_f)+\tfrac1n\sum_f n_f\,D_\varphi(\mu_f,\bar x)\quad\text{(exacto).}$$
**Corolario (la parte nuestra):** $R(K)=$ between/within es **estrictamente monótono creciente bajo refinamiento** ($R\to0$ en $K{=}1$, $\to\infty$ en $K{=}n$); luego **ningún criterio que maximice $R$ selecciona $K$** sin supervisión (formaliza H7.2).
**Lemas.** (L1) centroide derecho de Bregman $=$ media aritmética. (L2) identidad de tres puntos / Pitágoras generalizado. (L3) monotonía por refinamiento (descomposición telescópica).
**Fuentes.** Banerjee--Merugu--Dhillon--Ghosh, *Clustering with Bregman Divergences*, JMLR 2005 (la descomposición y L1); Amari--Nagaoka, *Methods of Information Geometry*, 2000 (Pitágoras generalizado); Caliński--Harabasz 1974 (caso L2 + monotonía).

## 8.2 T2 `[NUEVO-AMBICIOSO]` --- Garantía de recuperación de la fibración suave
**Enunciado.** Modelo plantado $x_i=\Pi(\theta_{f(i)}+\varepsilon_i)$, $\varepsilon_i$ sub-Gaussiano de escala $\sigma$ en la coordenada natural de una familia exponencial de cumulante $\varphi$. Si la separación apareada cumple $\min_{f\neq g}D_{\varphi^*}(\theta_f,\theta_g)\ge C\,\sigma^2\log(n/\delta)$, entonces el clustering aglomerativo bajo $D_{\varphi^*}$ recupera las fibras con $\mathrm{ARI}=1$ con prob.\ $\ge1-\delta$; y el umbral es **menor para la divergencia apareada $D_{\varphi^*}$** que para cualquier otra (la dualidad como gap de la constante $C$). Convierte el $+0.976$ de H6.3 en un teorema de umbral.
**Lemas.** (L1) concentración de $x_i$ alrededor de $\mu_f$ en $D_{\varphi^*}$. (L2) condición de margen $\Rightarrow$ single-linkage correcto. (L3) cota inferior (converse) por Fano/Le Cam, con factor de ineficiencia de la divergencia mismatched. (L4) traducción Bregman$\leftrightarrow$exp-family.
**Fuentes.** Vershynin, *High-Dimensional Probability*, 2018; Abbe, *Community Detection and SBMs*, FnT 2018 (umbrales, técnica Fano); Pollard 1981 (*consistency of $k$-means*); Banerjee 2005; von Luxburg (tutorial spectral clustering) + Davis--Kahan si vas por vía espectral.

## 8.3 T3 `[NUEVO-ALCANZABLE]` --- Optimalidad de la dualidad y la cota cúbica del mismatch
**Enunciado.** Bajo el modelo $e$-flat de T2: (a) el estimador insesgado del centro de fibra es el $e$-centroide ($=$ MLE), error $O(1/n_f)$; (b) $D_{\varphi^*}$ es localmente Fisher-eficiente para discriminar fibras; (c) usar la divergencia *mismatched* incurre una **pérdida de eficiencia asintótica de primer orden gobernada por el tensor cúbico de Amari--Chentsov** $T_{ijk}=\partial^3\varphi$: el gap $e/m$ se anula sii $T\equiv0$. Formaliza H6.2 + H6.5 (Spearman $+0.771$ del cúbico) como eficiencia.
**Lemas.** (L1) biyección Bregman$\leftrightarrow$familia exponencial regular. (L2) métrica de Fisher $=$ Hessiana de $\varphi$; $T$ como tercera derivada. (L3) Cramér--Rao / LAN. (L4) expansión de Taylor de la divergencia mismatched ($\propto T$).
**Fuentes.** Amari, *Information Geometry and Its Applications*, 2016 (cap. 2--4, tensor cúbico); Amari--Nagaoka 2000; Barndorff-Nielsen, *Information and Exponential Families*, 1978; Brown, *Fundamentals of Statistical Exponential Families*, 1986; Nielsen--Sun, arXiv:1704.00454 (KL cerca del borde --- el caso picudo).

## 8.4 T4 `[NUEVO-AMBICIOSO]` --- Sincronía robusta sobre coloreos $\varepsilon$-balanceados
**Enunciado.** Definí un **coloreo $\varepsilon$-balanceado** (partición donde, por celda, las distribuciones de color de in-vecinos distan $\le\varepsilon$ en $D$). Entonces para todo campo admisible de coupled-cell con acoplamientos $L$-Lipschitz, el **subespacio de $\varepsilon$-sincronía es aproximadamente invariante**: una trayectoria $\delta$-sincronizada permanece $O(\varepsilon+\delta e^{Lt})$-sincronizada (y $O(\varepsilon/\kappa)$ en régimen estacionario bajo contracción $\kappa$). En $\varepsilon\to0$ recupera la sincronía exacta de Golubitsky--Stewart. Es la versión-teorema de H7.1 (robustez topológica) + H7.5 (la dinámica denoisa).
**Lemas.** (L1) exacto: coloreo balanceado $\Leftrightarrow$ subespacio de sincronía invariante (Golubitsky--Stewart--Pivato; punto de partida). (L2) perturbación de subespacios invariantes: desbalance $O(\varepsilon)$ mueve el subespacio $O(\varepsilon/\text{gap})$ (Davis--Kahan / Stewart--Sun). (L3) Grönwall para propagar el error bajo el flujo Lipschitz. (L4) versión discreta: el operador de agregación suave es contracción en $D$ bajo mezcla.
**Fuentes.** Golubitsky--Stewart--Pivato, SIAM J. Appl. Dyn. Syst. 2 (2003); Golubitsky--Stewart, Bull. AMS 43 (2006); Stewart, *Groupoids, Fibrations, and Balanced Colorings*, IJBC 34 (2024); Stewart--Sun, *Matrix Perturbation Theory*, 1990; Boldi--Vigna, *Fibrations of graphs*, Discrete Math. 243 (2002); quasifibraciones, Makse et al., arXiv:2111.06999 (el marco de perturbación combinatorio a contrastar).

## 8.5 T5 `[NUEVO-ALCANZABLE]` --- Ubicación en la jerarquía de expresividad
**Enunciado.** El test $\varepsilon$-fibración con features distribucionales (i) es $\le$ 1-WL sobre inputs solo-estructura (recupera Velarde en el límite exacto), pero (ii) **separa pares 1-WL-equivalentes** cuando las features llevan señal con margen $>\varepsilon$ --- un punto *tunable* incomparable con 1-WL al añadir features.
**Lemas.** (L1) color-refinement $=$ 1-WL $=$ partición equitativa más gruesa (que refina el coloreo inicial). (L2) restricción a in-vecinos (Velarde) y su orden. (L3) testigo explícito de un par 1-WL-equivalente separado por features. (L4) estabilidad: el test $\varepsilon$ no colapsa fibras separadas por $>\varepsilon$.
**Fuentes.** Velarde--Parra--Boldi--Makse, arXiv:2408.15894 (Thms 1--2); Xu--Hu--Leskovec--Jegelka (GIN), ICLR 2019; Morris et al. (*WL go ML* survey); Müller--Morris, arXiv:2406.03148.

## 8.6 T6 `[CITAR+COROLARIO]` --- $K(\varepsilon)$ como rate--distortion y transiciones de fase
**Enunciado.** $K(\varepsilon)$ traza la curva rate--distortion con distorsión $=D_{\text{within}}$ de Bregman; bajo deterministic annealing del free energy $F_\beta=D_{\text{within}}-\beta^{-1}H$, $K$ crece por **transiciones de fase** en $\beta_c$ computables del Hessiano de la distorsión. Las mesetas de $K(\varepsilon)$ (H7.2) son los códigos estables.
**Lemas.** (L1) temperatura crítica de Rose (autovalor de la covarianza de cluster cruza $1/\beta$). (L2) convexidad rate--distortion (Blahut--Arimoto). (L3) IB como rate--distortion con distorsión KL.
**Fuentes.** Rose, Proc. IEEE 86 (1998); Rose--Gurewitz--Fox, PRL 65 (1990); Tishby--Pereira--Bialek, arXiv:physics/0004057; Cover--Thomas, *Elements of Information Theory*.

## 8.7 Dependencias lógicas (qué demostrar antes de qué)
- **T1 es el cimiento:** su descomposición y la monotonía de $R(K)$ son insumo de **T2** (la separación que controla la recuperación se mide con los mismos within/between) y de **T6** (la distorsión $=D_{\text{within}}$). Demostrar/citar T1 primero.
- **T3 alimenta a T2:** la biyección Bregman$\leftrightarrow$exp-family y la cota cúbica del mismatch (T3) son lo que le da a T2 su parte fuerte (*por qué* la divergencia apareada tiene el umbral menor). T3 antes que el "half" de optimalidad de T2.
- **T4 es independiente** (vive en sistemas dinámicos / perturbación de subespacios), pero comparte con T2 la lógica "$\varepsilon$ chico $\Rightarrow$ casi-invariancia": el lema de Davis--Kahan reaparece en ambos. Conviene desarrollar el aparato de perturbación una vez.
- **T5 es ortogonal** (expresividad combinatoria), no depende de los demás; es el puente más directo al SOTA de GDL.
- **T6 depende de T1** y es, en gran parte, *instanciar* a Rose; el contenido nuevo es atar $\varepsilon$ (tolerancia de fibración) al eje de distorsión/temperatura.
- **Greenfield (haces):** una vez probado T4 (sincronía robusta), el haz celular añade los mapas de restricción que la fibración olvida --- un "Sheaf-WL" sería el T4 con estructura adicional (Hansen--Ghrist 2019; Bodnar et al. 2022).

**Orden sugerido de estudio/ataque:** T1 (citar) $\to$ T3 (geometría info) $\to$ T2 (recuperación) en paralelo con T4 (dinámica) $\to$ T5/T6 como satélites. Detalle extendido en `research/auditoria-externa-2026-06-09.md` §5.

---

# 9. Preguntas abiertas

- **La palanca resolución (el pendiente principal):** *implementar* el tratamiento variacional de $K$ --- deterministic annealing / Information Bottleneck sobre el $D_{\text{within}}$ de Bregman, y observar si $K$ emerge por **transiciones de fase** al bajar la temperatura. Hoy tenemos la jerarquía $K(\varepsilon)$ y el resultado negativo (el ratio no auto-selecciona); falta el selector variacional.
- **D1 --- fibraciones $\to$ haces (cellular sheaves):** la generalización categórica/topológica (Sheaf-WL, teorema de compresión del haz).
- **KL suavizado:** ¿un add-$\epsilon$ rescata a KL en distribuciones picudas, o Fisher--Rao es estrictamente preferible? (medible).
- **Escala en LLMs:** modelos más grandes/profundos; head-pruning vía fibras como compresión competitiva; la info-geometría en atención cruda en una tarea downstream **donde la geometría cambie el número** (hoy en downstream real empatan, §5.4).

**Conectando con el SOTA de GDL (de la auditoría):**

- **Jerarquía de expresividad:** ¿el test $\varepsilon$-fibración separa pares 1-WL-indistinguibles cuando las features llevan señal? Falsable construyendo testigos (T5; Müller--Morris 2406.03148).
- **Compresión vs SOTA:** ¿el coarsening por fibras suaves bate la frontera compresión-precisión del *quasi-stable coloring* (Kayali--Suciu 2023, 2211.11912) en una GNN/transformer real?
- **$\beta$ sub-lognormal:** reconciliar $\beta\approx0.77$ (entre Poisson, $0.5$, y lognormal, $1$) con la narrativa "$e$-flat/multiplicativo" --- ¿qué modelo de ruido da exactamente $\beta\in(0.6,0.9)$? (ley de Taylor / fluctuation scaling).
- **Cabeza $=$ fibra vs scores de importancia:** ¿la membresía-de-fibra predice podabilidad mejor que el score de gradiente (Michel 2019) o las compuertas $L_0$ (Voita 2019)? ROC head-to-head.
- **OT cabeza-a-cabeza:** benchmark adverso info-geom barata vs Wasserstein-WL / OT-GNN / WHNN en *sus* regímenes, no en el nuestro.
- **Sheaf-WL:** ¿una refinación por haz celular (mapas de restricción sobre los colores de fibra) es estrictamente más expresiva que el coloreo balanceado y hereda la inmunidad al over-smoothing de Neural Sheaf Diffusion (Bodnar et al. 2022)?

---

# 10. Apéndices

## A. Tabla maestra de hipótesis (resumen)

| ID | Pregunta | Veredicto |
|---|---|---|
| H1/H2 | ¿info-geom $>$ L2 con $K$ oráculo? | sí (ruido apareado) |
| Dualidad | centroide insesgado $=$ MLE del ruido | sí |
| F5-b / H6.3 | tensión fidelidad/separabilidad; ratio predice ARI | sí (Spearman $+0.976$) |
| H6.6 | $\varepsilon$-robustez sin oráculo | depende del ruido (corregido) |
| Real-transfer | ¿H2 en grafos reales? | sí con ruido apareado (corregido) |
| H7.1 | suave robusto a ruido de topología | sí |
| H7.2 | $K$ como resolución / selección variacional | jerarquía sí, selección abierta |
| H7.3 | OT vs info-geometría | OT no vale |
| H7.4 | ¿confound del algoritmo? | refutado |
| H7.5 | mirada dinámica / sincronización | denoisa |
| H7.6 | fibración + dualidad en GRN reales | sí |
| H7.7 | eje de la frontera de fase | **el ruido** (reproducible, $\sigma$ por columna) |
| H7.8 | geometría del ruido de atención | ruido multiplicativo ($\beta{=}0.77$); en crudo Hellinger $\gtrsim$ KL $>$ L2, ventaja chica |

*(Detalle con números, evidencia y figuras: `research/REGISTRO.md`.)*

## B. Reproducibilidad

```bash
pytest tests/                 # infraestructura (83 tests)
# estructura y palancas
python src/run_alpha.py       # tensión, frontera de Pareto, Bregman-ANOVA (H6.1-3)
python src/run_main.py        # H2 (palanca geometría)
python src/run_phase.py       # d/K no colapsa la frontera (H7.7, solo logit)
python src/run_real_multinoise.py  # frontera de fase = el ruido, les_mis multi-sigma (H7.7)
python src/run_kepsilon.py    # K(epsilon), palanca resolución (H7.2)
python src/run_ot.py          # OT vs info-geom (H7.3)
# robustez y dinámica
python src/run_topo.py        # ruido de topología (H7.1)
python src/run_sync.py        # mirada dinámica (H7.5)
python src/run_eps_noise.py   # H6.6 re-verificado
# sustrato real
python src/run_bio.py         # fibración de GRN reales (H7.6a/c)
python src/run_bio2.py        # dualidad en biología (H7.6b/d)
python src/run_attn.py            # geometría del ruido de atención (H7.8b)
python src/run_attn_beta_null.py  # calibracion honesta de beta (null euclideo ~0)
python src/run_attn2.py           # cabezas-fibras + over-smoothing (H7.8c/d)
python src/run_attn3.py           # beta en distilbert/bert/gpt2
python src/run_attn_prune.py      # head-pruning vía fibras (binomial p)
python src/run_attn_down.py       # downstream: Bhattacharyya/Hellinger en atención cruda
```

Datos crudos en `results/*.csv`; figuras en `results/*.png`; cronología en `research/bitacora.md`; síntesis conceptual en `research/interpretaciones.md`.

## C. Bibliografía y estatus de cada claim

**Recordatorio (§0.1):** *ningún ingrediente es nuestro*; lo organizamos por su estatus respecto del prior --- `conocido` (lo usamos tal cual), `extensión` (lo llevamos a un contexto nuevo), `en tensión` (un prior activo dice otra cosa, a comparar).

**Fibraciones, GDL y biología (el punto de partida).**
- Velarde, Parra, Boldi, Makse. *The Role of Fibration Symmetries in Geometric Deep Learning*, arXiv:2408.15894 (2024). `extensión`: ellos exacto, nosotros suave/distribucional.
- Morone, Leifer, Makse. *Fibration symmetries uncover the building blocks of biological networks*, PNAS 117:8306 (2020); dataset: github.com/makselab/fibrationData. `conocido` (validamos contra sus redes; cotejo con su Tabla 1/SI pendiente).
- **Quasifibraciones:** Makse et al., *Quasifibrations of Graphs…*, arXiv:2111.06999 (J. Stat. Mech. 2022). `en tensión / a distinguir`: ya relajan la fibración, pero con error **combinatorio** de aristas, no una divergencia informacional --- ese es nuestro eje distinto.
- Boldi, Vigna. *Fibrations of graphs*, Discrete Math. 243 (2002). Golubitsky, Stewart, Pivato. *Symmetry groupoids and patterns of synchrony*, SIAM J. Appl. Dyn. Syst. 2 (2003); Stewart, IJBC 34 (2024). `conocido`: sincronía $\Leftrightarrow$ coloreo balanceado (base de T4).
- Kayali, Suciu. *Quasi-stable Coloring for Graph Compression*, PVLDB 16 (2023), arXiv:2211.11912. `extensión`: coloreo aproximado por umbral de conteos; nosotros por divergencia.

**Geometría de la información y clustering (los ingredientes del marco).**
- Banerjee, Merugu, Dhillon, Ghosh. *Clustering with Bregman Divergences*, JMLR 6 (2005). `conocido`: **la "ANOVA de Bregman" ES su descomposición de Bregman information**; centroide derecho $=$ media $=$ MLE.
- Caliński, Harabasz. *A dendrite method for cluster analysis* (1974). `conocido`: between/within $=$ índice CH; "el ratio predice recuperación" es su generalización.
- Amari. *Information Geometry and Its Applications* (2016); Amari, Nagaoka. *Methods of Information Geometry* (2000). `conocido`: dualidad $e/m$, tensor cúbico de Amari--Chentsov.
- Nielsen, Sun. *Clustering in Hilbert simplex geometry*, arXiv:1704.00454 (2018). `conocido`: Fisher--Rao vs KL vs Hilbert en el símplex; KL explota en el borde.

**Resolución / annealing.**
- Rose. *Deterministic Annealing for Clustering…*, Proc. IEEE 86 (1998); Rose, Gurewitz, Fox, PRL 65 (1990). `conocido`: "$K$ por transiciones de fase al bajar $T$" es suyo, literal.
- Tishby, Pereira, Bialek. *The Information Bottleneck Method*, arXiv:physics/0004057 (2000). `conocido`: $K(\varepsilon)$ como rate--distortion/IB.

**Transporte óptimo en GNN (`en tensión`).**
- Togninalli et al. *Wasserstein Weisfeiler-Lehman Graph Kernels*, NeurIPS 2019 (arXiv:1906.01277); OT-GNN (2006.04804); WHNN (2506.09682, 2025). Reportan que OT *sí* ayuda --- nuestro "OT no aporta" vale solo en nuestros regímenes de ruido.

**Atención: poda, colapso, geometría.**
- Michel, Levy, Neubig. *Are Sixteen Heads Really Better than One?*, NeurIPS 2019 (1905.10650); Voita et al., ACL 2019 (1905.09418). `conocido`: cabezas redundantes/podables.
- Dong, Cordonnier, Loukas. *Attention is not all you need (rank collapse)*, ICML 2021 (2103.03404); Ethayarajh 2019 (anisotropía). `conocido / reinterpretación`: el over-smoothing de atención.
- Geometría info de softmax/atención (2025--26): arXiv:2602.15293, 2508.08369, 2509.24728. `en tensión / solapa`: líneas concurrentes a §5, a citar y diferenciar.

**Haces celulares (dirección futura, `greenfield`).**
- Hansen, Ghrist. *Toward a spectral theory of cellular sheaves*, arXiv:1808.01513 (2019); Bodnar et al. *Neural Sheaf Diffusion*, NeurIPS 2022 (2202.04579). No hay "Sheaf-WL" --- nuestra dirección nueva más defendible.

*(Mapeo claim-por-claim con veredicto en `research/auditoria-externa-2026-06-09.md` §3.)*
