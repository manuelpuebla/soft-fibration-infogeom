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

> **Una fibración suave es la elección de un punto en una superficie de trade-off.** La superficie tiene una **estructura** fija --- la tensión **fidelidad$\leftrightarrow$separabilidad**, gobernada por la ANOVA de Bregman ($within+between=total$, constante) --- y dos **palancas** de control: la **resolución $K$** y la **geometría** (centroide y divergencia). Una palanca tiene una **regla de selección limpia** (*la geometría correcta es la que matchea el ruido* --- la **dualidad**); la otra es un **problema variacional abierto** (elegir $K$). Y la "geometría de la información" **no es monolítica**: Bregman/KL para ruido $e$-flat sobre distribuciones suaves; Fisher--Rao/Riemanniana para distribuciones *picudas*; L2 para ruido additive o señales agregadas.

Dos aportes concretos se desprenden:

1. **A la idea de Velarde / GDL** (§4): convertimos la fibración *exacta* en una fibración **suave/distribucional**, mostramos que es **robusta donde la exacta es quebradiza**, y la validamos en **las mismas redes biológicas** de Makse.

2. **Al contexto de LLMs / atención** (§5): el **ruido de la atención es info-geométrico** (medible, consistente entre arquitecturas), las **cabezas son fibras suaves podables**, el over-smoothing es un colapso real, y la geometría apareada para atención cruda es **Fisher--Rao** (no KL).

---

# 1. La tesis central: la fibración suave como superficie de trade-off

Recuperar una fibración suave **no** se reduce a elegir una geometría. Es **ubicarse en una superficie**: hay un objeto fundamental (la tensión, §1.1) y dos perillas que lo mueven (§1.2). De las dos, una sabemos resolverla (§1.3) y la otra queda abierta (§1.4); el diagrama de fases es el mapa de todo (§1.5).

## 1.1 La estructura: la tensión fidelidad$\leftrightarrow$separabilidad

Toda partición en fibras reparte una **"información total" fija** entre dos términos, pegados por la **ANOVA de Bregman**:
$$ D_{\text{total}} \;=\; D_{\text{within}} \;+\; D_{\text{between}}, \qquad D_{\text{total}}\ \text{constante.} $$

- $D_{\text{within}}$ = **interior** = dispersión *intra*-fibra = **fidelidad** (bajo $=$ fiel a la verdad, buena compresión).
- $D_{\text{between}}$ = **exterior** = separación *inter*-fibra = **separabilidad** (alto $=$ fibras distinguibles, buena recuperación).

Como la suma es constante, **comprimir y separar tiran en direcciones opuestas**: no se pueden maximizar ambos. El cociente $D_{\text{between}}/D_{\text{within}}$ es la **"altura"** de la superficie, y a resolución fija **predice la recuperación** (ARI) con correlación de Spearman $+0.976$, universal entre modelos de ruido (H6.3). La amplitud de la tensión está modulada por el tensor cúbico de Amari--Chentsov $\|T\|$ (atención plana $\to$ centro del símplex, $\|T\|$ chico, $e\approx m$; atención picuda $\to$ borde, $\|T\|$ grande, tensión fuerte). **Esta tensión es el objeto fundamental** --- todo lo demás es *cómo te movés sobre ella*. (Observado de forma contra-intuitiva en F5-b: un centroide *menos sesgado* puede recuperar *peor*.)

## 1.2 Las dos palancas: resolución $K$ y geometría

Uno se mueve sobre la superficie con **dos controles**, y **ambos mueven la misma tensión**:

- **Resolución $K$** (cuántas fibras). Más fino (mayor $K$) compra más *between* pero también fragmenta el *within*. Es la coordenada de *resolución*.
- **Geometría** (qué centroide agrega, qué divergencia clusteriza). Es la coordenada de *geometría*.

**$K$ y la geometría no son hiperparámetros independientes: son las dos coordenadas del mismo objeto** (la descomposición interior/exterior), y el ratio de Bregman es su altura. Si querés **comprimir** (el grafo base canónico de Velarde) $\to$ $K$ chico $+$ centroide *fiel*; si querés **recuperar/discriminar** $\to$ centroide que *afila* el exterior. No podés ambos, porque $within+between$ es fijo.

## 1.3 La palanca geometría: la dualidad geometría$=$ruido (la mitad *resuelta*)

Esta palanca **tiene regla de selección limpia**: *elegí la geometría que matchea el ruido que perturba las features* --- en las **dos** etapas (agregación y clustering). Es la **dualidad**, y se resume en un diccionario:

| Estructura del ruido / dato | Centroide apareado | Divergencia apareada |
|---|---|---|
| **additive** (euclídeo, $m$-flat) | aritmético | **L2** |
| **logit / exponential** ($e$-flat) | geométrico | **KL** (Bregman) |
| **dirichlet** (frontera del símplex) | aritmético | **KL** |
| **transporte** (corrimiento de masa) | baricentro de Wasserstein | **Fisher--Rao** ($\approx$ OT) |
| **picuda / cruda** | --- | **Fisher--Rao** (KL falla) |
| **agregada / suave** | aritmético | **L2** |

La info-geometría **no es monolítica**: la rama **dualmente plana (KL/Bregman)** captura el ruido $e$-flat pero **explota en soportes casi disjuntos** (distribuciones picudas, por $\log(p/q)$); la rama **Riemanniana (Fisher--Rao)**, vía el solapamiento $\sum\sqrt{p_iq_i}$, es **acotada y robusta** ahí. Esta distinción será decisiva en la atención (§5). **Esta es la mitad resuelta del cuadro.**

## 1.4 La palanca resolución: $K$ como $K(\varepsilon)$ y problema variacional (la mitad *abierta*)

$K$ aparece en **tres regímenes** según de dónde viene: (i) **fibración exacta** --- $K$ lo da la topología (balanced coloring), es un *dato*; (ii) **fibración suave** --- $K=K(\varepsilon)$ es una *elección de resolución* ($K$ y $\varepsilon$ son duales; la exacta es la más fina); (iii) **transformer** --- **no hay $K$ topológico**, $K$ es emergente y hay que *estimarlo* (el régimen difícil).

La formalización natural: $K(\varepsilon)$ es la **curva rate--distortion** (la distorsión $=$ el $D_{\text{within}}$ a resolución $K$); cada **meseta** de $K(\varepsilon)$ es un *código estable*. Es la lente del **Information Bottleneck / deterministic annealing**: al bajar la "temperatura" $\beta$, **$K$ emerge por transiciones de fase** --- *eso* es nuestro diagrama de fases del lado de la resolución.

**Pero esta palanca queda *abierta*.** El cociente crudo $D_{\text{between}}/D_{\text{within}}$ es **monótono en $K$** ($0$ en $K=1$, $\to\infty$ en $K=n$): **no puede auto-seleccionar $K$** (siempre dice "más fibras, mejor"). Por eso la selección no supervisada **falla** (CH-de-Bregman, persistencia del dendrograma; H7.2): la jerarquía $K(\varepsilon)$ existe y KL marca el $K$ topológico como meseta, pero *recuperar* $K$ sin oráculo es poco confiable. **Status honesto:** el marco variacional (rate--distortion / IB / annealing) está *planteado*; su **implementación** (annealing real, $K$ emergiendo por transición de fase) **no se desarrolló experimentalmente** --- es el principal pendiente teórico-experimental (§8).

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
- **H6.3:** ese cociente **predice la recuperación** (ARI), Spearman $+0.976$, universal entre modelos de ruido.
- **Tensión fidelidad$\leftrightarrow$separabilidad (F5-b):** un centroide *menos sesgado* puede recuperar *peor*; comprimir y separar tiran opuesto, modulados por el cúbico $\|T\|$ (H6.5).

![La frontera fidelidad$\leftrightarrow$separabilidad (H6.1): un centroide menos sesgado comprime mejor pero separa peor.](../results/fig_pareto.png){width=68%}

![El cociente de Bregman (between/within) predice la recuperación, universal entre modelos de ruido (H6.3, Spearman $+0.976$).](../results/fig_bregman_anova.png){width=68%}

## 3b. La palanca geometría --- el diccionario geometría$\leftrightarrow$ruido

*Pregunta:* ¿qué decide si gana la info-geometría o la euclídea: el número de fibras, el apiñamiento, el algoritmo... o el ruido?

- **H2:** con $K$ oráculo y ruido apareado, la info-geometría **supera** a L2 (ventaja pareada, fracción de aciertos $\to 1$).
- **Dualidad $e$/$m$ (H6.2):** el centroide *insesgado* es la **MLE del ruido** ($m$-flat $\to$ aritmético; $e$-flat $\to$ geométrico).
- **H7.7 (decisivo):** sobre *el mismo* grafo real (*les misérables*, $K=52$), el ganador depende **solo del ruido**: additive $\to$ L2 ($0.39$ vs $0.24$); **logit $\to$ KL** ($1.00$ vs $0.94$); dirichlet $\to$ KL ($0.47$ vs $0.15$). Ni $K$, ni $d/K$, ni el sesgo colapsan la frontera.
- **H7.3:** Optimal Transport gana solo bajo transporte y **marginalmente sobre Fisher--Rao**; en señales intercambiables es el *peor*. **OT no aporta** sobre la info-geometría barata.

## 3c. La palanca resolución --- $K(\varepsilon)$ y por qué elegir $K$ es difícil

*Pregunta:* ¿$K$ se puede elegir solo, como solución de un problema variacional?

- **H7.2:** la jerarquía $K(\varepsilon)$ existe y **KL marca el $K$ topológico como meseta** (Fig 3); es la curva rate--distortion.
- **Pero la selección no supervisada es poco confiable:** el ratio es monótono en $K$ (no auto-selecciona); persistencia y CH-de-Bregman fallan. La palanca **resolución** queda como problema abierto (§1.4, §8).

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
- **H7.8c:** en un transformer, las **cabezas forman fibras estables** (ARI $0.93$).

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

1. **La geometría del "ruido" de la atención es info-geométrica (H7.8b) --- el hallazgo clave.** La variabilidad de una fila bajo perturbación del input se mide con la pendiente $\beta$ de $\log(\text{std})$ vs $\log(\text{media})$ (calibrada: $\beta_{\text{additive}}=0.21$, $\beta_{\text{logit}}=0.90$). En la atención real $\beta=0.77$, **consistente en las 6 capas** e **independiente de la arquitectura** (distilbert $0.77$, bert-base $0.76$, gpt2 $0.62$). El ruido es **$e$-flat, no euclídeo** $\Rightarrow$ la geometría apareada es info-geométrica. *La geometría del ruido es caracterizable en casos reales.*

2. **Las cabezas son fibras suaves *podables* (H7.8c + pruning).** Se agrupan establemente (ARI $0.93$); y conservar una cabeza por fibra (18 de 72) preserva la salida del modelo (MLM) **mejor que podar al azar** (KL $3.25$ vs $3.70$, gana en $10/15$ textos). Las fibras capturan **redundancia comprimible** (conexión con head-pruning).

3. **El over-smoothing es un colapso real (H7.8d).** La similitud coseno media entre tokens crece con la profundidad: $0.08 \to 0.59$ (capas $0\to5$). Es nuestro F5-c en un transformer real.

4. **La geometría apareada depende de crudo vs agregado --- y KL no siempre gana (downstream).** Perfiles *agregados* (suaves) $\to$ **L2** (H7.8c); filas *crudas* (picudas) $\to$ info-geometría. kNN sobre filas crudas (cabeza-de-origen, 72 clases):

   | geometría | L2 | KL | **Fisher--Rao** | Hellinger |
   |---|---|---|---|---|
   | accuracy | 0.053 | 0.014 (=azar) | **0.245** | 0.245 |

   **KL es *patológico* en crudo** (soportes disjuntos $\to$ explota): cae a nivel de azar. **Fisher--Rao gana 5$\times$ a L2.** $\Rightarrow$ la info-geometría que sirve para atención cruda es la rama **Riemanniana (Fisher--Rao)**, no la Bregman (KL). El matiz más importante para la aplicabilidad: *"info-geometría" no es una sola cosa* (§1.3).

**En una línea:** la atención *es* un campo de distribuciones con estructura de fibración; la geometría correcta para operar sobre ella es Fisher--Rao en crudo y L2 en agregado --- la palanca geometría, otra vez, fijada por la estructura del dato.

---

# 6. Higiene científica: lo que corregimos

La fortaleza del programa está en haber **falsado nuestras propias conclusiones** cuando los parámetros las cambiaban:

- **"H2 no transfiere a datos reales / L2 gana" $\to$ artefacto del ruido additive.** Con ruido apareado (logit/dirichlet) KL gana en el mismo grafo real (§3b). La inversión era del *ruido*, no del régimen de fibras.
- **"L2 más $\varepsilon$-robusto sin $K$ oráculo" (H6.6) $\to$ mismo artefacto.** Re-verificado: additive $\to$ L2, pero **logit $\to$ KL** ($7.1\times$ vs $4.5\times$), dirichlet $\to$ KL ($9.6\times$ vs $8.3\times$).
- **"El L2 gana a $K$ alto por el algoritmo" (H7.4) $\to$ refutado.** El ranking es idéntico bajo agglomerative y Bregman/Fisher $k$-means.
- **"OT vence a la info-geometría" $\to$ no.** Gana marginal y solo en su nicho; no aporta y es caro.

Estas correcciones **refuerzan** la tesis: todas se explican por la misma palanca (la geometría correcta es la del ruido) y eliminan los contraejemplos aparentes.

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
9. *¿Qué geometría tiene el ruido de la atención?* $\to$ info-geométrica; Fisher--Rao en crudo (H7.8b, downstream).

Tabla maestra completa (18 hipótesis) en `REGISTRO.md` (Apéndice A).

---

# 8. Preguntas abiertas

- **La palanca resolución (el pendiente principal):** *implementar* el tratamiento variacional de $K$ --- deterministic annealing / Information Bottleneck sobre el $D_{\text{within}}$ de Bregman, y observar si $K$ emerge por **transiciones de fase** al bajar la temperatura. Hoy tenemos la jerarquía $K(\varepsilon)$ y el resultado negativo (el ratio no auto-selecciona); falta el selector variacional.
- **D1 --- fibraciones $\to$ haces (cellular sheaves):** la generalización categórica/topológica (Sheaf-WL, teorema de compresión del haz).
- **KL suavizado:** ¿un add-$\epsilon$ rescata a KL en distribuciones picudas, o Fisher--Rao es estrictamente preferible? (medible).
- **Escala en LLMs:** modelos más grandes/profundos; head-pruning vía fibras como compresión competitiva; Fisher--Rao en atención cruda en una tarea downstream con métrica.

---

# 9. Apéndices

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
| H7.7 | eje de la frontera de fase | **el ruido** |
| H7.8 | geometría del ruido de atención | info-geom; Fisher--Rao en crudo |

*(Detalle con números, evidencia y figuras: `research/REGISTRO.md`.)*

## B. Reproducibilidad

```bash
pytest tests/                 # infraestructura (83 tests)
# estructura y palancas
python src/run_alpha.py       # tensión, frontera de Pareto, Bregman-ANOVA (H6.1-3)
python src/run_main.py        # H2 (palanca geometría)
python src/run_phase.py       # diagrama de fases = el ruido (H7.7)
python src/run_kepsilon.py    # K(epsilon), palanca resolución (H7.2)
python src/run_ot.py          # OT vs info-geom (H7.3)
# robustez y dinámica
python src/run_topo.py        # ruido de topología (H7.1)
python src/run_sync.py        # mirada dinámica (H7.5)
python src/run_eps_noise.py   # H6.6 re-verificado
# sustrato real
python src/run_bio.py         # fibración de GRN reales (H7.6a/c)
python src/run_bio2.py        # dualidad en biología (H7.6b/d)
python src/run_attn.py        # geometría del ruido de atención (H7.8b)
python src/run_attn2.py       # cabezas-fibras + over-smoothing (H7.8c/d)
python src/run_attn3.py       # beta en distilbert/bert/gpt2
python src/run_attn_prune.py  # head-pruning vía fibras
python src/run_attn_down.py   # downstream: Fisher-Rao en atención cruda
```

Datos crudos en `results/*.csv`; figuras en `results/*.png`; cronología en `research/bitacora.md`; síntesis conceptual en `research/interpretaciones.md`.

## C. Bibliografía mínima

- Velarde, Parra, Boldi, Makse. *The Role of Fibration Symmetries in Geometric Deep Learning* (arXiv:2408.15894).
- Morone, Leifer, Makse. *Fibration symmetries uncover the building blocks of biological networks* (PNAS 2020; dataset: github.com/makselab/fibrationData).
- Amari. *Information Geometry and Its Applications*. Nielsen, Sun. *Clustering in Hilbert simplex geometry*.
- Banerjee et al. *Clustering with Bregman Divergences* (2005). Tishby, Pereira, Bialek. *The Information Bottleneck Method*. Rose. *Deterministic Annealing for Clustering*.
- Golubitsky, Stewart. *Coupled cell networks: synchrony and balanced colorings*.
