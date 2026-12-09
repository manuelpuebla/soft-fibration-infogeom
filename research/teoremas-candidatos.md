---
title: "Teoremas candidatos del programa de fibraciones suaves"
subtitle: "Enunciados, lemas, estrategias de demostración, dependencias lógicas y posicionamiento frente a la literatura"
author: "Manuel Puebla"
date: "9 de junio de 2026"
lang: es
geometry: margin=2.5cm
fontsize: 11pt
toc: true
toc-depth: 2
---

# 0. Propósito y cómo leer este documento

Este documento toma la sección §8 del consolidado (`consolidado-investigacion.md`) y la convierte en un **programa de demostración**: para cada teorema candidato da (i) **3--4 párrafos de contextualización** --- de dónde viene, qué tensión resuelve, por qué importa ---, (ii) el **enunciado** que querríamos probar, (iii) los **lemas y teoremas previos** que entran en juego, (iv) un **esbozo de demostración** con la estrategia general y la analogía concreta con la técnica de la bibliografía revisada, y (v) las **referencias** (papers y libros de texto) específicas de ese teorema. Cierra con el **mapa de dependencias lógicas** (§2) y una **sección de referencias completa** (§9).

La diferencia con el consolidado §8 no es de contenido sino de **propósito y honestidad**: acá el objetivo no es vender los resultados sino *dimensionar dónde hay aporte real*. Por eso la §1 (posicionamiento) es central y debe leerse antes que los teoremas: dice, para cada candidato, **cuánto ya está hecho en la literatura** (equitable-partition recovery, cluster-synchronization stability, geometría de la información) y **qué wedge angosto queda libre**. Sin esa lectura, varios de estos "teoremas" parecen más originales de lo que son.

**Convención de madurez** (la misma del consolidado, refinada por el chequeo bibliográfico de §1):

- `[CITAR]` --- el resultado ya es teorema en la literatura; nuestro trabajo es citar y, a lo sumo, un corolario menor. *No es aporte.*
- `[ESPECIALIZAR]` --- existe un teorema general directamente aplicable; nuestro trabajo es instanciarlo a nuestro setting (fibración/símplex/divergencia). *Aporte expositivo/consolidación, no matemática nueva.*
- `[REFINAR]` --- existe la versión L2/espectral/combinatoria; el wedge es la versión **info-geométrica/distribucional**, que la literatura no cubre. *Aporte real pero incremental, y solo si dice algo que la versión clásica no da.*
- `[PUENTE]` --- el contenido nuevo es **empírico/cross-domain**: mostrar que la estructura (y las hipótesis del teorema) **aparecen y son medibles** en un sustrato nuevo (atención de transformers, GRN). *Aporte aplicado genuino.*

---

# 1. Posicionamiento: dónde contribuimos (y dónde no)

> Esta sección expande la respuesta de la consulta "¿es un aporte original?". Sirve para (1) **dimensionar el lugar exacto** donde hacemos contribuciones, su lugar relativo en la teoría y las herramientas a usar, y (2) entender el **aporte específico** de este programa.

## 1.1 El mapa honesto: ingredientes de la literatura vs. lo nuestro

Conviene decirlo de entrada, sin eufemismo: **casi todo el andamiaje matemático que usamos ya existe.** El programa no inventa herramientas; descubre *qué combinación y en qué contexto* clarifican el panorama de las fibraciones suaves. La auditoría (`auditoria-externa-2026-06-09.md`) y el chequeo bibliográfico posterior dejaron esto crudo:

- La **ANOVA de Bregman** ($within+between=total$) es la *Bregman information* de Banerjee et al. (2005). El **cociente $between/within$** como predictor de recuperación es la generalización del índice de **Caliński--Harabasz** (1974). La **dualidad $e/m$** (centroide insesgado $=$ MLE) es geometría de la información clásica (Amari; Nielsen). "**$K$ por transiciones de fase**" es el *deterministic annealing* de **Rose** (1990/1998). **Fisher--Rao vs KL en el símplex** ya está estudiado (Nielsen--Sun, 2018), incluyendo que **Fisher--Rao $\equiv$ Hellinger $\equiv$ Bhattacharyya para ranking**.
- Y --- el hallazgo que más aprieta --- las dos piezas que parecían "nuestras" tienen prior art directo: la **recuperación/aproximación de equitable partitions bajo ruido** es una línea activa (Scholkemper--Schaub; "Blind Extraction…"), que ya enuncia que la recuperación exacta bajo ruido **colapsa a singletons** (nuestro H7.2, exacto); y la **estabilidad de la sincronización en clusters** está *completamente caracterizada* (Sorrentino--Pecora et al., 2016), con cotas de perturbación para **almost-/quasi-equitable partitions**.

La conclusión, sin maquillaje: **como "teoremas nuevos", la mayoría no lo son.** Demostrar T1/T6 es exponer lo conocido; demostrar T2/T4 "a secas" es especializar resultados existentes. Lo valioso no es probar los teoremas sino **encontrar el enunciado que la literatura clásica no cubre y que la evidencia exige** --- y ése vive en el lado info-geométrico/distribucional y en el puente a atención/GDL.

## 1.2 El lugar relativo: entre tres cuerpos de teoría

El programa se sienta en la intersección de tres literaturas maduras, y su contribución se define por *cómo las conecta*, no por extender ninguna sola:

1. **Particiones equitativas / fibraciones / WL (lado combinatorio-estructural).** Boldi--Vigna (fibraciones), color refinement $=$ 1-WL, Velarde (fibración en GDL), y la línea reciente de *aproximar* equitable partitions bajo ruido (Scholkemper--Schaub; quasi-stable coloring de Kayali--Suciu; quasifibraciones de Makse). Acá la relajación existente es **combinatoria** (errores en aristas/conteos) o **L2/espectral** (matriz de desviación).
2. **Redes de celdas acopladas / sincronización (lado dinámico).** Golubitsky--Stewart--Pivato (coloreo balanceado $\Leftrightarrow$ subespacio de sincronía invariante), y la caracterización completa de **estabilidad** de cluster synchronization (Sorrentino--Pecora). Acá ya hay **cotas cuantitativas de estabilidad** y nociones de sincronía aproximada.
3. **Geometría de la información del clustering (lado estadístico-geométrico).** Banerjee (Bregman), Amari (dual flatness, tensor cúbico), Nielsen--Sun (símplex). Acá vive la única pieza que las otras dos **no** tienen: la **divergencia apareada al ruido** y el costo del mismatch.

Nuestro programa es el **vértice** que toma la relajación del lado (1), la pregunta de estabilidad/recuperación de los lados (1)+(2), y la **mide con la geometría del lado (3)** --- y lo ancla empíricamente en sustratos (GRN, atención) donde nadie cruzó (1)+(3).

## 1.3 Las herramientas que vamos a usar

El kit es estándar; conviene listarlo porque define qué hay que dominar antes de atacar nada:

- **Perturbación de subespacios invariantes** (Davis--Kahan $\sin\Theta$; Stewart--Sun, *Matrix Perturbation Theory*) --- el caballo de batalla de T2 y T4: un desbalance $O(\varepsilon)$ mueve el subespacio de sincronía $O(\varepsilon/\text{gap})$.
- **Desigualdad de Grönwall** y estabilidad de ODEs/contracción --- para propagar el error de sincronía bajo el flujo (T4).
- **Master Stability Function** y la descomposición por bloques de Sorrentino--Pecora --- el marco *exacto* de estabilidad de cluster sync que T4 tendría que reusar (no reinventar).
- **Biyección Bregman$\leftrightarrow$familia exponencial** (Banerjee), métrica de Fisher $=$ Hessiana del cumulante, **tensor cúbico de Amari--Chentsov** (Amari--Nagaoka) --- el motor de T3.
- **Concentración** (sub-Gaussiana/Bernstein; Vershynin) y **cotas de recuperación tipo SBM/Fano** (Abbe) --- para el lado fuerte de T2.
- **Jerarquía WL / expresividad** (Xu et al. GIN; Morris; Müller--Morris) --- para T5.

## 1.4 El aporte específico: tres wedges, y una advertencia

Dado lo anterior, **el aporte original alcanzable no es "probar los teoremas"** sino tres cosas concretas:

1. **El refinamiento info-geométrico (si dice algo que la versión clásica no da).** Reemplazar la matriz de desviación L2/combinatoria por una **divergencia a tolerancia $\varepsilon$**, y enunciar que **la divergencia apareada al ruido es la óptima**, con la pérdida del mismatch **gobernada por el tensor cúbico de Amari--Chentsov** (T3). Esto *no* está en la literatura de equitable partitions (que es L2/espectral). Es el único lugar donde puede haber matemática genuinamente nueva.
2. **El puente empírico a atención/GDL** `[PUENTE]`. Nadie conectó la matemática de fibration-symmetry con la **estructura de cabezas de atención** vía geometría de la información. "Las cabezas son fibras suaves, el ruido de la atención tiene geometría medible, la estructura predice podabilidad" es interpretabilidad mecanística casi virgen. Es donde el aporte vive con más claridad --- *aplicado*, no de matemática pura.
3. **La forma "teorema + datos que muestran que sus hipótesis se cumplen en sistemas reales."** Probar que una estructura conocida *efectivamente aparece y es medible* en GRN y atención **es** una contribución (el modo de la network-science / ML aplicado), y además **de-riskea la trampa de la circularidad**: la data demuestra que las hipótesis del teorema se satisfacen, lo cual es el contenido empírico.

**Advertencia de framing.** Esto es un **paper aplicado/puente** (venue GDL/ML, complex-networks, o interpretabilidad), **no** un paper de "teoremas nuevos". Con ese framing, honesto contra el prior art, es original y publicable. Con el framing "demostramos teoremas nuevos", un referee que conozca quasi-equitable-partitions o cluster-sync-stability lo voltea.

## 1.5 La trampa de la circularidad (y cómo cada teorema la evita)

La auditoría marcó que la "dualidad ruido$\leftrightarrow$geometría" es, en sintético, **casi tautológica**: si inyectás el ruido en las coordenadas $e$-flat y después gana KL (la divergencia de esa misma estructura), no descubriste nada --- recuperás en la geometría en que inyectaste. Cualquier enunciado que se reduzca a esto es **trivial**. Las salidas, que cada teorema debe respetar:

- **Optimalidad, no consistencia** (T3): el enunciado no es "la métrica apareada recupera" (circular) sino "es **minimax/Fisher-óptima** y el mismatch cuesta una cantidad **medible** ($\propto\|T\|$)". Eso es falsable y no trivial.
- **Medición en datos reales** (T3, todo el lado `[PUENTE]`): "¿qué geometría tiene el ruido?" en atención/GRN es una **pregunta empírica**, no una consecuencia de cómo parametrizamos.
- **Cuantificación, no cualidad** (T2, T4): no "el suave es robusto" (vago) sino "$\varepsilon$-balanceado $\Rightarrow$ error $\le f(\varepsilon)$ explícito", con la constante apareada a la geometría del ruido.

---

# 2. Mapa de dependencias lógicas

*(Qué hay que probar/citar antes de qué. Flechas = "usa / depende de".)*

```
                +---------------------------------------------+
                |  CIMIENTO (citar, no probar):               |
                |  Banerjee 2005 . Amari-Nagaoka . Rose 1998  |
                |  Golubitsky-Stewart-Pivato . Boldi-Vigna    |
                +----------------------+----------------------+
                                       |
         +-----------------------------+-----------------------------+
         |                             |                             |
         v                             v                             v
   +-----------+               +--------------+              +---------------+
   |   T1      |  within =     |   T6         |              |   T3          |
   | ANOVA +   |  distorsion   | K(eps) rate- |              | dualidad      |
   | no-sel. K |  ---------->  |  distortion  |              | optima +      |
   +-----+-----+               +--------------+              | cubico ||T||  |
         |                                                   +-------+-------+
         |  (within/between, separacion)                             |
         |                                            (matched divergence)
         v                                                           v
   +------------------------------------------+             +----------------+
   |  T2  recuperacion de la fibracion suave  | <-----------|  T2 lado       |
   |  (umbral de separacion, ARI=1 whp)       |  optimalidad|  fuerte        |
   +-----+------------------------------------+             +----------------+
         |  (mismo aparato de perturbacion: Davis-Kahan)
         v
   +------------------------------------------+
   |  T4  sincronia robusta sobre coloreos    |   (independiente en lo
   |  eps-balanceados (O(eps) approx-synchro) |    dinamico; comparte
   +------------------------------------------+    Davis-Kahan con T2)

   +------------------------------------------+
   |  T5  expresividad (WL)  -- ORTOGONAL     |   (no depende de los demas;
   |                                          |    puente directo al SOTA GDL)
   +------------------------------------------+
```

**Lectura del DAG.**

- **T1 es el cimiento algebraico** (descomposición y monotonía de $R(K)$). Es insumo de **T2** (la separación que controla la recuperación se mide con los mismos within/between) y de **T6** (la distorsión $=D_{within}$). Citar/probar T1 primero, es barato.
- **T3 alimenta el lado fuerte de T2**: la biyección Bregman$\leftrightarrow$exp-family y la cota cúbica del mismatch (T3) son lo que le da a T2 su parte no-trivial (*por qué* la divergencia apareada tiene el umbral menor). T3 antes que la mitad de optimalidad de T2.
- **T4 es independiente en lo dinámico** pero **comparte con T2 el lema de Davis--Kahan**: conviene desarrollar el aparato de perturbación de subespacios **una sola vez** y usarlo en ambos.
- **T5 es ortogonal** (expresividad combinatoria); no depende de los demás y es el puente más directo al SOTA de GDL.
- **T6 depende de T1** y es, en gran parte, *instanciar* a Rose; el contenido nuevo es atar $\varepsilon$ (tolerancia de fibración) al eje de distorsión/temperatura.

**Orden sugerido de ataque:** T1 (citar) $\to$ T3 (geometría info, el wedge real) $\to$ T2 (recuperación) en paralelo con T4 (dinámica, reusando Davis--Kahan) $\to$ T5/T6 como satélites.

---

# 3. T1 --- ANOVA de Bregman y no-seleccionabilidad de $K$  `[CITAR + REFINAR]`

## Contexto

Toda partición de un conjunto de puntos del símplex en "fibras" reparte una cantidad fija de información entre dispersión *intra*-fibra (within, fidelidad) y separación *inter*-fibra (between, separabilidad). En el caso euclídeo esto es la descomposición de la varianza (la ANOVA clásica) y su razón es el índice de Caliński--Harabasz. La pregunta natural --- ¿se generaliza a divergencias de Bregman, y la razón entre términos sigue prediciendo qué tan recuperable es la partición? --- **tiene respuesta conocida y afirmativa**: es la *Bregman information* de Banerjee et al. (2005), donde la media aritmética es el minimizador único del riesgo de Bregman (sea cual sea la divergencia), y vale la identidad de Pitágoras generalizada $Total=Within+Between$.

Para nuestro programa este resultado cumple un papel **estructural, no de aporte**: es la "ecuación de la superficie de trade-off". Lo usamos para hablar con precisión de fidelidad vs. separabilidad, y como insumo de T2 (la separación que controla la recuperación) y T6 (la distorsión $=D_{within}$). El error de la auditoría fue presentar la correlación empírica "ratio $\to$ ARI, Spearman $+0.976$" como hallazgo: es un **vínculo mecanístico** (la razón es la altura de la misma superficie cuya recuperación medimos), sobre $n=10$ puntos, no una predicción independiente.

Lo único que tiene sabor a aporte aquí es un **corolario negativo y honesto** (nuestro H7.2): la razón $R(K)=between/within$ es **estrictamente monótona creciente bajo refinamiento** de la partición, lo que prueba que *ningún criterio que la maximice puede seleccionar $K$ sin supervisión*. Esto formaliza por qué la selección no supervisada de resolución falla, y conecta con la conocida patología de los índices de validez tipo Caliński--Harabasz (que también es monótono en regímenes). El refinamiento info-geométrico (que la monotonía valga para toda Bregman, con la constante atada al generador) es el `[REFINAR]`.

## Enunciado

**Teorema (ANOVA de Bregman; Banerjee et al. 2005).** Sea $\{x_i\}_{i=1}^n\subset\mathrm{ri}(\Delta^{d-1})$ particionado en fibras $\{F_f\}$, con centroides $\mu_f=\frac{1}{n_f}\sum_{i\in F_f}x_i$ y centroide global $\bar x=\frac1n\sum_i x_i$ (medias aritméticas $=$ centroides derechos de Bregman). Para toda divergencia de Bregman $D_\varphi$ con $\varphi$ estrictamente convexa y diferenciable:
$$\underbrace{\tfrac1n\textstyle\sum_i D_\varphi(x_i,\bar x)}_{D_{\text{total}}}=\underbrace{\tfrac1n\sum_f\sum_{i\in F_f}D_\varphi(x_i,\mu_f)}_{D_{\text{within}}}+\underbrace{\tfrac1n\sum_f n_f\,D_\varphi(\mu_f,\bar x)}_{D_{\text{between}}}.$$

**Corolario (no-seleccionabilidad de $K$; nuestro).** Para todo refinamiento $\mathcal P'\preceq\mathcal P$, $R(\mathcal P')\ge R(\mathcal P)$ con $R=D_{between}/D_{within}$; en particular $R$ crece de $0$ (partición trivial, $K=1$) a $+\infty$ ($K=n$, singletons), de modo que $\arg\max_K R(K)=n$ siempre. Ningún selector de $K$ que maximice $R$ es consistente.

## Lemas / teoremas involucrados

- **L1.** El centroide derecho de Bregman es la media aritmética: $\arg\min_c \sum_i D_\varphi(x_i,c)=\bar x$, independiente de $\varphi$. *(Banerjee et al. 2005, Prop. 1.)*
- **L2.** Identidad de tres puntos de Bregman: $D_\varphi(x,z)=D_\varphi(x,y)+D_\varphi(y,z)+\langle\nabla\varphi(y)-\nabla\varphi(z),\,x-y\rangle$, que con $y=\mu_f$, $z=\bar x$ y suma sobre la fibra anula el término cruzado (Pitágoras generalizado / proyección de Bregman).
- **L3 (corolario).** Monotonía: al partir una fibra $F_f$ en dos, $D_{within}$ baja y $D_{between}$ sube (descomposición telescópica del término de $F_f$ vía L2).

## Esbozo de demostración

El teorema **se cita**, no se prueba: la identidad sale de L1 + L2 sumando sobre fibras (el término cruzado se anula porque $\sum_{i\in F_f}(x_i-\mu_f)=0$). La **estrategia para el corolario** es la única parte a escribir: aplicar L2 al refinar una fibra y observar el signo de cada término (telescópico). Es elemental; el valor es enunciarlo como *obstrucción* a la selección de $K$, alineándolo con la literatura de validez de clustering (donde la monotonía de índices tipo varianza-ratio es folklore). **Analogía bibliográfica:** la prueba de L1/L2 es estándar en Banerjee et al. (2005, §3); la lectura "índice monótono $\Rightarrow$ mal selector de $K$" es la misma que en la discusión de Caliński--Harabasz y los métodos tipo *gap statistic*.

## Referencias (T1)

- A. Banerjee, S. Merugu, I. Dhillon, J. Ghosh. *Clustering with Bregman Divergences.* JMLR 6 (2005) 1705--1749. — descomposición, L1, L2.
- T. Caliński, J. Harabasz. *A dendrite method for cluster analysis.* Comm. Statist. 3 (1974) 1--27. — el caso L2 y su monotonía.
- S. Amari, H. Nagaoka. *Methods of Information Geometry.* AMS/Oxford (2000), cap. 3 — Pitágoras generalizado / proyecciones duales.
- F. Nielsen. *An elementary introduction to information geometry.* Entropy 22(10):1100 (2020) — centroides sided de Bregman. [en biblioteca]

---

# 4. T2 --- Garantía de recuperación de la fibración suave  `[REFINAR]` *(wedge angosto, prior art fuerte)*

## Contexto

La pregunta de T2 es la más directa del programa: *si planto una fibración y la observo a través de features ruidosas, ¿cuándo puedo recuperarla, y qué geometría conviene para hacerlo?* Aquí es donde el chequeo bibliográfico fue más severo, porque **la recuperación de particiones equitativas plantadas bajo ruido es una línea activa y técnica**, con teoremas de umbral ya demostrados. Hay que conocerlos en detalle para no reinventarlos.

El prior art tiene dos sabores. **(a) Umbral de recuperación exacta tipo SBM** (Scholkemper--Schaub 2023, Thm 4.3): bajo un modelo *Role-Infused Partition* (un SBM que planta $c$ comunidades subdivididas en $k$ roles), con separación $\delta=\min_{i\ne j}\|(\Omega H)_{i,\cdot}-(\Omega H)_{j,\cdot}\|$ **medida en $\ell_2$** entre filas de adyacencia esperada, *average linkage* recupera el rol exacto de una sola muestra si $n>-\tfrac{9}{2\delta^2}W_{-1}\!\big((q-1)\delta^2/9k^2\big)$ (rama inferior de Lambert-W). **(b) Cota espectral por eigengap** (Scholkemper--Schaub 2022, "Blind Extraction", Thm 1): recuperás la cEP desde señales (sin ver aristas) clusterizando los *structural eigenvectors* de la covarianza muestral, con error $\le \frac{8k\|\Sigma\|_2\Theta(\cdot)}{\delta}$ controlado por **Davis--Kahan** y un *eigengap* $\delta\le\gamma_k-\hat\gamma_{k+1}$, bajo ruido **gaussiano**. Ambos vienen con el hecho de degeneración (la cEP exacta se rompe a singletons bajo cualquier ruido) --- el premisa de T1.

Del lado de las fibraciones propiamente dichas, **Velarde et al. (2024) ya tiene una noción "suave"**, pero es **puramente heurística** (su §4.7). En la misma página (p. 21) define dos medidas: $\xi_{i,i'}=\frac1{|S|}|\sum_x (h_i^l-h_{i'}^l)|<\epsilon_l$, con $\epsilon_l=0.1$, y $\Lambda$, la media de $|h_i^l-h_{i'}^l|$. Lo que su código ejecuta es $\Lambda$ (una distancia $\ell_1$ promediada) con *average linkage* y umbral $0.3$ (`external/FibrationSymm-GDL/src/plots/plot_mlp_fibrations_gral.py`, líneas 37 y 55--59). Es **el mismo procedimiento que nuestro `run_kepsilon.py`**: *average linkage* cortado a una distancia. No tiene modelo de ruido ni garantía de recuperación. *Corrección del 8-dic-2026:* frente a Velarde, lo nuestro no es el procedimiento sino **la divergencia**, y el modelo de ruido que la elige. Hay más arte previo de cocientes aproximados: particiones $\varepsilon$-equitativas, *lumping* aproximado de cadenas de Markov y métricas de bisimulación (ver `experimentos_propuesta/monoides/crit_arte/INFORME.md`).

Por lo tanto T2 es `[REFINAR]`: el aparato (concentración + margen + linkage, o concentración + Davis--Kahan) está **dado**, y replicarlo con una divergencia en vez de $\ell_2$ sería *especialización*, no aporte. El **único wedge no subsumido** es la parte de **optimalidad apareada**: que cuando el ruido pertenece a una familia exponencial, la **divergencia de Bregman apareada a esa familia minimiza el umbral** (la constante $C$), y que la divergencia equivocada lo empeora en una cantidad atada al cúbico de T3. Eso ningún paper lo dice: todos miden la separación en $\ell_2$/operador y ninguno enuncia que *cambiar la métrica por la apareada al ruido* baje el umbral. Sin esa pieza, T2 colapsa a Scholkemper con otra norma.

## Enunciado

**Teorema (recuperación con divergencia apareada — forma objetivo).** Sea una fibración plantada sobre un grafo, con features de fibra $x_i=\Pi(\theta_{f(i)}+\varepsilon_i)$, $\varepsilon_i$ i.i.d. sub-Gaussiano de escala $\sigma$ en la coordenada natural de una familia exponencial de cumulante $\varphi$. Defínase la separación apareada $\delta_\varphi=\min_{f\ne g}D_{\varphi^*}(\theta_f,\theta_g)$. Entonces:

1. **(Recuperación).** Si $\delta_\varphi\ge C(\varphi)\,\sigma^2\log(n/\eta)$, el clustering aglomerativo *average-linkage* bajo la divergencia apareada $D_{\varphi^*}$ recupera la partición plantada con $\mathrm{ARI}=1$ con probabilidad $\ge1-\eta$.
2. **(Optimalidad apareada — el wedge).** La constante $C(\varphi)$ de la divergencia apareada es **menor** que la de cualquier otra divergencia $D_\psi$; el exceso $C(\psi)-C(\varphi)$ es, a primer orden, la pérdida de eficiencia de T3 ($\propto\|T\|$). En el régimen *picudo* (soportes casi disjuntos) la divergencia apareada es la de solapamiento (Bhattacharyya/Hellinger), no KL.
3. **(Converse).** Existe un umbral $\delta_\varphi\lesssim\sigma^2\log K$ por debajo del cual ninguna regla recupera la partición con probabilidad acotada (Fano).

## Lemas / teoremas involucrados

- **L1 (concentración).** Concentración de $x_i$ alrededor de $\mu_f$ en $D_{\varphi^*}$ (sub-Gaussiano/Bernstein en la coordenada natural; para `logit`, en log-espacio). *(Vershynin, cap. 2--3.)*
- **L2 (margen $\Rightarrow$ linkage correcto).** Si $\min$-between $>2\cdot\max$-within-radio, *average linkage* recupera --- **exactamente el argumento de Scholkemper--Schaub 2023** (intra $\le k\delta/3$ < inter $\ge k(\delta-2\delta^*)$), trasladado a la divergencia.
- **L3 (alternativa espectral).** Davis--Kahan $\sin\theta$ sobre los structural eigenvectors $+$ transferencia al costo k-means --- **el template de "Blind Extraction" (Thm 1)**.
- **L4 (converse).** Fano / Le Cam para la cota inferior de información. *(Abbe 2018; Tsybakov.)*
- **L5 (puente con T3).** Biyección Bregman$\leftrightarrow$exp-family (Banerjee Thm 4) para identificar $D_{\varphi^*}$ y la cota cúbica del mismatch (T3).

## Esbozo de demostración

**Estrategia (parte 1, recuperación):** copiar la arquitectura de prueba de Scholkemper--Schaub 2023, **reemplazando la separación $\ell_2$ por $D_{\varphi^*}$**: (i) L1 concentra cada feature alrededor del centroide de su fibra en la divergencia apareada; (ii) un union-bound sobre los $\le K^2$ pares de fibras, invertido (Lambert-W o simplemente $\log$), da el umbral en $n$; (iii) L2 garantiza que con el margen resultante el average-linkage no mezcla fibras. Es *especialización* --- no es el aporte.

**Estrategia (parte 2, optimalidad — el aporte):** aquí no alcanza con copiar. Hay que (i) expandir la *probabilidad de mala asignación* entre dos fibras vecinas como función de la divergencia usada (Chernoff/Bhattacharyya-bound: el exponente de error de un test binario es la divergencia de Chernoff entre las dos distribuciones de fibra), y (ii) mostrar que **ese exponente se maximiza con la divergencia apareada a la familia exponencial del ruido**, con la diferencia a primer orden $\propto\langle T,\cdot\rangle$ (T3). **Analogía bibliográfica directa:** es la teoría clásica del *error exponent* de tests de hipótesis (Chernoff information $=$ óptimo; Bhattacharyya como caso simétrico) --- Cover--Thomas cap. 11 ---, fusionada con la geometría de Amari. La novedad es atar ese error-exponent a la *separación de fibras* en el grafo y exhibir el cúbico como su coeficiente.

**Estrategia (parte 3, converse):** Fano estándar construyendo $K$ hipótesis de fibras a distancia $\delta_\varphi$, como en los umbrales de recuperación de SBM (Abbe). 

**Riesgo honesto:** si uno no logra que la parte 2 diga algo más fuerte que "la métrica apareada tiene mejor constante" (que es casi la definición del error-exponent óptimo), T2 se queda en `[ESPECIALIZAR]`. El aporte vive o muere en cuantificar el exceso con $\|T\|$ y **medirlo** en atención/GRN.

## Referencias (T2)

- M. Scholkemper, M. T. Schaub. *An Optimization-based Approach to Node Role Discovery: Approximating Equitable Partitions.* arXiv:2305.19087 / NeurIPS 2023 — Thm 4.3 (umbral de recuperación, Lambert-W), Thm 4.1/4.2. [en biblioteca]
- M. Scholkemper, M. T. Schaub. *Blind Extraction of Equitable Partitions from Graph Signals.* arXiv:2203.05407 / ICASSP 2022 — Thm 1 (cota espectral Davis--Kahan). [en biblioteca]
- O. Velarde, L. Parra, P. Boldi, H. Makse. *The Role of Fibration Symmetries in GDL.* arXiv:2408.15894 — §4.7 (la $\varepsilon$-sincronicidad heurística que formalizamos). [en biblioteca]
- E. Abbe. *Community Detection and Stochastic Block Models.* FnT in Comm. and Inf. Theory (2018) — umbrales de recuperación, técnica Fano.
- R. Vershynin. *High-Dimensional Probability.* Cambridge (2018), cap. 2--4 — concentración.
- T. Cover, J. Thomas. *Elements of Information Theory.* Wiley (2006), cap. 11 — Chernoff/Bhattacharyya error exponents (parte 2).
- A. Banerjee et al. *Clustering with Bregman Divergences.* JMLR (2005) — L5.

---

# 5. T3 --- Optimalidad de la dualidad y la cota cúbica del mismatch  `[REFINAR]` *(el wedge real)*

## Contexto

Éste es el único candidato donde puede haber **matemática genuinamente nueva**, porque toca algo que la literatura de equitable partitions (L2/espectral) **no** tiene: la afirmación de que, cuando las features son distribuciones ruidosas, **la divergencia correcta para agrupar fibras es la apareada a la geometría del ruido**, y que usar la geometría equivocada cuesta una cantidad *medible*. La auditoría fue tajante en que la versión ingenua de esto es **circular**: si generás el ruido en coordenadas $e$-flat y después gana KL, no descubriste nada. Por eso el enunciado tiene que ser de **optimalidad** (no de consistencia) y la magnitud del costo tiene que ser un objeto geométrico concreto.

Ese objeto existe y es clásico: el **tensor cúbico de Amari--Chentsov** $T_{ijk}=\partial_i\partial_j\partial_k\varphi$, la tercera derivada del cumulante (o del potencial dual). Es exactamente lo que mide la asimetría entre la conexión $e$ y la $m$: $T\equiv0$ sii la geometría es autodual (el caso gaussiano, donde $e=m$ y todo es euclídeo). La intuición del programa --- que la "tensión" de la fibración la modula $\|T\|$ (atención plana $\to$ centro del símplex, $\|T\|$ chico; atención picuda $\to$ borde, $\|T\|$ grande) --- sugiere que **la pérdida de eficiencia por usar la divergencia mismatched es, a primer orden, una contracción de $T$ con la perturbación del ruido**. Si eso se prueba, tenemos un enunciado falsable y no circular.

La estrategia honesta es **local/asintótica**: tratar la recuperación de fibras como un problema de estimación (¿de qué fibra viene este punto?) y usar la maquinaria de eficiencia de Fisher (Cramér--Rao, LAN). En ese marco, la métrica de Fisher es la Hessiana del cumulante, la divergencia de Bregman apareada es la $f$-divergencia local de segundo orden, y el término de sesgo de orden superior que distingue $e$ de $m$ es justamente $T$. Es un cálculo de geometría de la información de manual (Amari), trasladado al problema de discriminación de fibras --- por eso es `[REFINAR]` y no `[CITAR]`: la pieza nueva es *atarlo a la recuperación de la partición*, no la geometría en sí.

El riesgo a vigilar: que el enunciado, bien hecho, resulte ser **una reescritura de "el estimador eficiente usa la métrica de Fisher"** --- conocido. Para que sea aporte, la cota tiene que (a) ser *cuantitativa en $\|T\|$* y (b) **predecir un número medible** en atención/GRN (cierra con el lado `[PUENTE]`). Si solo dice "usá Fisher", es `[CITAR]`.

## Enunciado

**Teorema (dualidad óptima + cota cúbica).** Sea un modelo de fibración plantada donde las features de la fibra $f$ son $x=\Pi(\theta_f+\varepsilon)$, con $\varepsilon$ ruido de media cero y escala $\sigma$ en la coordenada natural $\theta$ de una familia exponencial de cumulante $\varphi$ (geometría $e$-flat). Entonces, asintóticamente en el tamaño de fibra $n_f$:

1. **(Centroide).** El estimador insesgado de $\theta_f$ es el $e$-centroide (media en $\theta$, $=$ MLE), con error cuadrático $O(\sigma^2/n_f)$; el $m$-centroide (media en coordenadas de momento) tiene un **sesgo de piso** $b(\theta_f)\neq0$ que no decae con $n_f$.
2. **(Divergencia).** La divergencia de Bregman $D_{\varphi^*}$ (dual) es **localmente Fisher-eficiente** para discriminar fibras: minimiza, a primer orden, la probabilidad de mala asignación entre $\{F_f\}$.
3. **(Cota del mismatch).** Usar una divergencia mismatched $D_\psi$ incurre una pérdida de eficiencia asintótica de primer orden $\Delta\;\propto\;\langle T,\,u\otimes u\otimes \delta\rangle+O(\sigma^3)$, con $u$ la dirección inter-fibra y $\delta$ la del mismatch; en particular $\Delta=0$ para todo mismatch sii $T\equiv0$ (caso autodual/gaussiano).

## Lemas / teoremas involucrados

- **L1.** Biyección Bregman $\leftrightarrow$ familia exponencial regular: a cada $D_\varphi$ le corresponde una exp-family con $\varphi$ el cumulante, y $D_\varphi(x,\mu)=$ menos log-verosimilitud salvo términos en $x$. *(Banerjee et al. 2005, Thm. 4.)*
- **L2.** Métrica de Fisher $g=\nabla^2\varphi$; conexiones $\alpha$ y el tensor cúbico $T=\nabla^3\varphi$ como invariante que mide la desviación de la autodualidad. *(Amari--Nagaoka 2000, cap. 2--3.)*
- **L3.** Normalidad asintótica local (LAN) / Cramér--Rao: el estimador eficiente alcanza la cota de Fisher; el sesgo de orden superior se expande en $T$. *(van der Vaart, *Asymptotic Statistics*, cap. 7--8.)*
- **L4.** Comportamiento de KL cerca del borde del símplex (explota en soportes casi disjuntos) vs. la rama de solapamiento (acotada): justifica que en el régimen *picudo* la divergencia óptima cambia de KL a Bhattacharyya/Hellinger. *(Nielsen--Sun 2019.)* *(Corregido el 8-dic-2026: el enunciado matemático sigue en pie, pero la evidencia empírica que lo motivaba (H7.8, KL al nivel del azar) era un artefacto de un bug de NumPy; en las filas crudas de atención KL y Hellinger casi empatan, 0.232 contra 0.245.)*

## Esbozo de demostración

**Estrategia:** plantear la recuperación de fibras como **test/estimación** y aplicar geometría de la información local. (i) Por L1, el modelo de ruido $e$-flat hace del $e$-centroide la MLE (parte 1, directo). (ii) Por L2--L3, expandir la probabilidad de mala asignación entre dos fibras vecinas en función de la divergencia usada; el término líder es la métrica de Fisher (parte 2), y el **primer término que distingue una divergencia de otra es la contracción del cúbico $T$** con la geometría de la perturbación (parte 3). (iii) El caso picudo se trata aparte con L4 (cambio de rama). **Analogía bibliográfica:** la técnica es la de las *expansiones de Edgeworth / geometría de la estimación* de Amari (los cálculos de eficiencia de tercer orden donde aparece $T$); el traslado a "discriminación de clusters" se parece a los análisis de error de clasificación de Bayes vía divergencias (Bhattacharyya/Chernoff). La parte no-trivial y nueva es **identificar $\|T\|$ como el coeficiente exacto** del costo del mismatch en el problema de recuperación de fibras y conectarlo con la cantidad medible de §5.

## Referencias (T3)

- S. Amari, H. Nagaoka. *Methods of Information Geometry.* AMS (2000) — métrica de Fisher, $\alpha$-conexiones, tensor de Amari--Chentsov, eficiencia.
- S. Amari. *Information Geometry and Its Applications.* Springer (2016), cap. 2--4.
- A. Banerjee et al. *Clustering with Bregman Divergences.* JMLR (2005) — L1.
- F. Nielsen, K. Sun. *Clustering in Hilbert simplex geometry.* (2019) — KL en el borde vs. solapamiento. [en biblioteca]
- F. Nielsen. *An elementary introduction to information geometry.* Entropy (2020). [en biblioteca]
- A. van der Vaart. *Asymptotic Statistics.* Cambridge (1998), cap. 7--8 — LAN, eficiencia.
- O. Barndorff-Nielsen. *Information and Exponential Families.* Wiley (1978).

---

# 6. T4 --- Sincronía robusta sobre coloreos $\varepsilon$-balanceados  `[REFINAR]` *(prior art muy fuerte: $\delta$-QEP)*

## Contexto

T4 era, en mi evaluación inicial, el candidato "más ambicioso y novedoso". El chequeo bibliográfico lo **redimensionó hacia abajo de forma importante**, y es honesto decirlo de entrada: la versión cuantitativa-espectral de este teorema **ya existe**. Lo que queda libre es angosto pero genuino, y conviene tenerlo claro antes de invertir.

La cadena de prior art es densa. El **cimiento exacto** es Golubitsky--Stewart--Török (2005, Thm 4.3, reformulando Stewart--Golubitsky--Pivato): un coloreo es *robustamente polisincrónico* (la polidiagonal $\Delta_\bowtie$ es invariante para **todo** campo admisible) **si y solo si** es balanceado. Es el límite $\varepsilon\to0$ que T4 debe recuperar; es cualitativo (pertenencia, no métrica). Joly--Percie du Sert (2026) lo refuerzan al plano genérico (la sincronía no-balanceada es no-genérica), también sin métrica. Sorrentino--Pecora (2016) caracterizan completamente la **estabilidad** de un estado de cluster-sync *exacto* vía descomposición por representaciones irreducibles y exponentes de Lyapunov transversales (estilo *master stability function*) --- pero de un subespacio **exactamente** invariante, no de uno casi-balanceado. La línea de quasifibraciones de Makse (Boldi--Leifer--Makse 2021) relaja la fibración pero con error **combinatorio** (Def. V.1: $\delta_\xi=$ liftings$-1$; error total $=$ diferencia simétrica de aristas $G\triangle G'$; reparación por ILP), **sin dinámica ni divergencia**.

Y entonces está el paper que hay que **batir**: **Timofeyev--Patania (arXiv:2503.18978, 2025)**. Ya definen una relajación *cuantitativa* de una partición equitativa --- la **$\delta$-quasi-equitable partition ($\delta$-QEP)** --- vía una **matriz de desviación** $E=LP-PL^\pi$ con $\|E\|\le\delta$, y prueban exactamente las cotas que T4 perseguía: **Prop. 7** $\|\boldsymbol\epsilon\|\le\sigma_1(E)\|v\|\le 2k\|v\|\max_i\sum_j|e_{ij}|$ (la invariancia aproximada del subespacio de sincronía), y **Prop. 8** $\|Pv-u\|\le(\delta/\gamma)\sqrt{n-m}$ (perturbación del autovector con denominador de *spectral gap*, sabor Davis--Kahan), recuperando la AEP exacta cuando $\delta\to0$. *El esqueleto cuantitativo-espectral de T4 ya está demostrado ahí.*

Por eso T4 es `[REFINAR]`, y el wedge tiene que ser preciso o no existe. Timofeyev--Patania (i) miden $\varepsilon$ como **norma de operador de una desviación del Laplaciano** ($\|E\|$), no como una **divergencia informacional** entre distribuciones de color de in-vecinos; (ii) su dinámica es **Kuramoto-específica y solo linealizada/espectral** ("la fuga a modos no-estructurales es chica"), sin **cota de trayectoria $O(\varepsilon)$ no-lineal tipo Grönwall** ni para campos admisibles generales. Ahí --- divergencia en vez de norma matricial, y dinámica no-lineal de flujo completo --- vive lo que queda de T4.

## Enunciado

**Teorema (sincronía robusta, divergence-based — forma objetivo).** Sea un *coloreo $\varepsilon$-balanceado*: una partición donde, para toda celda, la divergencia $D$ entre las distribuciones de color de in-vecinos de celdas del mismo color es $\le\varepsilon$. Sea un campo admisible con acoplamientos $L$-Lipschitz cuya linealización transversal al subespacio de sincronía es **contractiva** con tasa $\kappa>0$ (hipótesis importada de Sorrentino--Pecora: exponentes de Lyapunov transversales negativos). Entonces:

1. **(Invariancia aproximada).** El subespacio de $\varepsilon$-sincronía es $O(\varepsilon)$-aproximadamente invariante: la desviación de campo es $\le c_1\varepsilon$ (vía la traducción divergencia $\to$ desviación, que importa Prop. 7--8 de Timofeyev--Patania).
2. **(Cota de trayectoria — el wedge).** Una trayectoria que arranca $\delta$-sincronizada permanece $\|x(t)-\Delta_\bowtie\|\le c_1\varepsilon/\kappa + \delta\,e^{-\kappa t}$, y en régimen estacionario $O(\varepsilon/\kappa)$ --- una cota **no-lineal, de flujo completo, para campos admisibles generales** (no solo Kuramoto), vía Grönwall.
3. **(Límite exacto).** En $\varepsilon\to0$ se recupera Golubitsky--Stewart--Török Thm 4.3 (invariancia exacta de la polidiagonal balanceada).

## Lemas / teoremas involucrados

- **L1 (cimiento).** GST Thm 4.3: balanceado $\Leftrightarrow$ $\Delta_\bowtie$ invariante para todo campo admisible. *(Golubitsky--Stewart--Török 2005; Kamei--Cock 2012, Thm 2.4/3.9 para el criterio de bloque homogéneo.)*
- **L2 (el esqueleto a importar/batir).** Cotas $\delta$-QEP: $\|\boldsymbol\epsilon\|\le\sigma_1(E)\|v\|$ (Prop. 7) y $\|Pv-u\|\le(\delta/\gamma)\sqrt{n-m}$ (Prop. 8). *(Timofeyev--Patania 2025.)*
- **L3 (contracción transversal).** Descomposición por IRR y exponentes de Lyapunov transversales que dan $\kappa>0$. *(Sorrentino--Pecora 2016.)*
- **L4 (propagación no-lineal).** Desigualdad de Grönwall + estabilidad ISS para pasar de la cota lineal a la trayectoria completa.
- **L5 (la pieza nueva).** Relación entre la **divergencia-$\varepsilon$** sobre distribuciones de color de in-vecinos y la **norma de la matriz de desviación** $\|E\|$: una desigualdad $\|E\|\le \psi(\varepsilon)$ que traduce el lado informacional al lado espectral (Pinsker para TV/KL; cota de transporte para Wasserstein).

## Esbozo de demostración

**Estrategia.** En tres pasos, dos importados y uno nuevo. **(Paso 1, lineal/espectral — importado):** por L5, un coloreo $\varepsilon$-balanceado en divergencia induce $\|E\|\le\psi(\varepsilon)$; por L2 (Timofeyev--Patania Prop. 7--8) el subespacio de sincronía es entonces $O(\psi(\varepsilon))$-aproximadamente invariante. *Esto no es aporte* --- es traducir su resultado a nuestra $\varepsilon$. **(Paso 2, no-lineal — el aporte):** bajo la hipótesis de contracción transversal de L3, escribir la ecuación de la desviación transversal $\eta$ como $\dot\eta = -\kappa\eta + g(\eta) + r(\varepsilon)$ con $\|r\|\le c_1\varepsilon$ (el residuo de la no-invariancia) y $g$ el término no-lineal Lipschitz; aplicar Grönwall/ISS para obtener la cota de trayectoria de la parte 2. **(Paso 3):** $\varepsilon\to0\Rightarrow r\to0\Rightarrow$ invariancia exacta $=$ L1. **Analogía bibliográfica:** el paso 1 es Timofeyev--Patania *verbatim* (con $E$ traducido); el paso 2 es el argumento estándar de *Input-to-State Stability* de subespacios casi-invariantes (Grönwall sobre la dinámica transversal contractiva) --- el mismo espíritu que la persistencia de variedades invariantes bajo perturbación (Fenichel), pero en su versión elemental. La hipótesis de contracción es exactamente lo que Sorrentino--Pecora *calculan* (no hay que reprobarlo: se cita y se asume).

**Riesgo honesto (importante).** Si uno se queda en el Paso 1, **re-derivó la $\delta$-QEP con otra norma** --- `[ESPECIALIZAR]`, sin aporte. T4 solo es contribución si (a) la traducción L5 dice algo no-trivial (p. ej. que la divergencia apareada al ruido da la $\psi(\varepsilon)$ más ajustada, conectando con T3) **y** (b) el Paso 2 da la cota no-lineal de flujo completo para campos admisibles generales, que Timofeyev--Patania no tienen (ellos linealizan Kuramoto). Es el candidato con el wedge **más angosto** de los tres "ambiciosos".

## Referencias (T4)

- M. Golubitsky, I. Stewart, A. Török. *Patterns of Synchrony in Coupled Cell Networks with Multiple Arrows.* SIAM J. Appl. Dyn. Syst. 4(1):78--100 (2005). — L1 (Thm 4.3). [en biblioteca]
- T. Timofeyev, A. Patania. *Cluster Synchronization via Graph Laplacian Eigenvectors.* arXiv:2503.18978 (2025). — **el resultado a batir**: $\delta$-QEP, Prop. 7--8. [en biblioteca]
- F. Sorrentino, L. Pecora, A. Hagerstrom, T. Murphy, R. Roy. *Complete Characterization of the Stability of Cluster Synchronization.* Sci. Adv. 2:e1501737 (2016); arXiv:1507.04381. — L3 (estabilidad transversal). [en biblioteca]
- H. Kamei, P. Cock. *Computation of Balanced Equivalence Relations and their Lattice for a Coupled Cell Network.* arXiv:1211.6334 (2012). — criterio de bloque homogéneo, retículo. [en biblioteca]
- P. Boldi, I. Leifer, H. Makse. *Quasifibrations of Graphs to Find Symmetries in Biological Networks.* arXiv:2111.06999 (2021). — el contraste: error combinatorio, no divergencia. [en biblioteca]
- R. Joly, M. Percie du Sert. *Generic balanced synchrony patterns in network dynamics.* arXiv:2510.08187 (2026). — genericidad (refuerza el cimiento). [en biblioteca]
- N. Fenichel. *Persistence and smoothness of invariant manifolds for flows.* Indiana Univ. Math. J. 21 (1971). — persistencia de variedades invariantes (Paso 2).

---

# 7. T5 --- Ubicación del test de fibración-suave en la jerarquía de expresividad  `[REFINAR]`

## Contexto

T5 es el candidato más **ortogonal** (no depende de los demás) y el **puente más directo al SOTA de GDL**: ¿dónde cae nuestro test de fibración-suave (divergencia a tolerancia $\varepsilon$, sobre features distribucionales) en la jerarquía 1-WL / $k$-WL / graph-transformers? La pregunta es natural porque la fibración exacta ya tiene lugar asignado y la maquinaria para ubicar tests aproximados existe --- pero nadie ubicó *este* test.

El cimiento es **Velarde et al. (2024)**: su *Fibration test* (comparar bases de fibración, usando solo in-vecinos / input trees) es $\le$ 1-WL para grafos no dirigidos y **estrictamente más fino en el caso dirigido** (Thms 1--2: una GNN con agregado/update inyectivo está acotada por el test de fibración, con orden $EF_{\text{fib}}\le EF_{\text{cov}}\le EF_{\text{iso}}$). Pero su test es de **isomorfismo exacto de árboles**; su única noción suave (§4.7) es la $\varepsilon$-sincronicidad heurística (distancia $\ell_1$ de activaciones; en su código, *average linkage* con umbral, ver T2), **no ubicada en ninguna jerarquía**.

Del lado transformer, **Müller--Morris (ICML 2024)** dan la maquinaria moderna y precisa: tokenización + positional encodings alinean un transformer con $k$-WL (Thm 2: el 1-GT simula 1-WL; Thm 6: el (2,1)-GT es *estrictamente* más expresivo que 1-WL con $O(n+m)$ tokens). Y --- detalle clave para nosotros --- formalizan el motivo "**$\varepsilon$-aproximación a un test discreto**" (Def. 1: un PE es "suficientemente adjacency-identifying" si se aproxima a la identificación discreta a $\varepsilon$ para todo $\varepsilon$). Ése es exactamente el sabor de nuestro test suave, pero ellos lo usan para *identidad de color WL exacta*, nunca para una fibración ni una divergencia.

El wedge de T5 es entonces claro y de tamaño medio: ningún paper ubica un test **de fibración** (in-vecino/dirigido), **distribucional** y **a tolerancia $\varepsilon$ por divergencia** en la jerarquía. Es `[REFINAR]` porque la plantilla de demostración (cómo se prueba "$\le$/$\sqsupset$ $k$-WL") está dada por Velarde y Müller--Morris; lo nuevo es el nodo que insertamos y su caracterización.

## Enunciado

**Teorema (ubicación del test $\varepsilon$-fibración).** Sea $T_\varepsilon$ el test que colorea nodos por cercanía $\le\varepsilon$ (en una divergencia $D$) de las distribuciones de color de sus in-vecinos. Entonces:

1. **(Cota superior estructural).** Sobre inputs solo-estructura, $T_\varepsilon$ no refina más fino que 1-WL; y $T_0$ (límite exacto) coincide con el *Fibration test* de Velarde ($\le$ 1-WL no dirigido, estrictamente más fino dirigido).
2. **(Separación con features).** Existen pares 1-WL-indistinguibles que $T_\varepsilon$ **sí separa** cuando las features distribucionales llevan un margen $>\varepsilon$ entre las clases --- es decir, $T_\varepsilon$ es un punto *sintonizable* incomparable con 1-WL al añadir señal.
3. **(Estabilidad).** $T_\varepsilon$ no colapsa fibras separadas por $>\varepsilon$ (robustez de la partición a perturbaciones $<\varepsilon$).

## Lemas / teoremas involucrados

- **L1.** Color refinement $=$ 1-WL $=$ partición equitativa más gruesa que refina el coloreo inicial (clásico; la más fina es siempre la trivial, de nodos sueltos).
- **L2.** Velarde Thms 1--2: el Fibration test (in-vecino) y su orden de expresividad; coincide con GIN/1-WL no dirigido, más fino dirigido. *(Velarde et al. 2024.)*
- **L3.** Expresividad aumentada por features: una GNN con readout inyectivo sobre features distingue pares que la estructura sola confunde. *(Xu et al., GIN, 2019.)*
- **L4 (la analogía de método).** $\varepsilon$-aproximación a un test discreto: Müller--Morris Def. 1 y Thms 2/6 (cómo se prueba "$\sqsupset k$-WL" vía identificación aproximada). *(Müller--Morris 2024.)*
- **L5.** Estabilidad: si $\min$-margen inter-fibra $>\varepsilon$, $T_\varepsilon$ no mezcla (mismo argumento de margen que L2 de T2).

## Esbozo de demostración

**Estrategia.** (i) *Cota superior:* las distribuciones de color de in-vecinos son exactamente los histogramas que 1-WL refina; por L1, comparar esas distribuciones no puede ser más fino que 1-WL en el caso estructural, y en $\varepsilon=0$ es el test de Velarde (L2). (ii) *Separación:* construir un **testigo explícito** --- un par 1-WL-equivalente (mismos histogramas de color) cuyas features distribucionales difieren con margen $>\varepsilon$ --- y mostrar que $T_\varepsilon$ los separa (L3). (iii) *Estabilidad:* L5. **Analogía bibliográfica:** el método de (ii) es el dual del de Müller--Morris (L4): ellos prueban "$\sqsupset k$-WL" mostrando que un PE *aproxima* la identificación discreta; nosotros mostramos que un test *relajado* por $\varepsilon$ sobre features **gana** resolución que la estructura sola no tiene. La construcción del testigo se modela sobre los pares clásicos 1-WL-indistinguibles (CFI / regular graphs) decorados con features.

**Status.** Madurez media: la jerarquía y la plantilla están dadas; el aporte es el nodo "$\varepsilon$-fibración distribucional" y su caracterización (cota superior $+$ separación con margen). No es matemática profunda, pero es el **puente limpio al SOTA de GDL** y el más fácil de hacer riguroso.

## Referencias (T5)

- O. Velarde, L. Parra, P. Boldi, H. Makse. *The Role of Fibration Symmetries in GDL.* arXiv:2408.15894 (2024) — L2. [en biblioteca]
- L. Müller, C. Morris. *Aligning Transformers with Weisfeiler--Leman.* ICML 2024; arXiv:2406.03148 — L4 (Def. 1, Thms 2/6). [en biblioteca]
- K. Xu, W. Hu, J. Leskovec, S. Jegelka. *How Powerful are Graph Neural Networks?* (GIN), ICLR 2019 — L3.
- C. Morris et al. *Weisfeiler and Leman go Machine Learning: The Story so far.* JMLR (2023) — survey de la jerarquía WL.
- B. Weisfeiler, A. Leman. *The reduction of a graph to canonical form…* (1968) — color refinement (L1).

---

# 8. T6 --- $K(\varepsilon)$ como curva rate--distortion y transiciones de fase  `[ESPECIALIZAR]`

## Contexto

La "palanca resolución" del programa --- cuántas fibras $K$ elegir, o equivalentemente con qué tolerancia $\varepsilon$ --- tiene una formalización natural que **ya es un teorema clásico**: la curva *rate--distortion*, y la emergencia de $K$ por **transiciones de fase** al bajar una temperatura, es exactamente el *deterministic annealing* de Rose (1990/1998). Cada meseta de $K(\varepsilon)$ es un código estable; al bajar la temperatura $\beta^{-1}$, los clusters se *parten* en temperaturas críticas $\beta_c$ computables del Hessiano de la distorsión. Nuestro H7.2 (KL marca el $K$ topológico como meseta; la selección no supervisada es poco confiable) es una observación empírica dentro de este marco, no una teoría nueva.

Por eso T6 es `[ESPECIALIZAR]`: el trabajo no es probar nada nuevo sino **instanciar Rose/Information-Bottleneck** con la distorsión $=D_{within}$ de Bregman y la tolerancia $\varepsilon$ de la fibración suave como el eje de distorsión. El único contenido propio sería conectar las **mesetas** observadas con los **plateaus de rate--distortion** y mostrar que el $K$ topológico (el de la fibración exacta de Velarde) aparece como una meseta distinguida. Es valioso como *encuadre* (le da a la palanca resolución un marco variacional preciso) pero no como matemática.

Importa señalar el límite honesto: el programa **planteó** este marco pero **no implementó** el annealing real (no observamos $K$ emergiendo por transición de fase en nuestros datos). T6 es, por ahora, un *programa de trabajo*: la teoría a citar existe; falta el experimento que la active. Esto lo distingue de T2/T3/T4, que son enunciados a demostrar.

## Enunciado

**Proposición (especialización de Rose).** Sea la distorsión $D(\mathcal P)=D_{within}(\mathcal P)$ de Bregman y el funcional de energía libre $F_\beta=D_{within}-\beta^{-1}H(\mathcal P)$. Entonces la solución de annealing $\mathcal P^*(\beta)$ traza la curva rate--distortion $K\mapsto D^*(K)$, y el número efectivo de fibras $K(\beta)$ aumenta por transiciones de fase en temperaturas críticas $\beta_c$ donde un autovalor de la matriz de covarianza (de Bregman) de un cluster cruza $\beta^{-1}$; las mesetas de $K(\varepsilon)$ corresponden a tramos planos de la curva, y el $K$ topológico de la fibración exacta es una de ellas.

## Lemas / teoremas involucrados

- **L1.** Temperatura crítica de Rose: un cluster se parte cuando $\beta\,\lambda_{\max}(\Sigma_{cluster})=1$. *(Rose 1998; Rose--Gurewitz--Fox 1990.)*
- **L2.** Convexidad y caracterización Blahut--Arimoto de la curva rate--distortion. *(Cover--Thomas, cap. 10.)*
- **L3.** Information Bottleneck como rate--distortion con distorsión KL inducida. *(Tishby--Pereira--Bialek 2000.)*

## Esbozo de demostración

**Estrategia:** identificar términos. La energía libre de mass-constrained clustering de Rose con divergencia de Bregman (en vez de L2) sigue teniendo la misma estructura variacional (Banerjee et al. ya muestran que el paso E/M de Bregman es formalmente idéntico al euclídeo); por lo tanto **la derivación de la temperatura crítica de Rose se traslada verbatim** cambiando la covarianza euclídea por la de Bregman. No hay teorema nuevo; hay un *diccionario*. **Analogía bibliográfica:** literal --- Rose (1998, §III) para las transiciones de fase, Banerjee (2005, §5) para el soft-Bregman-clustering que justifica el reemplazo, Tishby et al. (2000) para la lectura IB. El experimento que falta (annealing real sobre $D_{within}$, ver si el $K$ topológico emerge) es lo que convertiría esto de `[ESPECIALIZAR]` en un resultado con datos.

## Referencias (T6)

- K. Rose. *Deterministic annealing for clustering, compression, classification, regression…* Proc. IEEE 86(11):2210--2239 (1998).
- K. Rose, E. Gurewitz, G. Fox. *Statistical mechanics and phase transitions in clustering.* Phys. Rev. Lett. 65:945 (1990).
- N. Tishby, F. Pereira, W. Bialek. *The Information Bottleneck method.* arXiv:physics/0004057 (2000).
- T. Cover, J. Thomas. *Elements of Information Theory.* Wiley (2006), cap. 10 (rate--distortion, Blahut--Arimoto).
- A. Banerjee et al. *Clustering with Bregman Divergences.* JMLR (2005), §5 (soft Bregman clustering).

---

# 9. Referencias completas

*(Marcadas `[B]` las que están en `biblioteca/geometric-deep-learning/` e indexadas con study-biblio.)*

## A. Geometría de la información, divergencias y clustering (T1, T2, T3, T6)

1. A. Banerjee, S. Merugu, I. S. Dhillon, J. Ghosh. *Clustering with Bregman Divergences.* Journal of Machine Learning Research 6 (2005) 1705--1749.
2. T. Caliński, J. Harabasz. *A dendrite method for cluster analysis.* Communications in Statistics 3(1) (1974) 1--27.
3. S. Amari, H. Nagaoka. *Methods of Information Geometry.* Translations of Mathematical Monographs 191, AMS/Oxford Univ. Press (2000).
4. S. Amari. *Information Geometry and Its Applications.* Applied Mathematical Sciences 194, Springer (2016).
5. F. Nielsen. *An elementary introduction to information geometry.* Entropy 22(10):1100 (2020). `[B]`
6. F. Nielsen, K. Sun. *Clustering in Hilbert simplex geometry.* arXiv:1704.00454 (2019). `[B]`
7. O. Barndorff-Nielsen. *Information and Exponential Families in Statistical Theory.* Wiley (1978).

## B. Fibraciones, particiones equitativas y recuperación bajo ruido (T1, T2, T5)

8. O. Velarde, L. C. Parra, P. Boldi, H. A. Makse. *The Role of Fibration Symmetries in Geometric Deep Learning.* arXiv:2408.15894 (2024). `[B]`
9. M. Scholkemper, M. T. Schaub. *An Optimization-based Approach to Node Role Discovery in Networks: Approximating Equitable Partitions.* arXiv:2305.19087; NeurIPS 2023 (OpenReview ztDxO15N7f). `[B]`
10. M. Scholkemper, M. T. Schaub. *Blind Extraction of Equitable Partitions from Graph Signals.* arXiv:2203.05407; ICASSP 2022. `[B]`
11. P. Boldi, S. Vigna. *Fibrations of graphs.* Discrete Mathematics 243(1--3) (2002) 21--66.
12. P. Boldi, I. Leifer, H. A. Makse. *Quasifibrations of Graphs to Find Symmetries in Biological Networks.* arXiv:2111.06999 (2021). `[B]`
13. M. Morone, I. Leifer, H. A. Makse. *Fibration symmetries uncover the building blocks of biological networks.* PNAS 117(15) (2020) 8306--8314. `[B]`

## C. Redes de celdas acopladas y sincronización (T4)

14. M. Golubitsky, I. Stewart, A. Török. *Patterns of Synchrony in Coupled Cell Networks with Multiple Arrows.* SIAM J. Applied Dynamical Systems 4(1) (2005) 78--100. `[B]`
15. I. Stewart, M. Golubitsky, M. Pivato. *Symmetry groupoids and patterns of synchrony in coupled cell networks.* SIAM J. Applied Dynamical Systems 2(4) (2003) 609--646.
16. T. Timofeyev, A. Patania. *Cluster Synchronization via Graph Laplacian Eigenvectors.* arXiv:2503.18978 (2025). `[B]`
17. F. Sorrentino, L. M. Pecora, A. M. Hagerstrom, T. E. Murphy, R. Roy. *Complete Characterization of the Stability of Cluster Synchronization in Complex Dynamical Networks.* Science Advances 2(4):e1501737 (2016); arXiv:1507.04381. `[B]`
18. H. Kamei, P. J. A. Cock. *Computation of Balanced Equivalence Relations and their Lattice for a Coupled Cell Network.* arXiv:1211.6334 (2012). `[B]`
19. R. Joly, M. Percie du Sert. *Generic balanced synchrony patterns in network dynamics.* arXiv:2510.08187 (2026). `[B]`
20. N. Fenichel. *Persistence and smoothness of invariant manifolds for flows.* Indiana Univ. Math. J. 21(3) (1971) 193--226.

## D. Expresividad Weisfeiler--Leman y graph transformers (T5)

21. L. Müller, C. Morris. *Aligning Transformers with Weisfeiler--Leman.* ICML 2024 (PMLR 235); arXiv:2406.03148. `[B]`
22. K. Xu, W. Hu, J. Leskovec, S. Jegelka. *How Powerful are Graph Neural Networks?* (GIN). ICLR 2019; arXiv:1810.00826.
23. C. Morris, Y. Lipman, H. Maron, B. Rieck, N. M. Kriege, M. Grohe, M. Fey, K. Borgwardt. *Weisfeiler and Leman go Machine Learning: The Story so far.* JMLR (2023); arXiv:2112.09992.
24. B. Weisfeiler, A. Leman. *The reduction of a graph to canonical form and the algebra which appears therein.* Nauchno-Tech. Informatsia 2(9) (1968) 12--16.

## E. Rate--distortion, Information Bottleneck y deterministic annealing (T6)

25. K. Rose. *Deterministic annealing for clustering, compression, classification, regression, and related optimization problems.* Proceedings of the IEEE 86(11) (1998) 2210--2239.
26. K. Rose, E. Gurewitz, G. C. Fox. *Statistical mechanics and phase transitions in clustering.* Physical Review Letters 65(8) (1990) 945--948.
27. N. Tishby, F. C. Pereira, W. Bialek. *The Information Bottleneck Method.* arXiv:physics/0004057 (2000).

## F. Herramientas: perturbación, concentración, teoría de la información (T2, T3, T4)

28. G. W. Stewart, J.-G. Sun. *Matrix Perturbation Theory.* Academic Press (1990). — Davis--Kahan $\sin\Theta$.
29. R. Vershynin. *High-Dimensional Probability: An Introduction with Applications in Data Science.* Cambridge Univ. Press (2018).
30. E. Abbe. *Community Detection and Stochastic Block Models: Recent Developments.* Foundations and Trends in Communications and Information Theory (2018); JMLR 18 (2018).
31. T. M. Cover, J. A. Thomas. *Elements of Information Theory.* 2nd ed., Wiley (2006).
32. A. W. van der Vaart. *Asymptotic Statistics.* Cambridge Univ. Press (1998).
33. A. B. Tsybakov. *Introduction to Nonparametric Estimation.* Springer (2009). — Fano/Le Cam (converse de T2).

---

# 10. Apéndice --- Anclaje empírico (el lado "+ datos")

La fuerza del programa no es probar los teoremas (la §1 dejó claro que la mayoría son `[CITAR]`/`[ESPECIALIZAR]`) sino **mostrar que sus hipótesis se cumplen y son medibles en sustratos reales** --- el contenido `[PUENTE]` y la salida a la trampa de circularidad (§1.5). Para cada teorema, el dato que lo ancla:

| Teorema | Hipótesis a verificar empíricamente | Evidencia actual (experimento) | Estado |
|---|---|---|---|
| **T1** | el ratio $R(K)$ es monótono y no auto-selecciona $K$ | `run_kepsilon.py` (H7.2): persistencia/CH-de-Bregman fallan | sí medido |
| **T2** | con divergencia apareada, el umbral de recuperación baja | `run_main.py` (H2), `run_phase.py`/`run_real_multinoise.py` (H7.7) | sí direccional; falta la curva umbral |
| **T3** | el ruido real *tiene* geometría medible; $\|T\|$ modula la tensión | `run_attn*.py` ($\beta{=}0.77$), `run_cubic.py` ($\|T\|$, $\rho{=}0.771$) | parcial medido pero $\beta$ sub-lognormal |
| **T4** | las fibras/clusters existen y son $\varepsilon$-balanceadas en redes reales | `run_bio.py` (GRN 74--96% en fibras), `run_topo.py`/`run_sync.py` | sí estructura; falta la cota dinámica |
| **T5** | el test suave separa pares que la estructura confunde | `run_attn2.py` (cabezas-fibras), pendiente: testigo 1-WL | parcial parcial |
| **T6** | $K$ emerge por transiciones de fase al bajar $T$ | --- | no no implementado (annealing real) |

**Lectura.** Donde el dato ya existe y es robusto (T1, T4-estructura, T2-direccional), el teorema correspondiente es el más "barato" de cerrar como *teorema + datos*. Donde el dato es débil o falta (T3 con $\beta$ sub-lognormal; T5 sin testigo; T6 sin annealing), **el trabajo experimental es prerrequisito del teorema**, no posterior: sin medir que la hipótesis se cumple, el teorema --- aunque se pruebe --- no tiene contenido empírico y recae en la circularidad. El orden de inversión recomendado (§2) ya refleja esto: T3 (medir bien la geometría del ruido) y T4-dinámica son donde el wedge y el dato coinciden.

*Fuentes de la evidencia: `research/REGISTRO.md`, `research/consolidado-investigacion.md` §3--§5, `research/auditoria-externa-2026-06-09.md`.*
