---
title: "Puente gdl_info ↔ CDL: la geometría de la información como cociente graduado"
subtitle: "Contexto, evidencia, puentes con Categorical Deep Learning y HilbNets, teoremas candidatos y usos (incluido entrenamiento de LLMs)"
author: "Manuel Puebla"
date: "8 de diciembre de 2026 (v2.4)"
lang: es
geometry: margin=2.5cm
fontsize: 11pt
toc: true
toc-depth: 2
---

# 0. Propósito, alcance y convenciones

Esta nota conecta el programa de fibraciones suaves de `gdl_info` con los dos trabajos de la carpeta `claudio/cdl - atoaa/`:

- **CDL** --- Gavranović, Lessard, Dudzik, von Glehn, Araújo, Veličković. *Position: Categorical Deep Learning is an Algebraic Theory of All Architectures.* ICML 2024, arXiv:2402.15332. La equivarianza de GDL es un homomorfismo de álgebras de una mónada; el marco se extiende más allá de los grupos (monoides, endofuntores) y a la 2-categoría $\mathbf{Para}$ de funciones con parámetros, con álgebras laxas.
- **HilbNets** --- Tandon, Gould, Bhatia, Dominici, Ribeiro, Battiloro. *Consistent Geometric Deep Learning via Hilbert Bundles and Cellular Sheaves.* NeurIPS 2026, arXiv:2605.06395. Convolución con el Laplaciano de conexión de un fibrado de Hilbert, discretizada como haz celular sobre un grafo, con teoremas de convergencia y transferibilidad.

La pregunta de fondo es **qué puede aportar la geometría de la información a la reducción del espacio de búsqueda que en GDL clásico se obtiene pasando al cociente por simetrías**. La nota desarrolla cuatro puntos:

1. **Del cociente a la proyección con presupuesto de error** (§3): el cociente exacto es todo o nada; con una divergencia, identificar nodos parecidos tiene un costo exacto y medible.
2. **En el espacio de parámetros, Fisher ya hace el cociente** (§4): la métrica de Fisher detecta simetrías continuas sin conocer el grupo y pone precio a las reparametrizaciones que no son simetrías.
3. **La geometría del cociente la dicta el ruido** (§5): qué divergencia y qué agregador usar depende del modelo de ruido, y los agregadores son álgebras de la mónada de distribuciones.
4. **La reducción también puede estar en el transporte** (§6): en HilbNets se restringe la clase de transportes del haz, y eso también tiene un costo de proyección.

Para cada punto hay contexto, evidencia empírica, puentes con el formalismo de CDL, teoremas candidatos con su encaje en CDL, y usos posibles. Los usos para entrenamiento de LLMs están en cada sección y resumidos en §8. Las definiciones de geometría de la información están en §2. La §10 propone cómo seguir: cómo atacar los candidatos a contenido nuevo, una quinta línea (los parámetros como distribuciones) y el lugar de todo esto en un sistema de descubrimiento automatizado de arquitecturas (§10.5).

**Qué no es.** No es un paper ni un plan de fase. Ninguno de los dos papers menciona fibraciones de grafos ni cocientes. Lo verificamos sobre el texto completo de ambos: en HilbNets, "fibra" es siempre la fibra de un fibrado. **Todos los puentes son lectura nuestra** y se marcan como tales.

## Convenciones de atribución

- **[CDL §x]**, **[HilbNets §x]**: lo afirma el paper, en esa sección.
- **[gdl_info: Hx]**: evidencia empírica del repo. Las cifras salen de `research/REGISTRO.md`, salvo las de H6.6 corregido y H7.8, que salen de `research/resultados-fase7-real.md`.
- **[nuestro]**: lectura o propuesta de esta nota.
- El resto de la literatura (geometría de la información, poda, compresión, etc.) se cita de memoria bibliográfica. Para esta nota **no se re-verificó**, salvo indicación.

## Convención de madurez

Es la de `teoremas-candidatos.md`, con dos marcas más. Son las únicas etiquetas de estado de la nota (también en §2.11 y §7):

- `[CITAR]`: ya es teorema en la literatura.
- `[ESPECIALIZAR]`: hay un teorema general que se instancia.
- `[REFINAR]`: existe la versión L2/combinatoria y el aporte es la versión info-geométrica.
- `[PUENTE]`: el aporte es empírico o de dominio cruzado.
- `[PROBADO-AQUÍ]`: la prueba es elemental, está incluida, y hay chequeo numérico en el Apéndice A.
- `[ABIERTO]`: sin prueba ni esbozo completo.

Los teoremas de esta nota se numeran **P1.x–P4.x** (P de "puente"), para no confundirlos con los T1–T6 de `teoremas-candidatos.md`.

## Notación

| Símbolo | Significado |
|---|---|
| $G=(V_G,E_G)$, $B$ | grafo (dirigido salvo aviso) y base; arcos $e:u\to v$ |
| $\Gamma$ | grupo de simetrías (§1.1) |
| $\varphi:G\to B$ | fibración de grafos (exacta) |
| $c:V_G\to[K]$ | partición, sobreyectiva (candidata a fibración suave); clases $b,b'\in[K]$ |
| $w_v>0$, $W_b=\sum_{c(v)=b}w_v$, $W=\sum_vw_v$ | pesos (masas) de nodos, de clases, total |
| $c^*$ | levantamiento: $(c^*y)_v=y_{c(v)}$ (ídem $\varphi^*$) |
| $\xi:\mathcal D(\Omega)\to\Omega$ | mapa de estructura de un álgebra de la mónada de distribuciones $\mathcal D$ (§2.7); $\xi_m$, $\xi_e$, $\xi^{\rm pot}_a$, $\xi^{\rm esc}_a$ en P3.1 |
| $\pi_\xi$ | contracción a la base con el agregador $\xi$ (§3.3) |
| $\mu_b$, $\mu^e_b$ | centroides $m$ (aritmético) y $e$ (geométrico normalizado) de la clase $b$ |
| $\Delta^\circ$ | símplex abierto $\{p\in\mathbb R^d_{>0}:\sum p_i=1\}$; $N(q)=q/\sum_i q_i$ |
| $D_\phi$ | divergencia de Bregman $D_\phi(x,y)=\phi(x)-\phi(y)-\langle\nabla\phi(y),x-y\rangle$ |
| $d_H(p,q)=\lVert\sqrt p-\sqrt q\rVert_2$ | distancia de Hellinger (sin el factor $1/\sqrt2$); $H(p)$ es la entropía |
| $F$, $T$ | métrica de Fisher y tensor cúbico de Amari–Chentsov |
| $a$ | exponente de una media de potencia; $a=(1-\alpha)/2$ con la representación $\alpha$ (§2.9) |
| $\kappa$ | núcleo de Markov |
| $\Delta$ | tres usos, distinguidos por la decoración: $\Delta^\circ$ símplex; $\Delta_G$, $\Delta_B$, $\Delta_{\mathcal F}$ Laplaciano de haz (HilbNets); $\Delta_P$ copia (CDL) |
| "fibra" | dos usos: fibra $\varphi^{-1}(b)$ de una fibración de grafos (§1.2, §3); fibra $E_x$ de un fibrado (§1.4, §6) |
| M1 / M2 | variedad de parámetros / símplex de filas de atención (ver `plan-fase8.md` §1) |

---

# 1. Contexto: qué compra el cociente y por qué falla con ruido

## 1.1 El cociente en GDL clásico

Con un grupo $\Gamma$ actuando sobre el dominio, imponer equivarianza reduce el espacio de búsqueda a dos niveles:

- **Parámetros.** Las capas lineales equivariantes forman $\mathrm{Hom}_\Gamma(V,W)$. Para representaciones de permutación $\mathbb R^X$ y $\mathbb R^Y$, una base de $\mathrm{Hom}_\Gamma$ está indexada por las órbitas de $\Gamma$ en $X\times Y$: los pesos son constantes sobre órbitas (*weight sharing*).
- **Funciones.** Una $f$ invariante factoriza como $f=\bar f\circ q$ con $q:X\to X/\Gamma$, y la complejidad muestral mejora en función del tamaño del grupo (Elesedy 2021; Bietti–Venturi–Bruna 2021; no re-verificados aquí).

**[CDL §2.1, Ej. 2.6]** reformula esto: una capa equivariante es un homomorfismo entre álgebras de la mónada $\Gamma\times-$, y el cuadrado $f(g\cdot x)=g\cdot f(x)$ es el cuadrado de homomorfismo de la Def. 2.5. La **Obs. 2.7** extiende esto a monoides: las álgebras de $M\times-$ son funtores $\mathbf BM\to\mathbf{Set}$, y los homomorfismos son transformaciones naturales (como en *natural graph networks*, de Haan et al. 2020).

## 1.2 Fibraciones (Velarde et al., arXiv:2408.15894)

Un morfismo de grafos $\varphi:G\to B$ es una **fibración** (Boldi–Vigna 2002) si los arcos entrantes se levantan de forma única: para cada arco $e$ de $B$ y cada nodo $x$ de $G$ con $\varphi(x)=t(e)$, existe un único arco $\tilde e$ de $G$ con $t(\tilde e)=x$ y $\varphi(\tilde e)=e$.

- La **base mínima** se obtiene por *balanced coloring*: la partición equitativa más gruesa sobre vecinos entrantes, equivalente a 1-WL sobre in-vecinos.
- El **teorema de sincronía** (Teorema 3 de Velarde, instancia de Golubitsky–Stewart–Pivato 2003) dice que nodos de la misma fibra quedan sincronizados bajo cualquier *message passing* admisible.
- Resultado: la red se puede calcular sobre la base **sin pérdida**.

Las simetrías involucradas forman un **grupoide** (no un grupo), y el morfismo $\varphi$ **no es invertible**. Esto encaja con lo que CDL señala como límite de GDL: no todas las operaciones a las que se quiere alinear una red son invertibles [CDL §1.1], y GDL está atada a los axiomas de grupo [CDL §2.2]. CDL no menciona grupoides ni fibraciones: la identificación es nuestra.

**Fibraciones y autómatas** [Boldi–Vigna 2002; re-verificado el 8-dic, §10.7]. Un DFA es un morfismo de su grafo de transiciones al bouquet de $|A|$ lazos con levantamiento único de los arcos **salientes**: una opfibración. La base mínima, con el coloreo inicial dado por la salida, es el DFA mínimo (Myhill–Nerode). Con la convención de Velarde (in-vecinos) se obtiene sobre el grafo invertido. El monoide de transiciones de esa base, sin estados inalcanzables, es el monoide sintáctico. Éste es el puente directo entre las fibraciones y los monoides de CDL (Obs. 2.7), y es conocido. La versión lineal (bisimulación lineal; dimensión mínima = rango de Hankel) es estrictamente más fuerte que las particiones.

## 1.3 CDL en cinco piezas

1. **Mónada, álgebra, homomorfismo** [CDL Def. 2.1, 2.3, 2.5]. Una mónada $(M,\eta,\mu)$; un álgebra $(A,\xi:MA\to A)$; un homomorfismo $f$ con $f\circ\xi=\xi'\circ Mf$. La equivarianza es el caso $M=\Gamma\times-$ [Ej. 2.6].
2. **Endofuntores y (co)álgebras** [CDL §2.2]: listas, árboles, autómatas. Las RNN y redes recursivas aparecen como (co)álgebras paramétricas [Fig. 1].
3. **La 2-categoría $\mathbf{Para}$** [CDL §3.1, Def. G.1]:
   - 1-morfismos $X\to Y$: pares $(P,f)$ con $f:P\lhd X\to Y$.
   - 2-morfismos $(P,f)\Rightarrow(P',f')$: **reparametrizaciones** $r:P'\to P$ con $f\circ(r\lhd X)=f'$.
   - Atar pesos es precomponer con la copia $\Delta_P:P\to P\otimes P$.
4. **Cuadrados laxos** [CDL §3.2]. En una 2-categoría un cuadrado puede conmutar, conmutar salvo isomorfismo, o conmutar laxamente (hay una 2-celda en un sentido o en el otro). Según CDL §3.2, las RNN y redes recursivas son álgebras laxas de mónadas paramétricas libres; la equivalencia formal entre álgebras laxas de $\mathbf{Para}(F)$ y de la mónada libre queda como **Conjetura G.12**. El **Teorema G.10** dice que el objeto de parámetros de un álgebra laxa es un **comonoide**, con counidad $!_P:P\to I$ y comultiplicación $\Delta_P$ que salen de las celdas laxas: copiar y borrar entradas, "la esencia de atar pesos". En una categoría monoidal cartesiana, como la de los ejemplos de CDL, ese comonoide es único: copiar y borrar. G.10 no dice qué pesos atar ni cuánto cuesta; ese contenido lo ponen P2.3 (Fisher) y P5.6 [revisión del 8-dic, §10.7].
5. **"Elegir la categoría correcta"** [CDL §4]. Los resultados de CDL dependen de elegir la categoría, como los de GDL dependen de elegir el grupo. Las restricciones de equivarianza pueden ser paramétricas y laxas.

**Lo que CDL no tiene** [nuestro]: una noción **cuantitativa** de laxitud. En $\mathbf{Para}$, dadas dos 1-celdas, un mapa $r$ es o no es una 2-celda: cumple o no $f\circ(r\lhd X)=f'$. CDL no usa ninguna noción de costo ni de aproximación. No hay "conmuta salvo $\varepsilon$" ni "atar estos pesos cuesta tanto".

## 1.4 HilbNets en cinco piezas

1. **Fibrado de Hilbert y conexión** [HilbNets §3]. Las señales son secciones $S:M\to E$ con fibras de Hilbert. La convolución es $g(\Delta_\nabla)$, definida por el cálculo funcional de Borel [Def. 1]. La HilbNet apila filtros y no linealidades [Def. 2].
2. **Haz celular inducido por muestreo** [Def. 3]. Tallos de nodo y de arista son fibras del fibrado. Los mapas de restricción son $\sqrt{k_{ij}}$ por el transporte paralelo al punto medio, con $k_{ij}=e^{-d(x_i,x_j)^2/4t}$. El Laplaciano de haz se define en la Def. 4, y en forma de bloques en la Ec. (8):
   - diagonal: $\sum_r k_{ir}I_d$;
   - fuera de la diagonal: $-k_{ij}P_{x_j\to x_i}$.
3. **Convergencia** [Teo. 1, Teo. 2, Cor. 2.1, 2.2]. Generaliza Belkin–Niyogi: el Laplaciano de haz converge al Laplaciano de conexión (Teo. 1), las aproximaciones de rango finito también (Teo. 2), y las HilbNets discretas convergen a la continua y son transferibles entre muestreos (Cor. 2.1, 2.2). Hipótesis:
   - variedad cerrada y muestreo i.i.d. uniforme [§7, *Limitations*];
   - sección $C^3$ (Teo. 1, parte A) o $C^4$ (Teo. 1 parte B, Teo. 2);
   - ancho de banda $t_n=n^{-1/(m+2+\alpha)}$, con $m$ la dimensión de la variedad;
   - el Teo. 2 exige un fibrado **estrictamente infinito-dimensional**;
   - los corolarios piden una no linealidad Lipschitz en la norma de la fibra.
4. **Clases de transporte** [App. E.2]: $\mathcal C\subseteq O(d)$, con identidad congelada (=GCN), circulante, y $O(d)$ libre (reflexiones de Householder).
   - **Tabla 1** (sintético): la clase libre recupera los transportes de Levi-Civita a $\approx2\cdot10^{-7}$. Las clases restringidas se estancan en el piso analítico, dentro del 0.05 %. Ese piso es la distancia de Frobenius **al cuadrado** del transporte verdadero a la clase, normalizada por $d$ y **promediada sobre aristas** [App. F.1, Ec. 76].
   - **Tabla 2** (METR-LA, PEMS-BAY): aprender transportes no triviales mejora sobre la identidad. El paper lo afirma para todos los horizontes; en la tabla hay una excepción, el MAPE de PEMS-BAY a horizonte 3. La circulante es competitiva con $\approx1/10$ de los parámetros **totales** del modelo libre (11 656 contra 119 036 en METR-LA); en transportes por arista la razón es $\approx1/20$ [App. F.2.3].
5. **Geometría de la información en el paper.**
   - [Ej. 2, §6, App. F.1] La base del experimento sintético es una variedad de la geometría de la información: $\mathrm{Sym}^{++}(p)$ con la métrica de Otto–Wasserstein (gaussianas centradas; Malagò–Montrucchio–Pistone 2018). El Ej. 2 menciona Otto–Wasserstein y Fisher–Rao como métricas posibles. Los experimentos usan Wasserstein.
   - [Ej. 5] Otro ejemplo de fibra: funciones cuantil de distribuciones 1D, donde $W_2$ coincide con $L^2$. Es sólo un ejemplo, sin experimento.
   - Leer esto como dos papeles distintos (la geometría de la información como base o como señal) es nuestro [nuestro]. `gdl_info` está del lado de la señal: features que son distribuciones, comparadas sobre todo con KL y divergencias de Bregman, y con Hellinger/Bhattacharyya para filas de atención crudas.

El **App. B** propone tres líneas que tocan a `gdl_info`:

- *eigenmaps* y clustering espectral sobre haces;
- leer self-attention como un paso de difusión bajo un Laplaciano de haz aprendido; ahí las fibras son las representaciones del *residual stream* en cada posición, la base la dan las codificaciones posicionales, y la atención es el transporte dependiente de los datos;
- medir la **holonomía** de las cabezas. *(8-dic: ya se midió en un LLM de 3B, fijando el gauge con un árbol generador; arXiv:2603.00824. En una cabeza causal el grafo de atención es acíclico, así que hay que decir sobre qué ciclos se mide. Las clases de transporte de la App. E.2 corresponden a familias de transición de RNN lineales sólo al nivel del grupo generado: identidad ↔ atención lineal, circulante ↔ diagonal unitaria abeliana, Householder ↔ DeltaNet con β = 2.)*

## 1.5 El problema: la reducción exacta es todo o nada

| Evidencia | Resultado |
|---|---|
| **[gdl_info: H7.1]** | El coloreo exacto es catastróficamente frágil: con 5 % de *rewiring*, ARI 0.22. El coloreo suave sobre features queda plano en 0.92. |
| Scholkemper–Schaub (ICASSP 2022; NeurIPS 2023), recogido en `teoremas-candidatos.md` §1 | Bajo ruido, la partición equitativa exacta más gruesa colapsa a nodos sueltos. La reducción cae a cero. |
| **[gdl_info: H7.6]** | En redes regulatorias reales (E. coli, levadura, B. subtilis), entre 74 % y 96 % de los nodos están en fibras. Hay mucha estructura para comprimir, si se tolera el ruido. |

**Tesis de la nota** [nuestro]: la geometría de la información convierte el cociente exacto (binario, sin métrica) en una **proyección con presupuesto de error**. La reducción pasa a ser una elección sobre una curva. Esto da una noción cuantitativa de "laxo" que CDL no tiene.

*Alcance (8-dic, §10.7).* La tesis vale para **recuperar** una partición, que es lo que mide el repo (ARI). Como **compresión** a igual dimensión, las particiones son un caso particular de las proyecciones lineales y la truncación espectral les gana (Eckart–Young). En un piloto sintético con ruido, por 2–9× contra la mejor partición. La descomposición del costo de Bregman de una partición es de Banerjee et al. (2005); lo nuestro es leerla como laxitud cuantitativa.

---

# 2. Geometría de la información: definiciones y su adaptación a CDL

Cada entrada da la definición estándar y un párrafo de **adaptación a CDL** [nuestro salvo cita]. Referencias generales: Amari–Nagaoka (2000), Amari (2016), Ay–Jost–Lê–Schwachhöfer (2017).

## 2.1 Modelo estadístico y métrica de Fisher

Un modelo es una familia $\{p_\theta\}_{\theta\in P}$, con $P\subseteq\mathbb R^m$ abierto. Para modelos condicionales $p_\theta(y\mid x)$ se promedia sobre $x\sim q$.

- **Score**: $s_\theta=\nabla_\theta\log p_\theta$.
- **Fisher**: $F(\theta)=\mathbb E_{p_\theta}[s_\theta s_\theta^\top]$. Es la Fisher "verdadera", con $y\sim p_\theta$, no la empírica (Kunstner et al. 2019).
- **Expansión local**: $\mathrm{KL}(p_\theta\Vert p_{\theta+\delta})=\tfrac12\delta^\top F(\theta)\delta+O(\lVert\delta\rVert^3)$.

**Adaptación a CDL.** Sea $r:P'\to P$ una reparametrización (2-celda de $\mathbf{Para}$) con jacobiano $J$. El modelo reparametrizado tiene score $J^\top s$, y por lo tanto **Fisher $F'=J^\top F J$** (*pullback*).

La Fisher es entonces una asignación contravariante sobre las 2-celdas de $\mathbf{Para}$: a cada morfismo paramétrico con salida probabilística le asigna una métrica en su objeto de parámetros, y las 2-celdas la transportan por *pullback*. Esta es la base de §4.

## 2.2 Morfismos de Markov y teorema de Chentsov

Un núcleo de Markov $\kappa:X\to\mathcal D(Y)$ es un morfismo de la categoría de Kleisli de la mónada de distribuciones $\mathcal D$ (Giry 1982 en el caso medible; $\mathcal D$ finitamente soportada en el discreto).

**Teorema (Chentsov 1972/1982; Campbell 1986; Ay–Jost–Lê–Schwachhöfer 2017)** [CITAR]. Sobre los símplices $\Delta^\circ_n$, las estructuras invariantes bajo todas las inmersiones de Markov congruentes $\Delta^\circ_n\to\Delta^\circ_m$ son éstas:

- las métricas riemannianas son múltiplos constantes de $F$;
- los 3-tensores simétricos son múltiplos constantes de $T$;
- las conexiones afines son las de la **familia $\alpha$**.

**Adaptación a CDL.** Chentsov es un enunciado de "elegir la categoría" [CDL §4]: si los morfismos que se exigen respetar son los núcleos de Markov (estadísticos suficientes), la geometría queda fijada salvo una escala y el parámetro $\alpha$. El marco abstracto natural son las **categorías de Markov** (Fritz 2020). CDL ya cita la línea de "Markov categories and entropy" (Perrone 2022).

## 2.3 Divergencias $f$, divergencias $\alpha$ y desigualdad de procesamiento de datos

- **Definición**: $D_f(p\Vert q)=\sum_i q_i f(p_i/q_i)$, con $f$ convexa y $f(1)=0$.
- **Procesamiento de datos (DPI)**: $D_f(\kappa p\Vert \kappa q)\le D_f(p\Vert q)$ para todo núcleo de Markov $\kappa$.
- **Convexidad conjunta**: $D_f$ es conjuntamente convexa.
- **Casos**: KL ($f=t\log t$), Hellinger al cuadrado ($f=(\sqrt t-1)^2$, da $d_H^2$), variación total ($f=\tfrac12|t-1|$).
- **Divergencias $\alpha$** (Amari), sobre medidas positivas: $D^{(\alpha)}(p\Vert q)=\tfrac{4}{1-\alpha^2}\sum_i\big(\tfrac{1-\alpha}2p_i+\tfrac{1+\alpha}2q_i-p_i^{(1-\alpha)/2}q_i^{(1+\alpha)/2}\big)$ para $\alpha\ne\pm1$. El límite $\alpha\to-1$ es $\mathrm{KL}(p\Vert q)$ (generalizada), $\alpha\to1$ es $\mathrm{KL}(q\Vert p)$, y $\alpha=0$ da $2\,d_H^2$.
- **Lo que queda fuera.** La distancia de Wasserstein $W_2$ (transporte óptimo con costo cuadrático; su métrica riemanniana formal es la de Otto) depende de la métrica del espacio subyacente. No es invariante bajo núcleos de Markov arbitrarios, así que no entra en Chentsov. Es la geometría que usa HilbNets en su experimento sintético (§1.4).

**Adaptación a CDL.** La DPI dice que los núcleos de Markov son **no expansivos** para $D_f$. Si $D$ además cumple la desigualdad triangular, la categoría queda **enriquecida sobre $([0,\infty],\ge,+)$** (espacios métricos de Lawvere 1973), y "conmuta salvo $\varepsilon$" pasa a ser una relación dentro de la estructura.

**Advertencia**: KL **no** cumple la desigualdad triangular. Hellinger, Fisher–Rao, variación total y $\sqrt{\mathrm{JS}}$ sí. Precedentes categóricos de divergencias:

- **Baez–Fritz (2014)**: la entropía relativa es, salvo escala, el único funtor de $\mathbf{FinStat}$ a $[0,\infty]$ que es convexo-lineal, semicontinuo inferiormente y se anula en la subcategoría $\mathbf{FP}$.
- **Gagné–Panangaden (MFPS 2017)**: el caso medible.
- **Mardare–Panangaden–Plotkin (2016)**: teorías algebraicas *cuantitativas*, con ecuaciones $s=_\varepsilon t$.

## 2.4 Conexiones duales, familia $\alpha$ y tensor de Amari–Chentsov

Con $\ell=\log p_\theta$:

- **Tensor cúbico**: $T_{ijk}=\mathbb E[\partial_i\ell\,\partial_j\ell\,\partial_k\ell]$. En coordenadas de mezcla sobre el símplex, $T(u,v,w)=\sum_k u_kv_kw_k/p_k^2$.
- **Familia $\alpha$**: $\Gamma^{(\alpha)}_{ij,k}=\Gamma^{(0)}_{ij,k}-\tfrac\alpha2T_{ijk}$, donde $\Gamma^{(0)}$ es Levi-Civita de $F$. $\alpha=1$ es la conexión $e$ (exponencial) y $\alpha=-1$ la $m$ (mezcla).
- **Dualidad**: $\partial_kF_{ij}=\Gamma^{(\alpha)}_{ki,j}+\Gamma^{(-\alpha)}_{kj,i}$.
- **Curvatura del símplex**: para $d\ge3$ (símplex de dimensión $\ge2$), la $\alpha$-curvatura de $\Delta^\circ$ es constante e igual a $(1-\alpha^2)/4$. Entonces el símplex es **$\alpha$-plano sólo para $\alpha=\pm1$**. En $d=2$ toda conexión es plana.

**Adaptación a CDL** (§5, P3.1): las estructuras planas $e$ y $m$ del símplex dan las dos álgebras "obvias" de la mónada $\mathcal D$, sus baricentros afines. Pero la planitud y la ley de álgebra no van de la mano. Cualquier transporte del baricentro por una biyección de $\Delta^\circ$ es un álgebra, plana o no (P3.1, medias escort). Lo que falla para las medias de potencia de `gdl_info` es otra cosa: normalizan **después** de promediar.

## 2.5 Variedades dualmente planas, Legendre y divergencia canónica

En una familia exponencial $p_\theta(y)=\exp(\langle\theta,t(y)\rangle-\psi(\theta))$:

- **Coordenadas duales**: $\eta=\nabla\psi(\theta)=\mathbb E_\theta[t]$ y $\theta=\nabla\psi^*(\eta)$.
- **Divergencia canónica**: $\mathrm{KL}(p_\theta\Vert p_{\theta'})=D_\psi(\theta',\theta)=D_{\psi^*}(\eta,\eta')$.

**Adaptación a CDL.** Las coordenadas $\theta$ y $\eta$ son dos identificaciones del modelo con convexos de espacios vectoriales. Cada una induce un álgebra de $\mathcal D$, transportando el baricentro (§2.7).

## 2.6 Teorema de Pitágoras generalizado; proyecciones $e$ y $m$

Si la $m$-geodésica de $p$ a $q$ y la $e$-geodésica de $q$ a $r$ son $F$-ortogonales en $q$, entonces $\mathrm{KL}(p\Vert r)=\mathrm{KL}(p\Vert q)+\mathrm{KL}(q\Vert r)$.

- **$m$-proyección** sobre una familia $e$-plana $\mathcal E$: $q^*=\arg\min_{q\in\mathcal E}\mathrm{KL}(p\Vert q)$ (*moment matching*). Pitágoras vale para todo $r\in\mathcal E$.
- **$e$-proyección** sobre una familia $m$-plana $\mathcal M$ (Csiszár): $q^*=\arg\min_{q\in\mathcal M}\mathrm{KL}(q\Vert p)$. Vale $\mathrm{KL}(r\Vert p)=\mathrm{KL}(r\Vert q^*)+\mathrm{KL}(q^*\Vert p)$ para $r\in\mathcal M$.

**Adaptación a CDL.** El conjunto de configuraciones constantes por clase, $\{c^*y\}\subset(\Delta^\circ)^{V}$, se define por igualdades $x_u=x_v$, que son lineales **tanto** en $\eta$ como en $\theta$. Es un subespacio **doblemente plano**, y las dos proyecciones existen con su Pitágoras. Esto es P1.1 y su dual.

## 2.7 Centroides de Bregman e información de Bregman

Sea $\phi$ de tipo Legendre sobre $\Omega=\mathrm{int\,dom}\,\phi$.

- **Centroide derecho**: $\arg\min_y\sum_iw_iD_\phi(x_i,y)$ es la media aritmética $\bar x$.
- **Centroide izquierdo**: $\arg\min_y\sum_iw_iD_\phi(y,x_i)$ es $\nabla\phi^*\big(\sum_i\tfrac{w_i}{W}\nabla\phi(x_i)\big)$ (Nielsen–Nock 2009).
- **Información de Bregman**: $\sum_iw_iD_\phi(x_i,\bar x)$ (Banerjee et al. 2005).
- **Identidad de compensación**: $\sum_iw_iD_\phi(x_i,y)=\sum_iw_iD_\phi(x_i,\bar x)+W\,D_\phi(\bar x,y)$ para todo $y$.

**Adaptación a CDL.** Las álgebras de $\mathcal D$ son los **espacios convexos** (Świrszcz 1974; Jacobs 2010; Fritz 2009), y el mapa de estructura $\xi:\mathcal D(A)\to A$ es el baricentro. Entonces:

- el **centroide derecho es el mapa de estructura del álgebra convexa** $(\Omega,\xi_m)$;
- el **izquierdo es el baricentro transportado por $\nabla\phi$**, que es una biyección de $\Omega$ sobre el convexo $\mathrm{int\,dom}\,\phi^*$.

Para KL sobre el símplex hay que tomar $\phi$ restringida al hiperplano afín $\{\sum p_i=1\}$. Con $\phi(p)=\sum p\log p-p$ en todo el ortante, el centroide izquierdo es la media geométrica **sin normalizar**, que sale del símplex. Restringida, $\nabla\phi$ es $p\mapsto\log p-\overline{\log p}$ (coordenadas clr), y el centroide izquierdo es la media geométrica normalizada $\xi_e$.

Agregar por promedio en una GNN es aplicar un álgebra de $\mathcal D$. Sumar es aplicar un álgebra de la mónada de multiconjuntos, es decir, un monoide conmutativo. Este último caso conecta con [CDL App. D] (teorías de Lawvere, semianillos de Dudzik–Veličković).

## 2.8 Familias exponenciales y la biyección de Banerjee

**Teorema (Banerjee–Merugu–Dhillon–Ghosh 2005)** [CITAR]. Hay una biyección entre familias exponenciales regulares y divergencias de Bregman regulares, de modo que $\log p_\theta(y)=-D_{\psi^*}(t(y),\eta)+\text{(término sin }\theta)$.

Consecuencia: el *clustering* duro de Bregman es EM de clasificación (EM duro) para mezclas de esa familia, y el centroide óptimo de una clase es el promedio de los estadísticos suficientes $t(x_i)$.

**Amari (2009)** [CITAR]: sobre medidas positivas, las únicas divergencias que son a la vez $f$-divergencias y de Bregman son las $\alpha$-divergencias (§2.3). Sobre el símplex de probabilidades, sólo KL (en sus dos sentidos).

**Adaptación a CDL y relación con `gdl_info`.**

- **Lo que da Banerjee.** Una versión formal de "la geometría la dicta el ruido": la divergencia apareada a un ruido de familia exponencial es la que convierte la log-verosimilitud en una distancia. En términos de CDL, la familia fija un álgebra de $\mathcal D$: el baricentro en las coordenadas del estadístico suficiente $t$.
- **Lo que no da.** No es la única versión posible, y no coincide del todo con la de `gdl_info`. `gdl_info` llama "apareado" al centroide **insesgado** en las coordenadas donde el ruido está centrado. Para el ruido dirichlet, los dos criterios eligen álgebras distintas (P3.4).

## 2.9 Representaciones $\alpha$, Hellinger, Fisher–Rao y núcleo de Bhattacharyya

- **Representación $\alpha$**: $\ell_\alpha(p)=\tfrac{2}{1-\alpha}p^{(1-\alpha)/2}$ para $\alpha\ne1$, y $\ell_1(p)=\log p$.
  - $\alpha=-1$: $p$ (mezcla).
  - $\alpha=0$: $2\sqrt p$.
  - $\alpha=1$: $\log p$ (exponencial).
- **Medias de potencia.** Las medias de potencia de `gdl_info` (`centroid_power`, exponente $a$) promedian en la representación $\alpha$ con $a=(1-\alpha)/2$:
  - $a=1$ es $m$ ($\alpha=-1$) y $a=0$ es $e$ ($\alpha=1$);
  - $a=0.75$ es $\alpha=-0.5$, entre $m$ y la representación de Hellinger ($\alpha=0$);
  - $a=-0.25$ es $\alpha=1.5$, **más allá** de $e$.
- **Embedding de Hellinger**: $p\mapsto\sqrt p$ lleva $\Delta^\circ$ a la parte de la esfera unidad de $\mathbb R^d$ con coordenadas positivas (de $L^2$ en el caso continuo).
  - $d_H(p,q)=\lVert\sqrt p-\sqrt q\rVert$ es la cuerda.
  - $d_{FR}(p,q)=2\arccos\sum_i\sqrt{p_iq_i}$ es el arco en la esfera de radio 2.
  - Ambas son funciones monótonas del **coeficiente de Bhattacharyya** $\mathrm{BC}(p,q)=\langle\sqrt p,\sqrt q\rangle$, así que inducen el mismo orden de vecinos.
- **Núcleo**: $\mathrm{BC}$ es un núcleo definido positivo; es el *probability product kernel* con $\rho=\tfrac12$ (Jebara–Kondor–Howard 2004).

**Adaptación (a HilbNets más que a CDL).** Con $\sqrt p$, un campo de distribuciones es **una sección nativa de un fibrado de Hilbert**, y la distancia de Hellinger es la norma de la fibra.

## 2.10 Gradiente natural

- **Definición**: $\tilde\nabla L=F^{-1}\nabla L$ (o $F^+\nabla L$ si $F$ es singular). Es el descenso más empinado dentro de una bola de KL (Amari 1998).
- **Invariancia**: es invariante bajo reparametrizaciones **invertibles**.
- **Aproximaciones prácticas**: Fisher diagonal, K-FAC (Martens–Grosse 2015), Shampoo (Gupta–Koren–Singer 2018).

**Adaptación a CDL** (§4, P2.1): para 2-celdas no invertibles de $\mathbf{Para}$, la invariancia se vuelve **naturalidad laxa**, y la celda de laxitud es canónica: la proyección $F$-ortogonal.

## 2.11 Tabla de adaptación

| Concepto de geometría de la información | Objeto candidato en CDL | Estado |
|---|---|---|
| Fisher y su *pullback* | métrica asignada al objeto de parámetros, contravariante en 2-celdas de $\mathbf{Para}$ | [nuestro] (cálculo estándar) |
| Núcleos de Markov, DPI | Kleisli de $\mathcal D$ / categorías de Markov; morfismos no expansivos | [CITAR] (Fritz 2020; Perrone 2022) |
| Chentsov | "elegir la categoría" fija la métrica y la familia $\alpha$ | [CITAR] + [nuestro] |
| Centroides $m$, $e$ y escort | álgebras de $\mathcal D$ sobre $\Delta^\circ$ | P3.1 [PROBADO-AQUÍ] |
| Pitágoras de proyecciones | par sección–retracción $(c^*,\pi_\xi)$ con costo exacto | P1.1 [CITAR] + [PROBADO-AQUÍ] |
| Hellinger / Fisher–Rao | enriquecimiento métrico de Lawvere (KL no sirve) | [nuestro] |
| Gradiente natural | transformación laxa respecto de 2-celdas | P2.1 [PROBADO-AQUÍ] |
| Tensor $T$ | corrección cúbica del costo de una 2-celda | P2.2 [CITAR + REFINAR] |
| Representaciones $\alpha$ | secciones de un fibrado de Hilbert (HilbNets) | P4.2 [PROBADO-AQUÍ], P4.4 [ABIERTO] |

---

# 3. Punto 1 --- Del cociente a la proyección con presupuesto de error

## 3.1 Contexto

El cociente exacto identifica nodos *iguales* (mismo árbol de entrada) y no necesita ninguna métrica. Su versión suave tiene que decidir **qué** identificar y **cómo** resumir cada clase. La identidad de la ANOVA de Bregman, $D_{\text{total}}=D_{\text{within}}+D_{\text{between}}$, ya está en `gdl_info` (T1, Banerjee 2005).

Lo que esta sección agrega es **leerla como el costo del cociente**. Para una pérdida de Bregman, $D_{\text{within}}$ es exactamente lo que se pierde por calcular sobre la base, y no depende del modelo que se use en la base (P1.1).

## 3.2 Evidencia empírica

- **[gdl_info: H6.3]** El cociente between/within predice la recuperación (ARI), con Spearman $+0.976$ ($n=10$). La auditoría lo clasifica como **vínculo mecanístico**: generaliza Caliński–Harabasz y no es un hallazgo independiente.
- **[gdl_info: H6.1, F5-b]** Hay una **tensión fidelidad↔separabilidad**:
  - el exponente óptimo para recuperar es $a^*\approx-0.25$ y el de fidelidad $a\approx0.75$; son medias de potencia normalizadas (`centroid_power`) usadas como agregador del *message passing* en `run_alpha.py`;
  - el centroide menos sesgado recupera **peor**.

  Comprimir y separar tiran en direcciones opuestas porque within + between está fijo.
- **[gdl_info: H7.1, H7.2]** El exacto es frágil y la versión suave es robusta (§1.5). Hay jerarquía $K(\varepsilon)$ con mesetas. Se construye en `run_kepsilon.py` por *average linkage* sobre las divergencias entre pares de nodos, sin agregador. Pero **elegir $K$ sin supervisión no es confiable**, y el cociente between/within no sirve para elegirlo (crece con $K$; corolario de T1).
- **[gdl_info: H7.5]** Mirar la trayectoria limpia el ruido: el ARI pasa de 0.06 a 0.73 al aumentar el número de rondas.
- **Salvedad (auditoría 2026-06-09):** la identidad es de Banerjee y el índice es de Caliński–Harabasz. Lo propio de `gdl_info` es la conexión con fibraciones y agregación en *message passing*.

## 3.3 Puentes con CDL

**P1.A --- La sincronía exacta como homomorfismo de álgebras** [PROBADO-AQUÍ; forma de agregación del Teo. 3 de Velarde].

Sea $\varphi:G\to B$ una fibración, con pesos de arcos levantados ($w_{\tilde e}=w_{e}$). Sea $\mathrm{Agg}$ cualquier función de multiconjuntos ponderados. Considérese una capa de *message passing* con parámetros compartidos:

$$L_X(p,x)_v=\sigma\big(p_1x_v+p_2\,\mathrm{Agg}\{\!\{(w_e,x_u):e:u\to v\}\!\}\big),\qquad X\in\{G,B\}.$$

Entonces, para todo $p$, $\;L_G(p,\varphi^*y)=\varphi^*L_B(p,y)$.

*Prueba.* Por la unicidad del levantamiento, los arcos que entran a $v$ están en biyección con los que entran a $\varphi(v)$, y la biyección preserva pesos y clases de origen. Entonces los multiconjuntos coinciden: $\{\!\{(w_e,y_{\varphi(u)})\}\!\}=\{\!\{(w_{e'},y_{b'}):e':b'\to\varphi(v)\}\!\}$. Además $\sigma$, $p_1$ y $p_2$ actúan nodo a nodo. $\square$

*Encaje en CDL.* Fijado $p$, el par $(C^0(X),L_X(p,-))$ es una acción del monoide $(\mathbb N,+)$ (la acción $n\mapsto L_X^n$), o sea un álgebra de la mónada $\mathbb N\times-$ [CDL Obs. 2.7]. Entonces **$\varphi^*$ es un homomorfismo de álgebras** [Def. 2.5] para un monoide **no invertible**. Va entre portadores distintos ($C^0(B)$ y $C^0(G)$), como los homomorfismos entre álgebras distintas de [CDL App. C.1]; allí el grupo es $\Sigma_n$, que sí es invertible.

En $\mathbf{Para}$, el cuadrado conmuta **estrictamente y uniformemente en $p$**: el objeto de parámetros es el mismo en $G$ y en $B$. Esta es la reducción del espacio de búsqueda: entrenar en $B$ es entrenar en $G$ restringido a señales levantadas.

**P1.B --- El cociente suave como par sección–retracción** [nuestro].

Sea $c:V_G\to[K]$ una partición sobreyectiva (toda clase no vacía, $W_b>0$), $\Omega$ el espacio de features con un álgebra $\xi:\mathcal D(\Omega)\to\Omega$ (§2.7), y pesos $w$. Se define la contracción

$$\pi_\xi(x)_b=\xi\Big(\textstyle\sum_{c(v)=b}\tfrac{w_v}{W_b}\delta_{x_v}\Big).$$

Entonces:

- $\pi_\xi\circ c^*=\mathrm{id}$, por la ley de unidad: una clase constante se resume en sí misma;
- $c^*\circ\pi_\xi$ es idempotente, con imagen en el **subespacio polidiagonal** $\{c^*y\}$.

El cociente suave es este idempotente partido, y **qué** álgebra se usa es la elección de geometría (§5).

**P1.C --- Laxitud cuantitativa** [nuestro].

Cuando $c$ no es una fibración exacta, el cuadrado de P1.A deja de conmutar. Su **defecto** es $\sum_vw_vD\big(L_G(c^*y)_v,\,(c^*L_By)_v\big)$. Para una pérdida de Bregman, P1.1 lo descompone así:

$$\text{defecto}=\mathrm{within}\big(L_G(c^*y),c\big)+\sum_bW_b\,D\big(\mu_b,(L_By)_b\big)\;\ge\;\mathrm{within}\big(L_G(c^*y),c\big),$$

con $\mu_b$ los centroides de clase de la salida $L_G(c^*y)$. El término within de la salida es una **cota inferior** del defecto. Se alcanza sólo si la dinámica de la base reproduce esos centroides.

Para que "conmuta salvo $\varepsilon$" sea una 2-celda de una categoría enriquecida (Lawvere), hace falta una divergencia con desigualdad triangular: Hellinger o Fisher–Rao, **no KL** (§2.3). Para Bregman en general no hay subaditividad. Lo que hay es **aditividad exacta para proyecciones** (Pitágoras, P1.1), que es otra forma de componer costos.

## 3.4 Teoremas candidatos

**P1.1 (Pitágoras del cociente: reducción exacta para pérdidas de Bregman).** `[CITAR Banerjee 2005]` `[PROBADO-AQUÍ]`

Sean $x\in\Omega^{V}$, pesos $w$, una partición $c$, $\mu_b=\sum_{c(v)=b}\tfrac{w_v}{W_b}x_v$ y $D_\phi$ de Bregman. Para **toda** señal de base $y\in\Omega^{[K]}$:

$$\sum_vw_vD_\phi\big(x_v,(c^*y)_v\big)=\underbrace{\sum_vw_vD_\phi(x_v,\mu_{c(v)})}_{\text{within}(x,c):\ \text{costo del cociente}}+\underbrace{\sum_bW_bD_\phi(\mu_b,y_b)}_{\text{pérdida calculada en la base}}.$$

*Prueba.* Es la identidad de compensación (§2.7) aplicada a cada clase, y luego sumada. $\square$

*Corolarios.*

- **(a) Equivalencia de minimizadores.** Para cualquier familia de modelos $\{h_\theta\}$ sobre la base:
  $$\arg\min_\theta\sum_vw_vD_\phi(x_v,c^*h_\theta)=\arg\min_\theta\sum_bW_bD_\phi(\mu_b,h_\theta(b)).$$
  El costo de restringirse a la base es la **constante** within, independiente de $\theta$.
- **(b) Entropía cruzada.** Con $\Omega=\Delta^\circ$ y $D_\phi=\mathrm{KL}$, se tiene $\mathrm{CE}(x,y)=H(x)+\mathrm{KL}(x\Vert y)$. Para cualquier predictor constante por clase:
  $$\sum_vw_v\mathrm{CE}(x_v,y_{c(v)})=\sum_vw_vH(x_v)+W\cdot I(V;Y\mid C)+\sum_bW_b\mathrm{KL}(\mu_b\Vert y_b),$$
  con $V\sim w/W$, $Y\mid V=v\sim x_v$ y $C=c(V)$.

  El último término es $\ge0$ y se anula en $y_b=\mu_b$. **El cociente agrega a la entropía cruzada al menos $W\cdot I(V;Y\mid C)$ sobre el piso sin cociente ($\sum_vw_vH(x_v)$), con igualdad para el predictor óptimo por clase.** Es la regla de la cadena, $H(Y\mid C)=H(Y\mid V)+I(V;Y\mid C)$, ya que $C$ es función de $V$. No es nuevo. Lo nuevo es su papel como costo de una 2-celda de cociente.
- **(c) Versión dual** (§2.6). Con el centroide izquierdo (para KL, la media geométrica normalizada $\mu^e_b=N(\prod_{c(v)=b}x_v^{w_v/W_b})$) y la divergencia con los argumentos invertidos:
  $$\sum_vw_v\mathrm{KL}(y_{c(v)}\Vert x_v)=\sum_bW_b\mathrm{KL}(y_b\Vert \mu^e_b)+\sum_vw_v\mathrm{KL}(\mu^e_{c(v)}\Vert x_v).$$
  Cada álgebra ($m$ o $e$) viene con **su** Pitágoras para **su** sentido de la divergencia.

*Encaje en CDL.* Restringir un morfismo paramétrico a los que factorizan por $c$ es una 2-celda: los parámetros de la base se reparametrizan en los de $G$ a través de $c^*$. P1.1 dice que la **laxitud de esa 2-celda es uniforme**: la misma constante para toda la *hom-category* de la base.

Es una afirmación **estática**: cuánto cuesta representar $x$ con una señal constante por clase. within $=0$ si y sólo si $x$ ya es constante por clase (para $\phi$ estrictamente convexa), sea $c$ una fibración o no. Que la dinámica **preserve** la constancia por clase es lo que agregan P1.A (exacto) y P1.2 (aproximado).

**P1.2 (cuadrado laxo en Hellinger para capas de Markov).** `[PROBADO-AQUÍ para esta clase de capas; caso general = T4, REFINAR]`

Sea $G$ dirigido, con grado de entrada positivo en todo nodo, y $c:V_G\to[K]$ una partición con representantes $r_b\in c^{-1}(b)$. Sea $\rho_v\in\Delta([K])$ la distribución de clases de los in-vecinos de $v$, y

$$\varepsilon_H:=\max_vd_H\big(\rho_v,\rho_{r_{c(v)}}\big).$$

Considérese una capa de **agregación por promedio** de features-distribución, $(Mx)_v=\deg^-(v)^{-1}\sum_{u\to v}x_u$ con $x_u\in\Delta(\Sigma)$, eventualmente seguida de un mismo núcleo de Markov $\kappa$ en todos los nodos. La dinámica de la base es $(M_By)_b=\sum_{b'}\rho_{r_b}(b')\,y_{b'}$, seguida de $\kappa$. Si $x^0=c^*y^0$, entonces

$$\max_vd_H\big(x^t_v,\,y^t_{c(v)}\big)\le t\,\varepsilon_H.$$

Si además cada capa mezcla con una distribución fija, $x\mapsto(1-\gamma)Mx+\gamma\nu$ (*teleportation*), la cota es uniforme en el tiempo:

$$\sup_t\max_vd_H\le\frac{\sqrt{1-\gamma}}{1-\sqrt{1-\gamma}}\,\varepsilon_H.$$

*Prueba.* Inducción en $t$, con cuatro pasos:

1. **Convexidad conjunta de $d_H^2$** (es una $f$-divergencia): $d_H\big(\sum_u\lambda_ux_u,\sum_u\lambda_uy_{c(u)}\big)\le\max_ud_H(x_u,y_{c(u)})\le t\varepsilon_H$.
2. **DPI** para el núcleo de Markov $b'\mapsto y_{b'}$: $d_H\big(\sum_{b'}\rho_v(b')y_{b'},\sum_{b'}\rho_{r_b}(b')y_{b'}\big)\le d_H(\rho_v,\rho_{r_b})\le\varepsilon_H$.
3. **Desigualdad triangular** de $d_H$, que suma los dos pasos anteriores.
4. **DPI para $\kappa$**, que no expande la cota. Con mezcla: la convexidad conjunta da el factor $\sqrt{1-\gamma}$, y se suma la serie geométrica. $\square$

*Comentarios.*

- La constante es 1 y **no depende de la dimensión**. La versión L2 arrastra factores $\max_b\lVert y_b\rVert$.
- Como $d_H\le\sqrt2$ siempre, la cota $t\varepsilon_H$ sólo informa mientras $t\varepsilon_H<\sqrt2$. La de teleportación es uniforme en $t$. El Apéndice A las prueba en grafos casi equitativos, donde $\varepsilon_H$ es chico.
- $\varepsilon_H=0$ recupera la sincronía exacta de P1.A para esta clase de capas. La condición es que todos los nodos de una clase tengan la misma **proporción** de in-vecinos en cada clase. Es más débil que la partición equitativa (que pide **conteos** iguales) y alcanza porque la agregación es por promedio.
- Es el **mecanismo info-geométrico** (DPI más convexidad conjunta) que L2 no tiene.

*Encaje en CDL.* Las capas son morfismos de la categoría de Kleisli de $\mathcal D$ (aplicados nodo a nodo), y la agregación es el álgebra $\xi_m$ aplicada a la medida empírica de los in-vecinos. P1.2 es un **cuadrado que conmuta salvo $t\varepsilon_H$** en la categoría enriquecida por la métrica de Hellinger, y la laxitud se compone sumando.

*Abierto:* capas no Markovianas (softmax, normalizaciones, productos). Requieren constantes de Lipschitz en $d_H$ y contractividad transversal, y ahí está el T4 completo, con antecedentes fuertes (Sorrentino–Pecora; $\delta$-QEP).

**P1.3 (curva de reducción).** `[ESPECIALIZAR Rose 1998 = T6]`

Para $1\le K\le n$, sea $D^*(K):=\min_{|c|=K}\mathrm{within}(x,c)$. Es no creciente en $K$: refinar una clase no puede aumentar su within, porque cada subclase usa su propio centroide óptimo. Vale $D^*(1)=\mathrm{total}$ y $D^*(n)=0$ (clases unitarias). Es una curva **operacional** de distorsión contra número de clases, la de un cuantizador de tasa fija $\log K$ con distorsión de Bregman. No es la $R(D)$ de Shannon. El *annealing* determinístico (Rose 1998) la recorre por transiciones de fase (T6).

*Encaje en CDL.* Ordenando las particiones por refinamiento ($c\le c'$ si $c$ refina a $c'$), within es monótona: $c\le c'\Rightarrow\mathrm{within}(x,c)\le\mathrm{within}(x,c')$. Es un funtor entre posets. Que una torre de cocientes sea **coherente** (contraer en dos pasos = contraer en uno) requiere que el agregador cumpla la ley de multiplicación de $\mathcal D$: eso es P3.2.

## 3.5 Usos

- **Contabilidad del piso de pérdida de cualquier compresión de estado** (P1.1b). Sea un mecanismo que hace que la predicción dependa sólo de una clase de contextos: fusión o descarte en la caché KV, *token merging* (Bolya et al. 2023) o estados cuantizados. Ese mecanismo agrega a la entropía cruzada **al menos** $W\cdot I(V;Y\mid C)$, con igualdad si la predicción por clase es la óptima. Con un modelo maestro, $x_v$ se estima por sus distribuciones predictivas, y la cifra pasa a ser una estimación. **Criterio de diseño:** fusionar lo que minimiza el within-KL del maestro, que es *clustering* de Bregman (Banerjee) sobre distribuciones predictivas con pesos de frecuencia. *(8-dic: se sacaron los estados recurrentes de la lista. Un estado continuo induce una partición casi trivial de los contextos, y a igual dimensión la compresión lineal le gana a las particiones. Para recurrencias lineales la herramienta es el espectro de Hankel; ver §10.7.)*
- **Destilación hacia un cociente** (P1.1a, c). Si el alumno comparte predicciones entre contextos fusionados, el blanco óptimo depende de la pérdida:
  - KL directa / entropía cruzada → **promedio de las distribuciones del maestro** ($\xi_m$);
  - KL inversa → **media geométrica**, o sea **promedio de logits** ($\xi_e$).
- **Compresión de grafos antes de entrenar** (P1.A, P1.2). Es la promesa de Velarde, ahora con control de error cuando la fibración es aproximada. Hay que compararlo con *quasi-stable coloring* (Kayali–Suciu 2023).

---

# 4. Punto 2 --- En el espacio de parámetros, Fisher ya hace el cociente

## 4.1 Contexto

GDL reduce parámetros restringiendo a $\mathrm{Hom}_\Gamma$. CDL formaliza atar pesos como la 2-celda $\Delta_P$ y, en general, la estructura de las celdas laxas como un comonoide (copiar y borrar; Teo. G.10).

En el espacio de parámetros ya hay simetrías conocidas:

- permutar neuronas ocultas (discreta);
- reescalar entre capas en una ReLU (continua);
- en LoRA, $(B,A)\mapsto(BS,S^{-1}A)$ con $S\in GL(r)$ (continua).

La métrica de Fisher detecta las continuas **sin conocer el grupo** y mide el costo de las 2-celdas que **no** son simetrías.

**Advertencia M1/M2** (`plan-fase8.md` §1): todo lo de esta sección vive en la variedad de **parámetros** (M1), salvo P2.2(ii), que vale para cualquier salida softmax. Lo que `gdl_info` midió vive en el símplex de filas de atención (M2). Pasar de una a otra no está justificado y hay que hacerlo explícitamente.

## 4.2 Evidencia

- **En `gdl_info` es escasa, y hay que decirlo.**
  - **[gdl_info: H7.8, poda]** Podar cabezas guiándose por fibras es sólo direccional: KL 3.36 contra 3.82 ± 1.84 al azar, 19/30 textos, binomial $p=0.10$. No es significativo.
  - **[gdl_info: H6.5]** $\lVert T\rVert$ modula la tensión en sintético (Spearman $+0.771$), pero no es el único factor.
  - H8.1 y H8.3 **no se corrieron**.
- **Literatura (práctica establecida; no re-verificada aquí):**
  - costos cuadráticos de curvatura para podar: OBD (LeCun–Denker–Solla 1990), OBS (Hassibi–Stork 1993), *Fisher pruning* (Theis et al. 2018);
  - cuantización de segundo orden: GPTQ (Frantar et al. 2023);
  - aprendizaje continuo: EWC (Kirkpatrick et al. 2017);
  - fusión de modelos ponderada por Fisher (Matena–Raffel 2022);
  - SVD ponderada por Fisher (Hsu et al. 2022);
  - precondicionadores tipo gradiente natural: K-FAC, Shampoo.

## 4.3 Puentes con CDL

- **Fisher contravariante en 2-celdas** (§2.1): a la 2-celda $r:(P,f)\Rightarrow(P',f\circ(r\lhd X))$ le corresponde $F'=r^*F=J^\top FJ$.
- **Costo de una 2-celda** [nuestro]: $\mathrm{cost}_\theta(r):=\inf_{\theta'}\mathrm{KL}\big(p_\theta\Vert p_{r(\theta')}\big)$, promediado sobre entradas en modelos condicionales. Mide cuánto se pierde restringiendo $(P,f)$ a la imagen de $r$ cerca de $\theta$. Si el ínfimo se alcanza, vale cero si y sólo si alguna reparametrización realiza el mismo modelo.
- **El comonoide del Teo. G.10, con costo** [nuestro]: copiar ($\Delta_P$, atar) y borrar ($!_P:P\to I$, fijar o podar) son la estructura de comonoide del *weight sharing*. P2.3 da el costo de copiar; P2.2 el de cualquier 2-celda, borrar incluido.

## 4.4 Teoremas candidatos

**P2.1 (naturalidad laxa del gradiente natural).** `[PROBADO-AQUÍ; extiende la invariancia de Amari]`

Sea $(P,f)$ con salida probabilística y Fisher $F(\theta)\succ0$. Sea $r:P'\to P$ una 2-celda con $J=Dr(\theta')$ inyectivo, $\theta=r(\theta')$, y $L$ diferenciable. Entonces:

$$J\,\tilde\nabla L'(\theta')=\Pi_F\,\tilde\nabla L(\theta),\qquad\Pi_F=J(J^\top FJ)^{-1}J^\top F,$$

donde $L'=L\circ r$, y $\Pi_F$ es el proyector $F$-ortogonal sobre $\mathrm{im}J$.

- Si $r$ es un difeomorfismo local, $\Pi_F=I$ y la naturalidad es **estricta** (invariancia clásica).
- El gradiente euclídeo cumple $J\nabla L'=JJ^\top\nabla L$, que **no** es un proyector salvo que las columnas de $J$ sean ortonormales: su celda de laxitud depende de la parametrización.
- Si $J$ no es inyectivo (por ejemplo, LoRA con su simetría), la identidad vale igual con cualquier inversa generalizada de $F'$: $J(J^\top FJ)^-J^\top F$ no depende de la inversa elegida y sigue siendo el proyector $F$-ortogonal sobre $\mathrm{im}J$.

*Prueba.* Por la regla de la cadena, $s'=J^\top s$, así que $F'=J^\top FJ$, y $\nabla L'=J^\top\nabla L$. Entonces $JF'^{-1}J^\top\nabla L=JF'^{-1}J^\top F\,F^{-1}\nabla L=\Pi_F\tilde\nabla L$. Además $\Pi_F^2=\Pi_F$ y $F\Pi_F$ es simétrica. El caso no inyectivo es el resultado clásico de modelos lineales sobre $X(X^\top WX)^-X^\top W$. $\square$

*Encaje en CDL.* El gradiente natural es una asignación (morfismo paramétrico con pérdida) $\mapsto$ (campo vectorial en $P$) **laxamente natural respecto de las 2-celdas de $\mathbf{Para}$**, con una celda de laxitud **canónica**: sólo depende de la imagen de $r$ y de $F$. Cruttwell et al. (2022), citado por CDL, modela el aprendizaje por gradiente con lentes y categorías de derivada reversa. No verificamos si incluyen el gradiente natural: ese sería el lugar natural para P2.1.

**P2.2 (costo de una 2-celda: Fisher más la corrección cúbica de Amari–Chentsov).** `[CITAR + REFINAR]` `[PROBADO-AQUÍ en coordenadas e-afines]`

(i) Si $F\succ0$ y $\mathrm{im}\,r$ es una subvariedad embebida, localmente $\mathrm{cost}_\theta(r)=\tfrac12\,\mathrm{dist}_F(\theta,\mathrm{im}\,r)^2+O(\mathrm{dist}^3)$.

(ii) En coordenadas $e$-afines de una familia exponencial, que son **los logits $z$ de una salida softmax**, la expansión es exacta hasta el orden 3:

$$\mathrm{KL}\big(\mathrm{sm}(z)\Vert\mathrm{sm}(z+\delta)\big)=\tfrac12F_z(\delta,\delta)+\tfrac16T_z(\delta,\delta,\delta)+O(\lVert\delta\rVert^4),$$

con $F_z=\mathrm{diag}(p)-pp^\top$ y $T_z=\mathbb E_p[(e_Y-p)^{\otimes3}]$, el tercer momento central del vector *one-hot*.

*Prueba.* Entre miembros de una familia exponencial, la KL es una divergencia de Bregman del log-partición: $\mathrm{KL}(p_z\Vert p_{z'})=\psi(z')-\psi(z)-\langle\nabla\psi(z),z'-z\rangle$. Se desarrolla por Taylor, y las derivadas de $\psi$ son los cumulantes del estadístico (*one-hot*). $\square$

*Consecuencias.*

- El error relativo de un score cuadrático (OBD, *Fisher pruning*, EWC) es $\approx T(\delta,\delta,\delta)/3F(\delta,\delta)$. **$\lVert T_z\rVert$ en logits es el diagnóstico de cuándo confiar en el score cuadrático.**
- (ii) vale para cualquier salida softmax. Con $z$ = los scores de una cabeza (filas de atención, M2), da el $\lVert T\rVert$ de H8.3. Con $z$ = los logits de salida, da el diagnóstico para poda y EWC sobre el modelo, que viven en M1 vía el *pullback* de §2.1. H8.3 está planteada en M2; la versión M1 es análoga, no la misma.
- En coordenadas de parámetros, $z(\theta)$ no es lineal y el término cúbico recibe también $\nabla^2z$, que no es tensorial. Por eso el diagnóstico honesto es en logits, no en $\theta$.
- Podar una cabeza entera **no** es una perturbación chica, y ahí $T$ indica dónde se rompe la aproximación.

**P2.3 (atar pesos óptimamente es promediar con pesos de Fisher).** `[PROBADO-AQUÍ bajo Fisher bloque-diagonal; es Fisher merging]`

Sea $\theta=(p,q)$, con régimen cuadrático y Fisher bloque-diagonal $\mathrm{diag}(A,B)$ (sin términos cruzados). El costo cuadrático de la 2-celda $\Delta_P$ (atar $p$ y $q$) es

$$\min_u\tfrac12\big[(p-u)^\top A(p-u)+(q-u)^\top B(q-u)\big]=\tfrac12(p-q)^\top A(A+B)^{-1}B(p-q),$$

alcanzado en $u^*=(A+B)^{-1}(Ap+Bq)$. Para $k$ copias, $u^*=(\sum_iA_i)^{-1}\sum_iA_ip_i$.

- Con $A=B$, $u^*$ es la **media aritmética** y el costo es $\tfrac14(p-q)^\top A(p-q)$.
- Con $A_i$ diagonales es **Fisher merging** (Matena–Raffel 2022).

*Prueba.* El gradiente se anula en $u^*$. La forma cerrada es la "suma paralela" $(A^{-1}+B^{-1})^{-1}$. $\square$

*Encaje en CDL.* Pone precio a la comultiplicación del comonoide del Teo. G.10. Atar pesos deja de ser una decisión binaria y pasa a ser una 2-celda con costo, y su mejor representante es un centroide en la geometría de Fisher (§2.7).

**P2.4 (cociente por simetrías continuas de parámetros).** `[CITAR]`

Si un grupo de Lie actúa sobre $P$ preservando $p_\theta$, la órbita es tangente a $\ker F$: como $\tfrac{d}{dt}\log p_{\gamma(t)}=0$, se tiene $s^\top\zeta=0$ para el generador $\zeta$, y entonces $F\zeta=0$.

- **Si además $\nabla L\in\mathrm{im}\,F$**, el gradiente natural con cualquier inversa generalizada produce el mismo cambio de primer orden en $p_\theta$. Pasa, por ejemplo, si $L$ depende de $\theta$ sólo a través de las mismas $q(x)p_\theta(y\mid x)$ que definen $F$. La actualización queda bien definida en el cociente $P/G$, donde éste es una variedad. Sin esa hipótesis falla: si $L$ evalúa entradas que $q$ no pesa, distintas inversas generalizadas dan actualizaciones distintas.
- **Ejemplos:** el reescalado en una ReLU; el corrimiento de logits $z\mapsto z+c\mathbf 1$ ($F_z\mathbf 1=0$ en P2.2); la simetría $GL(r)$ de LoRA.
- **Donde el cociente no es una variedad** (singularidades; Amari–Park–Ozeki 2006), la dimensión efectiva la mide el umbral log-canónico real de Watanabe (2009), $\lambda\le m/2$.

*Encaje en CDL.* Las simetrías son 2-celdas **invertibles** $r:P\to P$ con $f\circ(r\lhd X)=f$, de costo cero y con $\Pi_F=I$. El cociente $P/G$ es el análogo paramétrico de pasar a $\mathrm{Hom}_\Gamma$ (§1.1). P2.4 dice que la geometría de Fisher lo ve sin conocer el grupo: las direcciones de órbita son el núcleo de $F$.

**P2.5 (composición de costos).** `[ABIERTO]`

¿Es $r\mapsto\mathrm{cost}_\theta(r)$ un funtor laxo de las 2-celdas a $([0,\infty],+)$?

- Composición vertical: $\mathrm{im}(r\circ s)\subseteq\mathrm{im}\,r$ implica $\mathrm{cost}(r\circ s)\ge\mathrm{cost}(r)$ (monotonía), pero KL no es subaditiva.
- Composición horizontal (capas en serie): con Fisher bloque-diagonal entre capas (supuesto de K-FAC) los costos se suman. Los términos cruzados rompen la aditividad, y eso es medible.

*Encaje en CDL.* La pregunta misma es de CDL: si el costo es un funtor laxo, las 2-celdas con costo forman una 2-categoría enriquecida y "atar/podar barato" se compone.

*Relevancia.* La composición horizontal es exactamente el supuesto sin testear de los pipelines industriales de búsqueda de arquitecturas por sustitución de bloques, como Puzzle; ver P5.2 y §10.5.

*Medido (8-dic, E3-lite de §10.6).* En GPT-2 small, con sustituciones de bloque sin entrenar (salto, atención local, media, atención o MLP de rango bajo):

- **La suma de costos aislados ordena bien** los costos conjuntos: Spearman 0.93 en 120 pares y 0.86 en 60 tríos.
- **Con KL la composición horizontal es superaditiva y local.** La interacción relativa mediana es +32 % entre bloques adyacentes, +14 % a distancia 2–4 y +1 % a distancia ≥ 5.
- **El término cruzado de segundo orden se calcula sin medir pares.** Linealizando la red en las sustituciones, $\mathrm{KL}(p_0\Vert p_S)\approx\sum_c\mathrm{KL}_c+\sum_{c<d}G_{cd}$, con $G_{cd}=\mathrm{Cov}_{p_0}\big(\log\tfrac{p_c}{p_0},\log\tfrac{p_d}{p_0}\big)$ promediada sobre posiciones: es el producto interno de Fisher de las perturbaciones aisladas.
  - Predice la interacción tan bien como una regla ajustada con 120 pares medidos: Spearman 0.70 contra 0.67.
  - Reproduce la localidad sin usar la distancia entre bloques, y la sobrestima a distancia (+9 % contra +1 %).
  - Explica poco en términos absolutos ($R^2\approx0.3$ en pares).
- **Dentro de un optimizador hace falta acotarlo.** Sin guardas, el problema entero elige sustituciones fuera del régimen local y queda peor que Puzzle (+0.16 a +0.35 nats). Con los términos cruzados recortados a $\ge0$ es la mejor regla en el texto del experimento, pero en TinyStories sólo empata con Puzzle.

Es técnica conocida en cuantización (CLADO) y en poda (Combinatorial Brain Surgeon), y la interacción local entre bloques vecinos ya está en SLEB. Lo abierto es si la interacción sobrevive a la destilación local de cada bloque, que es lo que hace Puzzle de verdad.

## 4.5 Usos (entrenamiento de LLMs)

- **Poda de cabezas con Fisher y diagnóstico $\lVert T\rVert$** (P2.2; H8.1 + H8.3). Comparar contra Michel et al. (2019), con test pareado. P2.2 predice que el score cuadrático falla donde $\lVert T_z\rVert$ es grande.
- **Conversión MHA→GQA/MQA** (P2.3 + P1.1). Ainslie et al. (2023) agrupan cabezas **adyacentes** y fusionan sus proyecciones K/V por **promedio**, que es el caso $A_i$ iguales.
  - Propuesta: agrupar por distancia de Fisher, o por fibras suaves de los perfiles de atención, y fusionar con $u^*$ de Fisher.
  - En H7.8c las cabezas forman grupos estables (ARI de estabilidad 0.93), y la mejor geometría para esos perfiles agregados fue L2.
  - Antes de reclamar novedad hay que revisar la literatura posterior a GQA.
- **Fusión de modelos y promedios de checkpoints** (P2.3): Fisher merging aparece como el costo óptimo de atar dos copias.
- **LoRA y compresión de bajo rango** (P2.1, P2.4). LoRA es la 2-celda $r(A,B)=W_0+BA$.
  - Su simetría $GL(r)$, $(B,A)\mapsto(BS,S^{-1}A)$, hace singular a $F'$, así que vale P2.4.
  - Donde $\mathrm{rank}(BA)=r$, el gradiente natural en coordenadas LoRA es la $F$-proyección del gradiente natural completo sobre el tangente de la variedad de rango $r$ (P2.1 con inversa generalizada).
  - En la inicialización estándar $B=0$ esto falla: $\mathrm{im}J=\{YA\}$ (sólo se mueve $B$), y $0$ es un punto singular de la variedad de rango $\le r$.
  - La SVD ponderada por Fisher (Hsu et al. 2022) es una $F$-proyección sobre el **conjunto** de rango $r$, no sobre su tangente, y sólo bajo una aproximación de Fisher diagonal por filas.
- **Cuantización** (P2.2): redondear a una grilla es una 2-celda, y su costo de segundo orden es la base de GPTQ/OBS.
- **Optimizadores** (P2.1): K-FAC y Shampoo aproximan $F$. P2.1 dice cuál es la actualización correcta cuando hay pesos atados o una reparametrización de bajo rango (la proyección $F$-ortogonal) y por qué la euclídea depende de la parametrización.
- **Aprendizaje continuo**: la penalización de EWC es el costo cuadrático de Fisher de moverse.

*Honestidad:* casi todos son práctica existente. El aporte posible es el **enunciado unificado** (costos de 2-celdas en $\mathbf{Para}$) y el **diagnóstico $T$**, que es medible y falsable en H8.3.

---

# 5. Punto 3 --- La geometría del cociente la dicta el ruido

## 5.1 Contexto

La igualdad exacta no necesita métrica. El cociente suave sí necesita dos elecciones: una **divergencia** para decidir qué identificar y un **agregador** para resumir cada clase. `gdl_info` encontró que la elección correcta la dicta el modelo de ruido (la "dualidad"). Esta sección le da a eso una forma categórica, a través de las álgebras de $\mathcal D$ y de Chentsov.

## 5.2 Evidencia empírica

**Modelos de ruido de `gdl_info`** (`src/features.py::add_noise`; convenciones en `REGISTRO.md`):

- **logit**: $x=\mathrm{softmax}(\log p+\sigma\varepsilon)$, $\varepsilon\sim N(0,I)$. Es gaussiano en coordenadas clr, centrado en $\mathrm{clr}(p)$: el ruido "$e$-plano" de `gdl_info`.
- **dirichlet**: $x\sim\mathrm{Dir}(p/\sigma^2)$, con $\mathbb E[x]=p$: "$m$-plano". Toca el borde del símplex.
- **additive**: $x=N\big(\max(p+\sigma(\varepsilon-\bar\varepsilon),10^{-3})\big)$: "$m$-plano" en el interior.

Resultados:

- **[gdl_info: H2, dualidad]**
  - Con $K$ oráculo, KL y Fisher–Rao superan a L2, con intervalo de confianza que excluye 0 para $\sigma\ge0.3$.
  - Ruido $m$-plano favorece el centroide aritmético y ruido $e$-plano el geométrico.
  - El centroide insesgado tiene error que tiende a 0 con $n$; el sesgado queda en un piso.
- **[gdl_info: H6.2, H6.6 corregido]** El exponente de fidelidad sigue al ruido. La re-verificación de H6.6 (`run_eps_noise.py`) mide el ancho de la ventana de $\varepsilon$ en la que se recupera el $K$ correcto, **sin $K$ oráculo**:

  | ruido | L2 | KL | más ancha |
  |---|---|---|---|
  | logit $\sigma=0.4$ | 4.5× | 7.1× | KL |
  | dirichlet $\sigma=0.15$ | 8.3× | 9.6× | KL |
  | additive $\sigma=0.06$ | 8.3× | 6.1× | L2 |
- **[gdl_info: H7.7; fila Real-transfer de REGISTRO]** El eje real es **el modelo de ruido**, no $d/K$ ni el sesgo: aditivo favorece L2, logit/dirichlet favorecen KL. En les_mis, logit $\sigma=0.3$: KL 1.00 contra L2 0.94; con ruido aditivo $\sigma=0.05$ gana L2.
- **[gdl_info: H7.6]** La dualidad transfiere a redes regulatorias reales.
- **[gdl_info: H7.8b]** **Ruido de atención multiplicativo.**
  - $\beta=0.77$ (por capa 0.70–0.88), en distilbert; bert 0.76, gpt2 0.62.
  - Referencias de calibración: null euclídeo $\approx0.00$; aditivo proyectado al símplex 0.21; ancla logit 0.90; umbral 0.55.
  - $\beta$ es la pendiente de $\log\mathrm{std}$ contra $\log\mathrm{media}$ de las entradas de una fila bajo ruido en los embeddings. Para esa pendiente, un ruido lognormal puro da 1 y uno de Poisson 0.5. $\beta=0.77$ queda entre ambos y por debajo del ancla logit.
  - Hasta el 2026-12-07 las fuentes daban como referencia $\beta=2$ (lognormal) y $\beta=1$ (Poisson), que son pendientes de la **varianza**; ya están corregidas (ver `bitacora.md`). La conclusión cualitativa no cambia.
- **[gdl_info: H7.8, tarea diagnóstica]** Para comparar filas crudas por vecinos gana **Bhattacharyya/Hellinger (≡ Fisher–Rao para ranking)**, por poco: 0.245 contra 0.232 de KL y 0.195 de L2 en la tarea "cabeza de origen" (azar: 0.014). En *downstream* real las geometrías empatan.
  - Hasta el 2026-12-08 las fuentes daban L2 0.053 y KL 0.014 (el azar) y leían "KL es patológica por soportes casi disjuntos". Era un artefacto de un bug de NumPy 1.26.4 con Python 3.14 (elisión de temporales); ya está corregido en las fuentes (ver `bitacora.md`).
- **[gdl_info: H7.8c]** Para agrupar cabezas por perfiles **agregados** gana **L2**: estabilidad 0.932, contra KL 0.797 y Fisher 0.763. Al promediar, el ruido se vuelve aditivo.
- **[gdl_info: H7.3]** Transporte óptimo: ganancia marginal sobre Fisher–Rao, y es el peor en el caso intercambiable.
- **Salvedad (auditoría):** en sintético, la dualidad es en buena parte un **diccionario de consistencia** (se recupera en la geometría que se inyectó). Los resultados reales (H7.6, H7.8) son menos circulares.

## 5.3 Puentes con CDL

- **Agregadores = álgebras de mónadas** (§2.7):
  - sumar es un álgebra de la mónada de multiconjuntos;
  - promediar es un álgebra de $\mathcal D$.

  Elegir la geometría es **elegir la estructura de álgebra sobre el mismo portador** $\Delta^\circ$. Los ganchos en CDL son la Obs. 2.7 y el App. D.
- **"Elegir la categoría"** [CDL §4] **y Chentsov** (§2.2): exigir invariancia bajo núcleos de Markov fija la métrica (Fisher) y la familia $\alpha$. El ruido elige el miembro, con la salvedad de P3.4 sobre qué quiere decir "apareado".
- **Homomorfismos**:
  - los núcleos de Markov son homomorfismos del álgebra $\xi_m$ (son lineales);
  - las actualizaciones bayesianas $p\mapsto N(p\odot\ell)$ y los *tilts* exponenciales son homomorfismos del álgebra $\xi_e$, porque $N\big(\prod_i N(p_i\odot\ell)^{w_i}\big)=N\big(\ell\odot\prod_ip_i^{w_i}\big)$ cuando $\sum_iw_i=1$.

## 5.4 Teoremas candidatos

**P3.1 (álgebras de $\mathcal D$ sobre el símplex abierto).** `[PROBADO-AQUÍ]`

(i) $\xi_m\big(\sum_iw_i\delta_{p_i}\big)=\sum_iw_ip_i$ y $\xi_e\big(\sum_iw_i\delta_{p_i}\big)=N\big(\prod_ip_i^{w_i}\big)$ son álgebras de Eilenberg–Moore de $\mathcal D$ sobre $\Delta^\circ$.

(ii) Para cada $a\ne0$, la **media escort**

$$\xi^{\rm esc}_a\big(\textstyle\sum_iw_i\delta_{p_i}\big)=N\Big(\big(\sum_iw_i\,N(p_i^{a})\big)^{1/a}\Big)$$

es un álgebra de $\mathcal D$ sobre $\Delta^\circ$. Además $\xi^{\rm esc}_1=\xi_m$, y $\xi^{\rm esc}_a\to\xi_e$ cuando $a\to0$.

(iii) Para $a\notin\{0,1\}$, la media de potencia normalizada $\xi^{\rm pot}_a\big(\sum w_i\delta_{p_i}\big)=N\big((\sum_iw_ip_i^{a})^{1/a}\big)$ (= `centroid_power` de `gdl_info`) cumple la ley de unidad pero **viola la ley de multiplicación**.

*Prueba.*

- (i) $\xi_m$ es el baricentro del convexo $\Delta^\circ$. $\xi_e$ es el baricentro transportado por la biyección $\iota:\Delta^\circ\to\mathbb R^d/\mathbb R\mathbf 1$, $p\mapsto[\log p]$. Transportar la estructura de un álgebra por una biyección da un álgebra. Concretamente: $N\big(\prod_j(c_j\prod_ip_{ji}^{v_{ji}})^{u_j}\big)=N\big(\prod_{j,i}p_{ji}^{u_jv_{ji}}\big)$, porque la normalización absorbe las constantes $c_j$.
- (ii) Es $\xi_m$ transportada por la biyección escort $\epsilon_a:\Delta^\circ\to\Delta^\circ$, $p\mapsto N(p^a)$, con inversa $q\mapsto N(q^{1/a})$: $\epsilon_a^{-1}\big(\sum_iw_i\epsilon_a(p_i)\big)=\xi^{\rm esc}_a(\cdot)$. El límite $a\to0$ sale de desarrollar $\log\sum_iw_iN(p_i^a)$ a primer orden en $a$: las constantes se van en la normalización y queda $\exp\sum_iw_i\log p_i$.
- (iii) La ley de unidad es $N((p^a)^{1/a})=p$. Para la de multiplicación, sean $x\ne y$, $s=\tfrac14x^a+\tfrac14y^a$, el promedio interno sin normalizar $m=(\tfrac12x^a+\tfrac12y^a)^{1/a}$ y $Z=\sum_im_i$.
  - Por la desigualdad de medias de potencia, coordenada a coordenada $m\le\tfrac12(x+y)$ si $a<1$ y $\ge$ si $a>1$, estricta donde $x_i\ne y_i$. Como $\sum\tfrac12(x+y)=1$, resulta $Z\ne1$.
  - Los dos lados de la ley para $\tfrac12\delta_{\tfrac12\delta_x+\tfrac12\delta_y}+\tfrac12\delta_r$ son $N\big((Z^{-a}s+\tfrac12r^a)^{1/a}\big)$ y $N\big((s+\tfrac12r^a)^{1/a}\big)$.
  - Son iguales sólo si $Z^{-a}s+\tfrac12r^a\propto s+\tfrac12r^a$. Con $Z^{-a}\ne1$, eso obliga a $r^a\propto s$. Cualquier $r$ con $r^a\not\propto s$ rompe la ley. $\square$

*Observaciones.*

- $\xi^{\rm esc}_a$ es $\xi^{\rm pot}_a$ con los pesos reponderados a $w_i/\sum_kp_{ik}^a$ (y renormalizados). La diferencia entre las dos es **cuándo** se normaliza: la escort normaliza cada término antes de promediar, la de `gdl_info` después.
- La biyección escort $p\mapsto N(p^a)$ es reescalar la temperatura por $1/a$. La media escort es "cambiar la temperatura, promediar probabilidades, deshacer el cambio".
- Las coordenadas escort son, creemos, las coordenadas afines duales de la geometría $q$ conformemente aplanada (Amari–Ohara 2011). No lo verificamos, y el resultado no depende de eso.
- Apéndice A: con $a\in\{0.75,0.5,-0.25,-1\}$, $\xi^{\rm pot}_a$ viola la ley por $1.8\cdot10^{-2}$ a $2.7\cdot10^{-1}$; $\xi^{\rm esc}_a$ la cumple a $\lesssim4\cdot10^{-16}$.

*Encaje en CDL.* Sobre el portador $\Delta^\circ$ hay muchas estructuras de álgebra de $\mathcal D$: toda biyección de $\Delta^\circ$ con un convexo transporta el baricentro. $\xi_m$ y $\xi_e$ son las de las dos coordenadas afines de la dualidad ($\eta$ y $\theta$), y la familia escort interpola entre ellas **dentro** de la categoría de álgebras. Quedan fuera las medias de potencia normalizadas, y no por el exponente sino por normalizar después de promediar.

*Antecedente.* `[CITAR Kolmogorov 1930; Nagumo 1930; Stone 1949; Świrszcz 1974]` El principio de la prueba es clásico. En una variable, que las medias "asociativas por bloques" (reemplazar un bloque de valores por su media no cambia la media total) sean exactamente las cuasi-aritméticas $\varphi^{-1}\big(\sum_iw_i\varphi(x_i)\big)$ es el teorema de Kolmogorov–Nagumo. En general, las álgebras de $\mathcal D$ son los espacios convexos, y los cancelativos se embeben en un espacio vectorial (Stone). La media escort es la cuasi-aritmética de generador $\epsilon_a$. Lo propio de P3.1 es esa instancia, el límite $a\to0$ y la prueba de que $\xi^{\rm pot}_a$ falla.

**P3.2 (coherencia: torres de cocientes y profundidad del *message passing*).** `[PROBADO-AQUÍ]`

Sea $\xi:\mathcal D(\Omega)\to\Omega$ un agregador.

(i) **Torres.** Sean $c_1$ una partición que refina a $c_2=h\circ c_1$, y pesos $w$. Sea $\pi^{(2\leftarrow1)}_\xi$ la agregación de las clases de $c_1$ con pesos $W_b$. Entonces

$$\pi^{(2)}_\xi=\pi^{(2\leftarrow1)}_\xi\circ\pi^{(1)}_\xi\ \text{ para todo }x,w\iff\xi\text{ cumple la ley de multiplicación de }\mathcal D.$$

(ii) **Profundidad.** Sea $M$ estocástica por filas (agregación ponderada sobre in-vecinos, con o sin el propio nodo) y $\mathrm{MP}_\xi(x)_v=\xi\big(\sum_uM_{vu}\delta_{x_u}\big)$. Entonces

$$\mathrm{MP}_\xi^t(x)_v=\xi\Big(\textstyle\sum_u(M^t)_{vu}\delta_{x_u}\Big)\ \text{ para todo }t,x,M\iff\xi\text{ cumple la ley de multiplicación}.$$

Es decir, $t$ rondas equivalen a una sola agregación sobre caminatas de $t$ pasos.

*Prueba.* ($\Leftarrow$) Es la ley de multiplicación; en (ii), por inducción en $t$. ($\Rightarrow$) Con pesos arbitrarios, una torre de dos niveles, o un grafo de tres capas $v\to u_j\to w_{ji}$, realiza cualquier mezcla anidada finita $\sum_ju_j\delta_{\sum_iv_{ji}\delta_{p_{ji}}}$. Los dos lados del enunciado son los dos lados de la ley. $\square$

*Observación.* La coherencia **no** implica la ley de unidad: un agregador constante $\xi\equiv p_0$ es coherente y no la cumple. Para tener un álgebra de Eilenberg–Moore, que es lo que usa P1.B, hay que pedir las dos leyes.

*Consecuencia para `gdl_info`.*

- **Dónde no se aplica.** La jerarquía $K(\varepsilon)$ de H7.2 no compone agregadores: usa *average linkage* sobre divergencias entre pares (`run_kepsilon.py`). P3.2(i) no se le aplica tal como está implementada.
- **Dónde sí.** En el *message passing* de H6.1. `run_alpha.py` llama a `messagepass(..., agg_centroid=power_centroid(a), n_rounds=T)`, que agrega en el vecindario cerrado con pesos iguales.
  - Con $\xi_m$ o $\xi_e$, $T$ rondas son una sola agregación sobre caminatas de $T$ pasos: la dinámica es una cadena de Markov en las coordenadas afines del álgebra.
  - Con las medias normalizadas que H6.1 encontró óptimas, no: cada ronda agrega una no linealidad, que por P3.6(ii) es una ganancia escalar por nodo. Son $a^*\approx-0.25$ (que es $\alpha=1.5$, más allá de $e$) y $a\approx0.75$ ($\alpha=-0.5$). En el Apéndice A la discrepancia tras dos rondas es $3.9\cdot10^{-3}$ y $1.0\cdot10^{-3}$.
  - Las medias escort con el mismo exponente sí son coherentes.

**Pregunta medible y barata** `[ABIERTO]`: ¿la ventaja de recuperación de $a^*\approx-0.25$ en H6.1 sobrevive al reemplazar $\xi^{\rm pot}_{a^*}$ por $\xi^{\rm esc}_{a^*}$ (coherente, mismo exponente)?

- Si sobrevive, importa el exponente y no la incoherencia.
- Si desaparece, la ventaja venía de la no linealidad entre rondas.

Es un cambio de una línea en `run_alpha.py`, porque `messagepass` acepta un centroide invocable.

**P3.6 (agregadores coherentes como recurrencias).** `[PROBADO-AQUÍ]` (la consecuencia (iii) es `[CITAR Grazzi et al. 2025; Merrill et al. 2024]`)

Sea la recurrencia de mezcla $h_t=\xi\big((1-\gamma_t)\delta_{h_{t-1}}+\gamma_t\delta_{x_t}\big)$ con $\gamma_t\in(0,1]$.

(i) Si $\xi=\varphi^{-1}\circ\xi_m\circ\mathcal D(\varphi)$ es un baricentro transportado ($\xi_m$, $\xi_e$, escort), en la carta $s=\varphi(h)$ la recurrencia es lineal con compuerta escalar: $s_t=(1-\gamma_t)s_{t-1}+\gamma_t\varphi(x_t)$. Se resuelve con un scan asociativo, y $h_T=\xi\big(\sum_tw_{T,t}\delta_{x_t}\big)$ con los pesos aplanados $w_{T,t}=\gamma_t\prod_{r>t}(1-\gamma_r)$.

(ii) Con $\xi^{\rm pot}_a$ (`centroid_power`) la recurrencia equivale exactamente a

$$u_t=(1-\gamma_t)\,u_{t-1}+\gamma_t\,\lVert u_{t-1}\rVert_{1/a}\,x_t^{a},\qquad h_t=N\big(u_t^{1/a}\big),\qquad\lVert u\rVert_{1/a}=\Big(\sum_iu_i^{1/a}\Big)^{a}.$$

Es lineal salvo una ganancia escalar, la norma del estado previo. Se puede paralelizar (por ejemplo con iteraciones de Newton tipo DEER, con Jacobiano diagonal más rango uno), pero no se aplana con pesos fijos.

(iii) En (i) el factor de transición es $1-\gamma_t\in[0,1)$: una recurrencia diagonal con autovalores no negativos, la clase de Mamba-2 o minGRU. Con precisión finita, esa clase no resuelve paridad (Grazzi et al.) ni, en general, seguimiento de estado (Merrill et al.).

*Prueba.* (i) Aplicar $\varphi$; los pesos aplanados salen de la ley de multiplicación por inducción (P3.2(ii) sobre una cadena). (ii) Si $h_{t-1}=N(u_{t-1}^{1/a})$, entonces $h_{t-1}^a=u_{t-1}/\lVert u_{t-1}\rVert_{1/a}$. Como $N$ absorbe escalares, $N\big(((1-\gamma)h_{t-1}^a+\gamma x^a)^{1/a}\big)=N\big(((1-\gamma)u_{t-1}+\gamma\lVert u_{t-1}\rVert_{1/a}x^a)^{1/a}\big)$. $\square$ (Apéndice A.)

*Lectura.*

- La ley de álgebra decide si la agregación **se aplana con pesos fijos**, no si es paralelizable.
- La coherencia que pide CDL, y que P3.2 liga a torres y profundidad, fuerza la clase de recurrencias que la literatura de 2024–2026 abandona para ganar expresividad (autovalores negativos, DeltaNet, DeltaProduct). **Coherencia algebraica y expresividad de estado tiran en direcciones opuestas.**
- En una capa de LM, una carta fija $\varphi$ queda absorbida por las proyecciones aprendidas de entrada y salida. La familia escort no da agregadores nuevos para LMs, y $\xi_e$ es el scan en espacio logarítmico que ya se usa (Heinsen 2023; minGRU, Feng et al. 2024). Lo que queda es un chequeo barato de caja negra (mezclas anidadas al azar) que detecta "normalizar antes de mezclar".

**P3.3 (la atención es $e$-afín en la consulta y $m$-afín en la fila).** `[PROBADO-AQUÍ]`

Con claves y valores fijos, sean $\mathrm{row}(q)=N(\exp(W_Kq))$ y $\mathrm{out}(\omega)=V^\top\omega$, con $\omega\in\Delta^\circ$ una fila de atención. Entonces:

- $\mathrm{row}\big(\sum_iw_iq_i\big)=\xi_e\big(\sum_iw_i\delta_{\mathrm{row}(q_i)}\big)$;
- $\mathrm{out}\big(\xi_m(\sum_iw_i\delta_{\omega_i})\big)=\sum_iw_i\,\mathrm{out}(\omega_i)$.

Una cabeza de atención es la composición de un homomorfismo hacia el álgebra $\xi_e$ (desde el espacio afín de consultas) con un homomorfismo desde el álgebra $\xi_m$. La escala $1/\sqrt{d_k}$ se absorbe en $W_K$.

*Consecuencias.*

1. **Ruido.** Una perturbación aditiva de los scores, $s\mapsto s+\zeta$, da $\omega\mapsto N(\omega\odot e^{\zeta})$: **ruido multiplicativo** en la fila. Si $\zeta$ es gaussiano e independiente de la fila, es exactamente el modelo logit ($e$-plano).
   - Esto es consistente con H7.8b, que mide ruido multiplicativo, aunque no $e$-plano puro ($\beta=0.77$ contra 0.90 del ancla logit).
   - Esa diferencia no la explica P3.3. Candidatos: varianza de $\zeta$ dependiente de la entrada, correlaciones entre entradas, normalizaciones de capa.
2. **Promediar filas.** Promediar filas entre cabezas que comparten $V$ conmuta con el cálculo de la salida **sólo** con $\xi_m$. Es la sutileza de H8.2 ("los values no son distribuciones"), ahora precisa: la agregación de values es $m$-lineal en la fila.
3. **Dos roles.**
   - **Agregar para calcular**: $\xi_m$, que conmuta con $V^\top$.
   - **Comparar**: depende del objeto. Para filas crudas, Bhattacharyya/Hellinger, apenas por delante de KL (tarea diagnóstica de H7.8). Para perfiles agregados de cabezas, L2 (H7.8c).

**P3.4 (la invariancia fija la familia; el ruido elige el miembro).** `[CITAR Chentsov + Banerjee + Amari 2009]` `[PUENTE gdl_info]`

1. Bajo invariancia de Markov: métrica $\propto F$, 3-tensor $\propto T$, conexiones de la familia $\alpha$ (Chentsov).
2. La única divergencia que es a la vez $f$ y Bregman sobre el símplex es KL, en sus dos sentidos (Amari 2009).
3. Para ruido de familia exponencial con estadístico suficiente $t$, la divergencia apareada es la de Bregman del dual del cumulante en $\eta=\mathbb E[t]$, y el centroide apareado es el promedio de los $t(x_i)$ (Banerjee).

**Lo que no dice**: que eso coincida con el "apareado" de `gdl_info`. `gdl_info` usa un criterio de **consistencia**: el centroide insesgado en las coordenadas donde el ruido está centrado. $\mathbb E[x]=p$ lleva a $\xi_m$, y $\mathbb E[\mathrm{clr}\,x]=\mathrm{clr}\,p$ lleva a $\xi_e$ (`src/structural.py::MATCHED`). Por modelo de ruido:

| Ruido | $t(x)$ | Banerjee: divergencia; centroide | `gdl_info`: centroide |
|---|---|---|---|
| logit (gaussiano en clr) | $\mathrm{clr}\,x$ | Aitchison al cuadrado (L2 en clr); $\xi_e$ | $\xi_e$ (coincide) |
| dirichlet $\mathrm{Dir}(p/\sigma^2)$ | $\log x$ | Bregman de la Dirichlet; $\xi_e$, **sesgado** para $p$ | $\xi_m$ (insesgado): **no coincide** |
| muestreo categórico / multinomial | $x$ | KL; $\xi_m$ | (no se usó) |
| additive (truncado) | no es familia exponencial | --- | $\xi_m$ |

Apéndice A: con $p=(0.5,0.3,0.2)$ y $\sigma=0.3$, $\xi_m$ da $(0.500,0.300,0.200)$. El centroide de Banerjee da $(0.524,0.295,0.181)$, que es su límite poblacional $N(\exp\psi(p/\sigma^2))$.

Dos predicciones falsables salen de acá `[ABIERTO]`:

- con ruido logit, la distancia de Aitchison debería igualar o superar a KL (`gdl_info` nunca la probó).
  - *Primer test real (8-dic, E1 de §10.6), negativo.* El ruido entre semillas de Pythia-160m sobre las distribuciones de siguiente token **es** gaussiano en log-cocientes sobre los tokens con probabilidad apreciable, así que el modelo logit vale. Pero para distinguir arquitecturas de semillas, Aitchison no le gana a JS: sobre el vocabulario completo falla (pone a las arquitecturas más cerca que las semillas, por ~1 900 tokens nunca vistos que difieren entre suites de semillas), y restringido y ponderado pierde a nivel de par. KL, Hellinger y JS dan lo mismo.
- con ruido dirichlet, el centroide de Banerjee debería clasificar mejor y estimar peor que $\xi_m$.

*Encaje en CDL.* Es la versión info-geométrica de [CDL §4]. La categoría (núcleos de Markov) fija la geometría salvo escala y $\alpha$; los datos eligen el miembro. Qué miembro depende del criterio (verosimilitud o insesgadez), y para el ruido dirichlet los dos criterios eligen **álgebras distintas** sobre el mismo portador.

**P3.5 (= T3 de `teoremas-candidatos.md`).** `[REFINAR]`

T3 tiene dos afirmaciones distintas, que conviene no mezclar:

- **Centroide (sesgo de piso).** Con ruido $e$-plano, el centroide $e$ es insesgado, y el $m$ tiene un sesgo de piso que no decae con el tamaño de la clase. A segundo orden en la dispersión, la diferencia entre los dos centroides es
  $$\xi_e(\mu)-\xi_m(\mu)=-\tfrac12\sum_iw_i\,T(d_i,d_i,\cdot)^\sharp+O(\lvert d\rvert^3),\qquad d_i=p_i-\xi_m(\mu),$$
  con $^\sharp$ el índice subido por $F$. En coordenadas, $T(d,d,\cdot)^\sharp=d^2/p-p\sum_kd_k^2/p_k$. [PROBADO-AQUÍ: cálculo directo; Apéndice A.]
- **Divergencia (eficiencia).** Usar una divergencia no apareada para discriminar clases cuesta eficiencia a primer orden $\propto\langle T,u\otimes u\otimes\delta\rangle$, con $u$ la dirección entre clases y $\delta$ la del desajuste. Se anula para todo desajuste sii $T\equiv0$. Enunciado y esbozo en `teoremas-candidatos.md` §5. [ABIERTO]

*Encaje en CDL.* $\xi_e$ y $\xi_m$ son dos álgebras sobre el mismo portador, y la identidad no es un homomorfismo entre ellas. El defecto de ese cuadrado ($\xi_e$ contra $\xi_m$ sobre la misma medida) es, a segundo orden, la contracción de $T$ de arriba. Es un costo de laxitud del mismo tipo que P1.C, ahora entre dos álgebras.

## 5.5 Usos (incluidos LLMs)

- **Ensembles y destilación** (P1.1, P1.1c, P3.1). Promediar probabilidades ($\xi_m$) es lo correcto para KL directa / entropía cruzada. Promediar logits, o sea producto de expertos ($\xi_e$), es lo correcto para KL inversa. Una torre de ensembles anidados es coherente con $\xi_m$, $\xi_e$ o cualquier media escort, pero no con medias de potencia normalizadas (P3.2).
- **Temperatura**: $N(p^{1/\tau})$ recorre la $e$-geodésica que pasa por $p$ y la uniforme: $\tau>1$ va hacia la uniforme y $\tau<1$ hacia los modos. Es la biyección escort $\epsilon_{1/\tau}$ de P3.1. Calibrar por temperatura es moverse sobre una $e$-geodésica.
- **Interpretabilidad**: *attention rollout* y los promedios de cabezas deberían usar $\xi_m$ si quieren ser consistentes con la salida (P3.3). Para comparar filas crudas, Hellinger (tarea diagnóstica de H7.8); para perfiles agregados, L2 (H7.8c).
- **Evaluación de robustez**: el ruido aditivo en los scores aparece multiplicativo en las filas (P3.3), y H7.8b lo mide así ($\beta=0.77$, no $e$-plano puro). Las métricas de sensibilidad sobre filas de atención deberían usar una geometría multiplicativa (KL, Hellinger, Aitchison), no L2.

---

# 6. Punto 4 --- La reducción también puede estar en el transporte

## 6.1 Contexto

En HilbNets el espacio de búsqueda incluye la **conexión**. Restringir la clase de transportes $\mathcal C\subseteq O(d)$ reduce parámetros con un precio que el paper mide como una **distancia de proyección**. En la Tabla 1, el piso de error es la distancia de Frobenius al cuadrado del transporte verdadero a la clase, normalizada por $d$ y promediada sobre aristas.

Es la misma estructura que within en §3: espacio restringido, y el precio es una distancia de proyección. La geometría de la información sugiere **medir ese precio en la métrica natural de la fibra** y da clases de transporte con sentido para fibras de distribuciones.

## 6.2 Evidencia

- **[HilbNets §6]**
  - Tabla 1: el piso de cada clase restringida coincide con su proyección analítica dentro del 0.05 %.
  - Tabla 2: la circulante usa $\approx1/10$ de los parámetros totales ($\approx1/20$ por arista en los transportes) y es competitiva. En METR-LA, horizonte 12, el MAE es 4.059 (circulante) contra 3.938 (libre) y 4.608 (identidad).
- **`gdl_info` no tiene evidencia directa.** Indirecta: H7.3 (el transporte óptimo aporta poco sobre Fisher–Rao) y H7.8 (Hellinger para filas crudas, en la tarea diagnóstica).

## 6.3 Puentes con CDL

- **Un haz celular es un funtor** del poset de incidencia del grafo (vértice ≤ arista) a $\mathbf{Vect}$, o a $\mathbf{Hilb}_{\mathbb R}$ en el caso de Hilbert [HilbNets Obs. 8–9; Curry 2014; Hansen–Ghrist 2019]. La Def. 3 de HilbNets es una instancia, y los morfismos de haces son transformaciones naturales. Así que los haces se expresan en lenguaje categórico. Pero CDL no trata haces, y conectarlos con las álgebras de mónadas es trabajo por hacer [nuestro].
- **La equivarianza gauge es una simetría de la conexión** [HilbNets App. C.1.2]. Por esa vía, la equivarianza de CDL llega a los haces.
- **Fibraciones y haces.** La pregunta D1 de `gdl_info` (consolidado §9: "fibraciones → haces", la generalización a *cellular sheaves*) tiene respuesta exacta: una partición equitativa más un haz con datos constantes por clase dan un Laplaciano reducido sobre la base (P4.1).
- **Representaciones $\alpha$ como secciones** (§2.9). Los transportes en $O(d)$ preservan la esfera unidad, donde vive $\sqrt p$. Los únicos que además llevan el ortante positivo en sí mismo son las **permutaciones**: una matriz ortogonal con entradas no negativas es una permutación.
- **La Ec. (15) de HilbNets con núcleo de Bhattacharyya.** En la App. D, los transportes se eligen maximizando $\sum_q\mathcal K(\tau S_{i,q},S_{j,q})$ sobre $\tau\in\mathcal C$. Tomamos fibras en representación $\sqrt p$ y núcleo lineal, que es Bhattacharyya cuando $\tau$ lleva raíces de distribuciones en raíces de distribuciones (por ejemplo, permutaciones):
  - para $\mathcal C=O(d)$ queda **Procrustes ortogonal**: $\tau^*=UV^\top$ con $\sum_q\sqrt{p_{j,q}}\sqrt{p_{i,q}}^{\top}=USV^\top$;
  - para permutaciones queda una **asignación lineal**.

  Ojo con el sentido: así escrita, $\tau$ lleva la fibra de $x_i$ a la de $x_j$. Pero el paper llama al maximizador $P_{x_j\to x_i}$, y en la Ec. (8) $P_{j\to i}$ actúa sobre $s_j$. Para usarlo ahí hay que tomar $\tau^{*\top}$.

## 6.4 Teoremas candidatos

**P4.1 (compresión exacta de HilbNets por particiones equitativas).** `[PROBADO-AQUÍ en dimensión finita]`

Sea $G$ no dirigido y $c$ una partición equitativa: cada nodo de la clase $b$ tiene exactamente $m_{bb'}$ vecinos en la clase $b'$. Sea un haz de red sobre $G$ con tallos $\mathbb R^d$ y Laplaciano como en la Ec. (8), con datos **constantes por clase**:

- $k_{vu}=\bar k_{c(v)c(u)}$, con $\bar k$ simétrica;
- $P_{u\to v}=Q_{c(u)\to c(v)}$ ortogonales, con $Q_{b'\to b}=Q_{b\to b'}^\top$.

Si hay aristas dentro de una clase ($m_{bb}>0$), esto obliga a $Q_{b\to b}$ a ser una **involución ortogonal simétrica** ($Q=Q^\top=Q^{-1}$; por ejemplo, la identidad o una reflexión). Una rotación constante dentro de una clase rompe la simetría de $\Delta_G$.

Se define

$$(\Delta_B)_{bb'}=\delta_{bb'}\Big(\sum_{b''}m_{bb''}\bar k_{bb''}\Big)I_d-m_{bb'}\bar k_{bb'}Q_{b'\to b}.$$

Entonces:

1. $\Delta_Gc^*=c^*\Delta_B$.
2. $\Delta_B$ es autoadjunto para $\langle y,y'\rangle_n=\sum_bn_b\langle y_b,y'_b\rangle$, con $n_b=|c^{-1}(b)|$.
3. $g(\Delta_G)c^*=c^*g(\Delta_B)$ para toda $g$ de Borel acotada.
4. Para toda $(n,d)$-HilbNet $\Omega$ [Def. 5] con no linealidad coordenada a coordenada, $\Omega_G(c^*s)=c^*\Omega_B(s)$, con el **mismo banco de filtros**.

*Prueba.*

- (1) $(\Delta_Gc^*y)_v=\sum_{u\sim v}\bar k_{c(v)c(u)}(y_{c(v)}-Q_{c(u)\to c(v)}y_{c(u)})=\sum_{b'}m_{c(v)b'}\bar k_{c(v)b'}(y_{c(v)}-Q_{b'\to c(v)}y_{b'})=(\Delta_By)_{c(v)}$.
- (2) $c^*$ es una isometría de $(C^0(B),\langle,\rangle_n)$ sobre $\mathrm{im}\,c^*$. Ese subespacio es invariante bajo el autoadjunto $\Delta_G$, y por lo tanto reductor. Entonces $\Delta_B$ es unitariamente equivalente a la restricción de $\Delta_G$, y es autoadjunto.
- (3) El cálculo funcional conmuta con equivalencias unitarias y con restricciones a subespacios reductores.
- (4) $\sigma$ coordenada a coordenada conmuta con $c^*$, que copia vectores. $\square$

$\Delta_B$ **no** es de la forma no ponderada de la Ec. (8). Es el Laplaciano de un haz ponderado sobre la base, con:

- pesos de vértice $n_b$;
- pesos de arista $n_bm_{bb'}\bar k_{bb'}$, simétricos porque $n_bm_{bb'}=n_{b'}m_{b'b}$;
- lazos, con mapas de restricción $I$ y $Q_{b\to b}$, para las aristas internas.

*Encaje en CDL.* $c^*$ es un homomorfismo de módulos sobre $\mathbb R[t]$ (los filtros polinomiales de la Ec. 10 de HilbNets son esa acción) y, más en general, sobre el álgebra de funciones de Borel acotadas. Es P1.A extendido a haces, y responde por la afirmativa la versión exacta de D1.

*Límite:* en HilbNets los pesos vienen de la geometría muestreada, $k_{ij}=e^{-d^2/4t}$, y no serán constantes por clase. La versión útil es la suave: P1.2 más perturbación de operadores (P4.3).

**P4.2 (transportes de permutación: positividad y masa).** `[PROBADO-AQUÍ]`

Si todos los transportes $P_{u\to v}$ son permutaciones y $k\ge0$ es simétrica, entonces:

1. $-\Delta$ es Metzler, así que $e^{-t\Delta}\ge0$ entrada a entrada para $t\ge0$.
2. $\mathbf 1^\top e^{-t\Delta}=\mathbf 1^\top$: la masa global se conserva, porque $\mathbf 1^\top P=\mathbf 1^\top$ y $k$ es simétrica.
3. $\Delta$ es el Laplaciano del grafo **cubriente** de $d$ hojas sobre $V\times[d]$.
4. **La masa se conserva nodo a nodo.** Sea $S=I_n\otimes\mathbf 1^\top$ (suma de cada tallo). Entonces $S\Delta=L\,S$, con $L$ el Laplaciano escalar ponderado por $k$, y por lo tanto $Se^{-t\Delta}=e^{-tL}S$. Como $L\mathbf 1=0$, si cada nodo empieza con masa 1 la conserva para todo $t$.

   Más aún, cada bloque es $[e^{-t\Delta}]_{vu}=[e^{-tL}]_{vu}\,K_{vu}$, con $K_{vu}$ estocástica por columnas. La difusión es entonces, nodo a nodo, una mezcla convexa de transformaciones de Markov de las entradas: una capa de Markov, sin renormalizar.

*Prueba.* (1)–(3) son directas. (4): $S\Delta=LS$ porque $\mathbf 1^\top P=\mathbf 1^\top$ en cada bloque. La factorización de los bloques sale de (1) y de que las columnas de cada bloque suman $[e^{-tL}]_{vu}$. $\square$

*Consecuencia.* Difundir distribuciones en la representación $\alpha=-1$ con transportes de permutación es un paseo al azar de tiempo continuo en el cubriente, y conserva la normalización nodo a nodo. Con $O(d)$ general se pierde la positividad.

*Encaje en CDL.* $e^{-t\Delta}$ es un núcleo de Markov sobre $V\times[d]$, es decir, un morfismo de la categoría de Kleisli de $\mathcal D$, que preserva las configuraciones "una distribución por nodo". Por eso le valen las herramientas de P1.2 (DPI, convexidad conjunta) y el enriquecimiento de Hellinger.

**P4.3 (costo de restringir la clase de transporte).** `[ESPECIALIZAR técnicas de estabilidad de GNNs, Gama–Bruna–Ribeiro 2020]`

Sean dos haces con los mismos $k$ y transportes que cumplen $P_{i\to j}=P_{j\to i}^\top$.

- **Norma de operador.** Por el test de Schur, $\lVert\Delta_{\mathcal F}-\Delta_{\mathcal F'}\rVert_{op}\le\max_i\sum_jk_{ij}\lVert P_{j\to i}-P'_{j\to i}\rVert_{op}$. Para filtros polinomiales $g(\lambda)=\sum_{q\le K_f}h_q\lambda^q$, $\lVert g(\Delta)-g(\Delta')\rVert_{op}\le\sum_q|h_q|\,q\,\Lambda^{q-1}\lVert\Delta-\Delta'\rVert_{op}$, con $\Lambda=\max(\lVert\Delta\rVert,\lVert\Delta'\rVert)$. Para la red completa, se acumula capa a capa con la constante de Lipschitz de $\sigma$.
- **Relación con la Tabla 1.** La Tabla 1 reporta un **promedio** sobre aristas. La cota de Schur necesita un **máximo** por nodo, ponderado, de distancias en norma de operador, y un promedio no lo acota.
- **Norma de Frobenius** [nuestro]. Como la diagonal coincide, $\lVert\Delta-\Delta'\rVert_F^2=\sum_{i\ne j}k_{ij}^2\lVert P_{j\to i}-P'_{j\to i}\rVert_F^2$ exactamente. Es una suma ponderada por $k^2\le1$ de las cantidades que promedia la Tabla 1, así que $\lVert\Delta-\Delta'\rVert_F^2\le2|E|\,d\cdot(\text{piso de la Tabla 1})$.
  - Para $A,B$ simétricas y $f$ $L$-Lipschitz, $\lVert f(A)-f(B)\rVert_F\le L\lVert A-B\rVert_F$. Prueba: con $A=\sum\lambda_iP_i$ y $B=\sum\mu_jQ_j$, $\lVert f(A)-f(B)\rVert_F^2=\sum_{ij}|f(\lambda_i)-f(\mu_j)|^2\lVert P_iQ_j\rVert_F^2$.
  - En Frobenius, el piso de la Tabla 1 **sí** da una cota de salida para toda $g$ Lipschitz, no sólo polinomial. Crece con $|E|$.

*Encaje en CDL.* Restringir la clase de transporte es una 2-celda de $\mathbf{Para}$: los parámetros de la clase restringida se reparametrizan, por inclusión, en los de $O(d)^{E}$. El piso de la Tabla 1 es su costo en la geometría de Frobenius, y P4.3 lo propaga a la salida. Es el análogo, en el transporte, del costo de una 2-celda de §4.3.

*Refinamiento info-geométrico* `[ABIERTO]`: medir el desajuste en la divergencia de la fibra (por ejemplo, Hellinger entre $\sqrt p$ transportadas) en lugar de Frobenius.

**P4.4 (convergencia de la difusión de haz en representación $\alpha$).** `[ESPECIALIZAR / ABIERTO]`

La parte lineal (difundir $\ell_\alpha(p)$ con transportes unitarios) es un caso del Teo. 1 de HilbNets, la convergencia del Laplaciano de haz. Los resultados para la arquitectura (Teo. 2, Cor. 2.1–2.2) exigen un fibrado **estrictamente infinito-dimensional**:

- con distribuciones sobre un alfabeto finito (filas de atención) las fibras son finitas, y sólo aplica el Teo. 1;
- con densidades sobre un espacio continuo ($\sqrt p\in L^2$) sí aplica el marco infinito-dimensional.

Requisitos:

- la sección $\ell_\alpha(p)$ es $C^3$ (Teo. 1A) o $C^4$ (Teo. 1B, Teo. 2);
- la renormalización se trata como no linealidad por fibra, y tiene que ser Lipschitz en la norma de la fibra **globalmente**, no sólo lejos de 0.

Obstáculos:

- la positividad bajo $O(d)$: sólo las permutaciones la preservan (§6.3);
- con $\alpha=-1$ y permutaciones no hace falta renormalizar, porque la masa por nodo se conserva (P4.2, ítem 4); para $\alpha\ne-1$ sí (con $\alpha=0$ la norma $\ell^2$ por nodo no se conserva), y la renormalización no es globalmente Lipschitz cerca de 0;
- las hipótesis del paper (variedad cerrada, muestreo uniforme).

*Encaje en CDL.* No tiene encaje propio todavía `[ABIERTO]`. Si P4.4 valiera, daría el límite continuo de las capas de Markov de P1.2 y P4.2; no lo formulamos como enunciado categórico.

## 6.5 Usos

- **Atención como transporte.** En [HilbNets App. B] las fibras son las representaciones del *residual stream* en cada posición, y la atención es el transporte.
  - **Variante nuestra** [nuestro]: tomar como fibras las **filas de atención** (distribuciones). La clase restringida natural serían los **corrimientos cíclicos**, que son a la vez circulantes y permutaciones, y se relacionan con la codificación posicional relativa.
  - Ojo: la parametrización circulante de HilbNets fija la fase de Nyquist ($\lambda_{T/2}=1$ para ventana par, Ec. 45). Eso excluye los corrimientos impares (determinante $-1$) en su ventana de 12 pasos. Para reusar su clase hay que liberar esa fase.
  - La holonomía alrededor de un ciclo es un corrimiento neto: un diagnóstico de cabezas. Se relaciona con H8.4, que plantea transporte paralelo de Amari entre capas sobre M2, pero es otra cosa y requiere una avenida nueva.
  - Por P4.2 ese transporte conserva positividad y masa por nodo.
  - Es hipótesis, no resultado.
- **Transportes alineados por núcleo** (Ec. 15) con Bhattacharyya, para señales de distribuciones sobre grafos: perfiles de expresión en las redes regulatorias de H7.6 o distribuciones de tokens.
- **Compresión exacta o suave de redes de haces** (P4.1) antes de entrenar, comparada con *quasi-stable coloring*.
- **Clustering espectral de haces** [HilbNets App. B] para detectar fibras suaves y **elegir $K$ por salto espectral** (*eigengap*). Ataca el problema abierto de H7.2.

---

# 7. Mapa: cómo encaja todo en CDL

| ID | Enunciado corto | Objeto de CDL | Estado | Relación |
|---|---|---|---|---|
| P1.A | sincronía exacta = homomorfismo | álgebras de $\mathbb N\times-$; cuadrado estricto en $\mathbf{Para}$ | PROBADO-AQUÍ | Velarde Teo. 3 |
| P1.1 | Pitágoras del cociente; piso $\ge W\cdot I(V;Y\mid C)$ | idempotente partido $(c^*,\pi_\xi)$; laxitud uniforme | CITAR + PROBADO-AQUÍ | T1 |
| P1.2 | cuadrado laxo en Hellinger | Kleisli de $\mathcal D$; enriquecimiento de Lawvere | PROBADO-AQUÍ (Markov) / REFINAR (T4) | T4 |
| P1.3 | curva de reducción | funcional monótono en el retículo de particiones | ESPECIALIZAR | T6 |
| P2.1 | naturalidad laxa del gradiente natural | celda de laxitud canónica $\Pi_F$ | PROBADO-AQUÍ | H8.1 |
| P2.2 | costo de una 2-celda; corrección por $T$ | costo de 2-celdas | CITAR + REFINAR | T3, H8.3 (M2) |
| P2.3 | atar = promedio con pesos de Fisher | comonoide del Teo. G.10 con costo | PROBADO-AQUÍ (bloque-diag.) | GQA, Fisher merging |
| P2.4 | cociente por simetrías de parámetros | 2-celdas invertibles de costo cero | CITAR | LoRA |
| P2.5 | composición de costos | ¿funtor laxo? | ABIERTO | --- |
| P3.1 | álgebras $\xi_m$, $\xi_e$, escort; $\xi^{\rm pot}_a$ no | álgebras de Eilenberg–Moore de $\mathcal D$ | PROBADO-AQUÍ (caso de Kolmogorov–Nagumo) | dualidad, H6.1 |
| P3.2 | coherencia (torres, profundidad) $\iff$ ley de multiplicación | ley de multiplicación de $\mathcal D$ | PROBADO-AQUÍ | H6.1 (*message passing*) |
| P3.3 | atención: $e$-afín ∘ $m$-afín | homomorfismos de álgebras | PROBADO-AQUÍ | H7.8b, H8.2 |
| P3.4 | invariancia fija la familia; dos criterios de "apareado" | "elegir la categoría"; dos álgebras para dirichlet | CITAR + PUENTE | T3, dualidad |
| P3.6 | agregadores coherentes = recurrencias lineales con compuerta en una carta; sin *state tracking* | ley de multiplicación como recurrencia | PROBADO-AQUÍ + CITAR | leyes de estado (§10.5) |
| P3.5 | sesgo de piso $\propto T$; eficiencia $\propto T$ | defecto de la identidad entre $\xi_m$ y $\xi_e$ | PROBADO-AQUÍ (sesgo) / ABIERTO (eficiencia) | T3 |
| P4.1 | compresión exacta de HilbNets | homomorfismo de módulos sobre $\mathbb R[t]$ y Borel | PROBADO-AQUÍ | D1 |
| P4.2 | permutaciones: positividad, masa por nodo | Kleisli de $\mathcal D$ en el cubriente | PROBADO-AQUÍ | §6.5 |
| P4.3 | costo de restringir transporte | 2-celda de restricción de clase | ESPECIALIZAR + [nuestro] (Frobenius) | Tabla 1 de HilbNets |
| P4.4 | convergencia en representación $\alpha$ | sin encaje todavía | ESPECIALIZAR / ABIERTO | --- |
| P5.1 | softmax es Lipschitz en Hellinger | pieza de T4 para atención | PROBADO-AQUÍ | T4 |
| P5.2 | funtorialidad laxa del costo métrico | funtor laxo con reindexación | PROBADO-AQUÍ | P2.5 |
| P5.3 | la esfera es el embedding de Hellinger | --- | CITAR | parámetros módulo escala |
| P5.4 | salida = baricentro $e$ de las neuronas | homomorfismo desde el álgebra libre $\mathcal D(\Theta)$ | PROBADO-AQUÍ | P3.3, H8.3 |
| P5.5 | Fisher de una mezcla de expertos, dominada | DPI en el Kleisli de $\mathcal D$ | CITAR | MoE |
| P5.6 | Wasserstein–Fisher–Rao como costo del comonoide | comonoide del Teo. G.10 | ABIERTO | HilbNets (Otto) |

**Lectura del mapa.** Lo **demostrado** es elemental, y su valor es organizar: muestra que las piezas de `gdl_info` son álgebras, homomorfismos y 2-celdas con costo. Lo que tiene **contenido nuevo posible** es esto:

- P1.2 más allá de capas de Markov (es T4);
- P2.2 como diagnóstico empírico (H8.3 en M2; su análogo en M1);
- P2.5, la composición de costos de 2-celdas: la vertical queda resuelta con costos métricos (P5.2); la horizontal tiene su término cruzado de Fisher medido en un piloto sin entrenar (§10.6), falta después de destilar;
- P3.2 ↔ H6.1: el experimento escort contra normalizada, barato y con dos resultados interpretables;
- P3.4: Banerjee contra insesgadez, con dos predicciones falsables (Aitchison con ruido logit, ya con un primer test negativo en §10.6; centroide de Banerjee con dirichlet);
- P3.5, la parte de eficiencia (T3);
- P4.3 refinado a la divergencia de la fibra, y P4.4;
- la línea de parámetros como medidas (§10.2–10.3), con la conjetura P5.6;
- el término de interacción horizontal en pipelines de sustitución anclados a un modelo entrenado (P2.5, §10.5–10.6): de lo que el marco ofrece a la búsqueda de arquitecturas, es lo único que sobrevivió a los pilotos.

§10 dice cómo atacar cada uno.

---

# 8. Usos en entrenamiento de LLMs (resumen)

Estado: **práctica existente** (ya se hace), **hipótesis** (propuesta sin experimento), **por correr** (experimento definido en `gdl_info`), **lectura** (reinterpretación sin predicción nueva).

| Uso | Apoyo | Qué cambiaría | Cómo testearlo con la infraestructura existente | Estado |
|---|---|---|---|---|
| Piso de pérdida de compresiones (KV, *token merging*, estado) | P1.1b | fusionar minimizando within-KL del maestro | distilbert/gpt2: agrupar estados, comparar el aumento de entropía cruzada con la estimación de $W\cdot I(V;Y\mid C)$ | hipótesis |
| Destilación hacia un cociente | P1.1a, c | blanco $\xi_m$ (KL directa) o $\xi_e$ (KL inversa) | sintético + gpt2 chico | lectura |
| Poda de cabezas con Fisher + $\lVert T\rVert$ | P2.2 | score de 2º orden y alerta cúbica | H8.1/H8.3, `run_attn_prune.py` | por correr |
| MHA→GQA por agrupamiento y fusión de Fisher | P2.3, P1.1 | grupos por Fisher o fibras; $u^*$ de Fisher | gpt2: agrupamiento adyacente + promedio contra Fisher | hipótesis; revisar literatura |
| Fusión de modelos y checkpoints | P2.3 | Fisher merging como costo de atar | --- | práctica existente (Matena–Raffel) |
| LoRA / bajo rango | P2.1, P2.4 | gradiente natural = $F$-proyección (fuera de $B=0$); simetría $GL(r)$ | experimento chico | lectura |
| Optimizadores con pesos atados | P2.1 | proyección $F$-ortogonal, no euclídea | --- | lectura |
| Cuantización | P2.2 | costo de 2º orden más alerta cúbica | --- | práctica existente (GPTQ/OBS) |
| Aprendizaje continuo | P2.2, P2.3 | EWC como costo cuadrático de Fisher | --- | práctica existente (EWC) |
| Ensembles (probabilidades contra logits) | P3.1, P3.2, P1.1c | elegir según la pérdida; torres coherentes con $\xi_m$, $\xi_e$ o escort | --- | lectura |
| Temperatura | P3.1 (escort) | calibrar = moverse sobre una $e$-geodésica | --- | lectura |
| Interpretabilidad (*rollout*, promedios de cabezas) | P3.3, H7.8 | agregar con $\xi_m$; comparar filas con Hellinger | distilbert: rollout con $\xi_m$ contra otros promedios | hipótesis |
| Robustez de filas de atención | P3.3, H7.8b | métricas multiplicativas, no L2 | perturbar embeddings y comparar métricas | hipótesis |
| Atención como transporte | P4.2, HilbNets B | corrimientos cíclicos; holonomía | avenida nueva (relacionada con H8.4) | hipótesis |

---

# 9. Límites y riesgos

1. **Nada de esto está en los dos papers.** CDL no menciona fibraciones ni costos; HilbNets no menciona cocientes. Los puentes son nuestros.
2. **Riesgo de "re-etiquetado".** Varios enunciados son elementales (P1.A, P1.1, P2.1, P2.3, P3.1, P3.3, P4.1, P4.2) o conocidos (P2.4, P3.4). Su valor depende de que **produzcan** algo testeable o un teorema no trivial. Los candidatos a eso están en §7 (lectura del mapa). Si ninguno rinde, la nota es sólo un glosario. La revisión del 8-dic encontró más antecedentes directos: P3.1 es un caso de Kolmogorov–Nagumo; P5.2 es la desigualdad triangular; la fusión de neuronas de §10.2 tiene arte previo (OT fusion, ZipIt!, Model Folding); y el costo anclado de P2.5 y P5.2 es el método de Puzzle. Los pilotos del 8-dic (§10.6) agregan: la cota telescópica de P5.2 es la desigualdad triangular y no sirve para elegir; Hellinger contra KL es un exponente; el término cruzado de Fisher de P2.5 es la técnica de CLADO; y la interacción local entre bloques está en SLEB.
3. **KL no es una métrica.** El enriquecimiento de Lawvere requiere Hellinger, Fisher–Rao o variación total. La aditividad de KL existe sólo para proyecciones (Pitágoras), y no hay una teoría de 2-celdas "con costo KL" que componga en general.
4. **M1 contra M2.** §4 vive en parámetros; §3, §5 y §6 en features y filas. Transferir hallazgos de M2 a M1 requiere un argumento que no está.
5. **Circularidad sintética** (auditoría): la dualidad en sintético es un diccionario de consistencia. La evidencia que pesa es la real (H7.6, H7.8), y en *downstream* real las geometrías empatan.
6. **Dos sentidos de "apareado"** (P3.4). Los resultados de `gdl_info` usan insesgadez; la teoría de Banerjee usa verosimilitud. Para el ruido dirichlet no coinciden, así que citar Banerjee como fundamento de la dualidad de `gdl_info` es inexacto.
7. **Usos en LLMs sin testear.** GQA y la fusión de cabezas tienen literatura posterior que no revisamos. La poda por fibras fue sólo direccional ($p=0.10$).
8. **Hipótesis de HilbNets** (variedad cerrada, muestreo uniforme, fibrado infinito-dimensional para la arquitectura) y **datos constantes por clase** (P4.1): poco realistas. La versión suave es la que importa y está abierta.

---

# 10. Direcciones futuras

Esta sección dice cómo atacar los candidatos a contenido nuevo de §7, y propone una línea más: tratar los parámetros como distribuciones. Todo es [nuestro] salvo cita. Los enunciados nuevos se numeran P5.x.

## 10.1 Las cinco direcciones, de la más barata a la más cara

**1. Escort contra `centroid_power` (P3.2; unas horas).** Es cambiar una línea en `run_alpha.py` y correr la misma grilla de H6.1.

- Si la ventaja de $a^*\approx-0.25$ sobrevive con $\xi^{\rm esc}_{a^*}$, importa el exponente.
- Si desaparece, venía de la no linealidad que se acumula entre rondas, porque $\xi^{\rm pot}_{a^*}$ no es un álgebra.

**2. Aitchison con ruido logit (P3.4; unas horas).** Agregar `aitchison` $=\lVert\mathrm{clr}\,x-\mathrm{clr}\,y\rVert^2$ a `DIVERGENCES` y volver a correr `run_main`, `run_eps_noise` y `run_real_multinoise`.

- Predicción: con ruido logit, Aitchison iguala o supera a KL.
- Con ruido dirichlet, comparar el centroide de Banerjee contra $\xi_m$: debería clasificar mejor y estimar peor.

**3. H8.3, el tensor cúbico como diagnóstico (P2.2; un día).** Calcular $\lVert T_z\rVert$ por cabeza a partir de las filas de atención, que ya están, y perturbar los scores.

- P2.2 predice un error relativo de la aproximación cuadrática $\approx T(\delta,\delta,\delta)/3F(\delta,\delta)$.
- Correlacionar $\lVert T\rVert$ con el daño de podar cada cabeza (`run_attn_prune.py`).
- La hipótesis muere si no hay correlación.
- **Chequeo sintético previo** (revisión del 8-dic, `eval_propuesta/scripts/chk_tflag.py`). En distribuciones tipo LM (V = 50 000, Zipf, temperatura y ruido), con perturbaciones isotrópicas o concentradas en los 50 tokens más probables:
  - la bandera $T/3F$ predice el error del costo cuadrático con correlación 0.92 a 1.00 hasta escala 1 de la perturbación, y 0.70 a 0.74 a escala 2;
  - explica más que la entropía sola: $R^2$ de 0.32 a 0.94 a escala 0.3, y de 0.13 a 0.63 a escala 1;
  - la corrección cúbica deja de servir a escala 2 (concentrada en el top-50: 36 % de error), aunque la bandera sigue marcando los costos malos.
  - Su nicho es chico: pipelines como Puzzle miden la KL directamente en lugar de aproximarla. Sirve donde haya puntajes de segundo orden (poda tipo OBS, EWC, Laplace). Falta H8.3 en un modelo real.

**4. T4: sincronía robusta más allá de capas de Markov (P1.2; teoría, semanas).** La observación clave es que una capa de atención es una capa de Markov cuyo núcleo, la fila de atención, depende de los datos. Hay dos piezas: una ya está, la otra falta.

**P5.1 (softmax es Lipschitz en Hellinger).** `[PROBADO-AQUÍ]` Para $z,\delta\in\mathbb R^C$, con $\mathrm{osc}(\delta)=\max_i\delta_i-\min_i\delta_i$:

$$d_H\big(\mathrm{sm}(z),\mathrm{sm}(z+\delta)\big)\le\sqrt{\mathrm{KL}\big(\mathrm{sm}(z)\Vert\mathrm{sm}(z+\delta)\big)}\le\frac{\mathrm{osc}(\delta)}{2\sqrt2}.$$

La cota no depende de $C$.

*Prueba.* Con $p=\mathrm{sm}(z)$, $\mathrm{KL}\big(p\Vert\mathrm{sm}(z+\delta)\big)=\log\mathbb E_pe^{\delta}-\mathbb E_p\delta\le\mathrm{osc}(\delta)^2/8$ por el lema de Hoeffding. Además $d_H^2=2(1-\mathrm{BC})\le-2\log\mathrm{BC}$, que es la divergencia de Rényi de orden $\tfrac12$, y ésta es $\le\mathrm{KL}$ porque las de Rényi crecen con el orden. $\square$ En el Apéndice A la cota se alcanza casi exactamente (cociente máximo 0.999998).

**La pieza que falta es una contracción.** En P1.2 la teleportación contraía porque mezclaba con un $\nu$ fijo. En general hace falta un paso de la capa con coeficiente de procesamiento de datos fuerte (SDPI) para $d_H^2$ menor que 1, $\eta<1$. Ese coeficiente está acotado por el de Dobrushin (Cohen–Kemperman–Zbăganu 1998; Raginsky 2016).

**Conjetura (T4 para atención).** `[ABIERTO]` Supongamos que el mapa de features a scores es $L$-Lipschitz de $d_H$ a $\mathrm{osc}$, y que algún paso por nodo contrae $d_H$ por $\sqrt\eta$. Esbozo de la recursión:

- por P5.1, las filas de atención cambian a lo sumo $c\,L\,e_t$, con $c=1/(2\sqrt2)$ y $e_t$ el desvío máximo en el paso $t$;
- por DPI sobre la distribución conjunta (nodo de origen, muestra) y la desigualdad triangular, $d_H\big(\sum_u\omega_ux_u,\sum_u\omega'_ux'_u\big)\le d_H(\omega,\omega')+\max_ud_H(x_u,x'_u)$;
- juntando,
  $$e_{t+1}\le\sqrt\eta\,\big((1+cL)\,e_t+\varepsilon_H\big)\quad\Longrightarrow\quad\sup_te_t\le\frac{\sqrt\eta\,\varepsilon_H}{1-\sqrt\eta\,(1+cL)}\quad\text{si }\sqrt\eta\,(1+cL)<1.$$

Con $L=0$ y $\sqrt\eta=\sqrt{1-\gamma}$ es exactamente la cota de teleportación de P1.2. Falta probar las dos hipótesis en una arquitectura concreta. Vale para features que son distribuciones; para los estados ocultos de un transformer hace falta otra métrica.

**5. Composición de costos (P2.5).** Con KL sólo hay monotonía (P2.5). Con una métrica hay también una cota superior.

**P5.2 (funtorialidad laxa del costo métrico).** `[PROBADO-AQUÍ]` Sea $d$ una métrica entre distribuciones: Hellinger o Fisher–Rao, y para modelos condicionales $d(\theta_1,\theta_2)=\big(\mathbb E_xd_H^2(p_{\theta_1}(\cdot\mid x),p_{\theta_2}(\cdot\mid x))\big)^{1/2}$. Sea $\mathrm{cost}^d_\theta(r):=\inf_{\theta'}d(p_\theta,p_{r(\theta')})$. Si $\theta'_*$ alcanza el ínfimo para $r$, entonces

$$\mathrm{cost}^d_\theta(r)\le\mathrm{cost}^d_\theta(r\circ s)\le\mathrm{cost}^d_\theta(r)+\mathrm{cost}^{d,(r)}_{\theta'_*}(s),$$

donde $\mathrm{cost}^{(r)}$ es el costo de $s$ para el morfismo reparametrizado $(P',f\circ(r\lhd X))$, medido en $\theta'_*$.

*Prueba.* La desigualdad izquierda sale de $\mathrm{im}(r\circ s)\subseteq\mathrm{im}\,r$. Para la derecha, para todo $\theta''$ vale $d(p_\theta,p_{r(s(\theta''))})\le d(p_\theta,p_{r(\theta'_*)})+d(p_{r(\theta'_*)},p_{r(s(\theta''))})$, y se toma ínfimo en $\theta''$. $\square$ (Apéndice A: modelo softmax lineal, 25 casos.)

*Encaje en CDL.* El costo es un funtor laxo de la composición vertical de 2-celdas a $([0,\infty],\ge,+)$, con **reindexación**: el costo de $s$ se mide en el punto al que proyectó $r$. Es la estructura que P2.5 pedía, del lado vertical. La composición horizontal (capas en serie) queda empírica: medir los términos cruzados contra el supuesto bloque-diagonal de K-FAC.

*Alcance.* P5.2 es elemental: la desigualdad izquierda es la monotonía de un ínfimo y la derecha la desigualdad triangular. Su valor está en dónde se aplica:

- **Representabilidad no es aprendibilidad.** Como ínfimo sobre $\theta'$, el costo mide qué puede representar la arquitectura de llegada, no qué aprende. Una CNN entrenada embebida en una red densa cae en cuencas que la red densa no alcanza desde su inicialización (d'Ascoli et al. 2019). Sin presupuesto, además, todo colapsa (una red densa "cubre" a una CNN con unas $10^5$ veces más parámetros); a presupuesto fijo, el costo sí separa familias.
- **Anclado a un modelo entrenado** $\hat\theta$, $\mathrm{cost}_{\hat\theta}(r)$ es la brecha de destilación a presupuesto: cuánto pierde la arquitectura de llegada al imitar lo que el padre aprendió. Ése es el método de Puzzle (NVIDIA, 2025), LANA (2022), DNA (2020) y DONNA (2021), y en esencia el de PostNAS (Jet-Nemotron, 2025), que encontró un bloque nuevo: puntajes locales de KL al padre por bloque, sumados en un problema entero, con destilación local barata (Puzzle usa ~1B tokens frente a los 15T del padre).
- **Esos pipelines suponen aditividad horizontal**, que es P2.5. Con una métrica hay una cota telescópica: si $p_i$ reemplaza los primeros $i$ bloques, $d(p_0,p_n)\le\sum_id(p_{i-1},p_i)$, con cada término medido **en el contexto de los reemplazos anteriores**. La diferencia entre ese término y el puntaje de "reemplazar un solo bloque" es el **término de interacción**, que es medible. Con KL, que no es métrica, ni siquiera hay cota.
  - *Corrección (8-dic, pilotos de §10.6).* La cota telescópica es la desigualdad triangular, así que se cumple siempre: el "se cumple en el 100 % de los casos" del piloto E3 no es un hallazgo. Además, para medir su último término hay que construir el modelo compuesto, que ya da el costo exacto, de modo que **no sirve para elegir**. Lo que sí sirve es la cota con costos *aislados*, $d(p_0,p_S)\le\sum_{c\in S}d(p_0,p_c)$, que no es un teorema. En E3 se cumplió en el 98–100 % de los pares y tríos, pero es floja: sobrestima entre 1.3 y 1.6 veces.
- **Predicción falsable** `[REFUTADA como efecto geométrico, 8-dic]`: sumar puntajes de Hellinger (o $\sqrt{\mathrm{JS}}$) da mejor cota y quizá mejores elecciones que sumar KL.
  - Para costos chicos, $\mathrm{KL}\approx4H^2$ (en E3, ±2 % con KL ≤ 0.3), así que sumar Hellinger es sumar $\sqrt{\mathrm{KL}}$: un cambio de exponente en la regla de composición, no de geometría.
  - En E3 cambió la elección en 1 de 7 presupuestos. Entre el 74 y el 88 % de la ganancia de la mejor regla con interacción lo da sumar $\sqrt{\mathrm{KL}}$ sin modelar nada.
  - El problema entero elige justo donde el modelo de costos más se equivoca: el costo real de lo elegido fue, en mediana, 1.7 veces el predicho con la suma de KL, y hasta 3.4 veces.

## 10.2 Los parámetros como distribuciones

¿Se pueden pensar los parámetros como una distribución de probabilidades, módulo multiplicación por un escalar, y reusar la maquinaria de la geometría de la información? Sí, en tres niveles, de menos a más profundo.

**(a) Una neurona módulo escala.** Hay varias fuentes de invariancia por escala:

- con ReLU, $(w_{\rm in},a_{\rm out})\mapsto(\lambda w_{\rm in},a_{\rm out}/\lambda)$ con $\lambda>0$ es una simetría; Path-SGD (Neyshabur–Salakhutdinov–Srebro 2015) es una geometría invariante por esos reescalados;
- con BatchNorm o LayerNorm detrás, los pesos de la capa anterior son invariantes por escala (p. ej. Arora–Li–Lyu 2019);
- en SwiGLU, la proyección lineal de entrada y la de salida de cada neurona admiten el mismo reescalado.

Entonces la dirección $w/\lVert w\rVert$ vive en la esfera, y $p=w^2/\lVert w\rVert^2$ la manda al símplex.

**P5.3 (la esfera es el embedding de Hellinger).** `[CITAR]` Con $p=w^2$ y $w$ en la esfera unidad, la Fisher del símplex es 4 veces la métrica redonda: $\sum_iu_i^2/p_i=4\lVert\dot w\rVert^2$ para $u=2w\odot\dot w$. (Apéndice A.)

Se reusa la **geometría**: geodésicas, Hellinger, Bhattacharyya entre neuronas. No se reusa la **estadística**: esa $p$ no es un modelo de nada, y con los signos la esfera es un cubrimiento ramificado del símplex.

**(b) Los logits de salida módulo una constante.** Acá no es una analogía: $z$ módulo $\mathbb R\mathbf 1$ son exactamente las coordenadas $e$ del símplex. La capa de salida es lineal para la estructura de espacio vectorial de Aitchison, con $\mathrm{clr}$ como isomorfismo con $\mathbf 1^\perp\subset\mathbb R^C$. Es la misma geometría de la dirección 2.

**(c) La red entera como medida (campo medio). Es el nivel profundo.** Una capa oculta de ancho $N$ es la medida $\mu=\sum_i\mu_i\delta_{\theta_i}$ sobre el espacio $\Theta$ de neuronas.

- El cociente por permutaciones de neuronas es automático: una medida no tiene orden.
- Con homogeneidad, $\mu$ vive sobre la esfera con masas. La geometría natural combina transporte para las direcciones y Fisher–Rao para las masas: es la de Wasserstein–Fisher–Rao, también llamada Hellinger–Kantorovich (Liero–Mielke–Savaré 2018; Chizat et al. 2018).
- En el límite de ancho, el descenso por gradiente sobre las neuronas es un flujo de gradiente de Wasserstein sobre $\mu$ (Mei–Montanari–Nguyen 2018; Chizat–Bach 2018). Con homogeneidad, la geometría conjunta es la de Wasserstein–Fisher–Rao (Chizat 2022). No lo re-verificamos.

La identidad que engancha el nivel (c) con el resto de la nota es ésta.

**P5.4 (la salida es el baricentro $e$ de los expertos-neurona).** `[PROBADO-AQUÍ]` Sea $g_\theta(x)\in\mathbb R^C$ la contribución a los logits de la neurona $\theta$, $\varphi_x(\theta)=\mathrm{sm}(g_\theta(x))$, y $\mu\in\mathcal D(\Theta)$ (normalización de campo medio). Entonces

$$\mathrm{sm}\Big(\sum_i\mu_ig_{\theta_i}(x)\Big)=\xi_e\Big(\sum_i\mu_i\delta_{\varphi_x(\theta_i)}\Big),\qquad\text{es decir,}\qquad f_x=\xi_e\circ\mathcal D(\varphi_x).$$

La salida es el producto de expertos (el baricentro exponencial) de las neuronas. Además, $f_x$ es el único homomorfismo de álgebras de $\mathcal D$ desde el álgebra libre $\mathcal D(\Theta)$ hasta $(\Delta^\circ,\xi_e)$ que extiende a $\varphi_x$.

*Prueba.* La normalización absorbe las constantes de cada $\mathrm{sm}(g_{\theta_i})$, como en P3.1. Que $\xi_e\circ\mathcal D(\varphi_x)$ sea homomorfismo sale de la naturalidad de la multiplicación de $\mathcal D$ y de la ley de multiplicación de $\xi_e$. La unicidad es la propiedad universal del álgebra libre. $\square$ (Apéndice A: identidad y ley de homomorfismo, $\approx10^{-16}$.)

Con pesos que no suman 1 (la parametrización estándar) vale lo mismo, con la mónada de multiconjuntos y el producto de expertos sin normalizar.

**P5.5 (mezclas de expertos: la Fisher del modelo está dominada).** `[CITAR monotonía de Chentsov]` Si la salida es una mezcla $p=\kappa\mu$ de expertos fijos con pesos $\mu\in\Delta^\circ_k$, entonces $\kappa$ es un núcleo de Markov y $F_p(\kappa v,\kappa v)\le F_\mu(v,v)$ para todo $v$ tangente. La Fisher del modelo queda acotada por la Fisher–Rao de los pesos de mezcla. (Apéndice A.)

**Qué compra el nivel (c).**

- **Fusionar neuronas es una fibración suave sobre los átomos de $\mu$.** Fusionar la clase $b$ en una sola neurona $\theta_b$ cambia los logits en $\delta_b(x)=\sum_{i\in b}\mu_ig_{\theta_i}(x)-\mu_b\,g_{\theta_b}(x)$. Por P2.2, el costo en KL es $\tfrac12F_z(\delta,\delta)+\tfrac16T_z(\delta,\delta,\delta)$, promediado en $x$.
  - Es el análogo del *within* de P1.1, en coordenadas $e$.
  - Lleva el diagnóstico $\lVert T\rVert$ de P2.2 a los parámetros (M1), por los logits de salida. H8.3 en M2 sería el caso de las filas de atención.
  - Para capas intermedias, la suma sobre neuronas sigue siendo un álgebra (de multiconjuntos), y el costo es el mismo con la Fisher tirada hacia atrás por la red de arriba (§2.1).
- **Mezclas de expertos.** Ahí P5.5 es un teorema, no una analogía.

**Arte previo** (revisión del 8-dic). Fusionar neuronas por alineamiento o por clustering ya está hecho:

- OT fusion (Singh–Jaggi 2020) trata las neuronas como medidas y las alinea por transporte óptimo;
- Git Re-Basin (Ainsworth et al. 2023) y Entezari et al. (2022), con permutaciones;
- ZipIt! (Stoica et al. 2024) y REPAIR (Jordan et al. 2023);
- Model Folding (ICLR 2025): k-means sobre neuronas sin datos, hasta LLaMA-7B.

Lo que queda de la nota es la identidad P5.4, que es una lectura nueva y no una predicción, y el costo $\tfrac12F+\tfrac16T$ con su bandera (§10.1, dirección 3).

**Límites del nivel (c).**

- El campo medio es limpio para una capa oculta; en redes profundas es bastante más técnico.
- GELU no es homogénea; SwiGLU conserva el reescalado sólo en la rama lineal.
- Hay dos Fisher distintas: la intrínseca de $\mu$ (Fisher–Rao sobre la medida) y la del modelo (el *pullback* de §2.1). Sólo P5.5 las compara, y sólo para mezclas de expertos.

## 10.3 Cómo interactúa con CDL

- **Simetrías.** Las simetrías de parámetros (permutaciones de neuronas, reescalados, $GL(d_k)$ en $W_QW_K^\top$) son 2-celdas invertibles de $\mathbf{Para}$ (P2.4). Pasar a medidas es tomar el cociente del objeto de parámetros por ellas.
- **El ancho es un álgebra libre.** Ancho $N$ módulo permutaciones son los multiconjuntos de neuronas, es decir, el monoide conmutativo libre. Con normalización de campo medio es $\mathcal D(\Theta)$, el álgebra libre de $\mathcal D$. Por P5.4, la capa es el homomorfismo que da la propiedad universal.
  - Agregar vecinos (§2.7, lo de `gdl_info`) y agregar neuronas son la misma operación algebraica: una actúa sobre los datos y la otra sobre los parámetros.
  - Por eso la maquinaria de fibraciones suaves (P1.1, P1.2, P3.2) se transfiere tal cual a las neuronas.
- **El comonoide del Teo. G.10 se vuelve geométrico.**

  **Conjetura P5.6.** `[ABIERTO]` Copiar (atar pesos) es fusionar átomos de $\mu$, la parte de transporte. Borrar (podar) es llevar masa a cero, la parte de Fisher–Rao. La geometría de Wasserstein–Fisher–Rao sería la métrica que les pone costo a las operaciones del comonoide. Su parte de Wasserstein es la de Otto que usa HilbNets (§1.4), así que ese punto une los tres marcos.

  *Antecedentes.* Las dinámicas de nacimiento y muerte de neuronas (Rotskoff et al. 2019; Chizat 2022) ya usan transporte más creación y destrucción de masa. OTMANN/NASBOT (Kandasamy et al. 2018) es transporte óptimo desbalanceado entre redes, con penalización lineal por masa no asignada, pero sintáctico: no usa pesos ni salidas. Lo propio de P5.6 sería la versión funcional y su conexión con el comonoide.
- **La simetría como sesgo de búsqueda, no como poda.** En los modelos de secuencia hay varios casos de simetría exacta que después se relaja haciéndola depender de la entrada:

  | Simetría exacta | Ley | Relajación dependiente de la entrada |
  |---|---|---|
  | traslación temporal (LTI) | S4 | compuertas y $\Delta$ selectivos: Mamba |
  | dilatación temporal | HiPPO-LegS (equivariante a escala de tiempo) | $\Delta$ aprendido o selectivo |
  | rotaciones de posición relativa | RoPE | rotaciones dependientes de los datos: Mamba-3 |
  | decaimiento fijo | RetNet | decaimiento con compuerta: GLA, Mamba-2 |

  Es el patrón del descubrimiento de ecuaciones con simetría: primero un esqueleto simétrico, después términos de ruptura. Ahí la ganancia es grande en sistemas chicos con simetría conocida (tasa de éxito de 0.15 a 0.90 y de 0.03 a 1.00 en ODEs de dimensión 2 a 4; Yang et al. 2024) y la versión relajada baja el RMSE mediano entre 68 y 86 % (Chen–Yang–Yu 2025). Para lenguaje, la ganancia sería menor:

  - las simetrías útiles ya están cobradas (pesos compartidos en el tiempo, RoPE, formas diagonales);
  - el esqueleto simétrico es subóptimo: los modelos LTI pierden en recall, y la ganancia vino de romper la simetría;
  - cada evaluación cara es un pretraining, no milisegundos.

  Sirve como **orden** de la búsqueda (simétrico primero, ruptura después), no como peso permanente. Una conexión concreta: pedir simetría de escala del estado, $(h,x)\mapsto(\lambda h,\lambda x)$, es pedir homogeneidad de grado 1, que favorece las leyes lineales, o sea las asociativas. La atribución es a la literatura de simetrías relajadas, no a `gdl_info`; el marco sólo agrega un criterio de cuándo relajar (P1.1: residuo contra piso de ruido).
- **Ancho infinito.** Aparece la mónada de Giry, y entrenar es un flujo de gradiente sobre un álgebra libre.

## 10.4 Orden propuesto

1. Las direcciones 1 y 2, ya: son baratas y usan la infraestructura existente.
2. La dirección 3 (H8.3) junto con un experimento de fusión de neuronas en las FFN de distilbert. Agrupar neuronas por geometría $e$ y Fisher contra L2 sobre los pesos, y contrastar el daño real con la predicción $\tfrac12F+\tfrac16T$. La revisión de esa literatura (8-dic) encontró arte previo directo (§10.2): el experimento vale como test de la predicción $\tfrac12F+\tfrac16T$ y de la bandera, no como método nuevo de fusión.
3. Del lado teórico: la conjetura de T4 para atención y la conjetura P5.6. P5.2, P5.4 y P3.6 ya están probadas.

## 10.5 Lugar en un sistema de descubrimiento automatizado de arquitecturas

El 8-dic evaluamos una propuesta de sistema que inventa arquitecturas (agente, motor matemático, motor geométrico, embudo experimental) en la que la "idea 1" era este marco: simetrías y equivalencias aproximadas para eliminar regiones redundantes del espacio de búsqueda. Los informes, con las fuentes, están en `research/eval_propuesta/`. Lo que importa para esta nota:

- **"Eliminar regiones" con equivalencias aproximadas no se sostiene.** La relación no es transitiva, así que union-find y los e-graphs pierden la congruencia; el ínfimo en $\theta'$ mide representabilidad; y no hay ningún número de reducción. La deduplicación exacta (isomorfismos, e-graphs) no es de este marco.
- **Nombre correcto: costos de sustitución anclados a un modelo entrenado.** Es un preorden con costos, no una equivalencia. Rinde como instrumento del embudo y de la conversión de modelos ya entrenados (tipo Puzzle o PostNAS), no como generador de arquitecturas. En la lista de ideas de la propuesta le corresponde un lugar medio, no el primero.
- **Lo que el marco agrega ahí** es angosto y comprobable: el término de interacción horizontal (P2.5) con su cota métrica telescópica (P5.2), la bandera $\lVert T\rVert$ (§10.1, dirección 3), y la elección de la divergencia según el ruido de semilla que predice P3.4. Para la búsqueda de leyes de estado, P3.6 es un resultado negativo útil. *Después de los pilotos (§10.6) queda sólo el término cruzado de Fisher de P2.5; la cota telescópica y la elección de divergencia no aportaron.*
- **Tres experimentos baratos**, en este orden:
  - **E1** (horas, sin entrenar): con familias abiertas entrenadas con los mismos datos y con varias semillas por tamaño (PolyPythias), medir si la distancia funcional entre arquitecturas supera a la distancia entre semillas, y si explica varianza de la pérdida a escala grande después de controlar por la pérdida a escala chica.
  - **E2** (gratis): guardar las salidas a lo largo de la escalera de fidelidad del embudo, para repetir E1 sobre candidatos nuevos.
  - **E3** (~$10^2$ GPU-h): un mini-Puzzle que compare sumar puntajes de Hellinger contra sumar KL y mida el término de interacción.
- **Criterio para subirle el rango:** que E1 o E2 muestren poder explicativo con un intervalo que excluya 0, o que E3 muestre que puntuar con una métrica y modelar la interacción mejora las elecciones. Sin eso, el marco es un glosario útil más un par de diagnósticos.
  - *Resultado (§10.6):* E1 no mostró poder explicativo más allá de la pérdida; E2 no se corrió; E3 mostró que modelar la interacción mejora algunas elecciones, pero no por la métrica. El rango no sube para el embudo de pre-entrenamiento; queda un experimento angosto de conversión.

## 10.6 Pilotos del 8-dic: qué quedó

Después de la evaluación de §10.5 pilotamos tres caminos para avanzar con la propuesta, cada uno con una revisión adversarial que reprodujo los números y atacó el método. Todo está en `research/experimentos_propuesta/` (`DECISION.md` es la síntesis; cada camino tiene su `INFORME.md` y su `REVISION.md`). Lo que toca a esta nota:

- **E1, distancia funcional** (25 modelos con el mismo tokenizador: Pythia con 10 semillas a 160M y 3 en cada uno de los otros cuatro tamaños, Mamba-130m y RWKV-4-169m; 20 480 tokens de un libro publicado después de sus datos de entrenamiento):
  - las arquitecturas se separan de las semillas, pero por poco: la distancia entre arquitecturas es $\approx1.2$ veces la distancia entre semillas;
  - descontando el piso de semilla y la diferencia de pérdida, lo propio de la arquitectura es del 1 al 26 % del piso, según la especificación del ajuste;
  - la única firma localizada (RWKV-4 copia peor) replica Zoology, y la ve igual la pérdida en esas posiciones;
  - KL, Hellinger y JS son intercambiables; Aitchison falla (P3.4).
  - Para un embudo: medir novedad o diversidad por la distribución de salida da casi lo mismo que mirar la pérdida.
- **E3-lite, mini-Puzzle sin entrenar** (GPT-2 small, 60 sustituciones aisladas, 120 pares, 60 tríos, 7 presupuestos, re-medido en otras ventanas y en TinyStories): ver P2.5 y el alcance de P5.2. Queda el término cruzado de Fisher; caen la cota telescópica y Hellinger contra KL.
- **Fuera del marco**, dos resultados que informan a la propuesta:
  - **Embudo.** En un régimen de juguete, las tareas sintéticas no predijeron la pérdida de lenguaje, y la tasa de aprendizaje pesó más que la arquitectura. Ya hay checkpoints públicos con los mismos datos (8 arquitecturas a 1.3B y 2.7B; escaleras de 130M a 2.8B) que permiten medir la fidelidad del embudo unas diez veces más barato que reentrenar.
  - **Compilador ley → forma por chunks.** Una plantilla de la clase "diagonal menos rango bajo" cubre 9 de 13 leyes, pero los kernels genéricos de flash-linear-attention y FlexLinearAttention ya ocupan casi todo ese lugar. Sobrevive elegir el método numérico según los datos.
- **Decisión.**
  - **NO-GO** para el marco dentro del embudo de pre-entrenamiento.
  - **GO** a un solo experimento de conversión tipo Puzzle, de unas 2 semanas y ~10 H100-h. Hipótesis pre-registradas: (a) el término cruzado de Fisher, estimado con las corridas aisladas, predice la interacción después de destilar localmente cada bloque; (b) con guardas, le gana a Puzzle y a la re-puntuación iterativa de SLEB.
  - Si (a) falla o (b) no le gana a SLEB, se cierra.

## 10.7 Monoides, CDL y fibraciones (8-dic, tarde)

La pregunta: ¿el uso de monoides en CDL, combinado con las fibraciones de Velarde, guía el diseño de token mixers de LLMs? Hubo tres propuestas y tres revisiones adversariales (matemática, arte previo y viabilidad), en `research/experimentos_propuesta/monoides/`; `CONCLUSIONES.md` es la síntesis. Lo que toca a esta nota:

- **CDL y monoides.** CDL menciona los monoides (Ej. 1.3, Obs. 2.7; ejemplos D.8, E.7, F.4–F.5), pero la vía que desarrolla es endofuntores → mónadas libres → Para con álgebras laxas. No hay ejemplo de capa para un monoide no invertible.
  - Para secuencias, la equivarianza desde el $A^*$-conjunto libre no restringe nada: toda recurrencia es el morfismo único desde el libre (Rem. 2.13).
  - Entre representaciones genéricas sólo conmutan los escalares (Burnside y Schur).
  - La receta de GDL no se traslada: lo que se diseña es el monoide de transiciones y su representación, y eso es teoría de autómatas y álgebra lineal numérica. Valor como guía de diseño: bajo.
- **Velarde y monoides** (§1.2): la base mínima de opfibración es el DFA mínimo, y su monoide es el sintáctico. Las particiones son estrictamente más débiles que lo lineal: $[\#a \bmod 4\in\{0,1\}]$ tiene rango de Hankel 3 y DFA mínimo de 4.
- **Una cota de optimalidad correcta.** Con una capa, lectura lineal, aritmética exacta y $f=\varphi\circ\pi$ ($\varphi$ inyectiva con valores en $K$), la dimensión del estado cumple $d\ge\operatorname{rank}H_f\ge d^K_{\min}(G)$, y se alcanza. Sin esas hipótesis es falsa: el icosaédrico binario sigue $A_5$ en dimensión 2 sobre $\mathbb C$; $S_5$ se sigue con capas de dimensión 3 y 1; nueve capas de dimensión 1 siguen un grupo extraespecial cuya representación fiel mínima es de dimensión 16. Probablemente es folklore.
- **Fibración suave como compresión de estados: NO-GO** (ver el alcance en §1.5). No afecta P1.1–P1.2 ni los resultados del repo, que miden recuperación.
- **Numérica de los algoritmos por chunks.** Restar log-productos acumulados (el scan en log-espacio de arXiv:2311.06281, que usa minGRU) pierde por cancelación y da NaN con compuertas exactamente 0. El `segsum` de Mamba-2 es robusto. Explica el NaN de la revisión del compilador y pasa a la suite adversa.
- **Arte previo nuevo** (§11): una forma eficiente de PD-SSM, la truncación balanceada del estado de Mamba-2 con rango asignado por el espectro de Hankel, SSM de grupos de Lie (Heisenberg, $S_5$, $2I$), holonomía medida en un LLM de 3B, y la atención como endofuntor paramétrico en $\mathbf{Para}(\mathbf{Vect})$.
- **Decisión.** Nada cambia el orden de DECISION.md. Quedan propuestas sin aplicar: tres chequeos en 0c, un ítem 0f para PD-SSM condicionado a la métrica, una hipótesis (c) de Hankel en el marco, y 0e sólo dentro de lo afín. Buscar "fuera de lo afín" con agentes queda en NO-GO.

---

# 11. Referencias

**Los dos papers analizados**

- Gavranović, B., Lessard, P., Dudzik, A., von Glehn, T., Araújo, J. G. M., Veličković, P. *Position: Categorical Deep Learning is an Algebraic Theory of All Architectures.* ICML 2024 (PMLR 235). arXiv:2402.15332.
- Tandon, K., Gould, J., Bhatia, T., Dominici, F., Ribeiro, A., Battiloro, C. *Consistent Geometric Deep Learning via Hilbert Bundles and Cellular Sheaves.* NeurIPS 2026. arXiv:2605.06395.

**Fibraciones, particiones equitativas, sincronía**

- Velarde, O., Parra, L., Boldi, P., Makse, H. Fibration symmetries in geometric deep learning. arXiv:2408.15894. (`REGISTRO.md` indica publicación en PNAS 2026; aquí se cita la versión arXiv.)
- Boldi, P., Vigna, S. Fibrations of graphs. *Discrete Math.* 243 (2002).
- Golubitsky, M., Stewart, I., Pivato, M. Symmetry groupoids and patterns of synchrony. *SIAM J. Appl. Dyn. Syst.* 2 (2003).
- Scholkemper, M. T., Schaub, M. T. Blind Extraction of Equitable Partitions from Graph Signals. ICASSP 2022 (arXiv:2203.05407); An Optimization-based Approach to Node Role Discovery. NeurIPS 2023 (arXiv:2305.19087).
- Kayali, M., Suciu, D. Quasi-stable Coloring for Graph Compression. PVLDB 16 (2023).

**Geometría de la información**

- Aitchison, J. *The Statistical Analysis of Compositional Data.* Chapman & Hall, 1986.
- Amari, S. Natural gradient works efficiently in learning. *Neural Computation* 10(2), 1998.
- Amari, S. α-divergence is unique, belonging to both f-divergence and Bregman divergence classes. *IEEE Trans. Inf. Theory* 55(11), 2009.
- Amari, S., Nagaoka, H. *Methods of Information Geometry.* AMS/Oxford, 2000. Amari, S. *Information Geometry and Its Applications.* Springer, 2016.
- Amari, S., Ohara, A. Geometry of q-exponential family of probability distributions. *Entropy* 13, 2011. (Sólo para la observación sobre coordenadas escort; no verificado.)
- Amari, S., Park, H., Ozeki, T. Singularities affect dynamics of learning in neuromanifolds. *Neural Computation* 18, 2006.
- Ay, N., Jost, J., Lê, H. V., Schwachhöfer, L. *Information Geometry.* Springer, 2017.
- Čencov (Chentsov), N. N. *Statistical Decision Rules and Optimal Inference.* AMS, 1982. Campbell, L. L. An extended Čencov characterization of the information metric. *Proc. AMS* 98, 1986.
- Banerjee, A., Merugu, S., Dhillon, I., Ghosh, J. Clustering with Bregman divergences. *JMLR* 6, 2005.
- Nielsen, F., Nock, R. Sided and symmetrized Bregman centroids. *IEEE Trans. Inf. Theory* 55(6), 2009.
- Jebara, T., Kondor, R., Howard, A. Probability product kernels. *JMLR* 5, 2004.
- Malagò, L., Montrucchio, L., Pistone, G. Wasserstein Riemannian geometry of Gaussian densities. *Information Geometry* 1(2):137–179, 2018.
- Watanabe, S. *Algebraic Geometry and Statistical Learning Theory.* Cambridge, 2009.
- Kunstner, F., Hennig, P., Balles, L. Limitations of the empirical Fisher approximation. NeurIPS 2019.

**Probabilidad categórica y métricas**

- Giry, M. A categorical approach to probability theory. LNM 915, 1982.
- Świrszcz, T. Monadic functors and convexity. *Bull. Acad. Polon. Sci.* 22, 1974. Jacobs, B. Convexity, duality and effects. IFIP TCS 2010. Fritz, T. Convex spaces I. arXiv:0903.5522.
- Fritz, T. A synthetic approach to Markov kernels, conditional independence and theorems on sufficient statistics. *Adv. Math.* 370, 2020.
- Perrone, P. Markov categories and entropy. 2022 (citado por CDL).
- Baez, J., Fritz, T. A Bayesian characterization of relative entropy. *TAC* 29, 2014. Gagné, N., Panangaden, P. A categorical characterization of relative entropy on standard Borel spaces. MFPS 2017.
- Lawvere, F. W. Metric spaces, generalized logic, and closed categories. 1973.
- Mardare, R., Panangaden, P., Plotkin, G. Quantitative algebraic reasoning. LICS 2016.
- Cruttwell, G., Gavranović, B., Ghani, N., Wilson, P., Zanasi, F. Categorical foundations of gradient-based learning. ESOP 2022.
- de Haan, P., Cohen, T., Welling, M. Natural graph networks. NeurIPS 2020.

**Haces y estabilidad**

- Curry, J. *Sheaves, Cosheaves and Applications.* PhD thesis, UPenn, 2014. Hansen, J., Ghrist, R. Toward a spectral theory of cellular sheaves. *J. Appl. Comput. Topol.* 3, 2019.
- Bodnar, C. et al. Neural sheaf diffusion. NeurIPS 2022.
- Gama, F., Bruna, J., Ribeiro, A. Stability properties of graph neural networks. *IEEE TSP* 68, 2020.

**Usos (LLMs y compresión)**

- Michel, P., Levy, O., Neubig, G. Are sixteen heads really better than one? NeurIPS 2019.
- Ainslie, J. et al. GQA: Training generalized multi-query transformer models from multi-head checkpoints. EMNLP 2023.
- Matena, M., Raffel, C. Merging models with Fisher-weighted averaging. NeurIPS 2022.
- LeCun, Y., Denker, J., Solla, S. Optimal brain damage. NeurIPS 1990. Hassibi, B., Stork, D. Second order derivatives for network pruning: Optimal brain surgeon. NeurIPS 1993. Theis, L. et al. Faster gaze prediction with dense networks and Fisher pruning. arXiv:1801.05787.
- Frantar, E. et al. GPTQ. ICLR 2023. Hsu, Y.-C. et al. Language model compression with weighted low-rank factorization. ICLR 2022.
- Kirkpatrick, J. et al. Overcoming catastrophic forgetting in neural networks. *PNAS* 114, 2017.
- Martens, J., Grosse, R. K-FAC. ICML 2015. Gupta, V., Koren, T., Singer, Y. Shampoo. ICML 2018.
- Bolya, D. et al. Token merging: your ViT but faster. ICLR 2023.
- Elesedy, B. Provably strict generalisation benefit for invariance in kernel methods. NeurIPS 2021. Bietti, A., Venturi, L., Bruna, J. On the sample complexity of learning under geometric stability. NeurIPS 2021.

**Direcciones futuras (§10)**

- Hoeffding, W. Probability inequalities for sums of bounded random variables. *JASA* 58, 1963.
- Cohen, J. E., Kemperman, J. H. B., Zbăganu, G. *Comparisons of Stochastic Matrices.* Birkhäuser, 1998. Raginsky, M. Strong data processing inequalities and Φ-Sobolev inequalities for discrete channels. *IEEE Trans. Inf. Theory* 62(6), 2016.
- Neyshabur, B., Salakhutdinov, R., Srebro, N. Path-SGD: path-normalized optimization in deep neural networks. NeurIPS 2015.
- Arora, S., Li, Z., Lyu, K. Theoretical analysis of auto rate-tuning by batch normalization. ICLR 2019.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Mei, S., Montanari, A., Nguyen, P.-M. A mean field view of the landscape of two-layer neural networks. *PNAS* 115(33), 2018.
- Chizat, L., Bach, F. On the global convergence of gradient descent for over-parameterized models using optimal transport. NeurIPS 2018.
- Chizat, L. Sparse optimization on measures with over-parameterized gradient descent. *Math. Program.* 194, 2022.
- Liero, M., Mielke, A., Savaré, G. Optimal entropy-transport problems and a new Hellinger–Kantorovich distance between positive measures. *Invent. Math.* 211, 2018. Chizat, L., Peyré, G., Schmitzer, B., Vialard, F.-X. Unbalanced optimal transport: dynamic and Kantorovich formulations. *J. Funct. Anal.* 274, 2018.

**Revisión del 8-dic (P3.1, P3.6, P5.2, §10.2–10.5).** Las fuentes las verificaron los revisores de `research/eval_propuesta/` salvo indicación; los detalles bibliográficos están ahí.

- Kolmogorov, A. N. Sur la notion de la moyenne. *Atti Accad. Naz. Lincei* 12, 1930. Nagumo, M. Über eine Klasse der Mittelwerte. *Japan. J. Math.* 7, 1930. Stone, M. H. Postulates for the barycentric calculus. *Ann. Mat. Pura Appl.* 29, 1949.
- Grazzi, R. et al. Unlocking state-tracking in linear RNNs through negative eigenvalues. ICLR 2025. Merrill, W., Petty, J., Sabharwal, A. The illusion of state in state-space models. ICML 2024.
- Heinsen, F. A. Efficient parallelization of a ubiquitous sequential computation. arXiv:2311.06281, 2023. Feng, L. et al. Were RNNs all we needed? arXiv:2410.01201, 2024. Lim, Y. H. et al. Parallelizing non-linear sequential models over the sequence length (DEER). ICLR 2024.
- d'Ascoli, S., Sagun, L., Bruna, J., Biroli, G. Finding the needle in the haystack with convolutions. NeurIPS 2019.
- Bercovich, A. et al. Puzzle: distillation-based NAS for inference-optimized LLMs. ICML 2025. Molchanov, P. et al. LANA: latency aware network acceleration. ECCV 2022. Li, C. et al. Block-wisely supervised NAS with knowledge distillation (DNA). CVPR 2020. Moons, B. et al. Distilling optimal neural networks (DONNA). ICCV 2021. Gu, Y. et al. Jet-Nemotron: efficient language model with post neural architecture search. NeurIPS 2025.
- Singh, S. P., Jaggi, M. Model fusion via optimal transport. NeurIPS 2020. Ainsworth, S., Hayase, J., Srinivasa, S. Git Re-Basin. ICLR 2023. Entezari, R. et al. The role of permutation invariance in linear mode connectivity. ICLR 2022. Stoica, G. et al. ZipIt! ICLR 2024. Jordan, K. et al. REPAIR. ICLR 2023. Model Folding (ICLR 2025).
- Rotskoff, G. et al. Global convergence of neuron birth-death dynamics. ICML 2019. Kandasamy, K. et al. Neural architecture search with Bayesian optimisation and optimal transport (NASBOT/OTMANN). NeurIPS 2018.
- Gu, A. et al. HiPPO: recurrent memory with optimal polynomial projections. NeurIPS 2020. Su, J. et al. RoFormer. *Neurocomputing* 568, 2024.
- Yang, J., Rao, W., Dehmamy, N., Walters, R., Yu, R. Symmetry-informed governing equation discovery. NeurIPS 2024. Chen, A., Yang, J., Yu, R. Governing equation discovery with relaxed symmetry constraints. TAG-DS 2025.

**Pilotos del 8-dic (§10.6).** Las verificaron los revisores de `research/experimentos_propuesta/`; los detalles están en cada `REVISION.md`.

- Kim, J. et al. SLEB: streamlining LLMs through redundancy verification and elimination of transformer blocks. arXiv:2402.09025, 2024.
- Deng, J. et al. CLADO: cross-layer dependency aware mixed-precision quantization. arXiv:2307.05657, 2023. Yu, X. et al. The combinatorial brain surgeon: pruning weights that cancel one another in neural networks. ICML 2022, arXiv:2203.04466.
- van der Wal, O. et al. PolyPythias: stability and outliers across fifty language model pre-training runs. ICLR 2025, arXiv:2503.09543.
- Arora, S. et al. Zoology: measuring and improving recall in efficient language models. arXiv:2312.04927, 2023.
- FlexLinearAttention: compiling a unified abstraction into scalable kernels for linear attention. ICLR 2026.
- Checkpoints públicos con datos comunes: `fla-hub/*-{1.3B,2.7B}-100B` (SlimPajama) y `state-spaces/mamba{,2}-*` (Pile).

**Monoides y fibraciones (§10.7).** Verificados en el abstract, salvo los marcados.

- Flash PD-SSM: memory-optimized structured sparse state-space models. arXiv:2605.19150, 2026. Structured sparse transition matrices to enable state tracking in state-space models (PD-SSM). NeurIPS 2025, arXiv:2509.22284.
- Balanced state subspaces with spectral rank allocation for Mamba-2 state compression. arXiv:2610.36617, 2026.
- Non-commutative Lie-algebraic state-space models: finite-division variety laws, semidirect cascades, and gradient saddle escape. arXiv:2610.00329, 2026.
- A gauge theory of superposition: toward a sheaf-theoretic atlas of neural representations. arXiv:2603.00824, 2026. Attention as lattice gauge theory: relations interact only through Wilson loops. arXiv:2610.37656, 2026.
- Self-attention as a parametric endofunctor: a categorical framework for transformer architectures. arXiv:2501.02931, 2025.
- Length-independent state tracking under a parallel scan. arXiv:2609.32447, 2026. Why are linear RNNs more parallelizable? ICML 2026, arXiv:2603.03612. The expressive limits of diagonal SSMs for state-tracking. ICLR 2026, arXiv:2603.01959.
- Efficient parallelization of a ubiquitous sequential computation. arXiv:2311.06281, 2023 (la resta de log-productos está en el cuerpo, según la revisión; el abstract no la menciona).
- Boreale, M. Weighted bisimulation in linear algebraic form. CONCUR 2009 [sin verificar].

---

# Apéndice A --- Chequeos numéricos

Script: `research/puente_gdl_cdl_checks.py`. Se corre con el venv del repo:

```
.venv/bin/python -I research/puente_gdl_cdl_checks.py
```

Salida (semilla fija, 2026-12-08; tarda $\approx5$ s; Python 3.14.3 con NumPy 2.5.5). Con el venv del repo, que tiene NumPy 1.26.4, la salida es la misma salvo el último dígito de P4.2. Ojo: esa combinación de versiones tiene un bug de NumPy que sobrescribe arrays locales grandes; acá los arrays son chicos y no lo dispara.

```
P1.A  |L_G(phi* y) - phi* L_B(y)| = 0.0e+00
P1.1  m: 0.0e+00   e (dual): 0.0e+00
P1.2  casos no vacuos (t*eps_H < sqrt2): 783/1056   max dev/(t eps_H) = 0.252   max dev/cota_teleport = 0.034  (ambos <= 1)
P2.1  |J g' - Pi g| = 3.1e-15   |Pi^2 - Pi| = 1.7e-15
P2.2  eps=0.1: |KL-quad| = 2.1e-04   |KL-quad-cub| = 7.4e-07
P2.2  eps=0.01: |KL-quad| = 3.1e-08   |KL-quad-cub| = 2.4e-10
P2.3  |costo - forma cerrada| = 1.8e-15   |grad en u* (k=5)| = 8.0e-15
P3.1  a=  1.0: normalizada 1.7e-16   escort 2.2e-16   unidad(escort) 2.2e-16
P3.1  a=  0.0: normalizada 2.2e-16   escort 2.2e-16   unidad(escort) 2.2e-16
P3.1  a= 0.75: normalizada 1.8e-02   escort 2.2e-16   unidad(escort) 2.2e-16
P3.1  a=  0.5: normalizada 3.2e-02   escort 2.2e-16   unidad(escort) 3.3e-16
P3.1  a=-0.25: normalizada 4.7e-02   escort 4.4e-16   unidad(escort) 3.3e-16
P3.1  a= -1.0: normalizada 2.7e-01   escort 2.2e-16   unidad(escort) 2.2e-16
P3.1  escort -> geometrica cuando a->0: a=0.01: 7.6e-04  a=0.001: 7.7e-05  a=0.0001: 7.7e-06
P3.2  normalizada a=  1.0: torre 5.6e-17   profundidad 1.1e-16
P3.2  normalizada a=  0.0: torre 1.1e-16   profundidad 1.1e-16
P3.2  normalizada a=-0.25: torre 1.1e-02   profundidad 3.9e-03
P3.2  normalizada a= 0.75: torre 1.7e-03   profundidad 1.0e-03
P3.2  escort      a=-0.25: torre 2.8e-16   profundidad 6.7e-16
P3.2  escort      a= 0.75: torre 1.1e-16   profundidad 1.7e-16
P3.3  e-afín: 5.6e-17   m-afín: 2.2e-16
P3.5  spread=0.1: |gap| = 9.0e-03   |gap + T#/2| = 8.0e-04
P3.5  spread=0.01: |gap| = 8.2e-05   |gap + T#/2| = 1.3e-07
P4.1  hexágono->triángulo: sim(Δ_G)=True  |Δ_G c* - c* Δ_B| = 0.0e+00   |e^(-tΔ_G) c* - c* e^(-tΔ_B)| = 2.2e-16
P4.1  aristas intra-clase: sim(Δ_G)=True  |Δ_G c* - c* Δ_B| = 4.4e-16   |e^(-tΔ_G) c* - c* e^(-tΔ_B)| = 2.2e-16
P4.2  min entrada e^(-tΔ): 7.4e-05   |S e^(-tΔ) - e^(-tL) S| = 5.0e-16   max |1 - masa por nodo| = 1.3e-15
P3.4  dirichlet p=[0.5 0.3 0.2], sigma=0.3:  m = [0.5 0.3 0.2]   Banerjee N(exp mean log x) = [0.524 0.295 0.181]   límite N(exp psi(alpha)) = [0.524 0.295 0.181]
P5.1  max d_H^2/KL = 0.921   max sqrt(KL)/(osc/(2 sqrt2)) = 0.999998  (ambos <= 1)
P5.2  max [cost(r∘s) - cost(r) - cost'(s)] = -3.0e-03 (<= 0)   min = -0.18   min [cost(r∘s) - cost(r)] = 3.2e-04 (>= 0)
P5.3  |Fisher(u,u) - 4 |w'|^2| = 0.0e+00
P5.4  identidad: 1.1e-16   homomorfismo f(flatten M) = xi_e(D f (M)): 4.2e-17
P5.5  max F_modelo(Kv,Kv) / F_mu(v,v) = 0.999  (<= 1)
P3.6  a= 0.75: escort rec-aplanada 8.3e-17   escort rec-scan carta 1.1e-16   pot rec-aplanada 2.5e-04   pot rec-forma u 5.6e-17
P3.6  a=-0.25: escort rec-aplanada 1.1e-16   escort rec-scan carta 1.4e-16   pot rec-aplanada 5.1e-04   pot rec-forma u 8.3e-17
```

**Qué muestra cada línea.**

| Línea | Muestra |
|---|---|
| P1.A | levantamiento por una fibración aleatoria (4 nodos de base, fibras de 1 a 3 nodos), con un agregador no lineal arbitrario: conmuta exactamente |
| P1.1 | las dos identidades de Pitágoras son exactas |
| P1.2 | 150 grafos casi equitativos (2 *rewires* sobre una partición equitativa; 132 con $\varepsilon_H>0$, 8 pasos cada uno) con núcleo $\kappa$ común. En los 783 casos donde $t\varepsilon_H<\sqrt2$ (cota informativa), el peor cociente es 0.252; con teleportación ($\gamma=0.3$), 0.034 de la cota uniforme |
| P2.1 | la identidad de naturalidad laxa y la idempotencia de $\Pi_F$ |
| P2.2 | el residuo tras el término cúbico es $O(\varepsilon^4)$, mientras que el cuadrático deja un $O(\varepsilon^3)$ |
| P2.3 | la forma cerrada con dos bloques y la condición de primer orden con $k=5$ copias |
| P3.1 | $\xi^{\rm pot}_a$ viola la ley de multiplicación para $a\notin\{0,1\}$, incluidas las óptimas de H6.1 ($-0.25$, $0.75$). $\xi^{\rm esc}_a$ cumple multiplicación y unidad para todo $a$, y tiende a $\xi_e$ linealmente en $a$ |
| P3.2 | torre de dos niveles y dos rondas de *message passing* en vecindario cerrado (como `messagepass`): coherentes con $\xi_m$, $\xi_e$ y escort; no con $\xi^{\rm pot}_{-0.25}$ ni $\xi^{\rm pot}_{0.75}$ |
| P3.3 | la $e$-afinidad de consulta → fila y la $m$-linealidad de fila → salida |
| P3.4 | ruido dirichlet: $\xi_m$ es insesgado; el centroide de Banerjee ($t(x)=\log x$) converge a $N(\exp\psi(p/\sigma^2))\ne p$ |
| P3.5 | la diferencia entre centroides es $O(s^2)$ y el residuo tras restar $-\tfrac12T^\sharp$ es de orden superior |
| P4.1 | el entrelazado en un hexágono que cubre un triángulo (rotaciones constantes por clase) y en un grafo con aristas internas (reflexiones como $Q_{b\to b}$) |
| P4.2 | positividad, $Se^{-t\Delta}=e^{-tL}S$ y conservación de la masa por nodo para $t\in\{0.3,2,10\}$ |
| P5.1 | 20 000 pares $(z,\delta)$ con $C$ entre 2 y 29: $d_H^2\le\mathrm{KL}$ y $\sqrt{\mathrm{KL}}\le\mathrm{osc}/(2\sqrt2)$; la segunda se alcanza casi exactamente |
| P5.2 | 25 modelos $p_\theta=\mathrm{sm}(A\theta)$ con $r,s$ lineales y ínfimos por BFGS con 12 arranques: se cumplen las dos desigualdades, con holgura de hasta 0.18 |
| P5.3 | Fisher del símplex en $p=w^2$ igual a 4 veces la métrica redonda |
| P5.4 | la identidad softmax = $\xi_e$ de los expertos y la ley de homomorfismo desde $\mathcal D(\Theta)$ sobre una mezcla anidada |
| P5.5 | 5000 mezclas de expertos al azar: el cociente entre la Fisher del modelo y la de los pesos nunca pasa de 1 |
| P3.6 | recurrencia de 40 pasos con $\gamma_t$ al azar: escort coincide con la fórmula aplanada y con el scan lineal en la carta; `centroid_power` no coincide con la aplanada pero sí con la forma $u$ con ganancia escalar |

---

# Apéndice B --- Registro de la revisión (7-dic-2026)

La v1 pasó por tres revisores independientes: matemática adversarial, coherencia interna y exactitud de las citas a los dos papers. Cambios aplicados en la v2:

**Matemática (tres afirmaciones falsas de la v1).**

- P4.2: la v1 decía que la masa por nodo no se conserva. Se conserva (ítem 4 nuevo), y la difusión es una capa de Markov sin renormalizar.
- P3.1–P3.2: la v1 decía que sólo $\xi_m$ y $\xi_e$ dan torres coherentes y que la familia $\alpha$ queda fuera de las álgebras. Las medias escort son álgebras para todo $a$. Lo que falla es normalizar después de promediar.
- P3.4: la v1 decía que el apareamiento de Banerjee es el de `gdl_info`. Para el ruido dirichlet no lo es, y para el logit la divergencia apareada es Aitchison, no KL.

**Matemática (hipótesis faltantes y correcciones).**

- Curvatura del símplex: hace falta $d\ge3$.
- P1.C: within es sólo una cota inferior del defecto.
- P3.2: la coherencia no implica la ley de unidad.
- LoRA: falla en $B=0$.
- P2.4: hace falta $\nabla L\in\mathrm{im}F$.
- P1.1: "al menos $W\cdot I$"; se corrigió además el encaje.
- P4.1: aristas internas y forma ponderada de $\Delta_B$.
- P4.3: cota en Frobenius para $g$ Lipschitz.
- P1.3, P1.B, P2.2(i), centroide izquierdo: se agregaron las hipótesis que faltaban.
- P3.1: la parte negativa ahora tiene prueba.

**Coherencia.**

- P3.2 se re-anclaba en H7.2, pero `run_kepsilon` no agrega. Ahora se ancla en el *message passing* de H6.1, con un experimento concreto.
- $a=(1-\alpha)/2$: $a^*=-0.25$ está más allá de $e$, no es "intermedio".
- Se agregó el encaje en CDL que faltaba en P2.4, P2.5, P3.5, P4.2, P4.3 y P4.4.
- P3.5 separa ahora el sesgo de piso (probado) de la eficiencia (abierta).
- Se corrigieron las etiquetas de estado de §2.11 y §7.
- Símbolos: $d_H$, $\xi$, $\Gamma$, $W_K$, $\tau$, $\bar k$, $D^*$, $\mu^e_b$.
- Se definieron los modelos de ruido, las divergencias $\alpha$ y $W_2$.
- Cifras de H6.6 como anchos de ventana; Hellinger sólo en la tarea diagnóstica (L2 en H7.8c).
- Se agregaron cinco filas a §8.
- H8.4 queda como "relacionado", no como "es".

**Citas.**

- Teo. 2 / Cor. 2.1–2.2 de HilbNets exigen un fibrado infinito-dimensional.
- CDL no trata haces; los haces son funtores según HilbNets Obs. 8–9.
- La lectura grupoide/fibración de CDL §1.1/§2.2 es nuestra.
- Ej. 5 de HilbNets es sólo un ejemplo.
- Las fibras de App. B son el *residual stream*.
- La Tabla 1 promedia sobre aristas.
- La equivalencia de álgebras laxas es la Conjetura G.12.
- Circulante: $\approx1/10$ de los parámetros totales y $\approx1/20$ por arista.
- Excepción de MAPE en la Tabla 2.
- Sentido de la Ec. (15) ($\tau^{*\top}$).
- Fase de Nyquist fija en la clase circulante.
- $!_P$ en lugar de $\epsilon_P$.
- Etiqueta "H7.8, poda".
- H7.1 en lugar de H7.2 para la fragilidad.
- Baez–Fritz con el axioma de $\mathbf{FP}$; Gagné–Panangaden MFPS 2017.

**Fuera de la nota** (corregido en los archivos de `gdl_info` el 2026-12-07; detalle en `bitacora.md`):

- Las referencias de $\beta$ (2 y 1, pendientes de varianza) en `resultados-fase7-real.md`, `consolidado-investigacion.md` y la auditoría, que concluía "sub-Poisson".
- "1-WL = partición equitativa más fina" (es "más gruesa") en `consolidado-investigacion.md`, `teoremas-candidatos.md`, `interpretaciones.md` y la auditoría.
- La síntesis de `REGISTRO.md`, desactualizada respecto de H6.6.

**v2.1 (7-dic-2026).** Se agregó la §10, Direcciones futuras, con P5.1–P5.6 y los chequeos de P5.1–P5.5 en el Apéndice A. Las referencias pasaron a la §11.

**v2.2 (8-dic-2026).** Incorpora la evaluación de una propuesta de descubrimiento automatizado de arquitecturas (`research/eval_propuesta/`):

- P3.1: antecedente de Kolmogorov–Nagumo, Stone y Świrszcz; lo propio es la instancia escort y la parte negativa.
- P3.6 nuevo: agregadores coherentes como recurrencias. `centroid_power` es lineal salvo una ganancia escalar y se puede paralelizar; la ley de álgebra decide el aplanado, no la paralelización; la clase coherente no hace *state tracking*.
- P2.5 y P5.2: P5.2 es elemental; representabilidad contra aprendibilidad; el costo anclado es el método de Puzzle, LANA, DNA, DONNA y PostNAS; cota telescópica y término de interacción; predicción Hellinger contra KL.
- §10.1, dirección 3: chequeo sintético de la bandera cúbica.
- §10.2–10.3: arte previo de fusión de neuronas y de P5.6; la simetría como sesgo de búsqueda.
- §10.5 nuevo y §9: lugar del marco en un sistema de descubrimiento; antecedentes que reducen la novedad.
- Apéndice A: P3.6, y salida corrida con NumPy 2.5.5 por el bug de NumPy 1.26.4 con Python 3.14.

**v2.3 (8-dic-2026).** Incorpora los pilotos de `research/experimentos_propuesta/` y la auditoría completa del bug de NumPy:

- H7.8, tarea diagnóstica (§5): las cifras de L2 (0.053) y KL (0.014) eran un artefacto del bug de NumPy 1.26.4 con Python 3.14. Los valores correctos son 0.195 y 0.232: KL no es patológica y Hellinger gana por poco. También H7.6b: la dualidad en redes reales se cumple 9 de 9.
- P2.5: medición de la composición horizontal y del término cruzado de Fisher (sin entrenar); antecedentes CLADO, Combinatorial Brain Surgeon y SLEB.
- P5.2: la cota telescópica es la desigualdad triangular y no sirve para elegir; la predicción Hellinger contra KL queda refutada como efecto geométrico (es un exponente).
- P3.4: primer test real de la predicción de Aitchison con ruido logit, negativo.
- §7, §9 y §10.5 actualizados; §10.6 nuevo, con los resultados y la decisión.

**v2.4 (8-dic-2026, tarde).** Incorpora el estudio de monoides, CDL y fibraciones (`research/experimentos_propuesta/monoides/`):

- §1.2: fibraciones y autómatas (Boldi–Vigna); la base mínima de opfibración es el DFA mínimo y su monoide es el sintáctico.
- §1.3: el comonoide de G.10 es único en el caso cartesiano.
- §1.4: la holonomía de cabezas ya se midió; correspondencia de las clases de transporte con familias de RNN.
- §1.5: alcance de la tesis (recuperación sí; como compresión, acotada a particiones); la descomposición de Bregman es de Banerjee.
- §3.5, P1.1b: sin estados recurrentes.
- §10.7 nuevo y referencias.
