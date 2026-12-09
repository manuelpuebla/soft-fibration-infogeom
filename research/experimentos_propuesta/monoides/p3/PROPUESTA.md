# Fibraciones, autómatas y token mixers como monoides de transiciones

*Propuesta del 8-dic-2026. Agente 3 de 3. Directorio: `.../scratchpad/monoides/p3/`.*

**Etiquetas.** [VELARDE p.X] y [HILBNETS p.X]: textual, página impresa. [PROBADO-AQUÍ]: con la prueba en este archivo.
[VERIFICADO-NUM]: script y salida en este directorio. [CITADO-L]: literatura clásica citada de memoria, sin releer.
[CITADO-B]: título y contenido confirmados hoy por búsqueda (sólo el resumen). [NUESTRO]: del programa `gdl_info`.
[CONJETURA]: sin prueba.

**Respuesta corta.** Las fibraciones de Velarde, aplicadas a autómatas, reproducen la minimización de Moore y el
monoide sintáctico, pero sólo con tres ajustes (invertir el grafo, colorear por la salida, podar inalcanzables).
La versión lineal que importa para token mixers ya existe: rango de Hankel (Fliess) y bisimulación lineal (Boreale).
Las particiones son el caso con matrices 0/1 y pueden perder contra lo lineal. Lo que sí rinde: una cota de
optimalidad **correcta** en un modelo restringido (B4) y una cota inferior de destilación (B5). Veredicto: **BAJO**
para diseñar mixers; **MEDIO-BAJO** como instrumento de certificación y diagnóstico.

## A. Autómatas como fibraciones

Sea 𝒜 = (Q, A, δ, q₀, F) un DFA completo. G_𝒜 tiene nodos Q y un arco q → δ(q,a) de color a. B_A es el *bouquet*:
un nodo y un lazo por letra.

**A1** [PROBADO-AQUÍ]. El morfismo G_𝒜 → B_A levanta de forma única los arcos **salientes** de cada color: es una
opfibración. Equivalentemente, G_𝒜^op → B_A^op es una fibración de Boldi–Vigna con arcos coloreados. Es la
construcción de Grothendieck de la acción A* → Set [CITADO-L]. *Prueba:* cada estado tiene exactamente un a-sucesor. ∎

Velarde define la fibración por árboles de entrada isomorfos [VELARDE p.14, Ec. 1] y arma la base con los
in-vecinos [VELARDE p.16]. Su Alg. 1 arranca del grado de entrada, L₀(u) = d_in(u) [VELARDE p.18].

**A2 (Teorema)** [PROBADO-AQUÍ]. Sea c* el *balanced coloring* de G_𝒜^op: la partición equitativa más gruesa sobre
in-vecinos, con conteos por color de arco, que refina c₀(q) = [q ∈ F]. Entonces c*(p) = c*(q) si y sólo si p ~_N q,
donde p ~_N q ⟺ ∀w: δ(p,w) ∈ F ⇔ δ(q,w) ∈ F. La base es el autómata cociente Q/~_N. Restringida a los estados
alcanzables desde q₀, es el DFA mínimo.

*Prueba.* En G^op, q recibe exactamente un arco de color a, desde δ(q,a). Para una partición c, "equitativa" dice:
si c(p) = c(q), para cada a y cada clase b, p y q reciben igual número de a-arcos desde b; o sea c(δ(p,a)) = c(δ(q,a)).
Las particiones equitativas que refinan c₀ son entonces las congruencias de 𝒜 que saturan F. (i) Toda tal congruencia
está contenida en ~_N: por inducción en |w|, c(p) = c(q) implica c(δ(p,w)) = c(δ(q,w)), con el mismo valor de c₀.
(ii) ~_N es una de ellas. Así ~_N es la más gruesa, y el refinamiento de colores la alcanza [CITADO-L: refinamiento
de colores = partición equitativa más gruesa; Kamei–Cock]. La base tiene un único a-arco saliente por clase: es un
DFA. Alcanzable y reducido es mínimo (Myhill–Nerode) [CITADO-L]. ∎

**A3 (Corolario)** [PROBADO-AQUÍ + CITADO-L]. Hay epimorfismos de monoides M(𝒜) ↠ M(Q/~_N) ↠ M(Alc/~_N) ≅ Synt(L).
El primero existe porque ~_N es congruencia. El segundo es la restricción al conjunto invariante de clases alcanzables.
El isomorfismo con el monoide sintáctico es el teorema clásico [CITADO-L]. **El monoide de transiciones de la base
mínima es el sintáctico sólo después de podar.** Las dos flechas pueden ser estrictas.

Velarde trae el Teo. 3 (misma fibra ⇒ estados iguales bajo cualquier *message passing*) [VELARDE p.20]. Sobre G^op,
con la salida como coloreo inicial, dice: estados Nerode-equivalentes producen la misma salida futura.

**A4. Dónde falla** (piloto 2, `pilot2_coloring_vs_moore.py` → `pilot2_out.txt`) [VERIFICADO-NUM]:

| Variante | Qué da | Evidencia |
|---|---|---|
| G^op, coloreo inicial = salida | Nerode = Moore = Hopcroft | 2000/2000 DFAs (n ≤ 30, \|A\| ≤ 3) |
| Alg. 1 literal: coloreo inicial = grado | en G^op todo nodo tiene grado \|A\|: la base es el bouquet | 2000/2000 colapsan a 1 clase (es A1) |
| sin invertir (in-vecinos = predecesores) | otra relación (bisimulación hacia atrás con conteos) | coincide con Moore en 869/2000 |
| estados inalcanzables | base reducida pero no accesible | base > DFA mínimo en 1551/2000; \|M(base)\| > \|Synt\| en 104/300 |
| monoide tras podar | \|M(DFA mín)\| = \|Synt(L)\|, Synt calculado aparte | 300/300 |
| NFA | bisimulación hacia adelante del ℕ-autómata (cuenta caminos) | nunca junta lenguajes distintos (0 de 4868 pares); separa 500 de 543 pares con igual lenguaje |
| pesos reales | agrupabilidad ordinaria (sumas por clase) | ver B: puede no llegar al mínimo |

Lo del NFA es correcto por construcción: igual color ⇒ igual número de caminos aceptadores para toda w ⇒ igual
lenguaje [PROBADO-AQUÍ, inducción]. La recíproca falla, como se espera: minimizar NFA es PSPACE-difícil [CITADO-L].

## B. La versión lineal: rango de Hankel y "fibración lineal"

Un WFA de dimensión n sobre un cuerpo K es (α, {M_a}, β), con f(w) = α M_{w₁}⋯M_{w_T} β. Una capa de recurrencia
lineal h_t = M_{x_t} h_{t−1} con lectura lineal es esto. Lo afín se homogeneiza en n+1. WFA y 2-RNN lineales son
equivalentes sobre símbolos discretos [CITADO-B: Rabusseau–Li–Precup 2019].

**B1** [CITADO-L: Schützenberger 1961; Carlyle–Paz 1971; Fliess 1974]. f es realizable si y sólo si rank H_f < ∞,
con H_f(u,v) = f(uv). La dimensión mínima es rank H_f. Las realizaciones mínimas son semejantes. Toda realización
se reduce a una mínima por el subcociente alcanzable/observable.

**B2. Fibración lineal** [definición NUESTRA; contenido CITADO-B: Boreale, CONCUR 2009]. Sean 𝒜 = (α, M, β) de
dimensión n y ℬ = (α′, N, β′) de dimensión m. Si X ∈ K^{n×m} cumple M_a X = X N_a para toda a, β = Xβ′ y α′ = αX,
entonces f_𝒜 = f_ℬ (pues αM_wβ = αM_wXβ′ = αXN_wβ′).
Es un morfismo de representaciones del *quiver* bouquet, el análogo de φ* en P1.A y P4.1 de la nota.
Boreale prueba que la mayor bisimulación lineal (subespacio invariante dentro de ker β) es la equivalencia de
lenguajes ponderados y da el autómata mínimo.

*Lema* [PROBADO-AQUÍ]. Si X es de amalgamación (X_ij = [c(i) = j]), M_a X = X N_a se lee
Σ_{j∈b′}(M_a)_ij = (N_a)_{c(i),b′}: el coloreo balanceado de Velarde (Kamei–Cock con pesos) sobre el grafo
invertido, y β = Xβ′ es el coloreo inicial por la salida. Con matrices 0/1 es A2. **Las fibraciones de Velarde son las
fibraciones lineales con X de 0/1.**

**B3 (las particiones pierden)** [PROBADO-AQUÍ]. Una letra, α = (1,2), β = (1,2)ᵀ, M = 2I. f(aᵗ) = 5·2ᵗ, rank H = 1.
Ninguna partición fusiona: hacia adelante pide β constante por clase; hacia atrás, α. Las particiones dan 2 y lo lineal
da 1. Ejemplo natural [VERIFICADO-NUM, piloto 1]: f = [#a mod 4 ∈ {0,1}] tiene DFA mínimo de 4 estados y rango real 3.

**B4 (cota de optimalidad correcta en el modelo restringido)** [PROBADO-AQUÍ].
*Modelo:* una capa, recurrencia lineal sobre K, lectura lineal, aritmética exacta, **función fija**.
Sea π: A* → G sobre un grupo finito, φ: G → K inyectiva y f = φ∘π. Entonces toda realización tiene
d ≥ rank H_f ≥ d_min^K(G), la mínima dimensión de una representación fiel sobre K. Además, hay φ con igualdad.

*Prueba.* La fila u de H_f es v ↦ φ(π(u)π(v)), y depende sólo de g = π(u). Como π es sobre, el espacio de filas es
V = span{ψ_g : h ↦ φ(gh)}, de dimensión rank H_f. G actúa en V por (ρ(k)ψ)(h) = ψ(k⁻¹h), con ρ(k)ψ_g = ψ_{gk⁻¹} ∈ V.
Si ρ(n) = id, entonces φ(n⁻¹h) = φ(h) para toda h. En h = e: φ(n⁻¹) = φ(e), y n = e por inyectividad. Así V es fiel y
rank H_f ≥ d_min. Para la igualdad, sea ρ fiel de dimensión d_min. Los b con estabilizador no trivial forman una unión
finita de subespacios propios ker(ρ(g) − I), g ≠ e. Para b genérico, g ↦ ρ(g)b es inyectiva, y un c genérico separa
esos |G| vectores. Entonces f(w) = cᵀρ(π(w))b, con el orden de producto adecuado, se realiza en dimensión d_min. ∎

*Contraste con la cota que resultó falsa* (`RESPUESTA_CORREGIDA.md`, `critica_matematica.md` #5). Cada contraejemplo
viola una hipótesis de B4:

| Contraejemplo | Hipótesis violada | Qué pasa con la lectura lineal |
|---|---|---|
| A₅ con 2I ⊂ SU(2), dim 2 | lectura | cᵀUb cambia de signo con −U: no es función de A₅. (cᵀUb)² sí lo es, con rango 3 = d_min^ℂ(A₅) [VERIFICADO-NUM] |
| S₅ con capas 3+1; extraespecial con 9 capas ±1 | una capa | una composición de capas no es una sola serie racional |
| s_t = (s_{t−1} + x_t)/2 codifica la cadena | lectura | decodificar exige lectura no lineal |

Ojo: el rango depende de φ, no del grupo. [π(w) = e] tiene rango |G| = Σd_ρ² (6 en S₃, 60 en A₅); el signo de S₃,
rango 1 [VERIFICADO-NUM]. "Expresividad fija" tiene que ser una función o un conjunto de lecturas fijos.

**B5 (cota inferior de destilación)** [PROBADO-AQUÍ]. Sean P, S conjuntos finitos de prefijos y sufijos, y f̂ realizada
en dimensión d con lectura lineal. Entonces Σ_{u∈P, v∈S}(f(uv) − f̂(uv))² ≥ Σ_{k>d} σ_k(H_f[P,S])².
*Prueba:* H_f̂[P,S] = F_P F_S tiene rango ≤ d; se aplica Eckart–Young–Mirsky en Frobenius. ∎
Vale igual para f vectorial, con el Hankel apilado.

*Versión KL.* Si los logits del profesor y del alumno cumplen ‖z‖∞, ‖ẑ‖∞ ≤ B sobre C clases, entonces
KL(p_z‖p_ẑ) ≥ (e^{−2B}/2C)‖Π(z − ẑ)‖², con Π la proyección a 1^⊥. Sumando sobre el bloque,
Σ KL ≥ (e^{−2B}/2C) Σ_{k>d} σ_k(H_{Πz})². *Prueba:* KL(p_z‖p_ẑ) es la divergencia de Bregman de log-sum-exp; su
Hessiano es Cov_p, y para x ⊥ 1, Var_p(x) ≥ p_min‖x‖² con p_min ≥ e^{−2B}/C. ∎ La constante es muy débil, pero
la desigualdad es casi justa en el peor caso [VERIFICADO-NUM, `check_kl_out.txt`: cociente mínimo 1.017 en 2·10⁵ casos].

Alcance: una capa, lectura lineal de los logits desde el estado, aritmética exacta. No cubre alumnos de varias capas ni
MLP entre el estado y los logits.

## C. Fibraciones suaves: qué ya existe y qué es nuestro

| Idea nuestra | Arte previo | Qué queda propio |
|---|---|---|
| cociente por partición con presupuesto de error | agrupabilidad ordinaria y casi-agrupabilidad [CITADO-L: Kemeny–Snell; Simon–Ando]; agregación KL-óptima de cadenas de Markov [CITADO-B: Deng–Mehta–Meyn; Geiger et al., vía *information bottleneck*]; fusión de estados en PDFA: ALERGIA [CITADO-L], MDI con KL [CITADO-B: Thollard–Dupont–de la Higuera, ICML 2000]; *quasi-stable coloring* y δ-QEP (ya en la nota) | Pitágoras de Bregman como costo exacto del cociente (P1.1: la identidad es de Banerjee; el papel de costo de 2-celda es nuestro) |
| distancia entre estados que acota el error de trayectoria (P1.2: Hellinger, cota tε) | métricas de bisimulación probabilística [CITADO-B: Desharnais–Gupta–Jagadeesan–Panangaden]; métricas de bisimulación para WFA [CITADO-B: Balle et al. 2017] | el mecanismo DPI + convexidad conjunta en Hellinger. [CONJETURA] puede ser un caso particular de la métrica de Balle et al.; no lo chequeamos |
| reducir a dimensión r con control de error | autómata de valores singulares y truncación [CITADO-B: Balle–Panangaden–Precup, LICS 2015 y MSCS 2019]; AAK para una letra [CITADO-B: Lacroce et al.]; destilar LMs en WFA minimizando KL [CITADO-B: Suresh et al. 2021]; compresión de SSM por valores de Hankel [CITADO-B, sólo resúmenes: 2402.15993, 2510.02823, 2510.22951, 2610.36617] | nada: la partición es el caso restringido (B2) y pierde a igual dimensión (piloto 3) |
| elegir la divergencia según el ruido | no lo encontramos para autómatas | el diccionario geometría↔ruido (empírico, con la salvedad de circularidad del consolidado §1.3) |

**Lectura** [NUESTRO]. La fibración suave es la minimización aproximada restringida a X de 0/1. Gana dos cosas:
el cociente es un autómata probabilístico válido, y se puede interpretar. Pierde dimensión frente a lo lineal.
Lo exacto de Velarde es frágil también acá: con ruido σ ≥ 0.1, el coloreo exacto no fusiona nada (12/12 clases,
piloto 3), como en H7.1.

## D. HilbNets: transportes y familias de transición

Las tres clases de HilbNets [HILBNETS pp.23–25, App. E.2]: identidad congelada (= GCN, Ec. 27–29); O(d) libre como
producto de R reflexiones de Householder, con det = (−1)^R (Ec. 32–37); circulante ortogonal = conmutante del
corrimiento cíclico ∩ O(d) = F*diag(λ)F con |λ| = 1 y fase de Nyquist fijada en 1 (Ec. 38–48).

| Clase HilbNets | Familia de RNN | Monoide generado | Juicio |
|---|---|---|---|
| identidad | atención lineal (transición I) | trivial: sólo conteos | real |
| circulante ortogonal | diagonal compleja de módulo 1, rotaciones tipo RoPE | abeliano (toro) | real salvo base fija y \|λ\| = 1 |
| producto de R Householder | DeltaNet (I − βkkᵀ), DeltaProduct | no abeliano; O(d) por Cartan–Dieudonné | real si β = 2; con β < 2 son contracciones, no isometrías |
| — | diagonal real en [0,1] (Mamba-2) | aperiódico, contrae | sin análogo: HilbNets sólo usa isometrías |

**D1 (en un árbol no hay nada que aprender en el transporte)** [PROBADO-AQUÍ]. Sea un árbol con raíz r y transportes
ortogonales con P_{j→i} = P_{i→j}ᵀ. Sea O_v el transporte compuesto de r a v. Entonces P_{j→i} = O_iO_jᵀ en cada
arista, y Δ_F = D(L_k ⊗ I_d)Dᵀ con D = diag(O_v). El espectro y los filtros g(Δ_F) son los de la identidad, salvo
una rotación fija por nodo. Sólo lo rompen las partes no invariantes de gauge: una no linealidad coordenada a
coordenada o una lectura en base fija. ∎

**D2 (dónde está la holonomía de una RNN)** [PROBADO-AQUÍ, es definicional]. Una RNN lineal es una conexión sobre
el bouquet B_A: una fibra ℝ^d y un transporte M_a por lazo. Su "holonomía" es el monoide generado por {M_a}, el
monoide de transiciones. La secuencia es el levantamiento de la palabra al cubriente universal (el árbol de A*),
donde la holonomía es trivial (D1). Todo vive en el transporte al extremo, g(w) = M_{w_T}⋯M_{w_1}. El grafo de un DFA
es una fibración sobre ese mismo bouquet (A1), y el DFA mínimo es la base mínima (A2).
**La correspondencia es real al nivel del grupo generado, no del camino.**

**HilbNets → RNN.** (i) La paridad del determinante (Ec. 36): con exactamente R reflexiones por token, todas las
transiciones tienen el mismo det. Restringe qué representaciones se alcanzan, no qué grupos. (ii) El alineamiento por
núcleo (Ec. 15, Procrustes en §6.3 de la nota) sirve para inicializar transiciones de un alumno desde pares de estados
del profesor [CONJETURA de utilidad]. (iii) El "piso de proyección" de la Tabla 1 mide el error de un paso; en
seguimiento de estado se acumula sobre productos, así que no es la métrica correcta.
**RNN → HilbNets.** (i) La teoría de expresividad dice qué holonomías alcanza cada clase en grafos con ciclos: la
circulante sólo abelianas. Explica por qué alcanza para tráfico con desfasajes [CONJETURA]. (ii) Los algoritmos WY/UT
calculan productos largos de Householder: holonomía en ciclos largos. (iii) Una advertencia para su App. B, que
propone medir la holonomía de cabezas de atención [HILBNETS p.20]: el grafo causal es un DAG y los pesos softmax no
son ortogonales. Hacen falta ciclos no dirigidos y una parte polar elegida a mano. En secuencias, el objeto correcto
es D2.

## E. Implicaciones para LLMs

**(a) Tamaño de estado a expresividad fija.**
[VELARDE] Los Teos. 1–2 [p.3] acotan la capacidad de distinguir grafos. En un camino dirigido con tokens, el árbol de
entrada de la posición t codifica el prefijo, así que cada posición es su propia fibra [PROBADO-AQUÍ]. En un lote,
comparten fibra las posiciones con prefijo idéntico: es el *prefix caching* que ya se usa [CITADO-L].
**Las fibraciones no triviales están en el grafo de estados, no en el de la secuencia.**
[NUESTRO] Con una capa y lectura lineal, el costo mínimo a función fija es rank H_f (B1), y con lectura inyectiva de
un grupo, d_min (B4). Definimos el **rango restringido a una clase** C: d_C(f), la mínima dimensión de una realización
con todas las M_a ∈ C. Vale d_C(f) ≥ rank H_f, con igualdad si C es cerrada por semejanza. Ejemplos [PROBADO-AQUÍ]:
- paridad ±1: diagonal, d = 1;
- S₃ inyectiva con letras (12) y (23): cada una es una reflexión en ℝ² (D₃), así que d = 2 = rank;
- A₅: rotaciones del icosaedro, cada una producto de 2 reflexiones, así que DeltaProduct con 2 por token alcanza d = 3;
- cualquier clase conmutativa con S₃ inyectiva: d_C = ∞, porque f dependería sólo del vector de conteos.

[CONJETURA] d_C es la celda "menor costo a expresividad fija" del protocolo. Decidir su valor es ∃ℝ
(`critica_matematica.md` #6), pero un testigo da la cota superior y B4 la inferior.

**(b) Compresión con presupuesto de KL; destilar en una recurrencia de dimensión d.**
[NUESTRO + PROBADO-AQUÍ] B5 es un diagnóstico de caja negra: basta consultar al profesor en u·v. Para una atención
softmax de una capa con pesos aleatorios, el piso relativo en d = 8 es 2–9·10⁻⁵ sin codificación posicional y
0.7–3·10⁻³ con PE sinusoidal [VERIFICADO-NUM, `pilot1b_out.txt`]. Sin PE la salida depende sólo del token actual y de
las proporciones del prefijo (ver d), y el Hankel decae rápido.
[VERIFICADO-NUM, piloto 3] A igual dimensión, la truncación espectral le gana a la fibración suave de r = 2 en
adelante. La fibración suave sólo gana en r = 1. Además necesita un espacio de estados finito, que un Transformer no
tiene. Para destilar un LLM en una recurrencia, la herramienta es espectral (Suresh et al., Lacroce et al.), no la
fibración. Lo nuestro aporta la cota B5 y su versión KL.

**(c) Fibraciones en pesos entrenados (MLPs) como compresión de ancho.**
[VELARDE pp.8–10, 21] Detectan neuronas sincronizadas por umbral ε y comprimen 5–6× las capas ocultas, con 95.73 %
de exactitud contra 97.67 % en MNIST. En la p.21 escriben ξ = |media de d|, que se anula si las diferencias se
cancelan; el código usa la media de |d| (`plot_mlp_fibrations_gral.py:55`, *average linkage*, umbral 0.3). En el
repositorio público `multilayer_fibers` guarda tamaños de fibra que `forward` no usa (`models.py:36–64`), y no
encontramos el Alg. 2 (FB-GD).
La p.21 afirma que sincronía para todo x hace "esperable" árboles de entrada isomorfos. Es falso: las ReLU muertas
están sincronizadas en 0 con pesos arbitrarios, y son 40–60 % de los nodos según su Fig. 4d [VELARDE p.8]
[PROBADO-AQUÍ, contraejemplo].
[NUESTRO] Una fibración exacta de una capa es atar los pesos de entrada de cada fibra (la copia Δ_P del comonoide);
la base suma los pesos de salida. P2.3 da el valor atado óptimo, un promedio con pesos de Fisher, y su costo; P5.6
sigue abierta. Para el ancho de las FFN de un LLM, esto es fusión de neuronas, con arte previo directo (ZipIt!,
Model Folding; §10.2 de la nota). Velarde no agrega nada específico.

**(d) Fibraciones del grafo de atención.**
[PROBADO-AQUÍ] En atención causal sin PE, con k_s, v_s funciones del token,
o_t = Σ_a n_a(t) e^{q_t·k_a} v_a / Σ_a n_a(t) e^{q_t·k_a}. Depende sólo de x_t y de las proporciones n_a(t)/t: es la
equitatividad por **proporciones** de P1.2, no la de conteos de Velarde. Fusionar claves idénticas con sesgo
log n_a es exacto. Es la *proportional attention* de ToMe [CITADO-L], y fusionar KV es arte previo. Con PE absoluta o
RoPE, cada posición es su propia fibra. [HILBNETS p.20] lo de "atención como transporte" es una propuesta del App. B,
sin resultados.

## F. Pilotos (CPU, cada uno < 1 min)

**F1. Rango de Hankel** (`pilot1_hankel.py` → `pilot1_out.txt`; rango con σ_k > 10⁻⁹σ₁; bloques de largo ≤ 6–7, o el
grupo entero) [VERIFICADO-NUM]:

| f | rank H | DFA mín. (filas distintas) | d_fiel |
|---|---|---|---|
| (−1)^{#a} / [#a par] | 1 / 2 | 2 / 2 | 1 (Z₂) |
| [#a ≡ 0 mod m], m = 3, 4, 5 | m | m | — |
| cᵀR^{#a}b (inyectiva), m = 3, 4, 5 | 2 | — | 2 |
| [#a mod 4 ∈ {0,1}] | **3** | 4 | — |
| S₃: [π = e] / signo / inyectiva (estándar) / one-hot | 6 / 1 / **2** / 6 | 6 / 2 / — / — | 2 |
| A₅: [π = e] / inyectiva (perm. 4-dim) / inyectiva (icosaedro) | 60 / 4 / **3** | 60 | 3 |
| 2I: cᵀUb / (cᵀUb)² (60 valores distintos) | 2 / **3** | — | 3 sobre ℂ |
| A\*abA\* / (ab)\* (star-free) | 3 / 2 | 3 / 3 (la fila del sumidero es 0) | — |
| [#a = #b] (no regular), L = 4, 6, 8 | 9, 13, 17 | ∞ | — |
| WFA aleatorio de dim 6 | 6 | — | — |
| atención 1 capa, NoPE, L = 4, 5, 6 | 35, 41, 44 (12, 12, 11 con tol 10⁻³) | — | — |
| atención 1 capa, PE sinusoidal, L = 4, 5, 6 | 98, 185, 301 (36, 46, 56 con tol 10⁻³) | — | — |

**F2. Coloreo contra Moore/Hopcroft**: la tabla de A4 (1.3 s).

**F3. Fibración suave contra truncación espectral** (`pilot3_soft_vs_spectral.py` → `pilot3_out.txt`). PFA de n = 12
estados, |A| = 3, K = 3 bloques agrupables plantados, ruido logit σ, 5 semillas. KL del símbolo siguiente, pesado por
f(w), |w| < 6 (medias):

| σ | coloreo exacto | KL esp. r=2 / suave K=2 | r=3 / K=3 | r=5 / K=5 | r=8 / K=8 |
|---|---|---|---|---|---|
| 0 | 3 clases | 1.1e-3 / 2.6e-3 | 0 / 0 (exacto) | 0 / 0 | 0 / 0 |
| 0.1 | 12 clases | 1.0e-3 / 3.3e-3 | 4.3e-6 / 7.9e-6 | 1.4e-7 / 6.6e-6 | 3.1e-9 / 2.2e-6 |
| 0.3 | 12 clases | 1.0e-3 / 3.7e-3 | 3.8e-5 / 7.7e-5 | 1.4e-6 / 3.1e-5 | 5.1e-8 / 1.8e-5 |
| 1.0 | 12 clases | 3.5e-3 / 7.4e-3 | 7.6e-4 / 1.9e-3 | 1.1e-4 / 2.0e-3 | 6.7e-6 / 8.1e-4 |

- En r = 1 gana la suave (6.6e-3 contra 7.7e-3 con σ = 0): es el unigrama KL-óptimo, y la espectral optimiza ℓ₂.
- Con σ ≤ 0.3 la suave en K = 3 recupera la partición plantada: su KL es igual al del oráculo.
- Al subir K la suave casi no mejora y no es monótona (σ = 0.3: 7.7e-5 en K = 3, 3.7e-4 en K = 7). La partición no
  captura el ruido dentro de cada bloque.
- Para igualar a la espectral en r = 3, la suave necesitó K ≥ 5, o no llegó con K ≤ 8, en 4, 4 y 3 de 5 semillas
  (σ = 0.1, 0.3, 1.0). A la inversa, la espectral igualó a la suave de K = 3 siempre con r ≤ 4.
- La cota B5 se cumplió en las 320 comparaciones. La espectral queda entre 2× y 3.5× del piso; la suave, entre 3×
  (r = 1) y 10⁵× (r = 8).
- La espectral no dio probabilidades negativas en este régimen.

## G. Veredicto

**¿Ayudan las ideas de Velarde a diseñar token mixers? BAJO.**
- Los objetos exactos correctos (A2, A3) aparecen sólo con tres ajustes: invertir el grafo, colorear por la salida y
  podar. Con eso reproducen Moore (1956), Myhill–Nerode y el monoide sintáctico: es **reetiquetar**.
- Sus Teos. 1–2 no dicen nada sobre secuencias: en un camino, las fibras son triviales.
- La versión lineal, la que importa para recurrencias, es Fliess y Boreale, y supera estrictamente a las particiones
  (B3, F3).
- La sección de MLPs es agrupar activaciones, con una afirmación falsa (ReLU muertas) y código incompleto.

**Como instrumento: MEDIO-BAJO**, en tres lugares concretos:
1. B4 rescata la cota de "optimalidad demostrable" en un modelo preciso: una capa y lectura lineal. Con d_C da un
   certificado de dos lados para la celda "menor costo a expresividad fija" del protocolo de originalidad.
2. B5 es una cota inferior de destilación de caja negra, barata, para elegir la dimensión de un alumno lineal.
3. D2 unifica las clases de transporte de HilbNets con las familias de transición: el invariante es el monoide
   generado, no la holonomía de un camino.

**Qué es nuevo y qué no.** A1–A3 y B1–B3: conocidos (Grothendieck, Moore, Fliess, Boreale). El lema de
amalgamación es una observación. B4: prueba de cinco líneas; puede ser folklore, pero no la vimos enunciada en la
literatura de expresividad de RNN lineales [CONJETURA, búsqueda limitada]. B5: Eckart–Young; lo nuevo es usarlo como
cota de destilación con su versión KL. La fibración suave sobre autómatas es ALERGIA/MDI/agregación KL, y pierde
contra lo espectral.

**Próximos pasos propuestos.** (1) Agregar d_C y rank H, con testigos, al archivo de leyes del protocolo (banco:
paridad, Z_m, S₃, A₅, star-free; sólo CPU). (2) Medir colas de Hankel de logits centrados de GPT-2 small, con P y S
muestreados de texto, y compararlas con el error publicado de alumnos linealizados (no corrido). (3) No seguir con
fibraciones suaves para comprimir estados de mixers; para extraer autómatas interpretables, comparar contra MDI.
