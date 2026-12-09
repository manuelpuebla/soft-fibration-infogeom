# Monoides compactos para mezcladores de tokens: viabilidad y corrección (propuesta p1)

8-dic-2026. Punto de partida: `originalidad/RESPUESTA_CORREGIDA.md` y `compilador/{INFORME,REVISION}.md`.
Todo lo que sigue está en `/private/tmp/claude-501/s/407049703035/scratchpad/monoides/p1/` (scripts `*.py`, salidas `*_out.txt`).

**Etiquetas.** [PROBADO-AQUÍ] con prueba en el texto · [VERIFICADO-NUM] con script y salida · [CITADO-L] leí abstract o texto · [CITADO-B] sólo resultado de búsqueda · [CONJETURA]. Los "hechos establecidos" del encargo los marco [CTX] y no los re-verifiqué, salvo donde digo lo contrario.

## 0. Resumen

- "Compacto" no alcanza como criterio. DeltaNet no comprime nada: la dimensión del conjunto de productos de k pasos es exactamente 6k hasta saturar en d²=36 (d=6). Lo que importa es que el producto se arme y se aplique con GEMMs. La definición A3 lo pide explícitamente, con un peso para lo que no es GEMM [VERIFICADO-NUM `e4_out.txt`].
- **Corrección a un hecho [CTX].** Las monomiales de PD-SSM **sí** tienen forma por chunks con GEMMs, sin pedir invertibilidad: dos niveles, como el chunking secundario de GLA. Da error 2.7e-16 contra la recurrencia, sin NaN con un 30 % de compuertas en 0, y entre 85 y 93 % de las operaciones son GEMM [VERIFICADO-NUM `c_out.txt`].
- "Fuera de lo afín" **colapsa** en tres lecturas:
  - lectura arbitraria con aritmética exacta: todo es afín de dimensión 2;
  - precisión finita: todo monoide es finito y por lo tanto lineal;
  - NFSM: su monoide es T_d, lineal one-hot.

  **Sobrevive** en dos lecturas precisas:
  - rango de Hankel infinito con lectura lineal o racional (tropical/Lindley) [PROBADO-AQUÍ];
  - robustez a perturbaciones η en precisión finita (2609.32447) [CITADO-L].
- La tensión "afín ⇒ autómatas definidos" contra "paridad por −1" se resuelve en el propio 2609.32447. Su teorema es en el peor caso sobre perturbaciones η > 0. Las cuentas con 0/1 son exactas pero "no robustas" (App. D) [CITADO-L]. Lo reproduje: el afín one-hot sigue S₅ sin error en 2·10⁵ pasos con η=0, y falla en t=7 877 con η=10⁻² [VERIFICADO-NUM `b_out.txt`].
- Indescomponible respecto de ⊕ es un filtro **demasiado débil**. diag(DeltaNet, PD-SSM) más un acople ε fijo pasa como indescomponible, con los mismos factores de composición. Hay que filtrar por la firma semisimple [VERIFICADO-NUM `e2_out.txt`].

## A. Definición utilizable por un verificador

**A1 (ley).** Una ley es una tupla L = (K, d, d_v, D, A, v, k, q):
- K es ℝ o ℂ;
- D es el dominio de parámetros, imagen de la parametrización;
- el estado es S ∈ K^{d_v×d}, con S_t = S_{t−1}A(θ_t) + v_t k_tᵀ y o_t = S_t q_t (la convención del piloto).

M_L es el monoide generado por A(D) y actúa sobre K^d por la derecha.

**A2 (esquema de codificación).** Es una tupla (E_k ⊆ K^{s(k)}, dec, ⊙, act) con:
- dec(enc(A₁…A_k)) = A₁⋯A_k;
- ⊙ : E_i×E_j → E_{i+j} homomórfico, con costo μ(i,j);
- act(e,S) = S·dec(e), con costo α(k)·d_v.

Se habla de:
- **Compacta** si s(k) ≤ s̄ para todo k.
- **Scan barato** si es compacta y μ = O(s̄). Así el scan de transiciones cuesta O(L·s̄) de trabajo y O(log L) de profundidad.
- **Crecimiento lineal** si s(k) = Θ(k). Ejemplo: WY, donde g_wy(k) = rango(P_k − c_k I) = min(k, d) [VERIFICADO-NUM].

**A3 (forma por chunks reducible a GEMM, con parámetros C, m₀, κ_o, κ_e).** Es un programa de línea recta P_C que calcula (o_1..o_C, S_C) a partir de (S_0, entradas del chunk). Sus operaciones se reparten en:
- W_g: GEMMs sobre (+,×) con las tres dimensiones ≥ m₀ (tile de tensor core, m₀ ≈ 16);
- W_o: elementales, gather/scatter y solves triangulares de tamaño ≤ C;
- W_e: trascendentes.

Requisitos:
- (i) (W_g+W_o+W_e)/C = O(d·d_v + C(d+d_v) + d²) por token, sin término d³;
- (ii) **dominancia en tiempo**: κ_o·W_o + κ_e·W_e ≤ W_g;
- (iii) entre chunks pasa sólo S;
- (iv) equivalencia exacta en D, con las condiciones laterales explícitas, y error en la precisión destino ≤ τ veces el del secuencial en una suite adversa congelada.

Pesos para H100, de cocientes de picos publicados [CITADO-B]:
- κ_o ≈ 15: FP32 sin tensor core 67 TF contra BF16 denso ≈ 989 TF;
- κ_e ≈ 256: 3.9 TF de funciones especiales contra 989 TF de matmul, según el blog de FlashAttention-3.

**Cómo lo chequea un verificador.**
- (i)–(iii): se traza la ejecución (TorchDispatchMode, como A8 de REVISION) y se clasifica cada op por forma.
- (iv): Lean para el álgebra (§E5) y pruebas diferenciales del código ejecutado.
- s(k) y μ se leen del esquema. g(k) se mide (§E4).

## B. ¿Qué es "fuera de lo afín"?

Sea f : Σ* → K la función entrada-salida de una ley desde h₀. Su matriz de Hankel es H_f[u,v] = f(uv).

**B1 (colapso con lectura arbitraria, aritmética exacta)** [PROBADO-AQUÍ]. Con Σ = {0..m−1} se toma:
- z_t = (z_{t−1}+x_t+1)/(m+1);
- ℓ_t = ℓ_{t−1}+1.

El par (z,ℓ) determina la palabra: z da los dígitos 1..m en base m+1 y ℓ el largo. Toda f es entonces ρ(z,ℓ) para alguna ρ, así que toda recurrencia es afín de dimensión 2 "en un levantamiento". c3 mostró que en float64 se pierde hacia los 60 tokens [CTX].

**B2 (lectura lineal: criterio exacto)** [PROBADO-AQUÍ]. Hay una realización lineal de dimensión n con lectura lineal ⇔ rango(H_f) ≤ n.
- (⇒) H[u,v] = cᵀL_vL_u z₀ factoriza con rango ≤ n.
- (⇐) Sea W = span{u ↦ f(uv) : v ∈ Σ*}. W es cerrado por el corrimiento g ↦ g(·x) y contiene a f. Una base g₁..g_n da φ(u) = (g_i(u))_i, con φ(ux) = L_xφ(u) y lectura lineal.

Es el teorema de Fliess y la versión Koopman del mismo argumento.

**B3 (Lindley, h ← max(0, h+x), x ∈ {±1}, está genuinamente fuera)** [PROBADO-AQUÍ, VERIFICADO-NUM].

Primera parte: para toda ψ inyectiva, rango(H_{ψ∘f}) ≥ N−1 sobre palabras de largo ≤ 2N.
- Se toman u_x = (+1)^x y v_c = (−1)^c, con f(u_xv_c) = (x−c)⁺.
- Se resta ψ(0)·J. Las filas x=1..N y las columnas c=0..N−1 forman una matriz triangular con diagonal ψ(1)−ψ(0) ≠ 0.
- Medido con rango exacto mod p (que es cota inferior del rango sobre ℚ): da n+1 para n=1..6, tanto con ψ = id como con 3^h y h². El contador h+x da rango 2.

Segunda parte: f ≠ ρ∘g para toda g lineal de dimensión n y toda ρ racional de grado ≤ δ.
- La sucesión x ↦ N(G_cL^x z₀) es recurrente lineal de orden ≤ r = C(n+δ,δ), porque los polinomios de grado ≤ δ forman un espacio invariante bajo la composición con L.
- Se anula en x = 0..c. Si c ≥ r−1, se anula idénticamente.
- Entonces 1 = f(u_{c+1}v_c) obliga a D = 0, lo cual es absurdo.

Esto cubre las lecturas proyectivas, porque lo lineal-fraccional tiene δ=1.

**B4 (a nivel de monoide)** [PROBADO-AQUÍ, VERIFICADO-NUM].
- Si existe un levantamiento lineal finito con φ inyectiva, entonces M_L embebe en M_n(K). La restricción a span φ(X) es una representación fiel.
- El monoide bicíclico ⟨p,q | pq=1⟩ no embebe en ningún M_n(K). Si ρ(1) = E, en im E se tiene PQ = id. Una inversa a un lado es inversa a los dos lados, así que QP = E y ρ no es inyectiva.
- En matrices tropicales triangulares 2×2 sí embebe: P = ((0,1),(−∞,1)), Q = ((0,0),(−∞,−1)), E = ((0,0),(−∞,0)). Se cumple PQ = E y QP ≠ E, y las 625 formas normales q^ip^j con i,j < 25 tienen imágenes distintas (aritmética entera).
- La acción h ↦ (max(a+h₁, b+h₂), c+h₂) determina (a,b,c). Por lo tanto el monoide de mapas también es bicíclico.

**B5 (cartas y levantamientos que SÍ linealizan)** [PROBADO-AQUÍ salvo donde se indica].
- (LSE,+) es (+,×) sobre matrices no negativas, por conjugación con exp.
- Softplus h ← log(1+e^{h+x}) es afín en u = e^h. Rango de Hankel 2 en esa carta, 11–15 en la carta h [VERIFICADO-NUM].
- Lo proyectivo es lineal en dimensión d+1. PGL_n es lineal vía Ad, de dimensión n²−1, porque el núcleo de Ad son los escalares. El numerador y el denominador tienen rango 2 y el cociente 57 de 63 [VERIFICADO-NUM].
- Carleman: hay levantamiento lineal finito ⇔ existe un subespacio finito de polinomios, invariante por composición, que contiene la lectura (por B2).

**B6 (precisión finita)**.
- Todo monoide es finito, y por lo tanto lineal: regular, o one-hot sobre los estados alcanzables [PROBADO-AQUÍ]. La diferencia es sólo **cuantitativa**: tamaño de codificación y costo contra la dimensión lineal fiel mínima.
- O bien es de **robustez**. 2609.32447 (Teo. 4.1) dice que un afín con ρ(A_w) ≥ 1 para alguna w no es η-robusto, y que si ρ < 1 para toda w sólo realiza autómatas definidos [CITADO-L].
- NFSM: Φ_x(h) = rd(θ_x rd(h)), donde rd es el one-hot del argmax. Su elemento de scan es σ ∈ T_d, con composición por gather, d⌈log₂d⌉ bits y combinación en O(d) [CITADO-L]. **Su monoide es lineal (one-hot); lo no afín es sólo la restauración fuera de los códigos.**

**Veredicto B.** La distinción colapsa salvo en dos formulaciones, y el protocolo tiene que elegir una:
- (α) rango de Hankel infinito con lectura lineal o racional de grado acotado, en aritmética exacta;
- (β) η-robustez en precisión finita, con el modelo de 2609.32447.

"Afín en un levantamiento más grande" es indistinguible de "no afín" en cualquier otra lectura.

## C. Inventario de candidatos

Modelo fijado para la columna "Expresividad (fp)": 1 capa, fp32, alfabeto finito, lectura arbitraria del estado, correcta en las corridas reales con T ≤ 2²⁰. La columna "η-robusta" usa el modelo de 2609.32447.

| Familia | Cierre | s(k) | Scan (μ) | Chunk A3 / tensor cores | Expresividad (fp) | η-robusta | Estabilidad |
|---|---|---|---|---|---|---|---|
| Diagonal [0,1] (SSD, GLA) | sí | d | O(d) | sí / sí | star-free (Sarrof et al.) [CTX] | definidos [CITADO-L] | factorizada desborda; log-espacio [CTX] |
| DPLR/WY (DeltaNet, GDN, DeltaProduct) | sí | Θ(dk) hasta d² | denso d³ | sí (UT) / sí | PNC¹-completo [CITADO-L, abstract sin modelo de precisión] | ρ=1 ⇒ no [CITADO-L] | UT con β≈2 viola tolerancias [CTX] |
| Columna-monomial (PD-SSM) | sí (f₁∘f₂, a₁[f₂]a₂) [PROBADO-AQUÍ, Lean §E5] | d + d log d bits | O(d) gather | **sí, dos niveles; 9–12 % no-GEMM** [VERIFICADO-NUM] / parcial | cualquier DFA de d estados [CITADO-L] | no: con D contractivo, definidos [CITADO-L] | 0/1 exacto; sin log ni división [VERIFICADO-NUM] |
| NFSM | sí (T_d) | d log d bits | O(d) gather | no hace falta (no hay escritura aditiva); hay que producir θ_x ∈ ℝ^{d×d} por token [CITADO-L]: GEMM si es una proyección lineal [CONJETURA] | DFA de d estados | **sí** [CITADO-L, VERIFICADO-NUM] | argmax: gradiente straight-through |
| Tropical (max,+) d×d | sí | d² | d³ tropical | **no exacta**; vía LSE_β el error es ≤ log n/β, y con R=10 hay no finitos desde β=100, con R=100 desde β=10 [VERIFICADO-NUM] | ⊇ Booleano: NFA de d estados [PROBADO-AQUÍ]; contadores con piso hasta 2²⁴ | [CONJETURA] no; es 1-Lipschitz en ‖·‖∞ [PROBADO-AQUÍ] | sin productos; el nivel deriva y hay que restar el máx. |
| Lindley (tropical 2×2 afín) | sí | 2 | O(1) | prefijo-max, sin GEMM | fuera de lo lineal (B3) | [CONJETURA] no | exacto en enteros |
| (LSE,+) / softmax como scan | sí (conjugada) | d² o d+2 | sí | sí, GEMM en carta exp con desplazamiento (FlashAttention) | = lineal no negativo; para una query fija el monoide es conmutativo [PROBADO-AQUÍ] | — | exp pesa κ_e ≈ 256 [CITADO-B] |
| Booleano (∨,∧) | sí | d² bits | d³ vía GEMM entero + umbral, exacto [PROBADO-AQUÍ] | prefijos cúbicos; sin análogo de WY [CONJETURA] | NFA de d estados; lineal fiel vía subconjuntos de dimensión ≤ 2^d−1 [PROBADO-AQUÍ] | — | discreto; el entrenamiento necesita relajación |
| Lineal-fraccional | sí (PGL_{d+1}) | (d+1)² | denso | hereda la del levantamiento d+1 | = lineal d+1 con lectura racional; no hace Lindley (B3) | [CONJETURA] no | renormalizar en coordenadas homogéneas |
| Afín a trozos general / max-afín | en PL | crece [CONJETURA: exponencial en k] | no compacto | no | — | — | — |
| Nilpotente (Heisenberg, firma de nivel 2) | sí, BCH finita | dim G | polinomial | sí: Σ_{s<t} x_s x_tᵀ es un GEMM enmascarado [PROBADO-AQUÍ] | sin torsión: Z₂ sólo con lectura mod | — | entradas ~T^n/n!, desborda [PROBADO-AQUÍ] |
| \tilde{SL}₂(ℝ) (ángulo levantado) | sí | 4+1 | O(1) con cociclo de vueltas [CONJETURA] | [CONJETURA] | sin representación fiel finita [CITADO-B] | — | — |

**Lectura de la tabla.** Los únicos candidatos fuera de lo lineal en el sentido (α) son el tropical, Lindley y \tilde{SL}₂, y los tres pierden la forma por chunks con GEMM exacta. El único en el sentido (β) es NFSM, que ya está publicado y es lineal a nivel de monoide.

Dedup: la equivalencia de series tropicales es indecidible (Krob, 1992/1994) [CITADO-B]. La de autómatas con pesos en un cuerpo es polinomial (Tzeng, 1992) [CITADO-B]. **Salir del cuerpo cuesta la deduplicación por comportamiento.**

## D. Costo a expresividad fija: qué se puede medir sin H100

**Medible en la Mac, sin valor predictivo de tiempos en H100:**
- censo de operaciones de A3 (W_g, W_o, W_e y formas), que no depende del hardware;
- error numérico en fp32 y bf16 emulado;
- memoria de intermedios.

Medido acá [VERIFICADO-NUM `d_out.txt`]:
- (max,+) por difusión cuesta 78–255× un GEMM fp32 en CPU (Accelerate) y 9.5–175× en MPS, con n = 128–512;
- fp16 en MPS no es más rápido que fp32.

**No medible:** tiempos en H100, el backward eficiente y bf16 en tensor cores. Coincide con [CTX]: CPU y MPS no predicen H100.

**Datos publicados que sirven:**
- FA3: el exp es 256× más lento por operación que el matmul en H100 [CITADO-B];
- SIMD² (ISCA 2022): instrucciones de matriz para semianillos (min-plus, max-plus, or-and…) dan, emuladas, 10.63× promedio y hasta 38.59× sobre CUDA optimizado [CITADO-B]. Es decir, hoy un semianillo no estándar corre un orden de magnitud por debajo de su potencial con hardware dedicado, que H100 no tiene;
- picos de H100: FP32 67 TF y BF16 denso ≈ 989 TF [CITADO-B].

**Proyección (modelo, no medición)** [CONJETURA]. En la monomial de dos niveles, W_o/W_g ≈ 0.08–0.13. Con κ_o = 15 se tiene κ_o·W_o/W_g ≈ 1.2–2.0: **no cumple A3(ii)**. Pasa lo mismo que con el KDA por pares (mismos FLOPs, ~9× más lento en CPU [CTX]).

**Plan mínimo honesto (2 semanas, sin GPU, más ≤ 10 H100-h):**
1. Fijar celdas en el modelo de §C, por ejemplo "DFA de n estados en 1 capa" o "S₅ exacta hasta 2¹⁶".
2. Para cada ley que llena una celda, censo A3 y error adverso.
3. Rankear por κ_o·W_o + κ_e·W_e + W_g, sólo como filtro.
4. Medir en H100, fwd+bwd, únicamente los 2–3 sobrevivientes contra GLA, DeltaNet y FLA-DPLR al mismo d.

El costo a expresividad fija no responde si esa celda le importa a la pérdida de LM. Las sintéticas no la predijeron (ρ entre −0.24 y 0.21) [CTX].

## E. Piezas del protocolo

**E1. Deduplicar módulo conjugación.**

| Caso | Decidibilidad | Fuente |
|---|---|---|
| Tuplas dadas (A_i), (B_i) | Polinomial y determinística (Chistov–Ivanyos–Karpinski 1997; Brooksbank–Luks) | [CITADO-B] |
| Tuplas dadas, versión simple | Aleatorizada: núcleo de X ↦ XA_i − B_iX más un elemento al azar, invertible c.p.1 por Schwartz–Zippel | [PROBADO-AQUÍ] |
| Clasificar | "Salvaje" | lo da la consigna; no lo re-verifiqué |
| Familias con parámetros semialgebraicos | ∃X ∀θ ∃φ: XF(θ)X⁻¹ = G(φ) (y recíproca) es una sentencia de primer orden sobre ℝ, decidible por Tarski–Seidenberg; costo práctico [CONJETURA: inabordable salvo d chico] | [PROBADO-AQUÍ] |

Demo [VERIFICADO-NUM `e1_e3_out.txt`]:
- con tuplas conjugadas, el núcleo tiene dimensión 1 y X se recupera ∝ X₀;
- con dos muestras de la misma familia DeltaNet, sin correspondencia, da "no conjugadas". **El test de tuplas no decide igualdad de familias.**

**Propuesta.**
- Refutar con invariantes baratos y conjugación-invariantes: rango(A−I), dim Alg, dim rad, dim de Lie y g_dim(k).
- Aceptar sólo con un testigo (X, ψ) dado por el agente, chequeado con PIT y con la inclusión de dominios.
- Para leyes tropicales, la deduplicación por comportamiento es indecidible (Krob).

**E2. Indescomponibilidad respecto de ⊕.** V es indescomponible ⇔ el conmutante End_A(V) es local. Sobre ℝ hay que juntar las órbitas {λ, λ̄}. Hay algoritmos exactos polinomiales (CIK 1997, que también descompone en sumandos) [CITADO-B].

Demo [VERIFICADO-NUM `e2_out.txt`]:

| Caso | Resultado |
|---|---|
| DeltaNet (β en (0,1) y en (0,2)) y PD-SSM | conmutante de dimensión 1, brecha de valores singulares ~10¹⁵: indescomponibles |
| Q·diag(DN₆, PD₅)·Q⁻¹ con cond(Q) = 1.9 | dimensión 2; idempotente de rango 5 con ‖E²−E‖ = 8e-16 y ‖[A,E]‖/‖A‖ = 1.3e-15 |
| Escalar a·I | dimensión 36 |
| Rotación 2×2 | indescomponible sobre ℝ (conmutante ≅ ℂ), descomponible sobre ℂ |

Tres trampas:
- **Muestras:** C(muestras) ⊇ C(F). Por eso "indescomponible con las muestras" es sano. Con m < d muestras de DeltaNet, en cambio, el conmutante mide 1+(d−m)², un falso "descomponible". Hacen falta m ≥ d.
- **Tolerancia:** con un acople ε el segundo valor singular es ≈ 3ε. Con tolerancia 10⁻⁷ y ε = 10⁻⁹ dice "descomponible"; con 10⁻¹³ dice "indescomponible".
- **Filtro débil:** [[DN₆, εC],[0, PD₅]] es indescomponible para todo ε ≠ 0, con dim Alg = 91 y dim rad = 30. Su parte semisimple mide 61 = 36+25, igual que la suma directa. Lo mismo pasa con lo afín: dim Alg = 11, rad = 5.

**Corrección.** Deduplicar por factores de composición y firma semisimple (dim Alg − dim rad, con Dickson y la forma traza), no sólo por ⊕.

**E3. Descomposición respecto de ⊗.**
- En base fija: M = A⊗B ⇔ rango R(M) = 1 (Van Loan–Pitsianis) [PROBADO-AQUÍ]. Conjugando, los valores singulares pasan a ser [10.7, 7.6, 7.1, 5.3]: **no es invariante** [VERIFICADO-NUM].
- Módulo conjugación, para familias conexas, hay un test **sano** de indescomponibilidad. Si s tiene espectro real positivo, exp(t log s) está en la clausura de Zariski de ⟨s⟩ [PROBADO-AQUÍ, esbozo: caracteres con λ^m = 1]. Por eso dim Lie⟨log muestras⟩ > máx(m²+n²−1) descarta X(GL_m⊗GL_n)X⁻¹.
- Medido [VERIFICADO-NUM]: DeltaNet d=6 da 36 > 12, así que es indescomponible; DN₂⊗DN₃ da 12, igual conjugada.
- Para grupos finitos (PD-SSM, ±1) el test no informa. Quedan los algoritmos de reconocimiento de grupos matriciales: Leedham-Green–O'Brien, Ankaralioglu–Seress y GAP `IsTensor`, que exige irreducibilidad y puede devolver "unknown" [CITADO-B]. Decidir ⊗ con parámetros es otra vez una sentencia de primer orden [PROBADO-AQUÍ]. Sin algoritmo práctico completo [CONJETURA].

**E4. Puntaje g(k)** [VERIFICADO-NUM `e4_out.txt`, d=6].

| Ley | g_dim(1,2,3,4,6,8) | g_wy(k) | g_grow (alfabeto de 3) |
|---|---|---|---|
| Mamba-2/SSD | 1,1,1,1,1,1 | 0 | — |
| GLA | 6,…,6 | 0 | 969 = C(19,3) con K=16: polinomial |
| DeltaNet β∈(0,1) y β∈(0,2) | 6,12,18,24,36,36 (**iguales**) | min(k,6) | 1.6 bits/paso: libre (exponencial) |
| Gated DeltaNet | 7,13,19,25,36,36 | min(k,6) | — |
| DeltaProduct n_h=2 | 12,24,36,… | min(2k,6) | — |
| PD-SSM (σ fija) | 6,…,6 (**igual que GLA**) | 6 | S₅: satura en 120 |

Qué separa y qué no:
- **Separa** constante de creciente y DeltaProduct de DeltaNet (doble velocidad).
- **No separa** β∈(0,1) de β∈(0,2) (paridad), ni PD-SSM de GLA (DFA contra abeliano).
- g_grow separa finito, polinomial y libre, pero necesita un alfabeto finito fijado por una persona.

Conclusión: g es una señal del lado del **costo** y tiene que ser vectorial, junto con el dominio espectral. No es una señal de calidad.

**E5. Lean congelado y pruebas diferenciales.** El instrumento sirve con imports puntuales [VERIFICADO-NUM: Lean, `e5_lean_log.txt`]:
- el control negativo `1 = 2` falla;
- se probó `colMon_mul`, el cierre columna-monomial sin invertibilidad que usa §C, con axiomas estándar y `example` de no vacuidad;
- el mutante f₂∘f₁ falla.

Viabilidad:
- **lemas de cierre:** baratos (minutos);
- **teorema de la plantilla UT con r ≥ 1:** ~2 meses estimados [CTX];
- **forma de dos niveles:** [CONJETURA] semanas.

Condiciones:
- (1) Una sola fuente. El IR que alimenta al generador es el objeto del enunciado (REVISION B2).
- (2) La suite adversa, con compuertas 0 y negativas, β≈2 y L no múltiplo de C, se congela junto con el hash de los enunciados.
- (3) Lean no cubre flotantes. Ahí van las pruebas diferenciales contra fp64 o mpmath.
- (4) El agente sólo agrega pruebas. Se compara el tipo elaborado y se controla `#print axioms`.

## F. Veredictos

| Objeto | Viabilidad | Corrección | Razón |
|---|---|---|---|
| Lugar 1: monoides compactos fuera de lo afín | VIABLE CON CONDICIONES | CORREGIR | Hay que elegir (α) o (β) (§B). En (α) existen candidatos, pero pierden GEMM exacto y la deduplicación es indecidible. En (β) el arte previo es NFSM y su monoide es lineal. [CONJETURA] rendimiento bajo. |
| Lugar 2: menor costo a expresividad fija | VIABLE CON CONDICIONES | CORREGIR | Hacen falta celdas en un modelo fijo, el costo A3 con pesos κ y H100 para los sobrevivientes. Hay un candidato concreto: PD-SSM con dos niveles. El competidor 2610.28887 [CTX] busca dentro de lo afín sin certificados. |
| E1 deduplicar por conjugación | tuplas: VIABLE; familias: VIABLE CON CONDICIONES | CORREGIR | Para tuplas es polinomial. Para familias, decidible pero inabordable: testigo más invariantes. Lo tropical es indecidible. |
| E2 indescomponible (⊕) | VIABLE | CORREGIR | El test funciona en la dirección sana, pero es un filtro débil: hay que usar la firma semisimple y m ≥ d muestras. |
| E3 descomposición (⊗) | VIABLE CON CONDICIONES | CORREGIR | Sólo hay un test sano de "no ⊗" para familias conexas. Para grupos finitos hace falta álgebra computacional de grupos. |
| E4 g(k) | VIABLE | CORREGIR | Es barato pero no separa expresividad. Usarlo como vector del lado del costo. |
| E5 Lean congelado + diferencial | VIABLE CON CONDICIONES | CORRECTO | El instrumento está verificado. El costo está en los teoremas de chunks y el enlace con el código exige una sola fuente. |
| [CTX] "monomiales sin chunks con matmul" | — | FALSO | Forma de dos niveles exacta, verificada. Lo que falta es la dominancia en tiempo, A3(ii). |
| [CTX] "afín en precisión finita ⇒ definidos" | — | CORREGIR | Vale en el modelo η-robusto. Con 0/1 la aritmética es exacta y no robusta (App. D de 2609.32447). |

## Reproducir

```
PY=/private/tmp/claude-501/s/407049703035/scratchpad/venv_np2/bin/python; cd .../monoides/p1
$PY -I e2_indecomp.py; $PY -I e4_gk.py; $PY -I b_lift.py; $PY -I c_monomial_chunk.py
$PY -I d_semiring_bench.py; $PY -I e1_e3_conj_tensor.py     # cada uno < 10 s
```
