# Plan de experimento --- Fibraciones de Velarde + visión de Information Geometry

**Proyecto:** `gdl_info`. **Stack:** Python. **Estado:** Fase 0 (arranque).

## Contexto en una frase

Velarde et al. (*Fibration Symmetries in GDL*, arXiv:2408.15894) encuentran la **fibración mínima** de un grafo dirigido con un *balanced coloring* **exacto y combinatorio**, y la usan para comprimir GNNs sin pérdida (Teorema 3: nodos de la misma fibra tienen features idénticos). Nuestro agregado: cuando los features de los nodos son **distribuciones** (filas softmax de atención = puntos del símplex), la igualdad exacta nunca se cumple y la fibración colapsa a singletons; hace falta una **fibración suave**. La pregunta es con qué **geometría** se mide ese "suave": la euclídea ($L_2$) o la **info-geométrica (Bregman/KL)**, que es la canónica del símplex dually-flat.

---

## 1. Preguntas que el experimento quiere resolver

- **P1 (¿tiene sentido la fibración suave?):** ¿una versión *aproximada* del balanced coloring recupera la fibración exacta de Velarde en el límite sin ruido?
- **P2 (¿la geometría importa? --- pregunta central):** sobre features distribucionales con ruido, ¿la divergencia de Bregman/KL detecta las fibras mejor y más establemente que $L_2$?
- **P3 (¿la compresión conserva información?):** colapsar una fibra por el **centroide de Bregman** (= m-proyección), ¿conserva más información que el promedio aritmético?

## 2. Hipótesis de trabajo

- **H1 --- Consistencia.** En el límite limpio ($\sigma\to 0$, tolerancia $\varepsilon\to 0$), el coloreo suave recupera la fibración mínima **exacta**.
  *(H0: no la recupera. Esperado: la recupera --- es el sanity check de que la formulación suave está bien planteada.)*
- **H2 --- Consistencia geométrica (la que decide el proyecto).** Bajo ruido $\sigma>0$, el método **Bregman/KL** recupera las fibras plantadas con **mayor exactitud** y **mayor estabilidad respecto de $\varepsilon$** que $L_2$.
  *(H2₀: no hay diferencia entre Bregman y $L_2$ --- la geometría no aporta. H2ₐ: Bregman > $L_2$. Este es el contraste que justifica --- o no --- toda la idea.)*
- **H3 --- Proyección que conserva información.** Contraer cada fibra por el centroide de Bregman conserva más información (menor error de reconstrucción / mejor desempeño downstream) que por la media aritmética.
  *(H3₀: igual. H3ₐ: Bregman conserva más. Versión empírica de "estadístico suficiente = fibración".)*

Un **resultado negativo** (H2₀ no se rechaza) también es valioso: significaría que sobre estos features la geometría euclídea alcanza, y conviene saberlo antes de invertir en demostraciones.

## 3. Cómo usamos el paper de Velarde

- Su **balanced coloring exacto** (§4.3) es nuestro **generador de ground truth** y el **baseline exacto** contra el que comparamos.
- Su **Teorema 3** (mismos-fibra → features iguales) es el **enunciado exacto** que la versión suave aproxima y debe recuperar en el límite (H1).
- Su esquema de **compresión $G\to B$** (§2.1.3) es lo que **generalizamos** a features distribucionales (H3).
- Sus **datasets** (QM9, BRCA-TCGA) quedan para una **Fase 2 de validación en datos reales**, no para el toy.
- **No** re-demostramos nada: usamos los teoremas *ya probados* (Velarde; Amari para Bregman/proyecciones) como andamiaje. Lean queda para *después* y *solo si* la evidencia justifica formalizar los teoremas **nuevos** (H1–H3).

## 4. Organización del experimento (pipeline)

La clave del diseño es **aislar una sola variable**: dentro del mismo lazo de refinamiento, reemplazar `(media aritmética + L2)` por `(baricentro de Bregman + KL)`, y nada más.

1. **Grafos sintéticos con fibración plantada.** Levantar un base $B$ chico a un $G$ dirigido que tiene a $B$ como fibración mínima exacta → conocemos el mapa `nodo → fibra` (ground truth).
2. **Features distribucionales.** A cada nodo, una distribución en el símplex; igual dentro de la fibra en el caso limpio.
3. **Ruido controlado** de magnitud $\sigma$ sobre las distribuciones (y opcionalmente las aristas): mismos-fibra quedan *cerca pero no iguales*.
4. **Refinamiento suave, dos variantes idénticas salvo la geometría:** baseline `(media + L2)` vs tratamiento `(baricentro de Bregman + KL)`; sub-opción centroide izq/der (e- vs m-proyección).
5. **Métricas vs ground truth:** acierto de recuperación (ARI/NMI), curvas de robustez vs $\sigma$ y $\varepsilon$, consistencia en el límite, y fidelidad de compresión.

---

## 5. Esquema de fases

> Notación: **[construir]** = infraestructura nueva nuestra; **[reutilizar]** = de terceros.

### Fase 0 --- Setup
- **Tareas:** estructura del repo (`src/`, `research/`, `external/`, `tests/`); entorno Python + `requirements.txt`; clonar e inspeccionar el repo de Velarde; fijar estructuras de datos (grafo dirigido + atributo de distribución por nodo).
- **[reutilizar]:** repo de Velarde (su balanced coloring); NetworkX; NumPy/SciPy/scikit-learn.
- **Entregable:** repo que corre un "hello graph" y reproduce un coloreo exacto de juguete.

### Fase 1 --- Ground truth: coloreo exacto + generador de lifts
- **Tareas:** (a) wrapper/implementación del **balanced coloring mínimo** sobre grafos dirigidos (reusar el de Velarde o implementar la partición equitativa más gruesa) y validarlo en ejemplos chicos; (b) **generador de lifts**: dado $B$ y tamaños de fibra, producir $G$ dirigido con $B$ como fibración mínima exacta + el mapa `nodo→fibra`; (c) sanity: el coloreo exacto sobre $G$ recupera las fibras plantadas.
- **[construir]:** `balanced_coloring.py`, `graphgen.py`.
- **[reutilizar]:** algoritmo de Velarde, NetworkX.
- **Entregable:** dado un $B$, generar $G$ y verificar que coloreo exacto = fibras plantadas.

### Fase 2 --- Features distribucionales + modelo de ruido
- **Tareas:** asignar a cada nodo un punto del símplex $\Delta^{d-1}$ (igual dentro de la fibra en limpio); definir el **modelo de ruido** parametrizado por $\sigma$ (p.ej. perturbación en logits + softmax, o ruido Dirichlet); barrido de $\sigma$.
- **[construir]:** `features.py` (símplex + ruido).
- **Entregable:** familia de instancias $(G, \text{features}, \sigma)$ reproducible por semilla.

### Fase 3 --- Refinamiento suave (el corazón: L2 vs Bregman)
- **Tareas:** un único lazo de **soft balanced coloring** parametrizado por `(agregación, divergencia)`: agregación de las distribuciones de in-vecinos = media aritmética **vs** baricentro de Bregman; agrupamiento a tolerancia $\varepsilon$ bajo $L_2$ **vs** KL/Bregman; sub-opción centroide izq/der. Salida: una partición (fibración suave) por `(σ, ε, método, semilla)`.
- **[construir]:** `soft_coloring.py`, `divergences.py` (L2, KL, Bregman + centroides).
- **Entregable:** función `soft_fibration(G, features, method, eps) -> partición`.

### Fase 4 --- Métricas y evaluación de hipótesis
- **Tareas:** acierto de recuperación (ARI/NMI vs ground truth); consistencia ($\sigma,\varepsilon\to0$ → ¿= fibración exacta?); curvas de robustez (acierto vs $\sigma$ y vs $\varepsilon$, L2 vs Bregman); fidelidad de compresión (colapsar $G\to B$ por cada centroide → error de reconstrucción y/o proxy downstream); repetición sobre semillas + intervalos de confianza; test formal de H2.
- **[construir]:** `metrics.py`, `experiment.py` (runner del barrido), `plots.py`.
- **[reutilizar]:** scikit-learn (ARI/NMI/clustering), Matplotlib.
- **Entregable:** tablas + figuras que aceptan/rechazan H1, H2, H3.

### Fase 5 --- Análisis y decisión
- **Tareas:** sintetizar resultados; nota corta de conclusiones; decidir próximos pasos: (a) validar en datos reales (QM9/BRCA con fibraciones de Velarde), (b) portar el kernel a Rust, (c) intentar las pruebas de H1–H3 (eventual formalización en Lean).
- **Entregable:** `research/resultados.md` con el veredicto sobre la pregunta central P2.

---

## 6. Infraestructura --- resumen

| A construir (nuestro) | A reutilizar (terceros) |
|---|---|
| `graphgen.py` (lifts con fibración plantada) | repo de Velarde (balanced coloring exacto) |
| `balanced_coloring.py` (ground truth) | NetworkX (grafos) |
| `features.py` (símplex + ruido) | NumPy / SciPy |
| `divergences.py` (L2, KL, Bregman, centroides) | scikit-learn (ARI/NMI, clustering) |
| `soft_coloring.py` (refinamiento parametrizado) | Matplotlib (figuras) |
| `metrics.py`, `experiment.py`, `plots.py` | *(Fase 2:* PyTorch/PyG solo si agregamos GNN downstream*)* |

## 7. Criterio de éxito

El proyecto **avanza** si rechazamos **H2₀** (Bregman > L2 de forma consistente y significativa bajo ruido) **y** confirmamos H1 (consistencia en el límite). H3 es deseable pero secundaria. Si H2₀ no se rechaza, el resultado (negativo, pero limpio) cierra la pregunta: sobre estos features la geometría euclídea alcanza.
