# Plan — Fase 7: regímenes de comportamiento (hipótesis candidatas)

**Estado:** registro de hipótesis candidatas — **a priorizar/debatir antes de testear.** Motivado por: (i) nuestras conclusiones son **regime-dependientes** (H2 se invirtió en datos reales y sin K oráculo); (ii) la búsqueda bibliográfica reveló regímenes que **no tocamos** y donde la historia puede volver a cambiar.

> Ver `REGISTRO.md` (qué se testeó) y `resultados-real.md` (el giro que motiva esto). Las fuentes están al final.

---

## Por qué Fase 7
El "teorema" que buscamos **no es universal — es un diagrama de fases.** Hasta ahora barrimos: ruido de *features*, K oráculo vs ε, σ/T/m/concentración, modelos de ruido, geometrías {L2, KL, Fisher-Rao, α-power}. **No** tocamos: ruido de *topología*, multi-resolución de K, geometría de Hilbert, otros algoritmos de clustering, la tarea de *sincronización*, grafos dirigidos/con signo. La literatura sugiere que varios de estos **invierten o matizan** las conclusiones.

## Hipótesis candidatas (a priorizar)

### H7.1 — Ruido en la TOPOLOGÍA (quasifibración) ⭐ prioridad alta
**Regimen:** links faltantes/espurios en el grafo (datos biológicos reales). El coloreo exacto **se vuelve inestable** (un edge cambia toda la partición). Hay que detectar fibraciones **aproximadas** tolerando perturbaciones de aristas.
**Por qué puede cambiar todo:** hasta ahora la topología era exacta y solo las features tenían ruido. Con topología ruidosa, el ground-truth K mismo es incierto → la pregunta "¿info-geom ayuda?" se mezcla con "¿qué partición es la verdadera?". Es **el régimen biológico real** (Boldi–Makse).
**Infra:** perturbar aristas (add/remove con prob), comparar coloreo exacto del grafo perturbado vs el limpio; ¿la versión suave es más robusta a ruido estructural? Conectar con `quasifibrations`.

### H7.2 — K como RESOLUCIÓN (jerarquía multi-resolución) ⭐ prioridad alta
**Regimen:** la fibración no es *una* partición sino una **torre** parametrizada por tolerancia: $K=K(\varepsilon)$ decrece al aflojar ε (la exacta = la más fina). K y ε son **duales**.
**Por qué importa:** desactiva en parte el caveat de H6.6 (no "adivinás" K — lo fija la resolución que pedís), y reformula el experimento: reportar el **dendrograma de fibraciones**, no un K fijo. Conecta con **graph coarsening** para GNN (super-nodos a resolución elegida) y profundidad de GNN.
**Infra:** barrer ε/tolerancia, registrar la jerarquía K(ε); medir estabilidad de cada nivel (¿hay "mesetas" de K robustas?).

### H7.3 — Geometrías competidoras: OT/Wasserstein vs info-geometría (+ Hilbert) ⭐ [PUNTO 3, detallado]

**Crux conceptual.** Info-geometría (KL/Fisher/Hilbert) es **permutación-invariante** (trata las d coordenadas del símplex como etiquetas intercambiables; mide diferencia "informacional"). **OT/Wasserstein** es **support-aware** (usa una métrica de base $d(i,j)$ sobre las coordenadas; mide el costo de **transportar** masa). **Pregunta madre: ¿importa la estructura del *soporte* para detectar fibras?** → completar el diccionario **geometría↔ruido** de H7.7 con la entrada "transporte". Competidor activo: línea **Wasserstein-GNN** (2506.09682, 2102.03450), mismo argumento que F5-b ("la media pierde la forma") pero con OT.

**Infra a construir.** (i) `POT` (Python Optimal Transport): distancia de Wasserstein exacta + **Sinkhorn** entrópico + **baricentro** de Wasserstein. (ii) `divergences.py`: `hilbert` (métrica de Hilbert del símplex, Nielsen–Sun, log-cross-ratio) y `hellinger`. (iii) `features.py`: generador **support-structured** (un *bump* sobre una grilla ordenada; las fibras difieren por la **posición** del bump = transporte), además del exchangeable (Dirichlet); y un **ruido de transporte** (jitter de masa sobre el soporte). Cross-check OT vs POT.

**Q3.1 — ¿importa el soporte? (DECISIVA).** *Hipótesis:* OT recupera mejor cuando las fibras difieren por **transporte** sobre soporte estructurado; info-geometría gana/empata cuando difieren **puntualmente** sobre soporte intercambiable. *Experimento:* dos modelos de señal (Dirichlet exchangeable vs bump-en-grilla por posición) con **separación inter-fibra calibrada igual** (control de dificultad) y mismo ruido; clusterizar con {L2, KL, Fisher, Hilbert, OT}, K oráculo, ≥20 semillas. *Decisión:* OT > info-geom en el estructurado **y** info-geom ≥ OT en el exchangeable. *Falsada si* OT no gana ni con soporte estructurado (→ no aporta, se descarta).

**Q3.2 — completar el diccionario geometría↔ruido.** *Hipótesis:* cada geometría es el detector apareado a un ruido: L2↔additive, KL↔logit, Fisher↔Hellinger, **OT↔transporte**; bajo ruido de transporte **OT > KL > L2**. *Experimento:* sobre señales support-structured, aplicar {additive, logit, transporte}; clusterizar con todas; tabla **ganador × ruido**. *Decisión:* OT gana **solo** bajo transporte, cada geometría bajo su ruido (extiende H7.7). *Falsada si* el patrón de matching no se da (p.ej. L2 gana bajo transporte).

**Q3.3 — Hilbert como alternativa barata.** *Hipótesis:* Hilbert matchea el mismo ruido que KL (ambas log-based), recupera ≥ KL, a menor costo. *Experimento:* incluir Hilbert/Hellinger en la tabla de Q3.2; medir recuperación + wall-clock. *Decisión:* Hilbert ≈ KL en matching+recuperación y más barato → drop-in. *Falsada si* Hilbert no sigue el régimen info-geométrico (se comporta como L2 o errático).

**Q3.4 — baricentro de Wasserstein y la tensión fidelidad↔separabilidad.** *Hipótesis:* el baricentro de Wasserstein cae en la **misma frontera de Pareto** (H6.1); la regularización entrópica λ actúa como el knob α (afilar↔suavizar). *Experimento:* computar el baricentro OT de las distribuciones de una fibra junto a los centroides m/e/Fréchet/α; ubicarlo en el plano (sesgo, ARI); barrer λ. *Decisión:* el baricentro OT traza la misma frontera; λ ≈ α. *Falsada si* no exhibe el trade-off (domina o es dominado en todo).

**Q3.5 — costo vs beneficio.** *Hipótesis:* la ganancia de OT (donde existe: soporte estructurado + transporte) **no** justifica su costo fuera de ese nicho; la info-geometría es Pareto-mejor (recuperación/costo) en el régimen exchangeable. *Experimento:* medir costo por distancia {L2, KL, Fisher, Hilbert, OT-exacto, OT-Sinkhorn} en dimensión d; plot recuperación-vs-costo. *Decisión:* OT Pareto-eficiente solo en el nicho. *Falsada si* Sinkhorn es barato y competitivo en todo (cae la objeción de costo).

**Q3.6 — relevancia LLM (la BISAGRA con el punto 4, NO se testea aún).** *Hipótesis:* las filas de atención tienen un soporte con geometría (embeddings de tokens) **informativa** para detectar fibras → OT (métrica de base = embeddings) detectaría fibras de atención mejor que info-geometría. *No se corre ahora* (es punto 4). Su respuesta la **predice Q3.1/Q3.2** sobre datos sintéticos.

**⭐ Cómo el punto 3 reescribe el punto 4 (decidir P3 ANTES de P4):**
- Si Q3.1/Q3.2 → **OT importa solo con soporte estructurado + ruido de transporte**, el punto 4 se **scopea**: la pregunta pasa a "¿la atención tiene soporte estructurado y ruido de transporte?" (medible). Si no → **info-geometría barata alcanza**, OT no agrega → **simplifica P4**.
- Si Q3.1/Q3.2 → **OT gana ampliamente** (aun sin estructura obvia), P4 **debe** incluir OT y la línea Wasserstein-GNN es el competidor a vencer.
- En cualquier caso, **el veredicto de P3 reescribe el plan de P4** — por eso lo decidimos primero.

### H7.4 — Algoritmo de clustering
**Regimen:** usamos aglomerativo-average. Nielsen usa **k-means++/k-center**. El ordenamiento L2-vs-infogeom podría depender del algoritmo (linkage, centroide).
**Infra:** k-means(++) Bregman, k-center, spectral; re-correr el ranking.

### H7.5 — SINCRONIZACIÓN dinámica (la tarea original de fibraciones) ⭐ base teórica sólida
**Base teórica que NO teníamos:** nuestro *balanced coloring* es **exactamente** el *synchrony subspace* de la teoría de **coupled cell networks de Golubitsky–Stewart** (décadas de literatura). Teorema central (Stewart–Golubitsky–Pivato): *un conjunto de celdas es robustamente sincrónico ⟺ están en la misma clase de una relación de equivalencia balanceada (= partición equitativa)*. O sea: las particiones equitativas = subespacios de sincronía invariantes para *toda* dinámica acoplada en ese grafo. Esto **funda** el puente Velarde↔dinámica (el Teorema 3 de Velarde *es* sincronización de cluster) y da peso a H7.5. Reciente: *Generic balanced synchrony patterns* (2510.08187, 2025); *Synchronization and equitable partitions in weighted networks* (Chaos 2018) → conecta con H7.6.
**Regimen:** detectar **sincronización aproximada** de un sistema dinámico sobre el grafo (no recuperación estática). La métrica de éxito cambia (sincronización, no ARI).
**Infra:** modelo dinámico (osciladores Kuramoto / consensus) en las fibras + ruido; medir si la geometría ayuda a detectar los clusters sincronizados.

### H7.6 — Grafos DIRIGIDOS / pesados / con signo
**Regimen:** las redes biológicas reales son dirigidas (regulación: activación/represión = signo) y pesadas. Usamos sociales no-dirigidos (fibras pendant-twin "fáciles").
**Por qué:** la fibración dirigida (in-trees) es la genuina de Velarde/Makse; el signo cambia la estructura de fibras.
**Infra:** cargar una red de regulación génica dirigida (Network Data Repository / RegulonDB).

### H7.7 — Distribución de tamaños de fibra (sesgo) y régimen d/K
**Regimen:** vimos que "pocas balanceadas" vs "muchas apiñadas" invierte la conclusión, pero no lo barrimos sistemáticamente. La concentración de distancias en alta-d ([cluster-validation high-d]) es el mecanismo.
**Infra:** barrer explícitamente #fibras, sesgo de tamaños, y d/K, mapeando la **frontera de fase** donde L2 deja de ganar.

### H7.8 — Soft-fibración sobre las filas de atención de un transformer (puente LLM) ⭐ novedad
**Regimen:** un transformer es message-passing sobre un grafo **completo, blando y aprendido** (los pesos de atención); las **filas de atención son softmax = puntos del símplex** = exactamente nuestro objeto. El WL discreto de Velarde **no aplica** a la atención blanda → la simetría interesante (aprendida, semántica) cae de **nuestro** lado continuo/geométrico.
**Hipótesis-puente:** en un transformer entrenado, ¿hay **fibras suaves** (tokens/cabezas con patrones de atención parecidos), detectables con nuestro soft-coloring sobre las filas de atención? ¿Aparecen la tensión fidelidad↔separabilidad y el over-smoothing en la atención real?
**Sub-preguntas concretas:**
- **Cabezas redundantes** = fibras de cabezas → compresión = *head pruning*.
- **Roles de token** (entidades, función-words) que atienden parecido = fibras suaves de tokens.
- **Over-smoothing** = *representation collapse / anisotropía* a lo largo de las capas (problema conocido en LLMs) — ¿el centroide lo afecta? (F5-c dice que no).
- La **agregación de atención** (promedio ponderado de values) *es* el centroide → ¿la tensión compresión-vs-discriminación se ve en capas reales?
**Infra:** modelo preentrenado chico (`transformers`/`torch` — dep nueva, más pesada); extraer matrices de atención / representaciones por capa; correr `soft_coloring`/`structural` sobre las filas softmax.
**Caveat:** dirección **novedosa y no validada** (fibración-simetría sobre transformers parece inexplorada); es un puente conceptual, no un resultado. Requiere setup real + cuidado.

## Cómo se relaciona con Velarde (GDL)
Ver la discusión en la sesión: Velarde dice que la fibración (= 1-WL / coloreo balanceado) es **la** simetría de las GNN (acota expresividad, explica redundancia, Teorema 3 = same-fiber → same feature). Nosotros agregamos la **lente info-geométrica** para el caso realista (features = distribuciones softmax, ruidosas) y encontramos un **diagrama de fases**. Fase 7 = mapear ese diagrama en los regímenes que *de verdad* aparecen en GDL: topología ruidosa (datos reales), multi-resolución (= profundidad/coarsening de GNN), sincronización (= Teorema 3 dinámico).

## Posicionamiento: dónde estamos parados (mapa de la comunidad)
- **Línea de Velarde/Makse** (fibración como sesgo de GNN, compresión, expresividad) → el paper salió en **PNAS 2026**. La continuación es el programa de fibraciones de Makse (quasifibraciones, conectoma). **Somos la extensión info-geométrica de esto.**
- **Competidor/primo activo (Fases 5/6):** la línea **Wasserstein/OT-GNN** hace lo nuestro con OT en vez de info-geometría (misma premisa "la media pierde info distribucional"). → no es rival a ignorar: **a comparar** (H7.3) y a usar para posicionar.
- **Base teórica (H7.5):** **Golubitsky–Stewart / coupled cell networks** = la cara dinámica de las fibraciones (balanced coloring = synchrony subspace).
- **WL-transformers (H7.8):** **Müller & Morris** (ICML 2024) ya alinean transformers con k-WL — pero desde *expresividad*, no detección de fibras suaves sobre la atención. Nuestro ángulo continuo/detección sigue libre.
- **Dos nichos desocupados (nuestra contribución potencial):** (i) fibración × **info-geometría de la agregación** (Fases 5/6); (ii) **soft-fibración sobre la atención** de un transformer (H7.8).

## Bibliografía (indexada en `biblioteca/geometric-deep-learning/`)
- Velarde–Parra–Boldi–Makse, *Role of Fibration Symmetries in GDL* (arXiv:2408.15894, **PNAS 2026**) — la semilla.
- Boldi–Makse et al., *Quasifibrations of Graphs* (arXiv:2111.06999) — H7.1.
- Nielsen & Sun, *Clustering in Hilbert simplex geometry* (arXiv:1704.00454) — H7.3, valida el diagrama de fases.
- Morone–Makse, *Fibration symmetries uncover building blocks* (PNAS, arXiv:2006.06826) — fundacional, K/n biológico.
- *Fibration sync in C. elegans connectome* (arXiv:2305.19367); *Multi-body systems* (arXiv:2510.11207) — H7.5.
- *Cluster validation in high-dimensional spaces* (arXiv:2201.05214) — H7.7.
- **Wasserstein Hypergraph NN** (arXiv:2506.09682, 2025); **Wasserstein GNN** (arXiv:2102.03450) — competidor OT, H7.3 / Fases 5-6.
- **Golubitsky–Stewart–Török**, *Patterns of synchrony in coupled cell networks* (+ *Generic balanced synchrony*, arXiv:2510.08187) — base de H7.5.
- **Müller & Morris**, *Aligning Transformers with Weisfeiler–Leman* (arXiv:2406.03148, ICML 2024) — H7.8.
