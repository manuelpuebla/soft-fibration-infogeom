# Resultados — Fase 7 (regímenes): H7.1, H7.2, H7.4, H7.5, H7.7

**Fecha:** 2026-06-09. **Estado:** cinco hipótesis testeadas. **Una corrección grande** a Fases 4–6.

> **Revisión 2026-06-09.** Sincronizado con la auditoría externa (`research/auditoria-externa-2026-06-09.md`).

## Resumen ejecutivo
- **H7.4 ❌ (confound refutado):** el ranking de geometría es robusto al algoritmo de clustering.
- **H7.2 ⚠️ (K resolución):** la jerarquía K(ε) existe y KL marca el K topológico, pero elegir K sin oráculo es poco confiable.
- **H7.1 ✅ (victoria del suave):** el coloreo exacto se rompe con ruido de topología; el suave por features es inmune.
- **H7.5 ✅ (victoria de la dinámica):** observar en el tiempo denoisa donde el snapshot falla.
- **H7.7 ❌→ el eje es el RUIDO:** la frontera L2↔info-geom NO la gobierna K/d/sesgo sino **¿la geometría matchea el ruido?** → **corrige** el "L2 gana en datos reales".
- **Resultado unificador:** la geometría correcta = la del ruido, en las **dos** etapas (centroide *y* divergencia). La **dualidad completa**.

---

## Cómo corrimos cada test (detallado)

### H7.4 — ¿el "L2 gana a K alto" es un confound del algoritmo?
- **Mecanismo:** implementamos `clustering.kmeans_div` — k-means de Lloyd con **asignación por divergencia** y el **centroide apareado**: para KL el centroide óptimo es la media aritmética (centroide de Bregman derecho, Banerjee 2005); para Fisher-Rao el Fréchet; asignación vectorizada. (Refs: bregclus, klkmeans — implementamos propio por compatibilidad numpy-1.26/py3.14.)
- **Corrida (`run_algo.py`, 12 semillas, K oráculo):** comparamos **agglomerative-average** (el algoritmo de Fases 4–6) vs **kmeans_div**, para L2/KL/Fisher, en (A) pocas fibras (random K≈5, σ=0.3 logit, d=5) y (B,C) real K alto (les_mis K=52, karate K=27, d=20, σ=0.05 additive).
- **Resultado:** el **ranking de geometría es idéntico** bajo los dos algoritmos (A: KL/FR 0.93 > L2 0.79; B/C: L2 > KL). Como el agglomerative no tiene mínimos locales y ya da el ranking, ni Bregman power-k-means lo daría vuelta. → **refutado** el confound; resultados Fases 4–6 robustos al algoritmo. (k-means es peor en valor absoluto con la distribución sesgada real — ortogonal al ranking.)

### H7.2 — K como resolución (jerarquía K(ε))
- **Mecanismo (`run_kepsilon.py`):** dendrograma (`scipy.linkage`, average, sobre la matriz de divergencia simetrizada); K(ε) = clusters al cortar a umbral ε (`fcluster`); **persistencia** = el K con la **meseta más ancha** en log-ε. 15 semillas, L2 y KL, en pocas-fibras (random) y les_mis.
- **Resultado:** la jerarquía existe; en casos favorables (`fig_kepsilon.png`, seed 0) **KL marca una meseta clara en el K topológico y L2 no**. Pero en promedio la **selección no supervisada de K es poco confiable** (K_err +3 a +13). Se une a "elegir K es difícil" (van CH, gap-log, ancho-de-meseta). El marco variacional (rate-distortion / IB / deterministic annealing — Rose, Tishby) da la *teoría* (ε=temperatura, K emerge por transiciones de fase = nuestro diagrama de fases) pero no la selección gratis.

### H7.1 — ruido de topología (quasifibración)
- **Mecanismo:** `graphgen.perturb_edges(G, rate, rng)` — rewire de una fracción `rate` de aristas (quita rate·|E| y agrega otras tantas al azar).
- **Corrida (`run_topo.py`, 20 semillas):** instancias random (n_base=6, d=5, σ=0.3 **logit**). Para cada tasa de rewiring r∈{0,…,0.5}, medimos la **recuperación de la fibración LIMPIA** con: (i) **coloreo exacto** de G' perturbado; (ii) **suave nr=0** (clusterizar features, KL — ignora el grafo); (iii) **suave nr=1** en G' (L2/KL — message-passing en el grafo perturbado).
- **Resultado:** exacto **catastróficamente quebradizo** (r=0.05 → ARI 0.22; r=0.5 → 0.01). Suave **nr=0 inmune** (0.92 plano — las features no cambian con la topología). Suave **nr=1 es lastre** (degrada con r — el ruido estructural se propaga). → **bajo ruido de topología, confiar en features, no en el grafo.** `fig_topo.png`.

### H7.5 — sincronización (mirada dinámica)
- **Base teórica:** Golubitsky–Stewart: las celdas de una fibra sincronizan bajo cualquier dinámica admisible (balanced coloring = synchrony subspace). El Teorema 3 de Velarde *es* esto.
- **Corrida (`run_sync.py`, 20 semillas):** fibración plantada (random, d=5). Generamos **T observaciones ruidosas** (additive σ=0.4) del estado sincronizado (señal per-fibra constante). **snapshot** = 1 obs.; **trayectoria** = promedio de T obs. Para cada uno: ARI a oráculo K (KL) y el error de K por persistencia. T∈{1,…,32}.
- **Resultado:** la trayectoria **denoisa fuerte** — a σ=0.4 el snapshot falla (ARI 0.06) pero la trayectoria recupera **0.06→0.73** (T=32); el error de K baja 14.6→7.5. → la mirada dinámica (muchas observaciones en el tiempo) es **estructuralmente más robusta** y **ayuda** (no resuelve) la dificultad de K. `fig_sync.png`. *(Caveat: el efecto es el promediado de T obs.; el punto es que la dinámica te las da.)*

### H7.7 — la frontera de fase L2↔info-geom
- **Corrida 1 (`run_phase.py`, 12 semillas):** barrido K∈{5,…,24} × d∈{3,…,30}, σ=0.3 **logit**, oráculo; gap = ARI(KL) − ARI(L2). **Resultado:** gap **siempre positivo** (KL gana) y **NO colapsa en d/K** (a igual d/K, gap varía).
- **Corrida 2 (sesgo, inline):** K=16, d=10, σ=0.3 **logit**, variando la fracción de **singletons** (0→58%). **Resultado:** KL gana en *toda* fracción (gap +0.08 a +0.14). → el sesgo **no** flipea.
- **Corrida 3 (la decisiva):** *les_miserables* (K=52, d=20, el **mismo grafo**, solo cambia el ruido), con **σ EXPLÍCITO por columna** — cada familia de ruido vive en otro sistema de coordenadas → σ distinto:

  | ruido | σ | ARI_L2 | ARI_KL | gana |
  |---|---|---|---|---|
  | additive | 0.05 | 0.40 | 0.23 | **L2** |
  | logit | 0.3 | 0.94 | **1.00** | **KL** |
  | dirichlet | 0.3 | 0.14 | **0.46** | **KL** |

- **Resultado:** **el ganador depende SOLO del modelo de ruido.** El eje real de la frontera es **¿la divergencia de clustering matchea la geometría del ruido?** (additive es euclídeo-natural → L2; logit/dirichlet son info-geométricos → KL.) El *flip cualitativo* (additive→L2, logit/dirichlet→KL) es **robusto a σ** (verificado a 2 σ por modelo, en *les_miserables* y *karate*), así que no es cherry-picking de σ; pero "el mismo grafo, solo cambia el ruido" **también cambia σ**, y por eso la columna lo explicita.
- **Reproducibilidad:** antes esta tabla solo existía como corrida ad-hoc (no en script — `run_real.py` hardcodea `additive`); ahora es **reproducible** vía `src/run_real_multinoise.py` → `results/real_multinoise.csv`.
- *Caveat de circularidad:* en lo sintético este "matcheo" es en buena parte un **diccionario de consistencia** — el ruido logit se inyecta en coordenadas log (e-flat) y gana KL, la divergencia de esa misma estructura. Lo no-circular es la fila `dirichlet` (gana KL por **efecto de borde/picudez**, no por matchear la familia — dirichlet es m-flat en masa) y la medición del ruido en datos reales.

---

## Qué resultados ANTERIORES desmentimos (importante)

1. **"H2 NO transfiere a grafos reales / L2 gana"** (`resultados-real.md`, Fase post-6) → **FALSO como estaba.** Era un **artefacto del ruido `additive`** que elegimos en `run_real.py`. Con ruido apareado (logit/dirichlet), **KL gana en el grafo real** (les_mis KL=1.00 vs L2 0.94 con logit σ=0.3 — ver tabla de Corrida 3). **H2 SÍ transfiere.** Corregido en `resultados-real.md`, `REGISTRO.md` (Real-transfer ✅), `interpretaciones.md` §6.
2. **El framing "la ventaja info-geométrica es regime-específica (pocas fibras balanceadas, separadas)"** → **impreciso.** No es el régimen de *fibras* (K, d/K, sesgo) lo que decide, es el **modelo de ruido**. Con ruido info-geométrico, KL gana también con muchas fibras / apiñadas / sesgadas.
3. **A RE-VERIFICAR (probable mismo artefacto):** **H6.6** ("sin K oráculo, L2 más robusto a ε") usó `additive` σ=0.06 → su "L2 gana" es **probablemente también un artefacto del ruido**, no del modo-ε. Falta re-correr H6.6 con logit/dirichlet. (No lo desmentimos aún — lo flaggeamos.)

## El nuevo enfoque que esto habilita

**La dualidad COMPLETA: la geometría correcta = la del ruido, en las DOS etapas.**
- **Centroide / agregación** = MLE del ruido (H6.2, dualidad e/m).
- **Divergencia / clustering** = la apareada al ruido (H7.7).

Esto reescribe el proyecto: **el resultado central (info-geometría > euclídea) es más robusto de lo que creíamos** — transfiere a grafos reales, a muchas fibras y a sesgo, *con tal de que el ruido sea info-geométrico*. **El eje de la frontera de fase no es K, ni d/K, ni el sesgo — es: ¿la geometría matchea el ruido?** Prescripciones prácticas:
1. **Topología incierta → confiar en features** (H7.1).
2. **Observar la dinámica en el tiempo** para robustez (H7.5).
3. **Aparear la geometría (centroide + divergencia) al ruido** (H6.2 + H7.7).

## Punto 3 (H7.3) — Q3.1/Q3.2: ¿importa el soporte? OT vs info-geometría
- **Setup:** dos modelos de señal — *exchangeable* (Dirichlet, coordenadas intercambiables) vs *structured* (bump por posición sobre grilla ordenada); tres ruidos — additive/logit (puntuales) vs **transport** (mueve masa en el soporte); seis geometrías {L2, KL, Fisher-Rao, Hilbert, **Wasserstein-1D**}, K oráculo, 20 semillas. Infra nueva: `divergences.{hilbert,hellinger,wasserstein_1d}` (W1 cerrado para soporte ordenado, sin `POT`), `features.{structured_clean_features,transport_noise}`. `run_ot.py`.

| señal × ruido | gana | dato clave |
|---|---|---|
| exchangeable × additive | **L2** | OT **peor** (0.12 — métrica de base sin sentido) |
| exchangeable × logit | **KL/Fisher/Hilbert** (1.0) | OT peor (0.50) |
| structured × transport (shift grande) | **Wasserstein** | pero **marginal** sobre Fisher-Rao (0.55 vs 0.51 a shift=4; L2 colapsa a 0.37) |

- **Q3.1 (¿importa el soporte?): SÍ pero modestamente.** OT (support-aware) gana bajo transporte **por margen mínimo sobre Fisher-Rao**; el que **colapsa es L2**. Fisher-Rao captura el transporte *indirectamente* vía solapamiento (Bhattacharyya). *(Nota: para ranking/kNN "Fisher-Rao" aquí es Bhattacharyya/Hellinger — son funciones **monótonas del mismo coeficiente** $\sum\sqrt{p_i q_i}$, por lo que dan el **mismo ranking**; la `arccos` de Fisher-Rao no aporta nada sobre el Hellinger barato en estas tareas.)* En señales exchangeable, OT es el **peor** (métrica de base arbitraria).
- **Q3.2 (diccionario geometría↔ruido): confirmado** para additive→L2, logit→info-geom; la entrada **transporte→OT es DÉBIL** — la entrada limpia es transporte→**Fisher-Rao** (info-geom), no OT.
- **Q3.3 (Hilbert, preview):** sigue a KL en el régimen info-geométrico (1.0 en exchangeable×logit); alternativa, no claramente mejor.

- **Q3.4 (baricentro de Wasserstein):** la dualidad del centroide **se extiende a OT** — bajo **transporte**, el baricentro de Wasserstein es el **más fiel** (W1 a la verdad 0.840 vs aritmético/geométrico 1.04); promedia *posiciones*, no masas. (Celdas additive/logit confundidas por medir fidelidad en W1; la dualidad ahí ya está en H6.2.) No testeamos la parte "λ entrópico ≈ α" (requiere baricentro de Sinkhorn).
- **Q3.5 (costo):** en **1D OT NO es caro** — W1 cerrado (~10 µs/par ≈ KL ~8 µs), baricentro-W (60 µs) **más barato que Fréchet** (155 µs). El costo de OT es del **caso general** (soporte multidim → Sinkhorn O(d²)), no del 1D. → en 1D la razón para no usar OT no es el costo, es la **ganancia marginal** (Q3.1).

**⭐ La bisagra P3→P4 se resuelve: NO necesitamos OT (H7.3 cerrada).** Aun en su régimen "de local" (soporte estructurado + ruido de transporte) OT le gana solo **marginalmente** a Fisher-Rao — más barata, permutación-invariante, captura el transporte vía solapamiento. La dualidad del centroide se extiende a OT (transporte→baricentro-W) pero el efecto es chico, y en soporte general OT sería caro (Sinkhorn). → **El punto 4 (transformers) NO necesita OT; la info-geometría (Fisher-Rao/KL) alcanza.** Esto **simplifica P4** y acota al competidor Wasserstein-GNN.

## Qué falta de Fase 7 (puntos 3 y 4)
- **Punto 3 (geometrías competidoras):** **H7.3** — agregar **Hilbert/Hellinger** y el competidor **OT/Wasserstein** (`POT`); ¿OT vs info-geometría, cuándo gana cuál?
- **Punto 4 (sustrato real):** **H7.6** — grafos **dirigidos/con signo** (biológicos, Makse); **H7.8** — **soft-fibración sobre la atención de un transformer** (LLM). H7.7 le da una pregunta *medible*: **¿qué geometría tiene el "ruido" de la atención?** (e-flat por el softmax/exponential family → KL; o euclídea → L2) — eso predeciría qué geometría conviene en LLMs.

## Reproducibilidad
```bash
python src/run_algo.py        # H7.4  -> results/algo.csv
python src/run_kepsilon.py    # H7.2  -> kepsilon.csv + fig_kepsilon.png
python src/run_topo.py        # H7.1  -> topo.csv + fig_topo.png
python src/run_sync.py        # H7.5  -> sync.csv + fig_sync.png
python src/run_phase.py       # H7.7  -> phase.csv + fig_phase.png
pytest tests/                 # 79/79
```
