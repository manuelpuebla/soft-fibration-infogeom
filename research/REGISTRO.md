# REGISTRO maestro — hipótesis, experimentos, conclusiones (cross-fase)

**Índice único de TODO lo testeado.** Consultar ESTO antes de planificar, correr o "investigar" algo nuevo.
Convención: ✅ confirmada · ❌ refutada · ⚠️ parcial/matizada · ⏳ pendiente.
Última actualización: 2026-06-09 (**revisión por auditoría externa** --- `research/auditoria-externa-2026-06-09.md`).

> **Revisión 2026-06-09 (auditoría).** Re-ejecución real + cotejo bibliográfico. Cifras mayormente reproducibles; matices materiales (ya incorporados abajo): la **dualidad** es un *diccionario de consistencia* en sintético (recuperás en la geometría que inyectaste), no un descubrimiento; "**Fisher-Rao en crudo**" → **Bhattacharyya/Hellinger** (idénticos para kNN); el null de **β** corregido (≈0, no 0.21); la **poda** es direccional (19/30, p=0.10); el pivote **H7.7/Real-transfer** ahora reproducible (`run_real_multinoise.py`); **H6.3** es vínculo mecanístico (generaliza Caliński-Harabasz). Teoremas candidatos en `consolidado §8`.

---

## 1. Tabla maestra de hipótesis

| ID | Hipótesis (qué testeamos) | Estado | Resultado clave | Evidencia (script · figura) | Doc |
|----|---------------------------|--------|-----------------|-----------------------------|-----|
| **H1** | consistencia: σ→0 recupera la fibración exacta | ✅ | ARI=1 a σ=0 (todos los métodos) | `run_main.py` | resultados.md |
| **H2** | divergencia info-geom > L2 para recuperar (**K oráculo**) | ✅ | KL/Fisher-Rao > L2; ventaja ↑ con ruido; frac_better→1.0; CI excluye 0 a σ≥0.3; ambos ruidos | `run_main.py` · `fig_recovery.png` | resultados.md |
| **H3** | ¿qué centroide conserva mejor al comprimir? | → dualidad | depende del ruido → ver *dualidad e/m* | `run_main.py` · `fig_compression.png` | resultados.md |
| **dualidad e/m** | el centroide insesgado = MLE del ruido (estimación aislada) | ✅ | m-flat→aritmético, e-flat→geométrico; insesgado→0 con n, sesgado→piso | `run_duality.py` · `fig_duality.png` | resultados.md |
| **F5-a** | pooling intra-fibra hace al grafo *esencial* | ✅ | rescata recuperación (m=8: ARI 0.05→0.99) — pero **geometría-agnóstico** (L2 también) | `run_structural.py` | resultados-fase5.md |
| **F5-b** | la dualidad del centroide se traduce a *recuperación* | ❌ **anti** | el menos sesgado (fiel) recupera **peor**; el que **afila** (e) separa mejor → **tensión fidelidad↔separabilidad** | `run_structural.py` · `fig_decoupling.png` | resultados-fase5.md |
| **F5-c** | el afilado resiste el over-smoothing | ❌ **refinado** | over-smoothing (consenso) es **geometría-agnóstico**; el geométrico resiste el **ruido por ronda**, no el over-smoothing | `run_oversmoothing.py` · `fig_depth.png` | resultados-fase5.md |
| **H6.1** | frontera de Pareto fidelidad↔separabilidad (knob α) | ✅ | $a^\*$(recup)≈−0.25 ≠ $a$(fidelidad)≈0.75; óptimo de recup **interior** | `run_alpha.py` · `fig_pareto.png` | resultados-fase6.md |
| **H6.2** | el $a$ óptimo depende del ruido | ✅ | $a$-fidelidad sigue al ruido (m-flat→m, e-flat→e); **forma** de frontera ruido-dependiente (trade-off vs afilado-gratis) | `run_alpha.py` · `fig_pareto.png` | resultados-fase6.md |
| **H6.3** | el ratio Bregman between/within predice el ARI (mecanismo) | ✅ | **Spearman +0.976** (n=10; generaliza **Caliński-Harabasz**, vínculo *mecanístico* no hallazgo independiente); additive+logit colapsan en una curva | `run_alpha.py` · `fig_bregman_anova.png` | resultados-fase6.md |
| **H6.5** | el cúbico de Amari $\|T\|$ es el motor de la tensión | ⚠️ **modula** | Spearman +0.771 (dirección correcta), pero **no único** (ganancia no se anula en el centro) | `run_cubic.py` · `fig_cubic.png` | resultados-fase6.md |
| **H6.6** | info-geom más robusta a ε **sin K oráculo** | ⚠️ **artefacto additive (corregido)** | el "L2 más ε-robusto" era del ruido additive; **re-verificado**: logit→KL gana (vent 7.1× vs L2 4.5×), dirichlet σ0.15→KL (9.6× vs 8.3×). La ε-robustez sigue la **dualidad** (geometría=ruido), no es contingente a K. *(`run_eps_noise.py` alineado a dirichlet σ=0.15 en la revisión.)* | `run_eps.py`, `run_eps_noise.py` | resultados-fase6.md ⚠️ |
| **ε-select** | el ratio de Bregman selecciona ε sin oráculo | ❌ | sobre/sub-segmenta; no rescata la ventaja (buen *predictor*, mal *selector*) | `run_eps_select.py` | resultados-fase6.md |
| **H6.4** | confirmar a profundidad realista (T=2–4) | ⏳ parcial | ya usamos T=4 en Fase 6; falta barrido sistemático 2–4 | — | — |
| **H6.7** | el trade-off mapea a downstream (GNN real) | ⏳ | no hecho | — | — |
| **Real-transfer** | ¿H2 transfiere a grafos reales? | ✅ **sí (corregido)** | el "L2 gana" era **artefacto del ruido additive**; con ruido apareado (logit/dirichlet) **KL gana en el grafo real** (les_mis logit σ=0.3: KL=1.00 vs L2=0.94; additive σ=0.05: gana L2). H2 transfiere. **Ahora reproducible** (`run_real.py` hardcodea additive; ver `run_real_multinoise.py`) | `run_real.py`, `run_real_multinoise.py` | resultados-real.md ⚠️ |
| **H7.4** | ¿el "L2 gana a K alto" es confound del algoritmo? | ❌ **no (refutada)** | el ranking de geometría es **idéntico** bajo agglomerative *y* Bregman/Fisher k-means → robusto al algoritmo | `run_algo.py`, `clustering.py` | — |
| **H7.2** | K(ε): ¿la jerarquía revela el K topológico (meseta)? | ⚠️ a medias | la meseta existe (KL la marca) pero la **selección no supervisada de K es poco confiable** | `run_kepsilon.py` · `fig_kepsilon.png` | — |
| **H7.1** | ¿el suave resiste el ruido de topología que rompe al exacto? | ✅ **sí** | coloreo exacto **catastróficamente quebradizo** (5% rewiring → ARI 0.22); suave por **features (nr=0) inmune** (0.92 plano); usar el grafo perturbado (nr≥1) es **lastre**. *Bajo ruido de topología, confiar en features no en el grafo* | `run_topo.py` · `fig_topo.png` | — |
| **H7.5** | ¿la mirada dinámica (observar en el tiempo) supera al snapshot? | ✅ **sí** | trayectoria denoisa fuerte (ARI 0.06→0.73 con T) donde el snapshot falla; K-recovery mejora (error 14.6→7.5) pero no se resuelve | `run_sync.py` · `fig_sync.png` | — |
| **H7.7** | ¿la frontera de fase L2↔info-geom es d/K o sesgo? | ❌→ **es el RUIDO** | ni d/K ni sesgo de fibras colapsan la frontera; el eje real es **el modelo de ruido** (additive→L2, logit/dirichlet→KL) = dualidad del lado clustering. **σ explícito por columna** (additive 0.05/logit 0.3/dirichlet 0.3); flip **robusto a σ**; ahora **reproducible** (antes ad-hoc). *Diccionario de consistencia (no descubrimiento; ver consolidado §1.3).* Corrige Real-transfer | `run_phase.py` (d/K, solo logit), `run_real_multinoise.py` · `fig_phase.png` | resultados-fase7.md |
| **H7.3 (Q3.1–Q3.5)** | ¿importa el soporte? ¿OT > info-geom? (CERRADA) | ⚠️ **modesto / OT NO vale** | OT gana bajo transporte pero **marginal sobre Fisher-Rao**; en exchangeable es el **peor**. Q3.4: el baricentro-W es el centroide apareado al transporte (extiende la dualidad). Q3.5: en 1D OT es barato (caro solo en soporte general). **Bisagra P3→P4: NO necesitamos OT → simplifica P4** | `run_ot.py`, `run_otbary.py`, `divergences`(hilbert/hellinger/wasserstein_1d + baricentro) | resultados-fase7.md |
| **H7.6 (a–d)** | ¿fibración y dualidad en GRN reales dirigidas/con signo? | ✅ (a/b/c) / ⚠️ (d) | GRN reales (E.coli/levadura/B.subtilis) **fibración riquísima** (74–96% nodos en fibras); el **signo afina** (+30%); la **dualidad transfiere** (additive→L2, logit/dirichlet→KL); ruido topología: exacto brittle/suave inmune pero **cruce tardío** (fibras grandes) | `biodata.py`, `run_bio.py`, `run_bio2.py` | resultados-fase7-real.md |
| **H7.8 (a–e)** | ¿geometría del ruido de atención? ¿cabezas=fibras? over-smoothing? downstream? | ✅ b/d, ⚠️ c/e | **ruido de atención MULTIPLICATIVO** (β=0.77, 6 capas; bert 0.76/gpt2 0.62; null euclídeo verdadero ≈0, proyectado 0.21; **sub-lognormal** → "e-flat puro" por afinar); cabezas: clustering **estable** entre mitades de textos (ARI 0.93 = *estabilidad*, no vs fibras-verdad), L2 mejor en agregados; **over-smoothing real** (0.08→0.59, = anisotropía conocida); **head-pruning vía fibras direccional pero NO signif.** (19/30, binomial p=0.10; 3.36 vs 3.82). **Downstream crudo: Hellinger (≡ Fisher-Rao) 0.245 > KL 0.232 > L2 0.195 solo en tarea diagnóstica; en downstream real empatan** (corregido el 8-dic-2026: el "5× y KL patológico" era un bug de NumPy; ver bitácora) | `attention.py`, `run_attn*.py`, `run_attn_beta_null.py`, `run_attn_prune.py`, `run_attn_down.py` | resultados-fase7-real.md |

**La gran síntesis:** dos geometrías, dos roles. La **divergencia** (clustering) decide la recuperación → info-geom > L2 **con K oráculo** (H2); sin oráculo, la geometría que matchea el ruido es la más ε-robusta (H6.6 re-verificado: la "inversión" era artefacto del ruido additive). El **centroide** (agregación) decide la compresión (MLE/dualidad) pero para recuperación hay una **tensión fidelidad↔separabilidad** (F5-b) gobernada por el **ratio between/within** (H6.3, mecanismo cerrado) y modulada por el **cúbico** $\|T\|$ (H6.5). El **pooling** hace útil al grafo (F5-a) geometría-agnósticamente.

---

## 2. Resultados ya conocidos — NO re-derivar

- **KL/Bregman > L2 para clusterizar distribuciones** ya es conocido (Banerjee et al. 2005, *Clustering with Bregman Divergences*). Nuestra **novedad** es la conexión a fibraciones / agregación en message-passing, **no** esto.
- Centroide **derecho** de Bregman = media aritmética = **MLE**; centroide **izquierdo** = media geométrica (e-proyección). (Nielsen.)
- α-conexiones de Amari: α=+1 (e), −1 (m), 0 (Fisher); el gap e/m lo gobierna el **cúbico de Amari–Čencov** $T_{ijk}=\partial^3\varphi$ ($=0\Rightarrow$ e=m).
- **ANOVA de Bregman**: Total = Within + Between (exacto para media aritmética + Bregman). **= la *Bregman information* de Banerjee 2005** (no es novedad nuestra).
- **between/within = índice de Caliński-Harabasz** (1974) generalizado a Bregman; "el ratio predice recuperación" es *lore* de validez de clustering (vínculo mecanístico, H6.3), no hallazgo nuestro.
- **Fisher-Rao ≡ Hellinger ≡ Bhattacharyya para ranking/kNN**: $d_{FR}=2\arccos(\sum\sqrt{p_iq_i})$ y Hellinger son monótonas del mismo coeficiente → mismo orden de vecinos. "Fisher-Rao gana" en kNN/clustering = "Hellinger gana"; Fisher-Rao solo aporta en el *centroide* (Fréchet). NO acreditar Fisher-Rao por lo que da Hellinger.
- **"K por transiciones de fase al bajar T" = deterministic annealing de Rose** (1990/1998); no re-derivar.
- **Over-smoothing** (convergencia a consenso) es **geometría-agnóstico** (lo confirmamos, F5-c). NO intentar "mitigarlo con e-proyección".
- El centroide **geométrico explota (log) en el borde del símplex** (ruido dirichlet) → **artefacto**. Usar ruido `additive` interior para desambiguar.

**Panorama de la comunidad (no reinventar; comparar):**
- **Balanced coloring = *synchrony subspace*** de coupled cell networks (**Golubitsky–Stewart–Pivato**): celdas robustamente sincrónicas ⟺ misma clase balanceada. Es la cara dinámica de las fibraciones (base de H7.5). Décadas de teoría — no re-derivar.
- **Agregación distribucional con Optimal Transport / Wasserstein en GNN** es una **línea activa** (Wasserstein-HGNN 2025, Wasserstein-GNN): misma premisa que nuestras Fases 5/6 (la media pierde info), con OT en vez de info-geometría. **Competidor a comparar, no a ignorar** (H7.3).
- **WL-transformers** (**Müller–Morris**, ICML 2024) ya existe, pero desde *expresividad* (no detección de fibras suaves sobre la atención → H7.8 sigue libre por ese ángulo).
- El paper de **Velarde–Makse salió en PNAS 2026**. Nichos desocupados nuestros: fibración × info-geometría de la agregación, y soft-fibración sobre atención.
- **Quasifibraciones (Makse et al., arXiv:2111.06999)**: ya relajan la fibración, pero con error **combinatorio** de aristas, **no** una divergencia informacional → nuestro eje (divergencia a tolerancia ε) es distinto. **Distinguirse explícitamente.**

**Teoremas candidatos + bibliografía (revisión 2026-06-09):**
- **Teoremas que la evidencia sugiere** (T1–T6: enunciados + lemas + fuentes + dependencias lógicas): `consolidado §8`. Bibliografía con estatus *conocido / extensión / en tensión*: `consolidado §10.C`.
- **Auditoría completa** (metodología, números re-ejecutados, novelty ledger, reading-list para demostraciones): `research/auditoria-externa-2026-06-09.md`.

---

## 3. Parámetros a recordar SIEMPRE (para no olvidar barrer)

- **Modelo de ruido** — los resultados DEPENDEN de él: `logit` (θ/e-flat), `dirichlet` (η/m-flat, **toca el borde→artefacto**), `additive` (m-flat **interior**, para desambiguar).
- **K oráculo vs ε** — H2 vale con oráculo; sin él decide el modelo de ruido (la "inversión" de H6.6 era artefacto del ruido additive, ver abajo). **SIEMPRE reportar cuál.**
- **Modelo de ruido (CRÍTICO — el eje real, H7.7):** lo que decide info-geom vs L2 **no es el régimen de fibras (K, d/K, sesgo) sino si la geometría matchea el ruido**: additive→L2, logit/dirichlet→KL. Las "inversiones" históricas (Real-transfer, H6.6) eran **artefactos del ruido additive**, no del régimen ni del oráculo-K (corregido). Vigilar SIEMPRE el modelo de ruido; reportar K/d/sesgo como contexto, no como causa.
- **Ruido aditivo escala con $\sqrt d$** — subir $d$ sube el ruido total; no confundir "más dimensión = más separación" con el colapso por ruido.
- **σ** (nivel de ruido) · **T** (profundidad; realista 2–4; T=12 **no** realista; over-smoothing a T alto) · **m** (pooling intra-fibra; m=0 = sin pooling; saturación a m alto+σ bajo) · **concentración** de señal (centro→$\|T\|$ chico, borde→$\|T\|$ grande) · **S1** (ruido una vez) vs **S2** (ruido por ronda).
- **Centroide de agregación (α)** vs **divergencia de clustering** están **desacoplados** → reportar ambos.
- **d** (dim símplex) · **#fibras** · **tamaños de fibra** (≥ m+1 si hay pooling) · **separación inter-fibra**.

---

## 4. Infraestructura existente (NO reconstruir) — `src/`

- **`balanced_coloring`** — coloreo exacto (cross-check vs Bertè). **`graphgen`** — `lift(B, sizes, rng, intra_fiber_m=m)` (pooling intra-fibra), `random_minimal_base`.
- **`features`** — `clean_features(..., concentration)`, `add_noise(model=logit|dirichlet|additive)`, `make_instance`/`make_random_instance(..., intra_fiber_m, concentration)`, `Instance`.
- **`divergences`** — `l2`/`kl`/`fisher_rao`; centroides `arithmetic`/`geometric`/`fisher_rao` + **`centroid_power(P,a)`/`power_centroid(a)`** (α-familia); `get_method`, `MATCHED`/`MISMATCHED`.
- **`soft_coloring`** — lazo acoplado (método). **`structural`** — `messagepass` (S1/S2, centroide callable), `cluster`, `recover` (agg-centroide ⟂ clustering-divergencia).
- **`metrics`** — `recovery_scores`, `fiber_aggregation_error`, `compression_error_endtoend`, `embedding_bias_by_round`, `fiber_separation`, `bregman_information`.
- **`clustering`** (Fase 7) — `kmeans_div` (Bregman/Fisher k-means, centroide-based). **`graphgen.perturb_edges`** (rewire de aristas, H7.1). **`realdata`** (grafos reales + fibración exacta).
- **Runners** — `run_main` (H1/H2/H3), `run_duality`, `run_structural` (F5-a/b), `run_oversmoothing` (F5-c), `run_alpha` (H6.1/2/3), `run_cubic` (H6.5), `run_eps`/`run_eps_select` (H6.6), `run_real` (transfer), `run_algo` (H7.4), `run_kepsilon` (H7.2), `run_topo` (H7.1), `run_sync` (H7.5), `run_phase` (H7.7). **`plots`** (figuras).
- **Refs externas** (`external/`): Velarde, Bertè (cross-check coloreo). Deps ref: geomstats/pyBregMan (cross-check divergencias).
- **Tests: 74** (`pytest tests/`).

**Figuras** (`results/`): `fig_recovery`, `fig_compression`, `fig_oversmoothing`, `fig_duality`, `fig_decoupling`, `fig_depth`, `fig_pareto`, `fig_bregman_anova`, `fig_eps`, `fig_cubic`. **CSVs**: `recovery`, `compression`, `duality`, `decoupling`, `oversmoothing`, `alpha`, `cubic`, `eps`, `eps_select`.

---

## 5. Pendiente / próximo (qué NO está hecho)

- **⭐ Fase 7 — regímenes no estudiados** (`plan-fase7.md`, hipótesis candidatas a debatir): **H7.1** ruido en la *topología* (quasifibración, régimen biológico real); **H7.2** K como *resolución* (jerarquía multi-resolución, dual con ε); **H7.3** [PUNTO 3, detallado en `plan-fase7.md`] geometrías competidoras OT/Wasserstein vs info-geom (+Hilbert) — 6 preguntas falsables Q3.1–Q3.6 (¿importa el *soporte*? OT=support-aware vs info-geom=permutación-invariante; completar diccionario geometría↔ruido con "transporte"; Hilbert barato; baricentro-W en la frontera de Pareto; costo; **Q3.6 = bisagra: la respuesta de P3 reescribe P4**). Infra: `POT`, Hilbert/Hellinger, features support-structured + ruido de transporte. **H7.4** algoritmo de clustering; **H7.5** *sincronización* dinámica (la tarea original); **H7.6** grafos dirigidos/con signo (biológicos); **H7.7** distribución de tamaños de fibra + d/K (frontera de fase); **⭐H7.8** *puente LLM* — soft-fibración sobre las filas de atención (softmax = símplex) de un transformer entrenado: cabezas/tokens redundantes como fibras suaves, over-smoothing = representation collapse; WL-discreto de Velarde NO aplica a atención blanda → cae de nuestro lado continuo (novedad, no validado). *Estos pueden volver a invertir conclusiones.*
- **H6.4**: barrido sistemático de profundidad realista T=2–4.
- **H6.7**: trade-off downstream en una GNN real (generalización vs discriminación).
- **Selección de ε no supervisada** por otros criterios (silhouette / estabilidad / gap del dendrograma) — el de Bregman falló.
- **Datos reales** (Velarde QM9/BRCA) — *con los caveats*: reportar K oráculo vs ε; el modelo de ruido real; el régimen σ/T/m.
- **Setup estructural-puro** (features uniformes, fibra emerge solo del grafo) — choca con el muro de expresividad de mean-aggregation (tipo GIN); dirección más dura, anotada.
- **Puente cohomológico** (D1∩D2): el $H^1$ del "haz estadístico" (obstrucción a pegar representantes) — conceptual, no implementado.

---

## 6. Mapa de documentos

| Doc | Qué es |
|-----|--------|
| **`REGISTRO.md`** | **este** — índice maestro, leer primero |
| **`interpretaciones.md`** | **ancla conceptual** (releer): papel de K · Velarde vs nosotros · LLMs · el enunciado-candidato en 4 formulaciones |
| `plan-experimento.md` | plan original (Fases 0–5, preguntas P1–P3, H1/H2/H3) |
| `plan-fase5.md`, `plan-fase6.md` | planes de fase (hipótesis, mecanismos, barridos) |
| `plan-fase7.md` | **regímenes candidatos** (H7.1–H7.7) + bibliografía nueva, a debatir |
| `resultados.md` | veredicto Fase 4 (H1/H2/H3 + dualidad) |
| `resultados-fase5.md` | veredicto Fase 5 (F5-a/b/c, tensión) |
| `resultados-fase6.md` | veredicto Fase 6 (H6.1–H6.6, frontera, mecanismo) |
| `resultados-real.md` | salto a datos reales (⚠️ corregido: H2 SÍ transfiere con ruido apareado) |
| `resultados-fase7.md` | Fase 7 (H7.1/2/4/5/7): cómo se corrió, qué desmentimos, la dualidad completa |
| `resultados-fase7-real.md` | Fase 7 sustrato real (H7.6 biológico + H7.8 transformers + re-verif. H6.6) |
| `consolidado-investigacion.{md,tex,pdf}` | **CONSOLIDADO** — nota de investigación (tesis dualidad + aportes a GDL y LLMs) |
| `bitacora.md` | cuaderno cronológico (entradas por hito) |
| `../README.md` | overview del proyecto + estado |
