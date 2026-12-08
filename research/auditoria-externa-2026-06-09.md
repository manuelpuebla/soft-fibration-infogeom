# Auditoría externa — `soft-fibration-infogeom`

**Fecha:** 2026-06-09 · **Auditor:** Claude (Fable 5), por encargo de M. Puebla

> **Correcciones 2026-12-07** (marcadas en el texto, el original tachado): la pendiente β es de log-std, así que 0.77 es sub-lognormal y super-Poisson, no sub-Poisson; y 1-WL es la partición equitativa más **gruesa**, no la más fina. Ver `bitacora.md`.
**Método:** lectura completa de `src/` + **re-ejecución real** de los experimentos en el `.venv` del proyecto (synthetic, biología y atención) + verificación contra `results/*.csv` + revisión bibliográfica (arXiv/journals). Las cifras "re-run" de este informe se obtuvieron corriendo el código, salvo donde se indique "vs CSV" (recomputado desde los CSV cacheados).

> **Veredicto en una línea.** La *infraestructura es honesta y las cifras son en su mayoría exactamente reproducibles* — la biología es impecable y la atención reproduce al decimal. Pero **dos de los tres claims "estelares" están sobre-vendidos**: la *dualidad ruido↔geometría* es en gran parte **cierta por construcción** (recuperás mejor en la geometría en que inyectaste el ruido), y la *"frontera de fase decisiva"* (les_mis) **no está en ningún script versionado** y sus tres columnas usan **σ distintos**. Ninguno de los problemas es fatal: **matizan**, no refutan. El programa es una buena *fenomenología*; falta el salto a *teoremas* (§5).

---

## 1. (Q1) ¿La metodología de testeo de cada hipótesis es correcta?

### 1a. Lo que está bien hecho (no tocar)
- **Baseline justo / sin fuga de etiquetas.** En H2/H7.7/H7.4 tanto L2 como info-geom reciben **el mismo K oráculo, el mismo clustering aglomerativo y las mismas rondas** (`experiment.py:36-39`, `structural.py:59-78`); lo único que varía es la divergencia. No hay leakage.
- **Estadística correcta donde importa.** H2 usa ventaja pareada por seed con IC 95% y `frac_better` (`experiment.py:72-88`); H7.1/H7.5/H7.3/H6.6 usan 12–25 seeds. La ANOVA de Bregman (`metrics.py:130`) es la descomposición de Banerjee aplicada correctamente (centroide aritmético + divergencia Bregman ⇒ identidad exacta).
- **Honestidad metodológica.** El proyecto **falsa sus propios negativos** (H7.4 refuta el confound de algoritmo; H6.6/Real-transfer se reabren) y **declara el caveat de K-oráculo** (H2 se invierte sin oráculo). El cross-check contra la implementación independiente de Bertè (`tests/test_crosscheck_berte.py`) para el coloreo es un buen control externo.

### 1b. Problemas metodológicos (ordenados por severidad)

1. **[SERIO — casi tautológico] La "dualidad ruido↔geometría" es mayormente definicional.**
   El ruido `logit` se genera como `softmax(log p + σ·N(0,I))` (`features.py:59`) — Gaussiano aditivo en **las coordenadas e-flat (log)** — y el centroide "apareado" es justamente el geométrico `exp(mean(log P))` (`divergences.py:82`), i.e. la media en la coordenada donde se inyectó el ruido (`structural.py:83`). Para `run_duality.py` esto es Gauss/MLE re-enunciado, no un descubrimiento. Para el lado clustering (H7.7) es algo *menos* circular (la calidad de clustering depende de la geometría global, no solo del centroide), pero sigue fuertemente predispuesto. **La frase "descubrimos que la geometría debe matchear el ruido" vende como hallazgo lo que es, en buena parte, una consecuencia de cómo se parametriza el ruido.** El caso `dirichlet` es la excepción interesante (ver §2): ahí KL gana **no** por matchear la familia generadora (dirichlet es m-flat en masa) sino porque las muestras son **picudas/cerca del borde**, donde L2 es malo — eso sí es contenido real (efecto de borde, no de coordenada).

2. **[SERIO → reproducibilidad] El pivote "decisivo" (H7.7 / Real-transfer) no está en ningún script versionado.**
   `run_real.py:44` **hardcodea `"additive"`**; `run_phase.py:32` corre **solo logit** (default, `features.py:144`). La tabla les_mis "additive→L2, logit/dirichlet→KL" (el corrector central de todo el programa) existe solo como números tipeados en `bitacora.md` / `resultados-real.md`, **no en CSV ni en `reproduce.sh`**. La reproduje a mano (§2) — **existe**, pero no es auditable desde el repo.

3. **[SERIO — cuantifica, no invalida] El "null aditivo" de β está contaminado.** En `run_attn.py:48`, el calibrador aditivo `clip(p+0.02·N, 1e-6)/sum` da β=0.21 **por la proyección al símplex**; el null euclídeo *verdadero* (sin renormalizar) es β≈0.00. Así, el umbral 0.55 se ancla en un baseline inflado, y "0.77 está entre 0.21 y 0.90" es más débil de lo que suena (0.77 está al ~86% del camino desde el null real 0.0). Cada β es un OLS sobre ~5–13 coords (`attention.py:43`); los titulares no reportan IC (aunque el `std` por capa **sí** está: ±0.12–0.17).

4. **[SERIO — mal atribuido] "Fisher-Rao gana 5×" es en realidad Hellinger/Bhattacharyya.** `fisher_rao = 2·arccos(Σ√(p·q))` y `hellinger = √(1−Σ√(p·q))` (`divergences.py:46,60`) son **ambas monótonas en el mismo coeficiente de Bhattacharyya** ⇒ kNN/ranking **idénticos**. El re-run lo confirma: **0.245 = 0.245** (no es coincidencia, es forzado). Fisher-Rao no aporta nada sobre el Hellinger barato en tareas de ranking; el hallazgo real es "una métrica acotada de √-solapamiento le gana a L2 y KL en filas crudas picudas".

5. **[MENOR→SERIO en pruning] Resultado de poda underpowered.** Re-run: fibras KL=3.246 vs azar 3.703**±2.236**, 10/15 textos. La diferencia es **< ¼ de 1 SD**; binomial P(≥10/15 | p=0.5) = **0.151 — no significativo**. El hedge del doc ("modesto pero positivo") es correcto; presentarlo como evidencia fuerte no.

6. **[MENOR — overreach interpretativo] ARI=0.93 y over-smoothing dicen menos que su prosa.** El ARI=0.932 (re-run) es **estabilidad de clustering** entre dos mitades de textos por geometría (`run_attn2.py:40`), **no** ARI contra fibras-verdad (no hay ground truth de "fibras de cabezas"). El over-smoothing 0.079→0.586 (re-run) es la **anisotropía/representation-degeneration** conocida de transformers (Ethayarajh 2019), reencuadrada como "colapso de fibras".

7. **[MENOR — n pequeño] Correlaciones titulares sobre pocos puntos.** Spearman +0.976 (H6.3) es sobre **n=10** (la grilla de α; `run_alpha.py:67`), correlacionando un índice de separabilidad (between/within sobre fibras-verdad) con la recuperación (ARI) de *esos mismos* embeddings — co-mueven casi por definición. H6.5 (+0.771) es **n=6, p=0.072** (no significativo); el propio doc lo modera.

---

## 2. (Q2) ¿Los resultados del consolidado (.md) son correctos? — verificación re-run

**Leyenda:** ✓ reproducido (re-run o recompute exacto) · ✓* reproducido con matiz · ✗-repro no auditable desde el repo.

| Claim (consolidado) | Valor en el .md | Re-run / recompute | Veredicto |
|---|---|---|---|
| H6.3 Spearman(ratio,ARI) | +0.976 (ambos ruidos) | +0.976 / +0.976 (vs `alpha.csv`, n=10) | ✓ (pero §1b-7) |
| H6.1 a*(recup)=−0.25 ≠ a(fid)=0.75 | −0.25 / 0.75 | exacto (vs `alpha.csv`) | ✓ |
| H6.5 cúbico ‖T‖ Spearman | +0.771 | +0.771 (vs `cubic.csv`, n=6, p=0.072) | ✓* (no signif.) |
| H6.6 additive L2/KL/FR ε-windows | 8.3 / 6.1 / 2.1× | 8.30 / 6.13 / 2.13× (vs `eps.csv`) | ✓ |
| H6.6 dirichlet σ=0.15 → KL 9.6× vs 8.3× | σ=0.15 | `run_eps_noise.py:17` usa **σ=0.40**, no 0.15 | ✗ param mismatch |
| **H7.7 additive → L2 0.39 vs 0.24** | les_mis | **L2 0.396 / KL 0.234** (re-run, σ=0.05) | ✓ |
| **H7.7 logit → KL 1.00 vs 0.94** | les_mis | **L2 0.935 / KL 1.000** (re-run, **σ=0.3**) | ✓* σ distinto |
| **H7.7 dirichlet → KL 0.47 vs 0.15** | les_mis | **L2 0.138 / KL 0.463** (re-run, **σ=0.3**) | ✓* σ distinto |
| H7.7 frontera no colapsa en d/K | gap>0 ∀ d/K | confirmado (vs `phase.csv`, solo logit) | ✓* (solo logit) |
| H7.1 rewiring exacto vs suave | 0.22/0.92 ; 0.01/0.92 | 0.221/0.916 ; 0.012/0.916 (vs `topo.csv`) | ✓ |
| H7.5 trayectoria denoisa | 0.06→0.73 ; Kerr 14.6→7.5 | exacto (vs `sync.csv`) | ✓ |
| H7.3 OT marginal sobre Fisher-Rao | marginal | W 0.482 vs FR 0.464 (vs `ot.csv`) | ✓ |
| H7.4 ranking idéntico entre algoritmos | idéntico | confirmado (vs `algo.csv`) | ✓ |
| **Bio E.coli** n/K/largest/% | 879/307/151/74% | **879/307/151/74%** (re-implementación stdlib independiente) | ✓ exacto |
| **Bio levadura** | 4562/1440/429/83% | **4562/1440/429/83%** | ✓ exacto |
| **Bio B.subtilis** | 1812/209/338/96% | **1812/209/338/96%** | ✓ exacto |
| H7.6c signo afina | Eco 307→405 ; Bsub 209→299 | exacto | ✓ |
| **H7.8b β atención** | distil 0.77 / bert 0.76 / gpt2 0.62 | **0.77 / 0.76 / 0.62** (re-run, ±0.15) | ✓ (pero §1b-3) |
| H7.8b β consistente 6 capas | sí | capas 0.70–0.88, todas > umbral (re-run) | ✓ |
| **H7.8e kNN crudo (72 clases)** | L2 .053 / KL .014 / FR .245 / Hell .245 | **.053 / .014 / .245 / .245** (re-run) | ✓ (FR=Hell forzado, §1b-4). **Corrección 8-dic-2026:** el re-run usó el mismo venv con el bug de NumPy 1.26.4 + Python 3.14 y reprodujo el error; los valores correctos son L2 .195 / KL .232 / FR .245 / Hell .245 |
| H7.8c ARI cabezas | 0.93 | 0.932 (re-run; es *estabilidad*, §1b-6) | ✓* |
| H7.8d over-smoothing | 0.08→0.59 | 0.079→0.586 (re-run) | ✓ |
| H7.8 pruning fibras vs azar | KL 3.25 vs 3.70, 10/15 | 3.246 vs 3.703±2.24, 10/15 (re-run) | ✓* underpowered |

**Hallazgos del re-run que el .md no cuenta:**
- **El pivote les_mis reproduce, pero con σ distinto por columna** (additive 0.05, logit 0.3, dirichlet 0.3). El *flip cualitativo* (additive→L2, logit/dirichlet→KL) **es robusto a σ** (additive: L2≥KL en todo σ; logit/dirichlet: KL>L2 en todo σ con señal), así que el claim no es cherry-picking de σ — pero la prosa "el mismo grafo, solo cambia el ruido" **oculta que también cambia σ**, y debería decirlo.
- **El "5× de Fisher-Rao" es de una tarea artificial.** En `run_attn_down.py` TAREA-2 (contenido-vs-función, downstream *real*): baseline 0.728, **L2 0.744, KL 0.725, Fisher 0.745** — todas empatadas cerca del baseline. El 5× solo aparece en TAREA-1 ("predecir cabeza-de-origen", diagnóstico sintético). El titular debería acotarse a eso.

**Conclusión Q2:** las cifras **no están infladas ni inventadas**; reproducen. Los dos matices materiales son (i) el pivote les_mis no es auditable desde el repo y mezcla σ, y (ii) la ventaja de Fisher-Rao es de Hellinger y es task-specific.

---

## 3. (Q3) ¿Existen en la bibliografía? ¿concuerdan, extienden o contradicen?

| Claim del proyecto | Prior más cercano | Estatus |
|---|---|---|
| Fibración suave por divergencia-a-ε | Velarde 2024 (exacto); **quasifibraciones, Makse, arXiv:2111.06999**; quasi-stable coloring (Kayali–Suciu, PVLDB 2023, 2211.11912); ε-equitable partition | **EXTENSIÓN, con TENSIÓN.** Las relajaciones existen pero toleran error **combinatorio** (aristas/conteos), no una **divergencia informacional** sobre distribuciones de vecinos. Ese eje geométrico es lo nuevo — **pero hay que distinguirse explícitamente de las quasifibraciones del propio grupo de Makse**, o un referee lo lee como re-skin. |
| ANOVA de Bregman (total=within+between) | **Banerjee, Merugu, Dhillon, Ghosh, JMLR 2005** | **CONOCIDO.** Es exactamente la *Bregman information decomposition*; el centroide derecho=media=MLE también es de ahí. Citar, no presentar como nuevo. |
| ratio between/within predice ARI (+0.976) | **Calinski–Harabasz 1974** (VRC) + Banerjee 2005 | **EXTENSIÓN/CONCORDANTE.** between/within es la generalización Bregman del índice CH; "el ratio predice recuperación" es folklore de validez de clustering; lo cuantificás. |
| dualidad e/m (centroide=MLE del ruido) | Amari–Nagaoka 2000; Nielsen (centroides Bregman) | **CONOCIDO.** Es la dualidad e/m clásica; lo aplicás a agregación en fibraciones (eso sí es la vuelta de tuerca). |
| K(ε) como rate–distortion/IB; K por transiciones de fase | **Rose 1990/1998** (deterministic annealing); Tishby–Pereira–Bialek 2000 | **CONOCIDO.** "K emerge por transiciones de fase al bajar T" es el resultado clásico de Rose, literal. |
| Atención = símplex; cabezas=fibras podables | folklore atención; **Michel NeurIPS 2019** (1905.10650); **Voita ACL 2019** (1905.09418) | **CONOCIDO (poda) / lente nueva (fibras).** La redundancia/podabilidad de cabezas está establecida; "fibras suaves" debe *predecir* podabilidad mejor que los scores existentes para ganarse el lugar. |
| Atención cruda es Fisher-Rao no KL | Nielsen–Sun 2018 (1704.00454); softmax-IG 2025–26 (2602.15293, 2508.08369) | **EXTENSIÓN, con TENSIÓN.** Fisher-Rao vs KL en el símplex ya está estudiado; hay papers 2025–26 de geometría info de softmax que solapan — citarlos y diferenciarse. (Y recordar: es Hellinger, §1b-4.) |
| over-smoothing = colapso de fibras | Dong ICML 2021 (rank collapse, 2103.03404); Oono–Suzuki ICLR 2020; Rusch–Bronstein 2023 | **CONCORDANTE / reinterpretación nueva.** El colapso es matemática conocida; leerlo como colapso a una fibra gruesa es encuadre nuevo, consistente. |
| OT no aporta sobre info-geom barata | WWL (Togninalli NeurIPS 2019, 1906.01277); OT-GNN; FGW 2022; WHNN 2025 | **TENSIÓN.** Una línea activa reporta que OT **sí** ayuda. El claim sobrevive **solo acotado** a tus regímenes de ruido; benchmark cabeza-a-cabeza necesario. |
| fibraciones → haces (Sheaf-WL) | Hansen–Ghrist 2019; Bodnar NeurIPS 2022 (2202.04579) | **NOVEL (greenfield).** No hay "Sheaf-WL / compresión por haz vía coloreo". Es tu dirección nueva más defendible. |

**β≈0.77 y "e-flat": ojo.** La ley de Taylor (log-var vs log-media) es diagnóstico estándar; β=1 Poisson, β=2 lognormal/multiplicativo. ~~**β≈0.77 es sub-Poisson**, *por debajo* del régimen multiplicativo~~ — así que la lectura "e-flat/multiplicativo" necesita defenderse, no es automática. (El propio re-run da β capa-a-capa 0.70–0.88.)

> **Corrección 2026-12-07.** La ley de Taylor usa la pendiente de log-**var**; la β del proyecto (`src/attention.py::noise_geometry_beta`) es la pendiente de log-**std**, donde Poisson da 0.5 y lognormal 1. Entonces β≈0.77 es **super-Poisson y sub-lognormal**, no sub-Poisson. La advertencia de fondo (multiplicativo ≠ e-flat/lognormal puro) se mantiene.

**Dato a cerrar:** los números biológicos reproducen exactamente *el coloreo del proyecto*, pero **nadie comparó contra la Tabla 1 / SI de Morone–Makse PNAS 2020** (10.1073/pnas.1914628117) ni Leifer et al. PLOS Comput Biol 2020 (10.1371/journal.pcbi.1007776). El "coincide con Makse" está **afirmado, no demostrado**. Pull de esas tablas pendiente.

---

## 4. (Q4) Preguntas no exploradas — alrededor del SOTA de GDL

1. **¿Dónde cae el test de fibración-suave en la jerarquía WL/k-WL/graph-transformers?** Velarde prueba fibración-exacta ⊂ 1-WL. ¿La versión ε-suave con features distribucionales **separa** pares 1-WL-equivalentes (cuando las features llevan señal)? Falsable: construir pares 1-WL-indistinguibles y testear. (Müller–Morris 2406.03148; Xu et al. GIN.)
2. **¿La dualidad es un teorema de recuperación, no solo empírica?** Para ruido = perturbación del parámetro natural de una familia exponencial, ¿la divergencia Bregman apareada es **minimax-óptima** para recuperar fibras? (→ §5, T2/T3.)
3. **¿ε mapea a un umbral de gap espectral / energía de Dirichlet para sincronía aproximada?** Conectar coloreos ε-balanceados con subespacios casi-invariantes. (Golubitsky–Stewart; Rusch–Bronstein 2303.10993 → §5, T4.)
4. **¿"cabeza = fibra suave" predice podabilidad mejor que los scores de Michel (gradiente) o Voita (compuertas L0)?** Falsable: ROC de membresía-de-fibra vs caída post-poda, head-to-head. (1905.10650, 1905.09418.)
5. **¿La poda-por-fibras es competitiva con structured pruning SOTA a escala (modelos grandes, tarea con métrica)?** El resultado actual (10/15, no signif.) no lo establece.
6. **¿Coincide "atención e-flat" con la pendiente ~~sub-Poisson~~ sub-lognormal medida (β≈0.77)?** *(corr. 2026-12-07)* Reconciliar o revisar la narrativa multiplicativa. (Eisler–Bartos–Kertész, Adv. Phys. 2008.)
7. **¿El cociente suave conmuta con la equivarianza?** Velarde enmarca la fibración como simetría *local* más allá del grupo global. ¿El cociente ε-fibración respeta GNN E(n)/permutación-equivariantes? (GDL proto-book; EGNN.)
8. **Sheaf-WL:** ¿una refinación por haz celular (mapas de restricción sobre los colores de fibra) da un coarsening estrictamente más expresivo que el coloreo balanceado, heredando los beneficios de Neural Sheaf Diffusion contra over-smoothing/heterofilia? (Bodnar 2202.04579.)
9. **Benchmark adverso OT vs info-geom barata** en datasets donde WWL/WHNN reportan ganancia (no en tu nicho de ruido). (1906.01277, 2506.09682.)
10. **Selección no-supervisada de ε/K por IB/MDL/estabilidad** donde el ratio (monótono en K) no puede. (Tishby 2000; Lange–Buhmann clustering stability.)
11. **Fibras dirigidas/causales/temporales:** la fibración es inherentemente *in-neighbor*. ¿La versión suave se extiende a máscaras causales (decoder) y grafos temporales, donde el in-tree es el cono causal? (Boldi–Vigna 2002.)
12. **¿La dualidad transfiere a una tarea downstream real con métrica?** El re-run muestra que en la TAREA-2 real las geometrías empatan — hace falta una tarea donde la geometría *cambie el número*.

---

## 5. (Q5) Teoremas que la evidencia sugiere — enunciados, lemas, fuentes

Clasifico cada uno por **madurez**: `[CITAR+COROLARIO]` = el núcleo ya es teorema, lo tuyo es un corolario; `[NUEVO-ALCANZABLE]` = enunciado genuinamente nuevo con demostración plausible; `[NUEVO-AMBICIOSO]` = el blanco fuerte/publicable.

### T1 `[CITAR+COROLARIO]` — Descomposición ANOVA de Bregman y no-seleccionabilidad de K
**Enunciado.** Sea $\{x_i\}\subset\Delta^{d-1}$ particionado en fibras $\{F_f\}$, con centroides aritméticos $\mu_f$ y global $\bar x$, y $D_\varphi$ una divergencia de Bregman. Entonces
$$\tfrac1n\sum_i D_\varphi(x_i,\bar x)=\underbrace{\tfrac1n\sum_f\sum_{i\in F_f}D_\varphi(x_i,\mu_f)}_{\text{within}}+\underbrace{\tfrac1n\sum_f n_f\,D_\varphi(\mu_f,\bar x)}_{\text{between}}\quad\text{(exacto).}$$
**Corolario (la parte tuya):** el cociente $R(K)=$ between/within es **estrictamente monótono creciente bajo refinamiento** ($R\to0$ en $K{=}1$, $R\to\infty$ en $K{=}n$); por lo tanto **ningún criterio que maximice $R$ puede seleccionar $K$** sin supervisión. Esto formaliza el resultado negativo de H7.2.
**Lemas necesarios.** (L1) centroide derecho de Bregman = media aritmética (minimizador único de $\mathbb E\,D_\varphi$). (L2) identidad de tres puntos de Bregman / Pitágoras generalizado. (L3) monotonía: refinar una fibra no puede bajar between ni subir within (descomposición telescópica).
**Fuentes.** Banerjee–Merugu–Dhillon–Ghosh, *Clustering with Bregman Divergences*, JMLR 2005 (la descomposición y L1); Amari–Nagaoka, *Methods of Information Geometry*, 2000 (Pitágoras generalizado, cap. 3); Caliński–Harabasz 1974 (el caso L2 y su monotonía); Nielsen, *On the centroids of Bregman divergences* (notas, centroides sided).

### T2 `[NUEVO-AMBICIOSO]` — Garantía de recuperación de la fibración suave
**Enunciado (forma objetivo).** Modelo plantado: $x_i=\Pi(\theta_{f(i)}+\varepsilon_i)$ con $\varepsilon_i$ sub-Gaussiano de escala $\sigma$ en la coordenada natural de una familia exponencial de cumulante $\varphi$. Si la **separación apareada** satisface
$$\min_{f\neq g}D_{\varphi^*}(\theta_f,\theta_g)\ \ge\ C\,\sigma^2\log(n/\delta),$$
entonces el clustering aglomerativo single-/average-linkage bajo $D_{\varphi^*}$ recupera la partición plantada con $\mathrm{ARI}=1$ con prob. $\ge1-\delta$; y el umbral es **menor para la divergencia apareada $D_{\varphi^*}$ que para cualquier otra** (la ventaja de la dualidad como gap de constante $C$). Convierte el Spearman +0.976 en un teorema de umbral.
**Lemas necesarios.** (L1) concentración de $x_i$ alrededor de $\mu_f$ en $D_{\varphi^*}$ (Bernstein/sub-Gaussiano en la coord. natural; para logit, concentración en log-espacio). (L2) **condición de margen** ⇒ single-linkage correcto: si min-between $>2\cdot$max-within-radio, linkage recupera (lema clásico de separación). (L3) cota inferior (converse) por Fano/Le Cam: bajo divergencia mismatched el radio efectivo crece por un factor gobernado por la razón de Fisher entre las dos geometrías. (L4) traducción Bregman↔exp-family para identificar $D_{\varphi^*}$.
**Fuentes.** Vershynin, *High-Dimensional Probability*, 2018 (concentración, caps. 2–4); Abbe, *Community Detection and Stochastic Block Models*, FnT 2018 (umbrales de recuperación exacta, técnica Fano); Pollard 1981 (*Strong consistency of k-means*); Banerjee 2005 (Bregman↔exp-family); von Luxburg, *A tutorial on spectral clustering* (si vas por vía espectral + Davis–Kahan).

### T3 `[NUEVO-ALCANZABLE]` — Optimalidad de la dualidad y la cota cúbica del mismatch
**Enunciado.** Bajo el modelo e-flat de T2: (a) el estimador insesgado del centro de fibra es el e-centroide (= MLE), con error $O(1/n_f)$; (b) $D_{\varphi^*}$ es localmente Fisher-eficiente para discriminar fibras; (c) usar la divergencia *mismatched* incurre una **pérdida de eficiencia asintótica de primer orden gobernada por el tensor cúbico de Amari–Chentsov** $T_{ijk}=\partial^3\varphi$: el gap e/m se anula sii $T\equiv0$ (caso Gaussiano autodual). Formaliza H6.2 + H6.5 (Spearman +0.771 del cúbico) como un enunciado de eficiencia.
**Lemas necesarios.** (L1) biyección Bregman↔familia exponencial regular (Banerjee Thm 4). (L2) métrica de Fisher = Hessiana de $\varphi$; conexiones $\alpha$ y $T$ como tercera derivada (Amari). (L3) Cramér–Rao / normalidad asintótica local (LAN) para el estimador de centroide. (L4) expansión de Taylor de la divergencia mismatched: el término líder del sesgo es $\propto T$ contraído con la perturbación.
**Fuentes.** Amari, *Information Geometry and Its Applications*, 2016 (caps. 2–4, tensor cúbico, $\alpha$-geometría); Amari–Nagaoka 2000 (dualidad e/m, eficiencia); Barndorff-Nielsen, *Information and Exponential Families*, 1978; Brown, *Fundamentals of Statistical Exponential Families*, 1986; Nielsen–Sun, *Clustering in Hilbert simplex geometry*, arXiv:1704.00454 (comportamiento de KL cerca del borde — tu caso picudo).

### T4 `[NUEVO-AMBICIOSO]` — Sincronía robusta sobre coloreos ε-balanceados
**Enunciado.** Definí un **coloreo ε-balanceado**: partición donde, para toda celda, las distribuciones de color de in-vecinos distan $\le\varepsilon$ en $D$. Entonces para todo campo admisible de coupled-cell con acoplamientos $L$-Lipschitz, el **subespacio de ε-sincronía es aproximadamente invariante**: una trayectoria que arranca $\delta$-sincronizada permanece $O(\varepsilon+\delta e^{Lt})$-sincronizada (y, bajo contracción con tasa $\kappa$, $O(\varepsilon/\kappa)$ en régimen estacionario). En $\varepsilon\to0$ se recupera la sincronía exacta de Golubitsky–Stewart. Es la versión-teorema de H7.1 (robustez topológica) + H7.5 (la dinámica denoisa).
**Lemas necesarios.** (L1) caso exacto: coloreo balanceado ⟺ subespacio de sincronía invariante para todo campo admisible (Golubitsky–Stewart–Pivato — ya es teorema; el punto de partida). (L2) perturbación de subespacios invariantes: un desbalance $O(\varepsilon)$ mueve el subespacio invariante $O(\varepsilon/\text{gap})$ (Davis–Kahan $\sin\Theta$ / Stewart–Sun). (L3) Grönwall para propagar el error de sincronía bajo el flujo Lipschitz. (L4) versión discreta (message-passing): el operador de agregación suave es una contracción en $D$ bajo condición de mezcla ⇒ cota de punto fijo (esto explica H7.5).
**Fuentes.** Golubitsky–Stewart–Pivato, *Symmetry groupoids and patterns of synchrony*, SIAM J. Appl. Dyn. Syst. 2 (2003); Golubitsky–Stewart, *Nonlinear dynamics of networks: the groupoid formalism*, Bull. AMS 43 (2006); Stewart, *Groupoids, Fibrations, and Balanced Colorings*, IJBC 34 (2024); Stewart–Sun, *Matrix Perturbation Theory*, 1990 (Davis–Kahan); Boldi–Vigna, *Fibrations of graphs*, Discrete Math. 243 (2002); quasifibraciones, Makse et al., arXiv:2111.06999 (el marco de perturbación combinatorio a contrastar y del que tomar el andamiaje).

### T5 `[NUEVO-ALCANZABLE]` — Ubicación del test de fibración-suave en la jerarquía de expresividad
**Enunciado.** El test ε-fibración con features distribucionales (i) es $\le$ 1-WL sobre inputs solo-estructura (recupera Velarde en el límite exacto), pero (ii) **separa pares 1-WL-equivalentes** cuando las features llevan señal con margen $>\varepsilon$ — i.e. es un punto *tunable* incomparable con 1-WL al añadir features. Da un teorema de expresividad parametrizado por $\varepsilon$.
**Lemas necesarios.** (L1) color-refinement = 1-WL = partición equitativa ~~más fina~~ más gruesa (clásico; *corr. 2026-12-07*). (L2) restricción a in-vecinos (Velarde) y su orden de expresividad. (L3) construcción explícita de un par 1-WL-equivalente separado por features (testigo). (L4) estabilidad: el test ε no colapsa fibras separadas por $>\varepsilon$.
**Fuentes.** Velarde–Parra–Boldi–Makse, arXiv:2408.15894 (Thms 1–2, orden de expresividad); Xu–Hu–Leskovec–Jegelka, *How Powerful are GNNs?* (GIN), ICLR 2019; Morris et al., *WL go Machine Learning* survey; Müller–Morris, *Aligning Transformers with WL*, arXiv:2406.03148.

### T6 `[CITAR+COROLARIO]` — K(ε) como curva rate–distortion y transiciones de fase por annealing
**Enunciado.** La resolución $K(\varepsilon)$ de la fibración suave traza la curva rate–distortion con distorsión $=D_{\text{within}}$ de Bregman; bajo deterministic annealing del free energy $F_\beta=D_{\text{within}}-\beta^{-1}H$, $K$ crece por **transiciones de fase** en $\beta_c$ computables del Hessiano de la distorsión (clustering masa-restringido). Las mesetas de $K(\varepsilon)$ (H7.2, KL marca el K topológico) son los códigos estables.
**Lemas necesarios.** (L1) temperatura crítica de Rose: la fase se divide cuando un autovalor de la covarianza de cluster cruza $1/\beta$. (L2) convexidad de la curva rate–distortion (Blahut–Arimoto). (L3) IB como rate–distortion con distorsión KL inducida.
**Fuentes.** Rose, *Deterministic Annealing for Clustering…*, Proc. IEEE 86 (1998); Rose–Gurewitz–Fox, PRL 65 (1990); Tishby–Pereira–Bialek, *The Information Bottleneck Method*, arXiv:physics/0004057; Cover–Thomas, *Elements of Information Theory* (cap. rate–distortion + Blahut–Arimoto).

### Dirección greenfield (sin teorema aún, alto techo)
**Sheaf-WL / compresión por haz.** Una fibración es el esqueleto groupoide; un **haz celular** añade los mapas de restricción que la fibración olvida. Conjetura: existe un "coloreo balanceado de haz" cuyo cociente es estrictamente más expresivo que el balanceado y hereda la inmunidad al over-smoothing de Neural Sheaf Diffusion. **Fuentes:** Hansen–Ghrist, *Toward a spectral theory of cellular sheaves*, arXiv:1808.01513; Bodnar et al., *Neural Sheaf Diffusion*, NeurIPS 2022, arXiv:2202.04579.

---

## 6. Recomendaciones accionables (orden de impacto)
1. **Versionar el pivote.** Añadir un `run_real_multinoise.py` que produzca la tabla les_mis additive/logit/dirichlet (con σ explícito por columna) y meterlo en `reproduce.sh`. Hoy el claim central no es auditable.
2. **Reencuadrar la dualidad** como *consistency check* (recuperás en la geometría que inyectaste) + **el caso dirichlet** como el contenido no-circular (efecto de borde). Bajar el tono de "descubrimiento".
3. **Acreditar Hellinger/Bhattacharyya**, no Fisher-Rao, en todo lo que sea ranking/kNN. Y acotar el "5×" a la tarea sintética (TAREA-1); reportar que en TAREA-2 real empatan.
4. **β:** reportar el null euclídeo real (≈0) y IC; reconciliar la pendiente ~~sub-Poisson~~ sub-lognormal (0.77) con la narrativa "e-flat" *(corr. 2026-12-07)*.
5. **Pruning:** reportar el binomial (p=0.15, no signif.) o subir n (más draws/textos, modelo grande).
6. **Citar el prior** explícitamente: Banerjee 2005 (ANOVA), Caliński–Harabasz (ratio), Rose 1998 (annealing), quasifibraciones 2111.06999 (y diferenciarse).
7. **Apuntar a T2/T3/T4** (§5): ahí está el salto de fenomenología a contribución demostrable.

*— Detalle de re-runs y file:line en el cuerpo. Backup de `results/` en `/tmp/gdl_results_backup` durante la auditoría (restaurado).*
