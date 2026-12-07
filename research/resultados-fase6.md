# Resultados — Fase 6: la frontera de Pareto fidelidad ↔ separabilidad

**Fecha:** 2026-06-08. **Estado:** Fase 6 **cerrada** (H6.1, H6.2, H6.3, H6.5, H6.6 + ε-selección). Pendiente menor: H6.4 (cubierto parcialmente con T=4), H6.7 (downstream).

> **Revisión 2026-06-09.** Sincronizado con la auditoría externa (`research/auditoria-externa-2026-06-09.md`).

## Resumen ejecutivo (Fase 6 cerrada)
Caracterizamos la tensión fidelidad↔separabilidad de la geometría de agregación con la **α-familia** (un knob continuo e↔m). Veredictos:

- **H6.1 ✅** Frontera de Pareto real: $a^\*$(recuperación)≈−0.25 (afilado) **≠** $a$(fidelidad)≈0.75 (≈m).
- **H6.2 ✅** El $a$ de fidelidad **sigue al ruido** (m-flat→m, e-flat→e); la **forma** de la frontera depende del ruido (trade-off real con m-flat; *afilado gratis* con e-flat).
- **H6.3 ✅ (mecanismo cerrado)** El ratio **between/within de Bregman predice el ARI**: Spearman **+0.976**; additive y logit colapsan en una **curva universal**.
- **H6.5 ⚠️** El cúbico de Amari–Čencov $\|T\|$ **modula** la tensión (Spearman +0.771, dirección correcta) pero **no es el único motor** (la ganancia no se anula en el centro).
- **H6.6 ❌ (caveat crucial)** Sin K oráculo (modo ε), **L2 es MÁS robusto** — la ventaja info-geométrica de H2 **se invierte**. H2 es contingente a K oráculo. **→ Superado:** era artefacto del ruido additive; con ruido logit/dirichlet la ventana de KL es la más ancha (ver *Actualización 2026-06-09* más abajo).
- **ε-selección con Bregman ❌** No rescata la ventaja (el ratio es buen *predictor* pero mal *selector*).

**Take-away:** la geometría de agregación es una **frontera fidelidad↔separabilidad** gobernada por el **ratio between/within** (mecanismo), modulada por el **cúbico** $\|T\|$; **pero** el resultado central **H2 se cae sin K oráculo**. Mapa más fino —y más cauto— de cuándo la info-geometría ayuda.

---

## Mecanismo: el α-centroide
`divergences.centroid_power(P, a)` = media de potencia per-coordenada normalizada: $a\to0$ geométrico (e), $a=1$ aritmético (m), $a<0$ afila más, $a>1$ suaviza más. Un knob continuo que interpola/extiende e↔m. `messagepass` acepta centroide *callable*.

## H6.1 / H6.2 — la frontera (T=4 realista, S2, 25 semillas)
Por cada $a$: fidelidad = sesgo del embedding vs trayectoria sin ruido; separabilidad = ARI. Ver `fig_pareto.png`, datos `results/alpha.csv`.

**Additive (m-flat): trade-off genuino.**

| $a$ | −1 | −0.5 | **−0.25** | 0 (e) | 0.25 | 0.5 | **0.75** | 1 (m) | 2 |
|---|---|---|---|---|---|---|---|---|---|
| sesgo (↓ fiel) | 0.397 | 0.358 | 0.262 | 0.147 | 0.079 | 0.053 | **0.047** | 0.047 | 0.058 |
| ARI (↑ recup.) | 0.207 | 0.244 | **0.249** | 0.226 | 0.154 | 0.102 | 0.064 | 0.038 | 0.019 |

- **$a^\*$(recuperación) ≈ −0.25** (afila *más* que el geométrico) vs **$a$(fidelidad) ≈ 0.75** (cerca de m) → **distintos** ⇒ tensión confirmada (H6.1).
- **Óptimo de recuperación interior:** afilar de más ($a<-0.25$, hasta armónico) **empeora ambas** (dominado). No es "más afilado siempre mejor".

**Logit (e-flat): afilado gratis.**
El sesgo es **plano** (~0.025) para todo $a$ — bajo ruido e-flat sharpening **no cuesta fidelidad**; el ARI sube monótono al afilar hasta $a^\*\approx-0.5$. La "frontera" degenera a una línea **vertical**.

## Lectura
- **H6.1 ✅:** la frontera de Pareto fidelidad↔separabilidad existe; recuperación y compresión piden $a$ distintos.
- **H6.2 ✅ + matiz:** el $a$ **de fidelidad** sigue al ruido (additive/m-flat → ~0.75≈m; logit/e-flat → plano/≈e) — coherente con la dualidad MLE. El $a$ **de recuperación** vive en la zona de **afilado** ($a<0$), pasando la e-proyección, y es **interior** (no extremo).
  - *Caveat de circularidad:* en lo sintético esta dualidad es en gran parte un **diccionario de consistencia, no un descubrimiento** — el ruido `logit` se inyecta en coordenadas log (e-flat) y el centroide insesgado resulta el e-centroide (= MLE de *esa misma* estructura): recuperás en la geometría que inyectaste (Gauss/MLE re-enunciado). Lo no-circular es el caso de **frontera** (dirichlet, picudez) y la medición en datos reales.
- **Hallazgo nuevo (dependencia esquiva):** la **forma** de la frontera depende de la geometría del ruido — *trade-off real* con m-flat, *afilado gratis* con e-flat. Práctica: con ruido e-flat conviene afilar sin más; con m-flat hay que elegir punto en la frontera según el objetivo.
- La e-proyección ($a=0$) **no** es el óptimo de recuperación: conviene ir más afilado (pero no al extremo).

## H6.3 — el mecanismo: la ANOVA de Bregman predice la recuperación ✅
Para cada $a$ medimos el ratio **between/within** de información de Bregman (Total = Within + Between, exacto para la media aritmética y KL) sobre los embeddings finales, y lo correlacionamos con el ARI. Ver `fig_bregman_anova.png`.

- **Spearman(ratio, ARI) = +0.976** (p≈1.5e-6) en **ambos** modelos de ruido.
- En la figura, additive y logit **colapsan en una sola curva** ARI↔ratio → el ratio es un predictor **universal**, absorbe la dependencia del modelo de ruido.

**Caveat (vínculo mecanístico, no hallazgo independiente):** el ratio between/within es la **generalización de Bregman del índice de Caliński–Harabasz (1974)**; se evalúa sobre las **fibras-verdad** y el ARI sobre el clustering de *esos mismos* embeddings, con **n=10** (la grilla de $a$) → co-mueven casi por construcción. Su valor es **interpretativo** (el ratio *es* la altura de la frontera), no una predicción independiente-sorpresa.

**Mecanismo cerrado:** afilar (bajar $a$) ayuda a recuperar **porque sube el ratio between/within** (separa fibras relativo a la dispersión intra-fibra); el ARI está gobernado casi por completo por ese ratio. El **óptimo interior** de recuperación se explica: en additive, afilar de más (armónico $a=-1$) **colapsa** el ratio (la media armónica se vuelve inestable bajo ruido → sube el within) → el ratio (y el ARI) pican en $a\approx-0.25$, donde se balancean separación y estabilidad. La tensión fidelidad↔separabilidad se reduce a: *el centroide mueve el ratio between/within del embedding, y ese ratio decide la recuperación*.

## H6.6 — robustez a ε sin K oráculo: ❌ se INVIERTE (caveat crucial a H2)
Clustering por umbral ε (sin K), ε normalizado por la distancia mediana de cada divergencia (comparable). additive σ=0.06, features crudas. Ver `fig_eps.png`.

| divergencia | pico ARI | ventana (ARI≥0.5) |
|---|---|---|
| **L2** | **0.870** | **8.3×** |
| KL | 0.758 | 6.1× |
| Fisher-Rao | 0.793 | 2.1× |

**Lo opuesto a la predicción:** sin oráculo, **L2 es el MÁS robusto a ε** (campana más ancha y alta); Fisher-Rao el más sensible (campana angosta). La ventaja info-geométrica (H2, *con* oráculo K) **se invierte** en el modo práctico ε.

**Mecanismo:** ε-clustering necesita un *gap uniforme* between/within para que un único umbral separe. L2 es homoscedástica (escala uniforme) → gap limpio y ancho → perdonadora a ε. KL/Fisher-Rao son heteroscedásticas (la escala varía con la posición en el símplex, sobre todo cerca del borde) → gap menos uniforme → ventana angosta. La sensibilidad info-geométrica que *ayuda* con K conocido (mejor separación) *daña* cuando hay que adivinar ε.

**Caveat crucial:** **H2 es contingente a tener K oráculo.** En la práctica (sin saber K), el modo ε **revierte** la ventaja — L2 recupera mejor y es más robusto al umbral *bajo ruido additive*. Importante de cara a datos reales.

**Actualización 2026-06-09 (ruido apareado, σ alineado):** re-corrido con `run_eps_noise.py` ahora usando **dirichlet σ=0.15** (antes σ=0.40, que daba ventanas degeneradas) — el flip por ruido del modo-ε se confirma: **dirichlet → KL 9.6× vs L2 8.3×**; **logit → KL 7.1× vs L2 4.5×**; additive → L2 8.3× / KL 6.1× (la tabla de arriba). El "L2 más robusto" era un **artefacto del ruido additive**, no del modo-ε: con ruido info-geométrico (logit/dirichlet) la ventana de KL también es la más ancha.

## H6.5 — ¿el cúbico $\|T\|$ es el motor? ⚠️ lo modula, pero no es el único
Variamos la concentración de las señales de fibra (centro $1/d$ → $\|T\|$ chico; borde → $\|T\|$ grande). Proxy de $\|T\|$ = gap e–m del centroide; medimos la ganancia al afilar (ARI$_{sharp}$ − ARI$_m$). Ver `fig_cubic.png`.

| conc | $\|T\|$ (gap e–m) | gain |
|---|---|---|
| 0.3 (borde) | 0.077 | 0.219 |
| 1.0 | 0.060 | 0.247 |
| 5.0 | 0.037 | 0.156 |
| 15 (centro) | 0.023 | 0.161 |

- El gap e–m (**$\|T\|$**) **decae del borde al centro** como predice la teoría ($\varphi=-H \Rightarrow \partial^3\varphi \sim 1/p^2$, grande cerca del borde).
- La ganancia al afilar **correlaciona positivo con $\|T\|$**: Spearman **+0.771** (p=0.072) — dirección correcta, el cúbico **modula** la tensión.
- **Pero no es el único motor:** la ganancia **no se anula** en el centro (piso ~0.16) y se aplana a $\|T\|$ alto. El afilado ayuda vía el ratio between/within (H6.3) aun cuando e≈m. **Limitación inherente:** no se puede llevar $\|T\|\to0$ sin volver las fibras idénticas (degenera).

**Lectura:** el cúbico de Amari–Čencov **amplifica** la tensión (más $\|T\|$ → más beneficio de afilar), confirmando que el e/m-gap importa; pero el mecanismo *proximal* sigue siendo el ratio (H6.3). $\|T\|$ es factor contribuyente, no la explicación completa.

## Selección de ε con el ratio de Bregman — ❌ no rescata la ventaja
Idea: usar el ratio de Bregman (que en H6.3 predijo el ARI tan bien) para elegir ε **sin K oráculo**, vía un índice Calinski–Harabasz de Bregman sobre los clusters *predichos*: $CH=\frac{between/(k-1)}{within/(n-k)}$, $\varepsilon^\*=\arg\max CH$. Resultado (additive σ=0.06):

| div | ARI (ε seleccionado) | ARI (mejor ε) | k elegido | K real |
|---|---|---|---|---|
| L2 | **0.626** | 0.898 | 11.7 | 5 |
| KL | 0.280 | 0.796 | 19.8 | 5 |
| Fisher-Rao | 0.433 | 0.820 | 2.7 | 5 |

- El índice **sobre-segmenta** (L2/KL → 12–20 clusters) o **sub-segmenta** (Fisher → 2.7); el ARI seleccionado queda **muy por debajo** del pico.
- **No recupera la ventaja info-geométrica:** L2 seleccionado (0.626) sigue ganando.

**Distinción clave:** el ratio de Bregman es un **predictor** excelente del ARI *dado* el clustering (H6.3, sobre clusters verdaderos), pero **no** un buen **selector** no supervisado de ε (sobre clusters predichos, falla la calibración de $k$). El penalti $(n-k)/(k-1)$ no contrarresta el sesgo de KL a sub-clusters. → **H6.6 confirmado: la ventaja info-geométrica de H2 es contingente a K oráculo; ni ε crudo ni selección-Bregman la rescatan.** (Alternativas pendientes: silhouette, estabilidad, gap del dendrograma.)

## Pendiente (Fase 6, `plan-fase6.md`)
- **H6.4** confirmar a profundidad realista (ya usamos T=4).
- Selección de ε no supervisada por otros criterios (silhouette / estabilidad / dendrograma).
- **H6.6** robustez a ε sin K oráculo (curvas ARI-vs-ε por método y por $a$).
- **H6.4** confirmar a profundidad realista (T=2–4; aquí ya usamos T=4).
- **H6.7** downstream (opcional).

## Reproducibilidad
```bash
python src/run_alpha.py   # frontera de Pareto -> results/alpha.csv + fig_pareto.png
pytest tests/             # 72/72
```
