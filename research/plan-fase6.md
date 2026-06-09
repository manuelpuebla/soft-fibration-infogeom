# Plan — Fase 6: caracterizar la tensión fidelidad ↔ separabilidad

**Estado:** plan. **Depende de:** Fases 1–5 (ver `resultados.md`, `resultados-fase5.md`).
**Idea en una frase:** volver *continua* la elección discreta del centroide (e/m/Fisher) con la **α-familia**, trazar la **frontera de Pareto fidelidad↔separabilidad**, y conectar la tensión con su motor diferencial (el **tensor cúbico de Amari–Čencov**) y con la robustez a ε sin K oráculo.

---

## 0. De dónde venimos (la tensión, Fase 5)

La geometría de la agregación tiene **dos roles opuestos** en *una sola elección* de centroide:
- **Interno (dentro de la clase):** fidelidad — el centroide insesgado (MLE del ruido). Rol **compresión**.
- **Externo (entre clases):** separación — fibras bien separadas. Rol **recuperación**.

El centroide que afila (e-proyección) separa mejor pero es infiel; el fiel (MLE) separa peor. Fase 6 caracteriza esa **frontera de trade-off** y su estructura.

## 1. Mecanismo central: la α-familia

**α-centroide (media de potencia / Hölder), per-coordenada + normalizar:**
$$ M_a(\{p_i\}) \propto \Big(\textstyle\sum_i w_i\, p_i^{a}\Big)^{1/a}, \qquad a\to 0 \Rightarrow \text{geométrico (e)},\quad a=1 \Rightarrow \text{aritmético (m)}. $$
- $a<0$ (hasta armónico $a=-1$): **afila más** que el geométrico.
- $a>1$: **suaviza más** que el aritmético.

Un solo knob $a$ interpola y extiende el eje e↔m, conectando con las **α-conexiones de Amari** ($\alpha=+1$ e, $-1$ m, $0$ Fisher) y, vía $\nabla^{(\alpha)}-\nabla^{(-\alpha)}=\alpha T^\sharp$, con el **cúbico de Amari–Čencov** $T_{ijk}=\partial^3\varphi$ (la asimetría que *genera* la tensión: $T=0 \Rightarrow$ e=m, sin tensión).

## 2. Hipótesis a testear

| H | enunciado | predicción | qué la falsa |
|---|---|---|---|
| **H6.1** Frontera de Pareto | existe una frontera fidelidad↔separabilidad trazada por $a$; el $a^\*$ óptimo de recuperación **≠** el óptimo de fidelidad | curva de Pareto no trivial; $a^\*_{\text{recup}} <$ $a^\*_{\text{fidel}}$ (más afilado) | un único $a$ optimiza ambos (sin tensión) |
| **H6.2** $a^\*$ y el ruido | el $a$ **de fidelidad** depende del ruido (m-flat→$a$=1, e-flat→$a$=0); el de **recuperación** se corre hacia afilar y es menos ruido-dependiente | el pico de fidelidad se mueve con el modelo de ruido; el de recuperación no tanto | el $a^\*$ de recuperación sigue al de fidelidad |
| **H6.3** Bregman-ANOVA predice | el ratio **between/within** de información de Bregman predice el ARI a lo largo de $a$ | correlación alta between/within ↔ ARI | no correlaciona |
| **H6.4** Profundidad realista | a $T$=2–4 (realista) la frontera y $a^\*$ difieren del régimen profundo (T=12) | frontera/$a^\*$ dependen de $T$; reportar a $T$ realista | invariante en $T$ |
| **H6.5** El cúbico es el motor | la magnitud de la tensión escala con $\|T\|$ (interior vs borde del símplex; cerca del centro $T$ chico) | cerca del centro la frontera **colapsa** ($a^\*$→fidelidad); al borde se abre | tensión independiente de $\|T\|$ |
| **H6.6** ε sin oráculo | sin K oráculo (clustering por umbral ε), la divergencia info-geométrica y el centroide que afila dan una **ventana de ε** más ancha de buena recuperación | curva ARI-vs-ε más ancha/alta para info-geom y $a$ afilado | misma sensibilidad a ε que L2 |
| **H6.7** Downstream (opcional) | el trade-off fidelidad↔separabilidad mapea a generalización↔discriminación en una GNN real | aparece el trade-off downstream | no aparece |

## 3. Mecanismos a implementar (construir / reutilizar)

1. **[construir]** `divergences.centroid_power(P, a)` (α-media) + factory `power_centroid(a)`. **Test:** $a=1$→aritmético, $a\to0$→geométrico.
2. **[construir]** `structural.messagepass`: aceptar `agg_centroid` **callable** (no solo nombre) → poder pasar $M_a$.
3. **[construir]** `metrics.bregman_information(emb, phi, div)` → within / between / ratio (Bregman-ANOVA, H6.3).
4. **[construir]** recuperación por **ε-umbral** + barrido de ε (`run` con `eps` grid) → curvas ARI-vs-ε (H6.6).
5. **[construir]** proxy de $\|T\|$ / régimen: instancias con señales cerca del **centro** vs cerca del **borde** del símplex (H6.5) — controlar la concentración de `fiber_dist`.
6. **[construir]** `run_alpha.py` (headline: frontera de Pareto fidelidad↔separabilidad por $a$ × ruido × σ × $T$) + `plot_pareto`. **[reutilizar]** todo Fases 1–5.
7. **Análisis + cierre:** `resultados-fase6.md` con veredicto por hipótesis.

## 4. Barridos (chequear dependencias esquivas)

$a \in [-1, 2]$ (grilla fina cerca de 0–1) · ruido ∈ {additive (m-flat), logit (e-flat), dirichlet} · σ ∈ {bajo, medio, alto} · $T$ ∈ {1,2,3,4, 8, 12} (incluyendo **realista** 2–4) · $m$ (pooling) ∈ {2,4,8} · ε grid (modo sin K) · concentración de señal (centro vs borde) · S1/S2 · ≥25 semillas. Barrer un eje por vez fijando los demás en un punto razonable.

## 5. Cómo cada lente teórica entra
- **Pitágoras generalizado (IG):** descompone divergencia en residuo-de-proyección (fidelidad) + parte-interna → la descomposición fidelidad/separación formal.
- **Información de Bregman (ANOVA):** Total = Within + Between; H6.3 lo mide directo.
- **α-divergencias/conexiones:** la α-familia es el knob; conecta con el cúbico (H6.5).
- **Cohomología KV / forma de Koszul (especulativo):** la clase de la diferencia de conexiones duales como invariante global del gap e/m; medible *indirectamente* vía $\|T\|$ (H6.5). La cohomología *operativa* sigue siendo la de haces ($H^1$, obstrucción a pegar representantes — puente a D1).
- **Information Bottleneck / rate-distortion:** la tensión como trade-off comprimir↔preservar-fibra (marco para H6.7).

## 6. Implicancias posibles
- Si H6.1+H6.2 se sostienen: la prescripción para GDL deja de ser "e o m" y pasa a "**elegí $a$ según el objetivo** (compresión vs recuperación) y el ruido", con una frontera caracterizada.
- Si H6.5 se sostiene: la tensión queda **explicada por un invariante diferencial** ($\|T\|$) — resultado fuerte y formalizable.
- Si H6.6 se sostiene: la info-geometría también compra **robustez a la mala especificación de ε** (relevante en la práctica, sin ground-truth de K).
- H6.3 cierra el **mecanismo** (por qué afilar ayuda: más between/within).

## 7. Amenazas a la validez
- La α-media (Hölder) no es *exactamente* la α-proyección de Amari; ambas interpolan e↔m pero conviene no confundir los enunciados (reportar cuál se usa).
- El cúbico $\|T\|$ se controla indirectamente (concentración de señal) — proxy, no medición directa del tensor.
- Régimen S2/T profundo no es realista (H6.4 lo acota).
- ε-robustez depende de la escala de cada divergencia (normalizar o barrer por método).

## 8. Criterio de éxito
Caracterizar la **frontera de Pareto** (H6.1) y su dependencia con el ruido (H6.2) con estadística; idealmente cerrar el **mecanismo** (H6.3) y el **motor** (H6.5). H6.6 (ε) es entregable independiente y valioso por sí solo.

## 9. Orden topológico
1. α-centroide + callable en messagepass (FUNDACIONAL) → **headline: frontera de Pareto (H6.1, H6.2)**.
2. Bregman-ANOVA (H6.3) · 3. ε-robustez (H6.6) · 4. cúbico/régimen (H6.5) · 5. profundidad realista (H6.4) · 6. downstream (H6.7, opcional).
