# Camino "marco": costos de sustitución anclados y métrica funcional calibrada por semillas

Fecha: 8 de diciembre de 2026. Contexto: `../../eval_propuesta/README.md`, `r2_marco_adv.md` (B1, B2, B5, B7, D) y `../../puente_gdl_cdl.md` (§10.5 y el "Alcance" de P5.2).

**Marcas.** **[M]** medido en esta máquina con el código de este directorio. **[E]** estimado (aritmética, extrapolación o literatura). **[I]** inferencia.

## Resumen

**E3-lite [M].** GPT-2 small; 60 sustituciones sin entrenar; 120 pares y 60 tríos; MIP tipo Puzzle con 7 presupuestos, re-medido fuera de muestra.
- **(a)** La suma de costos aislados **ordena** bien (ρ = 0.93 en pares), pero la KL es **superaditiva**. La interacción es **local**: +32 % entre bloques adyacentes, +1 % a distancia ≥ 5.
- **(b)** En nivel, predice mejor sumar KL (o H², que compone pitagóricamente) que sumar distancias de Hellinger, que sobrestima 1.3–1.6 veces. En este régimen KL ≈ 4H² (±2 %): "sumar Hellinger" es sumar √KL, un cambio de exponente y no de geometría.
- **(c)** La cota telescópica en d_H vale en el 100 % de los casos, con holgura que pasa de 0.73 (k = 2) a 0.38 (k = 6). En KL no es cota: falla en el 71 % de las combinaciones al azar.
- **(d)** Elegir por KL o por d_H cambia la elección en 1 de 7 presupuestos; ahí gana d_H, con ΔCE 0.59 contra 1.20. Modelar la interacción por distancia rinde más: −41 % y −61 % de ΔCE en 2 presupuestos, +3–8 % en otros 3, y el menor total.

**E1 [M].** 25 modelos con el tokenizador NeoX (Pythia de 14m a 410m con 3–10 semillas, Mamba-130m y RWKV-4-169m); 20 480 tokens; 300 pares.
- **(a)** La distancia entre arquitecturas supera a la de semillas: R = 1.18–1.30, AUC = 1. Pero, descontados el piso de semilla y la diferencia de pérdida, el exceso es sólo del 1–11 % del piso. La firma de arquitectura aparece localizada: RWKV-4 en las posiciones de copia, con R de 1.9–2.4, porque copia peor por 0.14 nats.
- **(b)** KL, H² y JS son intercambiables. El Aitchison falla sobre el vocabulario completo, y sobre el soporte vivo pierde a nivel de par.
- **(c)** El ruido de semilla es gaussiano en log-cocientes sobre el soporte vivo, con varianza que crece como p̄^−0.11. En clr sobre el vocabulario completo no lo es: ~1 900 tokens nunca vistos derivan sin cota y difieren entre suites de semillas (el Pythia original contra PolyPythias).

**Veredicto: go con cambios (§5).**
- La geometría por sí sola (Hellinger en vez de KL, Aitchison) no aporta a esta escala.
- Lo que aporta es la **contabilidad de composición**, es decir, la interacción local y la cota telescópica, y la **medición por sondas calibrada por semillas**.
- El programa (§4) tiene dos puntos de parada baratos en la semana 4.

**Presupuesto.** E3 tomó 52 min de GPU; E1, 37 min de GPU más 35 de CPU. Las dos cosas superan los 40 min por piloto, con la máquina compartida y en swap (§6).


---

## 1. Montaje común

- **Máquina.** Apple M1, 16 GB, GPU por MPS compartida con otros dos pilotos. 2 hilos de CPU; tope de MPS de 3.2 GB por proceso. Python de `venv_np2` (NumPy 2.5.5, torch 2.15, transformers 5.27).
- **Texto fijo.** Project Gutenberg #72766, *The Rambler Club's House-boat* (W. Crispin Sheppard, 1912).
  - Es de dominio público y Gutenberg lo publicó el 20-ene-2024. Por eso no está en el Pile (2020), ni en PG-19 (2019), ni en WebText (2019).
  - Se quitan el encabezado y el pie de Gutenberg y las marcas `[Illustration]`, y se unen las líneas de cada párrafo.
  - sha256 del archivo bajado: `a5180aa2…37e`. Tiene 78 145 tokens con el tokenizador de GPT-NeoX y 86 464 con el de GPT-2.
  - El texto se baja a `$MARCO_DATA` (por defecto `~/.cache/gdl_info_marco`) y los modelos a la caché de HF. Nada de eso queda en el repo.
- **Divergencias** entre distribuciones de siguiente token, en nats y promediadas sobre posiciones:
  - KL, y KLsym = ½(KL(a‖b)+KL(b‖a));
  - H² = ½Σ(√p−√q)² ∈ [0,1], con distancia d_H = (media H²)^½, que es una métrica (P5.2);
  - JS, con d_JS = (media JS)^½, también métrica;
  - A² = media sobre el vocabulario de (clr p − clr q)², el Aitchison al cuadrado dividido por V;
  - A²w = Aitchison ponderado por el modelo de ruido medido (§2).
- **Verificaciones [M].**
  - El forward propio de GPT-2 coincide con el de HF: diferencia máxima de 3·10⁻⁴ en log-prob.
  - Las divergencias de E1, calculadas por lotes (Gram y `bmm` en CPU), coinciden con un cálculo elemento a elemento en float64 (`e1_validate.py`, 12 posiciones × 300 pares). El error relativo de la media por par es ≤ 3·10⁻⁵ en KL, ≤ 5·10⁻⁶ en JS, ≤ 3·10⁻³ en H² y ≤ 9·10⁻³ en A².
  - Guardar las log-probs en fp16 mueve la KL en 4·10⁻⁵ relativo.

## 2. Piloto E1: ¿distancia entre arquitecturas por encima de la de semillas? [M]

**Montaje.**
- **25 modelos**, todos entrenados sobre el Pile y con el tokenizador de GPT-NeoX-20B:
  - Pythia 14m, 31m, 70m y 410m, con 3 semillas cada uno: la original y las semillas 1 y 2 de PolyPythias;
  - Pythia-160m con 10 semillas: la original y las semillas 1–9;
  - Pythia-160m-deduped, para comparar datos;
  - Mamba-130m (`state-spaces/mamba-130m-hf`) y RWKV-4-169m (`RWKV/rwkv-4-169m-pile`), para comparar arquitecturas a ~150M.
- **Tokenizador.** Se verificó que tokeniza idéntico en los 20 480 tokens usados.
- **Texto.** Los primeros 20 480 tokens del libro, en 20 ventanas independientes de 1024.
- **Distribuciones.** Restringidas a los 50 277 ids reales (Pythia rellena hasta 50 304 y Mamba hasta 50 280) y renormalizadas.
- **Divergencias.** 300 pares × 20 480 posiciones × 6 divergencias: KL(a‖b), KL(b‖a), H², JS, A² y A²w.
- **IC.** Por bootstrap de las 20 ventanas.
- **Peso de A²w.** w = 1/σ²(p̄), donde σ²(·) es la varianza de semilla del clr en función de la probabilidad media. Se estima con las semillas de 70m y 410m, que no entran en los contrastes a 160m.
- **Tiempo [M].**
  - Corrida: 2235 s (37 min) de GPU. Por supertrozo: ~100 s de forwards y ~150 s de pares, más 12 min de la curva de ruido en el primero (incidente 4).
  - Complemento de (b): ~35 min de CPU.
  - Antes hubo ~1 h de corridas descartadas (incidente 1).
- **Validación [M].** Sobre 12 posiciones × 300 pares contra un cálculo elemento a elemento en float64, el error relativo de la media por par es:
  - ≤ 3·10⁻⁵ en KL;
  - ≤ 5·10⁻⁶ en JS;
  - ≤ 3·10⁻³ en H²;
  - ≤ 9·10⁻³ en A².

**Falta de semillas.**
- PolyPythias publica las semillas 1–9 sólo para Pythia 14m–410m. Mamba, RWKV y Pythia ≥ 1B no tienen semillas públicas.
- Por eso, **el piso de semilla de todos los contrastes es el de Pythia-160m** (45 pares). Que el ruido de semilla de Mamba o de RWKV sea del mismo tamaño es un supuesto **[I]**, no una medición.
- A 14m, 31m, 70m y 410m se usaron sólo 3 semillas por tiempo; alcanzan para ver la tendencia con el tamaño, no para un IC.
- Además, la "semilla 0" es el Pythia original y **no es intercambiable** con las de PolyPythias en coordenadas clr. Se ve en (c).

**Pérdida en el texto (CE, nats/token) [M].**
- Pythia-160m: 3.022–3.083 según la semilla (media 3.048).
- Pythia-160m-deduped: 3.095.
- Mamba-130m: **2.887**.
- RWKV-4-169m: **2.970**.
- Pythia-410m: 2.725–2.731.

Mamba y RWKV son mejores que Pythia-160m en 0.16 y 0.08 nats. Toda comparación de arquitecturas tiene que descontar esa diferencia de calidad.

**Piso de semilla por tamaño** (media de los pares de semillas, `e1_seedfloor.csv`):

| | 14m | 31m | 70m | 160m | 410m |
|---|---|---|---|---|---|
| JS | 0.079 | 0.072 | 0.068 | 0.058 | 0.051 |
| H² | 0.085 | 0.077 | 0.073 | 0.062 | 0.054 |
| KLsym | 0.39 | 0.34 | 0.32 | 0.27 | 0.23 |

El ruido de semilla es grande y baja despacio con el tamaño: 35–40 % menos de 14m a 410m. **Dos semillas de Pythia-160m están, en JS, a 0.058 nats por token: el ~70 % de la distancia de Pythia-160m a Pythia-410m** (0.082).

### (a) ¿La distancia entre arquitecturas supera a la de semillas?

Cociente R = media del contraste / media de los 45 pares de semillas de 160m, con IC95 por bootstrap de ventanas (`e1_contrasts.csv`). `sep` es el mínimo del contraste sobre el máximo de las semillas: > 1 quiere decir que todo par del contraste está por encima de todo par de semillas. n95 son los tokens necesarios para que la diferencia pareada por token sea significativa al 95 %, sin contar autocorrelación.

| contraste | R (KLsym) | R (H²) | R (JS) [IC95] | sep (JS) | n95 (JS) |
|---|---|---|---|---|---|
| Mamba-130m vs Pythia-160m | 1.295 | 1.247 | 1.230 [1.219, 1.239] | 1.14 | 27 |
| RWKV-169m vs Pythia-160m | 1.233 | 1.197 | 1.180 [1.160, 1.205] | 1.10 | 50 |
| Pythia-160m-deduped vs Pythia-160m (datos) | 1.084 | 1.000 | 1.001 [0.995, 1.007] | 0.90 | 28 303 |
| Pythia 70m vs 160m (tamaño) | 1.723 | 1.647 | 1.607 [1.591, 1.622] | 1.37 | 7 |
| Pythia 160m vs 410m (tamaño) | 1.492 | 1.438 | 1.410 [1.387, 1.429] | 1.26 | 11 |

- **Sí, pero por poco.**
  - La arquitectura está un 18–30 % por encima del piso de semilla, y todo par de arquitecturas supera a todo par de semillas (AUC = 1).
  - Es bastante menos que un salto de tamaño (×2.5 de parámetros: +41–72 %).
  - Deduplicar los datos no se distingue del ruido de semilla en H² ni en JS.
- **Una vez descontada la calidad, casi no queda nada** (`e1_excess.csv`).
  - Modelo: D(a,b) = (piso_a + piso_b)/2 + β·|ΔCE|, con β ajustado en los pares de tamaño de Pythia con |ΔCE| < 0.5 (R² = 0.57).
  - Exceso de lo observado sobre lo predicho, en fracción del piso de semilla, con IC95:

  | | KLsym | H² | JS |
  |---|---|---|---|
  | Mamba vs Pythia-160m | +3.4 % [2.0, 5.2] | +1.4 % [0.2, 2.8] | +1.1 % [0.0, 2.4] |
  | RWKV vs Pythia-160m | +10.6 % [7.2, 15.4] | +8.3 % [6.0, 11.8] | +7.4 % [5.3, 10.3] |
  | Mamba vs RWKV | +2.8 % [−1.6, 9.4] | +0.5 % [−2.7, 5.1] | −0.2 % [−3.0, 3.7] |

  Para Mamba y RWKV se usa el piso de Pythia-160m, porque no tienen semillas [I]. **Sobre texto genérico, a ~150M, la distancia funcional entre un Transformer, un SSM y una RNN es la del ruido de semilla más la diferencia de pérdida, salvo un 1–11 % del piso.**

- **Donde sí aparece la arquitectura: posiciones de inducción** (`e1_induction.csv`).
  - Definición. Una posición t es "de inducción" si el bigrama (x_{t−1}, x_t) ya apareció antes en la ventana: es el 20.0 % de las posiciones. Es "de copia correcta" si, además, el token que siguió la vez anterior es el que sigue ahora: 7.0 %.
  - Es la sonda de recall asociativo de Zoology, medida sobre el mismo texto.

  | contraste | R en inducción / R en el resto (JS) [IC95] | R en copia correcta (JS / KLsym) | fracción del exceso en el 20 % de inducción |
  |---|---|---|---|
  | RWKV vs Pythia-160m | **1.17 [1.10, 1.28]** | **1.87 / 2.38** (resto: 1.15 / 1.19) | 28 % |
  | Mamba vs Pythia-160m | 1.01 [0.99, 1.03] | 1.23 / 1.33 (resto: 1.23 / 1.29) | 15 % |
  | control: Pythia 160m vs 410m | 0.99 [0.98, 1.00] | 1.21 / 1.26 | 14 % |
  | control: dedup vs 160m | 1.03 [1.02, 1.04] | 1.06 / 1.19 | — |

  CE en las posiciones de copia correcta:

  | | Pythia-160m | Pythia-410m | Mamba-130m | RWKV-169m |
  |---|---|---|---|---|
  | en copia correcta | 0.364 | 0.316 | 0.375 | **0.504** |
  | en todo el texto | 3.048 | 2.728 | 2.887 | 2.970 |

  - **RWKV-4 es mejor que Pythia-160m en promedio pero copia peor** (+0.14 nats). La métrica funcional lo localiza: su distancia a Pythia se duplica justo ahí.
  - En Mamba-130m no se ve la firma en este texto. Las repeticiones de un libro son de corto alcance, y Zoology la encuentra con recall de varias claves y a más distancia.
  - Los controles de tamaño y de datos no se concentran ahí.
  - **Es el único resultado de E1 en que la distancia funcional dice algo que la pérdida global promedia y esconde.**
  - Ojo: la CE restringida a esas mismas posiciones muestra lo mismo (0.504 contra 0.364). En este piloto, la distancia no ve nada que la *pérdida por sonda* no vea.
  - Su ventaja posible es que no necesita la respuesta correcta y compara distribuciones completas. Que eso agregue algo sobre la pérdida por sonda es parte de A1 (§4).

### (b) ¿Qué divergencia separa mejor?

| divergencia | R Mamba [IC95] | z par Mamba | n95 Mamba | R RWKV [IC95] | z par RWKV | n95 RWKV | R datos |
|---|---|---|---|---|---|---|---|
| KLsym | 1.295 [1.281, 1.309] | 14.2 | 26 | 1.233 [1.198, 1.279] | 11.2 | 58 | 1.084 |
| H² | 1.247 [1.236, 1.258] | 13.5 | 27 | 1.197 [1.174, 1.227] | 10.7 | 50 | 1.000 |
| JS | 1.230 [1.219, 1.239] | 13.5 | 27 | 1.180 [1.160, 1.205] | 10.6 | 50 | 1.001 |
| A² (clr sobre los 50 277 tokens) | **0.815** | −0.1 | — | **0.788** | −0.1 | — | 6.53 |
| A²w (ídem, con el peso de ruido) | **0.816** | −0.1 | — | **0.787** | −0.1 | — | 6.55 |
| A² en el soporte vivo (p̄ > 10⁻⁶)* | 1.103 [1.059, 1.161] | 0.10 | 22 | 0.997 [0.965, 1.037] | 0.00 | 43 | 35.8 |
| A²w en el soporte vivo, w ∝ p̄^0.107* | 1.121 [1.074, 1.179] | 0.12 | **19** | 1.013 [0.980, 1.053] | 0.01 | **37** | 44.9 |
| JS en las mismas posiciones* | 1.242 [1.221, 1.268] | 10.3 | 24 | 1.147 [1.128, 1.166] | 6.2 | 59 | 0.997 |

z par = (media del contraste − media de las semillas) / desvío entre pares de semillas. n95 usa la mediana de los efectos por token sobre las combinaciones de semillas, así que es robusto a una semilla atípica.

\* Sólo el último supertrozo (4096 posiciones), porque necesita las log-probs completas. `e1_live_aitchison.csv`. El soporte vivo tiene una mediana de 5 390 tokens por posición.

- **KL, Hellinger y JS son intercambiables.** R difiere en ≤ 0.07 y n95 en ≤ 20 %. KLsym da el R más alto, pero es la única que ve "datos" (1.08), y lo ve porque es sensible a la cola. Como primaria conviene **JS o H²**: son acotadas, son métricas (P5.2) y ordenan igual.
- **El Aitchison no sirve tal cual.** Sobre el vocabulario completo, ubica a las arquitecturas *más cerca* que las semillas (R ≈ 0.8).
- **Restringido al soporte vivo y con el peso que el modelo de ruido elige, el resultado es mixto.**
  - Por token, y contra una semilla típica, detecta algo antes que JS: n95 de 19 contra 24 en Mamba y de 37 contra 59 en RWKV.
  - A nivel de par, la separación desaparece: z de 0.1 contra 10, y R de 1.12 contra 1.24 en Mamba y de 1.01 contra 1.15 en RWKV.
  - La causa: el piso de semilla en Aitchison lo domina la semilla s0, de la suite original, que está a 3.7 veces la distancia mediana de las otras.
  - Por la misma razón, el Aitchison da 36–45 entre el deduped y el original, que JS no distingue.
- **Lectura.** La geometría que elige el modelo de ruido podría ganar en sensibilidad si el piso de semilla fuera limpio. Con las semillas públicas reales, pierde, porque pesa por igual miles de tokens de cola cuya forma difiere entre corridas de entrenamiento más que la función (ver (c)). Que gane con semillas intercambiables es una hipótesis de la etapa A, no un resultado.

### (c) ¿El ruido de semilla es gaussiano en logits centrados?

**En clr sobre el vocabulario completo, no** (`e1_noise_model.csv`).
- Shapiro–Wilk rechaza en el 79–99 % de las celdas. E[z⁴] vale 4.2–5.1, contra 1.99 para la gaussiana con n = 10, y E[z³] vale 1.3–1.8.
- El 99.98 % del A² entre semillas viene de tokens con p̄ < 10⁻⁴, que llevan el 5 % de la masa.
- La causa es identificable [M]. Hay ~1 900 tokens que no aparecen en el entrenamiento (`<|padding|>`, bytes sueltos, etc.) cuyo logit no fluctúa alrededor de una media: deriva sin cota.
  - En el Pythia-160m original (s0) tienen log p ≈ −295, y en las semillas 1–9 de PolyPythias ≈ −70.
  - Lo mismo pasa, en parte, con las semillas 6 y 9, y con Pythia-160m-deduped y Pythia-70m original (log p mínimo ≈ −800).
  - Eso corre el centro del clr de s0 en −11.5 nats. Por eso s0 tiene el clr más alto en el 96 % de las celdas, y en el 99.9 % de las de p̄ > 10⁻⁶.
  - Sin s0, E[z⁴] baja a 2.02, contra 1.90 de referencia con n = 9.

**En log-cocientes, sí** (log p_v − log p_top1, que no dependen del centrado; `e1_logratio_noise.csv`):

| p̄ del token | varianza de semilla (mediana) | Shapiro p < 0.05 | E[z⁴] (gauss: 1.99) |
|---|---|---|---|
| (0.1, 1] | 0.28 | 5.1 % | 2.03 |
| (0.01, 0.1] | 0.40 | 4.4 % | 2.00 |
| (10⁻³, 10⁻²] | 0.54 | 7.1 % | 2.01 |
| (10⁻⁶, 10⁻⁴] | 1.04 | 5.5 % | 2.01 |
| (10⁻⁸, 10⁻⁶] | 1.62 | 5.4 % | 2.04 |
| (10⁻¹⁰, 10⁻⁸] | 2.88 | 7.6 % | 2.14 |
| ≤ 10⁻¹² | 13.0 | 44 % | 3.29 |

- Hasta p̄ ≈ 10⁻¹⁰, la tasa de rechazo es la nominal y la curtosis la gaussiana. **El modelo logit gaussiano vale en el soporte vivo**, con 10 semillas de resolución.
- Es casi isótropo: la varianza crece como p̄^−0.107, cuando el logit isótropo predice pendiente 0 y el ruido tipo Fisher/multinomial predice −1.
- **Pero la geometría que ese modelo induce no gana a nivel de par** con las semillas públicas (ver (b)). Lo que distingue arquitecturas está sobre todo en la masa (KL, H², JS). Las coordenadas de Aitchison agregan la forma de la cola, que también cambia entre corridas de la misma arquitectura.
- Además, **las semillas no son intercambiables entre suites de entrenamiento.** El original y las PolyPythias difieren en la cola de una manera que JS no ve (distancia media de cada semilla a las otras: 0.97–1.02 de la mediana) y que el Aitchison sí ve (s0: 3.7–6.0 veces la mediana).

**Respuestas cortas.**
- **(a)** Sí, R = 1.18–1.30, pero ≈ lo que predice la diferencia de pérdida. El exceso sobre piso más calidad es del 1–11 % del piso. Concentrado en copia (RWKV), es de 1.9–2.4 veces el piso.
- **(b)** JS ≈ H² ≈ KLsym. El Aitchison completo falla. El soportado y ponderado es algo más sensible por token, pero pierde a nivel de par con las semillas públicas.
- **(c)** Gaussiano en log-cocientes sobre el soporte vivo, sí. En clr sobre el vocabulario completo, no, por los tokens nunca vistos.

---

## 3. Piloto E3-lite: mini-Puzzle sin entrenar sobre GPT-2 small [M]

**Montaje.**
- Padre: GPT-2 small (124M, 12 bloques). El forward es propio y verificado contra HF.
- Texto: 4 ventanas de 1024 tokens (4096 tokens). CE del padre: 3.192 nats/token.
- Sustituciones por bloque i, sin entrenamiento: 12 × 5 = 60 candidatas.
  - `attn_svd`: W_Q, W_K, W_V y W_O a rango 64 de 768;
  - `mlp_svd`: W_fc y W_proj a rango 128;
  - `skip`: identidad residual;
  - `local`: atención en una ventana de 32 tokens;
  - `mean`: media causal uniforme de los valores.
- Ahorro de FLOPs por token con contexto de 1024 [E, aritmética]: skip 5.9 %, mlp_svd 2.8 %, attn_svd 1.5 %, mean 1.5 %, local 0.6 %.
- Costos medidos contra el padre: KL(p₀‖p), d_H, H², d_JS y ΔCE (aumento de la pérdida en el token real, que hace de árbitro neutral).
- Pares y tríos: 120 pares y 60 tríos al azar, con semilla fija, entre las 56 candidatas no catastróficas. El umbral, fijado de antemano, excluye las de KL aislada > 1 nat: skip y mlp_svd del bloque 0, attn_svd del bloque 0 y skip del bloque 11.
- Cadena telescópica: en orden de bloque ascendente, cada término se mide con los reemplazos anteriores ya aplicados.
- Tiempo [M]: 201 s los aislados, 2247 s pares y tríos, 496 s el MIP, 38 s las reglas extra y 143 s la evaluación fuera de muestra. En total ~52 min de GPU, **por encima de los 40 previstos**: la GPU estuvo compartida con los otros pilotos, a ~0.5 s por forward de 1024 tokens.

**Costos aislados (KL al padre, nats).** El bloque 0 y el bloque 11 son críticos; en el resto, las 5 sustituciones cuestan entre 0.03 y 0.64 nats. Las cinco monedas ordenan casi igual a las 60 candidatas: Spearman KL–d_H = 0.995 y KL–ΔCE = 0.977. Como se espera localmente, KL ≈ 4H².

### (a) ¿La suma de costos aislados predice el costo conjunto?

| k | moneda | Spearman (suma, conjunto) | error multiplicativo mediano | sesgo: conjunto/suma (mediana) | % superaditivo |
|---|---|---|---|---|---|
| 2 | KL | 0.931 | 1.075 | +6 % | 78 % |
| 2 | d_H (suma lineal) | 0.927 | 1.338 | −25 % | 2 % |
| 2 | H² (= suma pitagórica de d_H) | 0.931 | 1.070 | +4 % | 73 % |
| 3 | KL | 0.861 | 1.226 | +21 % | 93 % |
| 3 | d_H (suma lineal) | 0.880 | 1.563 | −36 % | 0 % |
| 3 | H² | 0.887 | 1.166 | +15 % | 83 % |

(`e3_predict.csv`; ΔCE y d_JS se comportan como KL y d_H respectivamente.)

- **En orden, sí** (ρ ≈ 0.93 en pares y 0.86–0.89 en tríos). **En nivel, la KL es superaditiva**, y cada vez más con k: el supuesto aditivo de Puzzle subestima.
- **La interacción depende de la distancia entre bloques** (`e3_interaction.csv`, KL, mediana [p10, p90]):

  | Distancia entre bloques | Interacción |
  |---|---|
  | adyacentes | +32 % [+7, +80] |
  | 2 a 4 | +14 % [−2, +38] |
  | ≥ 5 | +1 % [−5, +8] |

  Es la observación más útil del piloto: lejos, la aditividad vale; cerca, no.
- **Maldición del optimizador.** En las combinaciones que elige el MIP, el costo real (KL) fue entre 1.6× y 3.4× la suma predicha. Por ejemplo, saltear los bloques 1 y 2 predice 0.21 y cuesta 0.39 nats. El MIP elige exactamente lo barato y vecino, que es donde la interacción es mayor.

### (b) ¿Predice mejor sumar Hellinger o sumar KL?

- **En orden: empate** (diferencias de ρ ≤ 0.02).
- **En nivel: gana sumar KL (o H²).** Sumar distancias de Hellinger sobrestima el costo conjunto entre 1.34× y 1.56×, porque la composición está mucho más cerca de Pitágoras que de la línea.
- Ajustando d_conj ≈ (Σ d_iᵖ)^{1/p}: **p = 1.71** para d_H y 1.78 para d_JS. El error log es 0.10 con el p ajustado, 0.29–0.44 con p = 1 (Hellinger lineal) y 0.11–0.13 con p = 2 (KL o H²).
- En moneda KL eso equivale a KL_conj ≈ (Σ KL_i^q)^{1/q} con q ≈ 0.83: **la KL compone algo peor que aditivamente** y la suma lineal de d_H compone demasiado pesimista.
- **Lectura:** la predicción de la nota ("sumar Hellinger da mejor cota y quizá mejores elecciones") **acierta en "cota" y falla en "predicción"**.
  - La suma aislada de d_H estuvo por encima del costo real en 178 de 180 combinaciones, pero no está garantizada.
  - Como predictor de nivel, es peor que la suma de KL.

### (c) Cota telescópica

| Origen | k | n | violaciones d_H / d_JS / KL | ajuste d_H: d_conj / Σ en contexto (mediana [mín]) |
|---|---|---|---|---|
| al azar | 2 | 120 | 0 / 0 / 92 | 0.73 [0.64] |
| al azar | 3 | 60 | 0 / 0 / 36 | 0.60 [0.47] |
| MIP | 5 | 7 | 0 / 0 / 1 | 0.44 [0.41] |
| MIP | 6 | 3 | 0 / 0 / 0 | 0.38 [0.34] |

- **Se cumple siempre**, como debe: es la desigualdad triangular más Minkowski.
- **Su ajuste empeora como ~k^{−1/2}**, lo que también indica composición casi ortogonal.
- **La "cadena" en KL no es cota**: KL(p₀‖p_k) superó la suma en contexto en el 71 % de los casos al azar, en hasta un 48 %.
- Los términos en contexto son mayores que los aislados: Σ aislados / Σ en contexto ≈ 0.92–0.98 al azar y 0.73–0.80 en el MIP. **La interacción positiva se ve término a término.**
- Como predictor, la cadena telescópica (error log medio 0.41) no mejora a la suma aislada (0.34). Es una garantía, no un estimador.

### (d) ¿Cambia la elección elegir por suma de KL o por suma de Hellinger? ¿Y su costo real?

**Formulación tipo Puzzle.**
- Se elige a lo sumo una sustitución por bloque, con ahorro de FLOPs ≥ objetivo (5 % a 35 %), minimizando la suma de costos aislados. Se resuelve con `scipy.optimize.milp`.
- Las reglas son la suma de KL (Puzzle), la suma de d_H, la de H², la de d_JS y la de ΔCE.
- Se agregan dos reglas **que modelan la composición**, ajustadas en los pares y tríos al azar y no en las selecciones:
  - `dhp`: Σ d_Hᵖ con p = 1.71;
  - `kl_int`: Σ KL_i + Σ_{i<j} γ(|Δbloque|)·√(KL_i KL_j). γ(δ) es la mediana de la interacción relativa en los pares al azar: 0.67 adyacentes, 0.59 a distancia 2, 0.19 a 3, 0.13 a 4 y 0.02 a ≥ 5. El producto se linealiza en el MILP.
- El costo real de cada selección se mide **en muestra** (las ventanas 0–3, con las que se calcularon los costos aislados) y **fuera de muestra** (las ventanas 4–7 del mismo libro, que ninguna regla vio).

**ΔCE real fuera de muestra (nats/token; en muestra da el mismo orden)** — `e3_holdout.csv`, `e3_rules_summary.csv`

| ahorro ≥ | KL (Puzzle) | d_H (= d_JS = dhp) | H² | ΔCE | **KL + interacción** |
|---|---|---|---|---|---|
| 5 % | 0.100 | 0.100 | 0.100 | 0.100 | 0.100 |
| 10 % | 0.430 | 0.430 | 0.430 | 0.430 | **0.252** |
| 15 % | 1.199 | 0.594 | 0.653 | 0.725 | **0.465** |
| 20 % | 0.767 | 0.767 | 0.790 | 0.881 | 0.827 |
| 25 % | 0.994 | 0.994 | 0.994 | 1.996 | 1.032 |
| 30 % | 1.388 | 1.388 | 1.388 | 1.405 | 1.443 |
| 35 % | 2.406 | 2.406 | 2.406 | 2.406 | 2.406 |
| **suma** | 7.29 | 6.68 | 6.76 | 7.94 | **6.53** |

- **Sumar KL o sumar d_H cambia la elección en 1 de 7 presupuestos.**
  - Con 15 %, la suma de KL elige 5 sustituciones chicas, tres de ellas vecinas (saltear 1 y 2, attn_svd en 3, local en 4, attn_svd en 8). Su ΔCE real es el doble que el de las 3 que elige la suma de d_H: 1.20 contra 0.59.
  - En los otros 6 presupuestos eligen lo mismo.
  - La regla d_H nunca pierde contra la de KL.
  - El mecanismo no es "métrica contra divergencia" sino **concavidad**: la suma lineal en distancia penaliza la cantidad de sustituciones, y eso compensa por casualidad una interacción que crece con el número de vecinos.
- **Modelar la interacción es lo que más rinde.** La regla `kl_int`:
  - baja el ΔCE real un 41 % con 10 % de ahorro y un 61 % con 15 %, frente a Puzzle;
  - es 3–8 % peor con 20–30 %, porque el modelo de pares no captura interacciones de orden 3+ entre 5–6 sustituciones;
  - empata con 35 %;
  - suma el menor ΔCE total.
- **El exponente ajustado (`dhp`) no cambia nada respecto de la suma de d_H.** Con un solo tipo de sustitución dominante (saltear bloques), lo que importa es **dónde** está cada sustitución (la distancia entre bloques), no **cómo** se agregan costos de igual tamaño.
- **Límites del piloto.**
  - Hay un solo padre, sin destilación local, y 7 presupuestos.
  - Las diferencias se concentran en 2–3 presupuestos.
  - Las sustituciones son groseras: KL aislada de 0.03 a 0.6 nats, contra los ~10⁻² de una alternativa destilada.
  - Que la interacción por vecindad sobreviva a la destilación local es la hipótesis B1 del programa (§4), no un resultado de acá.


---

## 4. Programa de experimentos a 3 y 6 meses

**Principio.** Cada etapa fija de antemano su hipótesis, su métrica y sus umbrales de éxito y de parada. Si una etapa para, las siguientes que dependen de ella no se corren. Todos los costos de GPU son **[E]**. Los umbrales se fijaron después de ver los pilotos, que son el estudio de dimensionamiento, y antes de correr cualquier etapa.

### Meses 0–3

**Etapa A. Métrica funcional: sondas en vez de texto genérico, con piso de semilla propio (semanas 1–4)**

- **Lo que el piloto ya contestó [M].** Sobre texto genérico, a ~150M, la distancia entre arquitecturas es el piso de semilla más la diferencia de pérdida, salvo un 1–11 % del piso (§2 (a)). La versión "texto genérico" de la hipótesis no se repite como hipótesis principal, sólo como control de escala.
- **Modelos.**
  - Familias con el tokenizador NeoX: Pythia de 70m a 1.4B (con las semillas de PolyPythias hasta 410m), Mamba de 130m a 1.4B, Mamba-2 de 130m a 1.3B y RWKV-4 de 169m a 1.5B. Hay que verificar el tokenizador de cada familia como en el piloto. RWKV-5 en adelante usa otro tokenizador.
  - **Más semillas propias:** 4 semillas de un Pythia de 70m y 4 de un Mamba de 70m, con los mismos datos y la misma receta (~10B tokens del Pile), para tener un piso limpio e intercambiable por familia.
- **Sondas.**
  - Posiciones de inducción sobre texto posterior a 2023, como en el piloto.
  - Recall asociativo de varias claves (MQAR) a distancias de 64 a 2048.
  - Copia a larga distancia.
  - Control: posiciones sin repetición.
- **Hipótesis (pre-registradas).**
  - **A1, firma localizada.** En las posiciones de recall o de copia, R_recall/R_resto ≥ 1.3 en JS, con IC95 que excluya 1, para ≥ 2 de las 3 familias recurrentes, a ≥ 2 tamaños. Los controles de tamaño y de datos deben dar ≤ 1.05. Además, el ranking de pares de arquitecturas por distancia en la sonda tiene que agregar información sobre el ranking por |ΔCE| en la misma sonda: correlación parcial con IC95 que excluya 0. Si no la agrega, alcanza con la pérdida por sonda. Piloto [M]: RWKV-4 1.17 [1.10, 1.28], con R en copia de 1.9; Mamba-130m 1.01; controles 0.99–1.03. La pérdida por sonda del piloto ya muestra la diferencia de RWKV.
  - **A2, piso transferible.** El piso de semilla en JS del Mamba propio cae dentro de ±25 % del de Pythia a igual CE. Si no, cada contraste usa el piso de su familia y el "piso de Pythia" del piloto queda invalidado.
  - **A3, geometría.** Con semillas propias intercambiables, el Aitchison en el soporte vivo y ponderado (w ∝ p̄^0.107, medido) da un z de nivel de par ≥ 1.5 veces el de JS en las sondas. Si no, JS queda como única divergencia y el Aitchison pasa a ser diagnóstico.
  - **A4, control de escala.** Sobre texto genérico, el exceso sobre piso más calidad crece con el tamaño y es ≥ 25 % del piso a 1.4B. Si queda < 15 %, la distancia en texto genérico se descarta como señal del embudo. Entre 15 y 25 %, el resultado es indeterminado y no habilita ni para.
- **Métricas.** R por sonda, z de nivel de par, n95, el exceso sobre piso más β·|ΔCE| y la CE por sonda.
- **Éxito:** A1 y A2. A3 y A4 deciden qué divergencia y qué texto usan las etapas C y E.
- **Parada:** si A1 falla (ninguna familia recurrente llega a 1.3 en las sondas donde la teoría dice que difiere), la métrica funcional no ve arquitectura más allá de la pérdida. Se cierra la rama "métrica funcional" y C y E no se corren.
- **Costo [E].** 10–20 GPU-h de inferencia, ~20 H100-h para las 8 semillas propias de 70m (6·N·D ≈ 4·10¹⁸ FLOPs cada una) y 2 semanas-persona.

**Etapa B. E3 real: mini-Puzzle con destilación local (semanas 2–9)**

- **Padre y biblioteca.**
  - Padre abierto de 0.4–1B (Pythia-410m o 1B, SmolLM2-360M o Qwen2.5-0.5B).
  - Biblioteca: GQA (KV/4), ventana deslizante de 512, atención lineal destilada (estilo LoLCATs), capa Mamba-2 o GDN destilada, MLP podado al 50 % y salto.
  - Cada alternativa se destila localmente con 50–200M tokens.
- **Hipótesis.**
  - **B1, el supuesto de Puzzle.** Con alternativas destiladas, la interacción relativa en KL entre bloques a distancia ≥ 5 tiene mediana |·| ≤ 10 %, y entre adyacentes es ≥ 20 %. El piloto sin entrenar da +1 % y +32 % **[M]**. B1 dice que el patrón "local" sobrevive a la destilación.
  - **B2, la regla de selección.** Con γ(|Δi|) ajustada en ≤ 100 pares al azar, la regla con interacción reduce el ΔCE real (tras una destilación global corta de ≥ 200M tokens) en ≥ 10 % frente a la suma de KL de Puzzle, en ≥ 3 de 5 presupuestos y fuera de muestra.
  - **B3, la geometría.** Elegir con la suma de d_H en vez de la suma de KL **no** mejora a la regla con interacción. Si la mejorara, la métrica aportaría algo más allá de la interacción.
- **Métricas.** ΔCE y KL reales antes y después de la destilación global; la interacción por distancia; la holgura telescópica.
- **Éxito:** B1 y B2.
- **Parada:**
  - si la interacción entre adyacentes es < 5 % tras la destilación local, la aditividad basta y el marco no aporta a Puzzle: se cierra la etapa B;
  - si B2 falla en todos los presupuestos, también.
- **Costo.** ~10² H100-h: destilación local de ~120 alternativas × 100M tokens (~10 h), destilación global de ~15 selecciones × 0.5B tokens (~60 h) y evaluación (~10 h).

**Etapa C. E2: salidas a lo largo de la escalera del embudo (semanas 4–12, en paralelo)**

- Si existe la escalera de fidelidad del embudo (16–20 arquitecturas, r1_embudo §6), se guardan las distribuciones de salida en cada peldaño, sobre un conjunto fijo de 2–5·10⁴ tokens **de las sondas de la etapa A**. El texto genérico se usa sólo como control, porque el piloto muestra que ahí la distancia es casi toda calidad. Si no existe, se usan las familias públicas de la etapa A a 3–4 tamaños.
- **C1:** la distancia funcional calibrada por semillas en el peldaño chico explica varianza de la pérdida del peldaño grande **después de controlar por la pérdida chica** (R² parcial con IC95 que excluya 0).
- **Éxito:** C1.
- **Parada:** IC95 que incluya 0 con ≥ 16 arquitecturas. Con 4–5 familias públicas el resultado es sólo descriptivo y no habilita ni para.
- **Costo.** ≈ 0 marginal: un forward por peldaño sobre las sondas, y disco (~2 GB por modelo en fp16 si se guardan las distribuciones completas, o 1/10 con top-k más clr de una proyección aleatoria).

### Meses 3–6 (sólo si B pasa)

**Etapa D. Puzzle con composición modelada (meses 3–5)**

- Sobre un padre de 1–3B: MIP con interacción por distancia, re-medición telescópica en contexto (Puzzle iterativo: seleccionar, medir en contexto y volver a resolver) y la bandera ‖T‖ como aviso de dónde falla el puntaje cuadrático.
- Se compara contra Puzzle base (suma de KL más destilación global) **con el mismo cómputo**, y con 3 semillas de destilación global.
- **Éxito:** ≥ 5 % menos ΔCE a igual ahorro, o ≥ 3 puntos más de ahorro a igual calidad, con IC que excluya 0 entre semillas.
- **Parada:** diferencia dentro del ruido de semilla de la destilación.
- **Costo.** 5·10²–10³ H100-h.

**Etapa E. Métrica funcional como criterio de diversidad del embudo (meses 4–6, sólo si A1 y C pasan)**

- Test: descartar candidatos cuya distancia a uno ya evaluado sea < percentil 95 del ruido de semilla no pierde al ganador del peldaño grande en la escalera, y ahorra ≥ 20 % de evaluaciones.
- Es deduplicación funcional calibrada, no "eliminar regiones".
- **Costo.** Bajo, sobre las salidas de la etapa C.

**Decisión al mes 6.**
- Si pasaron B y D, el marco tiene un lugar concreto: es la contabilidad de composición de un pipeline de conversión.
- Si sólo pasó A, es un instrumento de medición por sondas, calibrado por semillas.
- Si no pasó nada, queda como glosario más diagnósticos, como ya anticipaba r2 §D.

**Calendario y gasto [E].**
- Meses 0–3: A, B y C, por ~150 H100-h y ~3 meses-persona.
- Meses 3–6: D y E, por 500–1000 H100-h.
- El primer punto de parada barato es B1, en la semana 4, a ~10 H100-h. El segundo es A1, en la semana 4, a ~30 GPU-h.


---

## 5. Veredicto: **go con cambios**

**Qué dicen los pilotos sobre el marco, sin adornos.**

1. **La geometría por sí sola no elige mejor [M].**
   - En el régimen de sustituciones de Puzzle, todas las f-divergencias coinciden a segundo orden. En E3, KL/4H² tiene mediana 1.006–1.012 para KL ≤ 0.3 nats.
   - Por eso "sumar Hellinger en vez de KL" es lo mismo que sumar √KL en vez de KL: es un cambio de exponente de agregación, no de geometría.
   - Ese cambio movió 1 elección de 7, y por un mecanismo accidental: penaliza la cantidad de sustituciones.
   - Como predictor de nivel, la suma de d_H es peor que la de KL.
2. **Lo que sí aporta el marco es contabilidad de composición [M].**
   - La cota telescópica en métrica vale siempre, y en KL no.
   - La interacción entre sustituciones es local y medible: +32 % entre bloques adyacentes y +1 % a distancia ≥ 5.
   - Una regla que la modela, ajustada en 100–200 evaluaciones al azar, baja el ΔCE real fuera de muestra un 41–61 % en 2 de 7 presupuestos, y pierde 3–8 % en otros 3.
   - Es una mejora de Puzzle que no necesita la geometría de Hellinger. Sí necesita la disciplina del marco: medir en contexto, separar cota de estimador y decir de qué orden es cada término.
3. **La métrica funcional calibrada por semillas: casi todo es calidad, salvo donde la teoría dice que mires [M].**
   - Sobre texto genérico, a ~150M, la distancia Transformer–SSM–RNN es el piso de semilla más la diferencia de pérdida, salvo un 1–11 % del piso.
   - Calibrar por semillas es imprescindible: dos semillas de Pythia-160m están, en JS, al ~70 % de la distancia entre 160m y 410m. Pero la calibración sola no convierte la distancia en una señal nueva.
   - La señal nueva aparece en las posiciones de copia: RWKV-4 copia peor (+0.14 nats) aunque es mejor en promedio, y la distancia lo localiza (R 1.9 contra 1.15). Mamba-130m, en este texto, no. La CE por sonda muestra lo mismo: falta demostrar que la distancia agregue algo sobre la pérdida por sonda.
   - La geometría que elige el modelo de ruido (Aitchison, con ruido gaussiano en log-cocientes, que sí vale) no le gana a JS a nivel de par con las semillas públicas. KL, H² y JS son intercambiables.

**Por qué "go con cambios" y no "go" ni "no-go".**
- La pregunta original ("¿elegir con Hellinger en vez de con KL mejora Puzzle?, ¿la métrica calibrada separa arquitecturas?") tiene, a esta escala, una respuesta mayormente negativa. Eso justificaría un no-go para *esa* formulación.
- Pero los pilotos encontraron dos efectos medibles que el marco ordena y que el supuesto aditivo de Puzzle y la pérdida promedio no contemplan. Los dos se pueden falsar barato:
  - (B) la interacción local entre sustituciones, si sobrevive a la destilación local;
  - (A) la firma funcional localizada en sondas de recall, si se ve con un piso de semilla limpio.
- El programa cambia de objeto: de "la geometría elige mejor" a "contabilidad de composición y medición por sondas calibrada por semillas".

Si las dos dan negativo, el marco queda como glosario más diagnósticos, como ya anticipaba r2 §D, y hay que decirlo así.

**Tres riesgos principales.**

1. **La destilación local borra la interacción (B1 falla).**
   - Las sustituciones del piloto son groseras: KL aislada de 0.03 a 0.6, contra ~10⁻² con destilación.
   - Con alternativas buenas la interacción podría caer por debajo del 5 %. Entonces la suma de KL de Puzzle basta y el marco no aporta nada a la selección.
   - Mitigación: la etapa B mide justo esto en la semana 3–4, con ~10 H100-h, antes de gastar en la destilación global.
2. **El piso de semilla no es transferible ni intercambiable.**
   - No hay semillas públicas de Mamba, RWKV ni Pythia ≥ 1B.
   - El original y el deduped tienen una cola distinta de la de las semillas de PolyPythias: ~1 900 tokens nunca vistos con log p de −300 contra −70. JS no lo ve; el Aitchison sí, y por eso falla.
   - Todo contraste de arquitectura del piloto descansa en el supuesto [I] de que el ruido de semilla de Mamba y de RWKV es como el de Pythia. El exceso de 1–11 % sobre el piso está dentro de lo que ese supuesto podría mover.
   - Mitigación: semillas propias de dos familias con la misma receta (etapa A, ~20 H100-h), y JS como divergencia primaria.
3. **Maldición del optimizador y pocos presupuestos.**
   - El MIP elige exactamente donde el modelo de costos más se equivoca: costo real de 1.6 a 3.4 veces la suma predicha.
   - Las ganancias del piloto se concentran en 2–3 presupuestos de 7, con un solo padre y un solo texto.
   - Una mejora en 2 presupuestos puede ser ruido de selección.
   - Mitigación: evaluación fuera de muestra obligatoria; criterio de éxito en ≥ 3 de 5 presupuestos; 3 semillas de destilación global en la etapa D.


---

## 6. Reproducción, incidentes y qué está medido

**Comandos.** Todo desde este directorio, con el Python de `venv_np2` y 2 hilos (`run_all.sh` encadena todo):

```
PY=/private/tmp/claude-501/s/407049703035/scratchpad/venv_np2/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
$PY download_models.py                       # modelos -> caché de HF (~8 GB), una vez
$PY e3_lite.py --check                       # forward propio == HF
$PY e3_lite.py --phase iso   --nwin 4        # 201 s
$PY e3_lite.py --phase combo --nwin 4        # 2247 s
$PY e3_lite.py --phase mip   --nwin 4        # 496 s
$PY e3_mip_extra.py --nwin 4                 # 38 s  (reglas dhp y kl_int)
$PY e3_holdout.py                            # 143 s (ventanas 4-7)
$PY e3_analysis.py > e3_analysis.txt
$PY e1_pilot.py --nsc 5 --wpsc 4 --keep-tmp  # 2235 s
$PY e1_validate.py                           # ~2 min: 12 posiciones x 300 pares contra float64
$PY e1_live_aitchison.py > e1_live_aitchison.txt   # ~35 min de CPU; usa las log-probs del último supertrozo
rm -f ${MARCO_DATA:-$HOME/.cache/gdl_info_marco}/e1_tmp/lp_*.bin   # ~10 GB
$PY e1_analysis.py > e1_analysis.txt         # 34 s
```

- El texto (Gutenberg #72766) se baja a `$MARCO_DATA` (por defecto `~/.cache/gdl_info_marco`). Ahí quedan también `e1_pos.npz` (divergencias por posición, 134 MB), `e1_cells.npz` y los temporales de E1 (`e1_tmp/`, ~10 GB, que se borran al terminar salvo `--keep-tmp`). Nada de eso está en el repo.
- Los CSV de este directorio son las salidas de las corridas reportadas. Los `.txt` son la salida literal de los análisis.
- **No correr dos procesos de MPS a la vez** (ver incidente 2).

**Incidentes (todos [M]).**

1. **El `bmm` de MPS con dimensión interna 50 277 pierde precisión.** En la primera corrida de E1, KL y H² se calculaban como `negH − cruzado` y `1 − BC` con productos por lotes en la GPU. La cancelación amplificaba el error: KL y H² salieron mal en todas las posiciones, y con basura en el borde del lote en los pares con RWKV. Se detectó al validar contra un cálculo elemento a elemento en CPU. Se corrigió moviendo esa álgebra a la CPU (fp32) y dejando en MPS sólo la JS, que no tiene cancelación. La corrida reportada se validó de nuevo contra float64 (§2: error relativo de la media por par ≤ 3·10⁻⁵ en KL y ≤ 9·10⁻³ en A²).
2. **Dos procesos de MPS a la vez abortan con un error interno de Metal.** Pasó una vez, al lanzar una prueba de E1 mientras corría E3. Se volvieron a correr completas las fases `combo` y `mip` de E3.
3. **Presupuesto de tiempo excedido.** E3 tomó ~52 min de GPU y E1 37 min de GPU más ~35 min de CPU para el complemento de §2 (b), contra los 40 min previstos por piloto. Antes hubo ~1 h de corridas descartadas de E1 (la del incidente 1 y pruebas de memoria). La máquina estuvo todo el tiempo compartida con otros dos pilotos y en swap (~2.9 GB). Fuera del primer supertrozo, la fase de pares de E1 tomó ~150 s.
4. **`scatter_add_` sobre 48 bins en MPS es muy lento.** La curva de ruido de referencia (una sola vez, supertrozo 0) tardó ~12 min por eso. La estadística de ruido a 160 m ya usa `np.bincount` en CPU. Cambiar también la curva de referencia es trivial y no se hizo, para que el código sea el que produjo los números.
5. **Las pruebas chicas pisaron los CSV de E1.** Los reescribió la corrida completa.

**Qué está medido y qué no.**
- **[M]** son todos los números de las tablas de §2 y §3, y los tiempos.
- **[E]** son los ahorros de FLOPs de E3 (aritmética de conteo, no medidos), los costos en GPU-h del programa y la traducción a modelos de 1B o más.
- **[I]** son las lecturas: por ejemplo, que la interacción por vecindad sobrevive a la destilación, o que el ruido de semilla de Mamba se parece al de Pythia.

