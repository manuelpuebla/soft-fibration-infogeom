# Sudoku en grafos aleatorios: experimentos sobre las pistas del jefe

9 de diciembre de 2026. Paper: Fajas Descamps, Koller, Sergo, Duranthon y Zdeborová, "Phase transitions in depth of deductive reasoning: The Sudoku problem on random graphs", arXiv:2612.12049v1 (7 de diciembre de 2026). Código, datos y logs: `sudoku/`. Entorno: `ENTORNO.md` (M1, sólo CPU).

## 0. Qué estaba verificado antes y qué se corrió ahora

**Antes de la evaluación anterior casi no se había corrido nada.** Sólo:
- un refinamiento 1-WL sobre grafos 5-regulares con pistas al azar y una coloración voraz, que no eran instancias del paper;
- la lectura de la Tabla VII (profundidad acotada H) y una revisión del repositorio de los autores.

El piloto de sondeo que citó un revisor no estaba auditado. Todo lo demás era lectura del paper y bibliografía.

**Ahora se corrieron S0–S5**, todo en CPU, en un M1, en menos de una hora de cómputo, con un generador propio. La reproducción del paper (S1) va primero: el jefe aclaró que no había reproducido los resultados, y sin eso ninguna otra medición tiene base. Una auditoría adversarial independiente revisó el código y los números (§8).

**Lo que pide el jefe.** Son seis pedidos: la tabla "Qué le pediría a Manu" del primer mensaje y el §4 del segundo, que repite el de geometría.
- Cuatro admiten experimento: física estadística, fibraciones suaves, geometría de la información y teoría de categorías.
- Dos son de diseño: Lean y búsqueda automática de arquitecturas (NAS). Para esos va la teoría en detalle, con chequeos numéricos mínimos.

**E0–E4 (§6) quedan como propuestas: no las corremos nosotros.** Donde S0–S5 adelantan algo de ellas, está dicho.

## 1. Respuestas, una por pedido

| Pedido | Qué se midió | Resultado | Veredicto |
|---|---|---|---|
| Reproducir el paper | S1 | Densidades mínimas de la Tabla II a 3 decimales. T ∝ N^0,72 en el mínimo voraz. En (4,7) la transición cae en el ρc de la cavidad. Agregar al azar da log N. Min-T da O(1) sólo con un desempate que el paper no especifica | **Se reproduce**, con un ensamble de coloración distinto del de los autores. Hay un matiz en Min-T |
| Física estadística: identificar transiciones de fase en el razonamiento | S1 + teoría | La transición es de una regla fija (DD) sobre un ensamble de instancias | **Sí en este problema.** Llevarla a "razonamiento" en general exige una regla local y un ensamble; sin eso no hay transición, sólo curvas |
| Fibraciones suaves: comprimir grafos de dependencias | S2 | Una fibración exacta conserva T (teorema, 9/9 levantamientos). 1-WL separa todos los nodos en 3 rondas. Lo local explica R² ≈ 0,05–0,11 del tiempo de los nodos profundos | **NO-GO** para reducir profundidad. A lo sumo comprime ancho, y acá ni eso |
| Geometría de la información: estados intermedios equivalentes | S3, S3b | Shannon: todos equivalentes (0 bits). Un selector local barato baja T de ~430 a ~45 agregando el 3 % de N (al azar: ~118; Min-T: 17–20), unas 400 veces más rápido que Min-T | **Reformular**: lo útil no es comparar estados sino elegir *dónde* revelar. Esa parte es barata; el *qué* (el color) sigue siendo el problema |
| Teoría de categorías: componer transformaciones que reduzcan profundidad | S4 + teoría | 25–40 % de deducciones unarias; comprimir las cadenas baja T entre 5 y 14 %. El mejor despliegue en fórmula que encontramos del último nodo tiene 2^32–2^116 hojas | **NO-GO como fuente general de atajos.** La asociatividad casi no aplica, y rebalancear cuesta trabajo exponencial |
| Lean: verificar los atajos | S5d + teoría | Un certificado (coloración + tiempos) se chequea en una sola ronda paralela. Las propuestas parciales sólo se verifican completándolas | **Lean prueba una vez** la corrección del chequeador y de DD. No verifica cada atajo, y verificar no es lo caro |
| NAS: arquitecturas que reduzcan dependencias secuenciales | S5a–c, S5e–f + teoría | Teorema de localidad: para redes de paso de mensajes anónimas, DD es óptima entre las reglas sólidas. El diámetro es 6–7 y T llega a 1.900. Un proposer bayesiano local no sirve | **Diagnóstico, no ranker.** Una arquitectura que gane tiene que ver ciclos o adivinar y verificar. E1 lo decide |

El detalle de cada fila está en §3. El generador (S0) está en §2.

## 2. S0: el generador

**Por qué hizo falta.** El repositorio de los autores (`SPOC-group/Phase-transitions-in-deductive-reasoning-the-Sudoku-problem-on-random-graphs`, commit `929046b`) sólo tiene los solvers del método de cavidad y CSVs. No trae deducción directa (DD), ni generador, ni el procedimiento voraz, ni Min-T.

**Qué tiene.**
- `sudoku_core.c`:
  - DD sincrónica por frentes: en la ronda r se colorea todo nodo cuyos vecinos coloreados hasta la ronda r−1 muestran q−1 colores distintos;
  - el diseño voraz del paper: se parte de todo revelado, se recorren los nodos en orden aleatorio y se oculta cada uno si DD sigue resolviendo;
  - un paso de Min-T (una corrida de DD por candidato);
  - la coloración plantada al azar del Apéndice A.1.
- `core.py`: la coloración *fall* plantada y la interfaz.
- `bp.py`: propagación de creencias (BP) con ceros exactos.
- Scripts `s1_…` a `s5f_…`.

**Coloración fall.** En una coloración *fall* cada nodo ve los otros q−1 colores entre sus vecinos. Los autores toman un grafo regular uniforme y le buscan una coloración fall con BP reforzado más reparación tipo Tabucol.
- Probamos reparar por búsqueda local tabú y quedaba un 8–9 % de nodos sin la condición.
- Por eso usamos un ensamble **plantado**: cada nodo de color a sortea cuántos vecinos tiene de cada otro color (multinomial condicionada a ≥ 1 por color), se balancean las semiaristas entre clases y se aparean al azar.
- No es el ensamble de los autores. Por eso la validación de S1b importa: con las dos coloraciones, las densidades mínimas coinciden con la Tabla II a 3 decimales.

**Costo.** Una corrida de DD tarda 0,05 ms con N = 2.000 y 1,5 ms con N = 32.000. El voraz completo con N = 32.000 tarda 28 s.

## 3. Detalle por pedido

### 3.1 Reproducción y física estadística (S1)

**Qué pide.** "Identificar transiciones de fase en problemas de razonamiento". Antes de eso hace falta lo que el jefe no hizo: reproducir la transición del paper.

**Cómo.** Se usó (q,d) = (4,7) y (4,5), con N de 1.000 a 32.000.
- Entre 4 y 16 instancias por N.
- Para cada instancia, una corrida del voraz, detenida en cada densidad objetivo ρ como en el paper.
- Además se corrió el código de cavidad de los autores (`infinite_H.py`, leído antes y ejecutado aislado), para recalcular ρc.

**S1a: umbrales con el código de los autores.**

| (q,d) | ρc | ρmin (RS) | Rama |
|---|---|---|---|
| (4,5) | 0,4638 | 0,1921 | marginal |
| (4,7) | 0,2705 | 0,0672 | mixta |

Coincide con la Tabla I y con `data/thresholds.csv`.

**S1b: densidad mínima del voraz, N = 10⁴, 8 instancias.**

| (q,d) | Coloración | Nuestro | Paper (Tabla II) |
|---|---|---|---|
| (4,5) | fall | 0,3103 ± 0,0013 | 0,311 |
| (4,5) | al azar | 0,4792 ± 0,0027 | 0,478 |
| (4,7) | fall | 0,1714 ± 0,0014 | 0,171 |
| (4,7) | al azar | 0,2273 ± 0,0018 | 0,227 |

**S1c: T / log N en función de ρ** (media sobre instancias; entre paréntesis, la ρ mínima alcanzada).

(4,7), ρc = 0,2705:

| N | ρ mín. voraz | 0,18 | 0,20 | 0,22 | 0,24 | 0,26 | 0,28 | 0,30 | 0,33 | 0,40 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.000 | 21,7 (0,170) | 20,9 | 17,6 | 14,6 | 12,1 | 9,5 | 7,0 | 4,8 | 3,7 | 2,4 |
| 2.000 | 32,0 (0,171) | 30,4 | 27,2 | 23,5 | 19,3 | 13,6 | 8,2 | 5,1 | 3,5 | 2,2 |
| 4.000 | 48,8 (0,171) | 46,1 | 38,8 | 33,0 | 25,2 | 16,3 | 7,2 | 4,8 | 3,5 | 2,2 |
| 8.000 | 72,4 (0,170) | 69,1 | 60,0 | 47,0 | 37,9 | 18,3 | 6,3 | 4,6 | 3,4 | 2,2 |
| 16.000 | 114,6 (0,171) | 105,8 | 88,6 | 68,5 | 50,0 | 23,9 | 6,5 | 4,6 | 3,6 | 2,1 |
| 32.000 | 177,4 (0,170) | 167,6 | 137,7 | 110,7 | 72,3 | 29,8 | 6,2 | 4,3 | 3,5 | 2,2 |

(4,5), ρc = 0,4638:

| N | ρ mín. voraz | 0,32 | 0,35 | 0,38 | 0,41 | 0,44 | 0,47 | 0,50 | 0,55 | 0,60 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.000 | 15,4 (0,312) | 14,7 | 12,3 | 9,3 | 6,9 | 5,1 | 4,0 | 3,1 | 2,3 | 1,8 |
| 2.000 | 22,4 (0,312) | 21,0 | 17,2 | 13,1 | 8,6 | 5,8 | 4,1 | 3,2 | 2,3 | 1,5 |
| 4.000 | 34,2 (0,311) | 32,5 | 25,0 | 18,6 | 11,8 | 7,6 | 4,6 | 3,2 | 2,3 | 1,8 |
| 8.000 | 53,5 (0,311) | 49,9 | 38,1 | 28,0 | 17,6 | 9,1 | 5,6 | 3,8 | 2,5 | 1,9 |
| 16.000 | 80,3 (0,310) | 72,7 | 57,4 | 38,3 | 21,3 | 9,5 | 5,9 | 4,1 | 2,4 | 2,1 |
| 32.000 | 125,2 (0,311) | 116,9 | 86,8 | 65,7 | 41,9 | 16,5 | 6,9 | 4,5 | 2,7 | 2,0 |

Instancias por celda: 16 (N ≤ 2.000), 12, 8, 6 y 4 (N = 32.000).

**S1d: exponente a de T ∝ N^a** (ajuste en N = 1.000–32.000).

| (q,d) | Fase profunda (ρ < ρc) | Cruce | Fase rápida (ρ > ρc) |
|---|---|---|---|
| (4,7) | mín.: 0,72 · 0,18: 0,72 · 0,20: 0,71 · 0,22: 0,68 · 0,24: 0,62 | 0,26: 0,43 | 0,28: 0,06 · 0,30: 0,08 · 0,33: 0,11 · 0,40: 0,10 |
| (4,5) | mín.: 0,73 · 0,32: 0,72 · 0,35: 0,69 · 0,38: 0,67 · 0,41: 0,62 | 0,44: 0,43 · 0,47: 0,28 · 0,50: 0,23 | 0,55: 0,16 · 0,60: 0,18 |

Un exponente cercano a 0 corresponde a T ∝ log N. En la fase rápida, T/log N queda plano (tabla de arriba).

La serialidad ⟨m⟩ en el mínimo voraz es 0,43–0,47 en (4,7) y 0,20–0,21 en (4,5).

**S1e: agregar pistas desde el mínimo voraz, (4,7).** Se probaron tres procedimientos:
- Al azar.
- DD-first: revelar en el orden en que DD deduce.
- Min-T exhaustivo: probar cada nodo oculto y revelar el que deja menor T. Sólo con N ≤ 8.000, porque cuesta una corrida de DD por candidato y por paso. La tabla usa S1f (desempate al azar) y S1g (desempate por Σ t_v), hasta ρ = 0,26, dentro del rango que grafica el paper (Fig. 5, 0,21–0,30).

T medio (entre paréntesis, instancias por celda). Las filas de partida, al azar y DD-first usan las instancias de S1e; las de Min-T, las de S1f y S1g.

| Procedimiento | ρ | N = 1.000 | 2.000 | 4.000 | 8.000 | 16.000 |
|---|---|---|---|---|---|---|
| Partida: mínimo voraz | 0,171–0,174 | 165 | 240 | 417 | 712 | 1.195 |
| Al azar (6 / 6 / 6 / 3 / 3) | 0,20 | 84 | 113 | 118 | 139 | 166 |
| | 0,22 | 54 | 66 | 71 | 87 | 75 |
| | 0,25 | 33 | 39 | 47 | 43 | 52 |
| DD-first | 0,20–0,25 | 162–164 | 237–239 | 414–417 | 709–712 | 1.192–1.194 |
| Min-T, desempate al azar (6 / 6 / 6 / 3) | 0,20 | 22,5 | 29,0 | 35,3 | 48,0 | – |
| | 0,22 | 18,8 | 22,3 | 28,0 | 34,3 | – |
| | 0,24 | 16,5 | 19,3 | 23,2 | 29,0 | – |
| | 0,26 | 14,2 | 17,5 | 20,5 | 23,7 | – |
| Min-T, desempate por Σ t_v (6 / 6 / 6 / 3) | 0,20 | 17,0 | 17,7 | 20,0 | 21,3 | – |
| | 0,22 | 11,8 | 12,2 | 12,5 | 13,7 | – |
| | 0,24 | 8,8 | 9,3 | 10,0 | 10,3 | – |
| | 0,26 | 7,3 | 7,8 | 7,8 | 8,3 | – |

**S1g: el desempate de Min-T.** El paper no dice cómo desempata Min-T. Contamos los empates (`s1g_desempate.py`):
- Entre el 63 y el 85 % de los pasos de Min-T no hay ningún candidato que baje T (una meseta).
- En cada paso empatan en el mínimo, en promedio, entre 500 y 5.300 candidatos, y la cifra crece con N.

Con desempate al azar, Min-T gasta pistas en esas mesetas. Con desempate por la suma de los tiempos de DD (Σ t_v, un criterio secundario de progreso) no.

**Qué decide.**
- **La transición se reproduce** con un generador independiente y otro ensamble de coloración.
  - En (4,7), T/log N queda plano para ρ ≥ 0,28 (6,2–8,2 en 0,28; 4,3–5,1 en 0,30) y crece como potencia de N para ρ ≤ 0,24, con exponente 0,62–0,72. El cruce está entre 0,26 y 0,28, y la cavidad da ρc = 0,2705.
  - En (4,5), la rama marginal, el cruce es más difuso. En 0,47, apenas arriba de ρc = 0,4638, T/log N todavía sube de 4,0 a 6,9 entre N = 10³ y 3,2·10⁴, y recién se aplana hacia 0,55. Con estos N no se puede ubicar el umbral mejor que ±0,04.
- **En el mínimo voraz, T ∝ N^0,72–0,73**, compatible con el N^{3/4} del paper.
- **Agregar colores correctos al azar reproduce el log N del paper.**
  - En ρ = 0,22 y 0,25, ya por debajo de ρc, T/log N queda plano: 7,8–9,7 y 4,8–5,7.
  - Con N = 16.000, agregar el 5 % de N al azar lleva T de ~1.200 a ~75.
  - En ρ = 0,20, más cerca del mínimo y fuera del rango que grafica el paper, T/log N sube de 12 a 17.
- **DD-first casi no baja T** (la meseta que describe el paper).
- **Min-T: el O(1) se reproduce sólo con un desempate que el paper no especifica.**
  - Con desempate por Σ t_v, T casi no crece con N. En ρ = 0,26 da 7,3, 7,8, 7,8 y 8,3 para N = 1.000, 2.000, 4.000 y 8.000; en 0,22, 11,8, 12,2, 12,5 y 13,7. Son +1 a +2 en un factor 8 de N: compatible con el O(1) del paper, aunque con estos N no se distingue de un crecimiento muy lento.
  - Con desempate al azar, T crece: en ρ = 0,24 va de 16,5 a 29 entre N = 1.000 y 8.000, ≈ N^0,27.
  - El resultado del paper es real, pero depende de un detalle de implementación, y Min-T sigue siendo un oráculo: usa la solución y cuesta una corrida de DD por candidato y por paso.

**Qué no decide: la parte de "razonamiento en general".** La transición es una propiedad de tres cosas juntas:
1. una regla de inferencia local fija (DD);
2. un ensamble de instancias con un parámetro de densidad;
3. instancias localmente arborescentes, para que el método de cavidad prediga la dinámica.

Donde las tres se cumplen, la receta del paper se transfiere: el pelado del k-core sobre hipergrafos aleatorios (y el de XORSAT) es el caso clásico, con su propio umbral y su número de rondas estudiado. En problemas de razonamiento reales (demostraciones, programas) falta el ensamble y falta la estructura de árbol. Ahí se puede medir una curva de profundidad contra densidad de "hechos dados", pero llamarla transición de fase es una analogía.

**Veredicto.** GO para usar el generador como laboratorio, que ya existe y está validado. NO para presentar la transición como una propiedad del "razonamiento".

### 3.2 Fibraciones suaves: comprimir el grafo de dependencias (S2)

**Qué pide.** Comprimir el grafo de dependencias preservando la información relevante, con la idea de reducir profundidad.

**Proposición (levantamiento).** Sea π: G̃ → G un cubrimiento de grafos, o más en general una fibración, que respeta las pistas y los colores. Entonces cada nodo de G̃ se deduce en la misma ronda que su imagen: t̃(ṽ) = t(π(ṽ)).

La prueba va por inducción en las rondas. La regla de DD en ṽ sólo mira el multiconjunto de estados de sus vecinos, y π lo manda biyectivamente al de π(ṽ).

**Consecuencia.** El cociente por una fibración exacta (la partición equitativa más gruesa) tiene la misma profundidad T. Comprime ancho (N → N/k), nunca profundidad. La premisa "comprimir el grafo de dependencias reduce las dependencias secuenciales" es falsa para cocientes exactos.

**S2a: verificación numérica.** Se armaron 9 levantamientos aleatorios de orden k = 2, 5 y 10, sobre 3 instancias base con N = 2.000 y T entre 251 y 280. En los 9, T es igual y todos los tiempos coinciden nodo por nodo.

**S2b: el cociente exacto en instancias reales.** Se corrió refinamiento 1-WL, con etiqueta inicial igual al color de la pista o "oculto".

| N | ρ | T | clases/N tras 1, 2, 3 rondas | fracción deducida en las rondas 1, 2, 3 |
|---|---|---|---|---|
| 2.000 | mínimo | 228 | 0,048 · 0,991 · 1,0 | 0,21 · 0,24 · 0,26 |
| 8.000 | mínimo | 566 | 0,019 · 0,977 · 1,0 | 0,22 · 0,24 · 0,26 |
| 32.000 | mínimo | 1.847 | 0,006 · 0,928 · 1,0 | 0,22 · 0,24 · 0,25 |
| 32.000 | 0,30 | 50 | 0,012 · 1,0 · 1,0 | 0,41 · 0,47 · 0,52 |

A las 3 rondas la partición ya es discreta: el cociente exacto es la identidad y no comprime nada. La separación viene entera de las etiquetas de las pistas: sin ellas, un grafo regular no se refina en absoluto. El cociente WL-k conserva DD exactamente hasta la ronda k, pero a k = 3 eso cubre el 26 % de los nodos.

**S2c: la versión suave.** ¿Cuánto del tiempo de deducción t_v explican rasgos locales de radio ≤ 4? Son lo que ve una red de paso de mensajes de 4 capas. Se midió en N = 8.000, con 2 instancias por densidad.
- Un random forest con validación cruzada explica R² = 0,25–0,28 de t/T. Casi todo eso sale de separar a los nodos que caen en las primeras rondas.
- En los nodos con t > 3, que son entre el 69 y el 90 %, R² = 0,05–0,11 por debajo de ρc y ≈ 0 por encima.
- Agrupando en r clases por k-means sobre esos rasgos, la fracción de varianza de t explicada (η²) es 0,13–0,30. Con la partición oráculo por cuantiles de t es 0,86–1,0. Con una partición al azar, 0,00–0,01.

**Veredicto: NO-GO.** Ninguna compresión, exacta o suave, conserva la estructura de deducción y reduce T. Coincide con el NO-GO de `monoides/CONCLUSIONES.md` (fibración suave como compresión de estados). La homogeneidad que sí sirve es la del ensamble, y ya la explota el método de cavidad con mensajes uniformes. Esa homogeneidad no es de cada instancia.

### 3.3 Geometría de la información: estados equivalentes (S3, S3b)

**Qué pide.** Detectar qué estados intermedios contienen información equivalente. El segundo mensaje dice "identificar estados aproximadamente equivalentes".

**Hecho.** En una instancia que DD resuelve, la solución es función de las pistas. Para todo estado intermedio S (pistas más colores correctos) vale H(coloración | S) = 0. En información de Shannon todos los estados son equivalentes, y la herramienta no ve la diferencia que importa, que es la profundidad que falta.

La versión con contenido es la información accesible con cómputo acotado: la V-information de Xu et al. (2020).

**S3: experimento.** Se usaron 3 instancias (4,7) con N = 4.000 en el mínimo voraz (T₀ = 395, 498 y 415).
- Para m = 40 y m = 120 nodos agregados se armaron 35 estados con la misma cantidad de nodos revelados: DD-first, los últimos deducidos, 8 ventanas del orden de DD (dos repiten los dos anteriores), 12 al azar, 12 mezclas y el de Min-T.
- En cada estado se midió la profundidad restante T_S y cuatro medidas de observador acotado:
  - la entropía de filtrado de un paso, Σ log₂ |D_v|, con D_v los colores que ningún vecino revelado muestra. Es *forward checking*, no la consistencia de arcos completa;
  - la entropía de las marginales de BP con k = 2, 8 y 32 iteraciones;
  - la entropía cruzada de la solución bajo esas marginales;
  - la precisión de BP en los nodos que todavía no están forzados.

Resultados:
- **Sobre los 35 estados**, Spearman entre la medida y T_S da 0,2–0,9 según la medida (0,53–0,71 con la entropía de filtrado). Pero eso sale de comparar procedimientos: dentro de las ventanas del orden de DD, la entropía de filtrado da 0,80–0,99.
- **Entre estados al azar**, que son los comparables, la correlación es débil y cambia de signo: entre −0,42 y 0,76 según instancia y medida. No sirve para ordenar estados parecidos.
- **El estado de Min-T sale primero**, con la menor entropía residual entre 35, en las 6 combinaciones de instancia y m, con la entropía de filtrado y con las de BP. Pero es evidencia débil, por dos razones:
  - con BP es casi tautológico: BP de k iteraciones fuerza exactamente los nodos con t ≤ k + 1 (S5a), y Min-T es el único estado con T_S chico (31–35 con m = 120), así que BP32 ya lo resolvió casi entero (0–11 bits contra ≥ 551 en los demás);
  - con la entropía de filtrado el margen es chico (por ejemplo, 4.607,8 contra 4.628,5 bits).
  
  La prueba que importa es S3b: si esa señal alcanza para *elegir* posiciones.

**S3b: ¿alcanza esa señal para reemplazar a Min-T?** Se usaron las mismas instancias. Todos los selectores revelan el color verdadero; sólo cambia cómo eligen la posición.
- `ac_greedy` revela el nodo que más baja la entropía de filtrado. Usa el color verdadero del candidato.
- `pos_only` no usa ningún color nuevo: toma el nodo con dominio más grande y más vecinos ocultos con dominio grande.

| Selector | T con m = 40 | T con m = 120 | Tiempo por instancia |
|---|---|---|---|
| al azar | 245–284 | 112–121 | ~0 |
| `pos_only` | 171–221 | 60–79 | 0,07 s |
| `ac_greedy` | 149–191 | 43–46 | 0,1 s |
| Min-T exhaustivo, desempate al azar | 50–58 | 33–38 | 45–58 s |
| Min-T exhaustivo, desempate por Σ t_v (S3c) | 40–55 | 17–20 | 52–53 s |

Con m = 120 (el 3 % de N):
- `ac_greedy` logra el 93–95 % de la bajada absoluta de T que consigue el mejor Min-T, entre 390 y 450 veces más rápido.
- Pero su T final queda 2,2–2,6 veces más alto (43–46 contra 17–20).
- Con m = 40, Min-T es 3–4 veces mejor: la búsqueda exhaustiva importa cuando hay pocas pistas y en el último tramo.

**Qué decide.** "Estados equivalentes" no es la pregunta útil. La útil es *dónde* conviene revelar, y eso lo responde una medida local barata, sin geometría de Fisher–Rao. Pero los cuatro selectores leen el color del oráculo. El problema real, inferir el *color* sin recorrer la cadena, queda intacto: §3.6 muestra que la información local no alcanza para eso.

**Veredicto.** Reformular "detectar estados equivalentes" como "ordenar posiciones candidatas a revelar". Esa parte se puede usar ya como heurística de diseño de instancias. La geometría de la información como marco sigue en NO-GO (`DECISION.md`).

### 3.4 Teoría de categorías: componer para reducir profundidad (S4)

**Qué pide.** Componer y reutilizar transformaciones que reduzcan la profundidad computacional.

**Hay exactamente dos maneras de cambiar trabajo por profundidad componiendo.**

**1. Cadenas unarias.**
- Si v depende de un solo vecino deducido p, y los demás colores los dan pistas, entonces v = f_v(color de p), con f_v: [q] → [q] fija por las pistas.
- Una cadena de ℓ funciones así se compone de manera asociativa. Con prefijos en paralelo (Ladner–Fischer), la cadena entera sale en ⌈log₂ ℓ⌉ rondas.
- Es el mecanismo de los "atajos" algebraicos: Krohn–Rhodes, "shortcuts to automata".

**2. Rebalanceo de fórmulas.**
- Se despliega el DAG de deducción en una fórmula (un árbol).
- Una fórmula de tamaño S se rebalancea a profundidad O(log S): Spira (1971) lo prueba para fórmulas booleanas y Brent (1974) para aritméticas. Para compuertas sobre [q] con fan-in ≤ q−1 vale lo mismo, por contracción de árboles con mapas unarios [q] → [q] (Miller–Reif) o por la generalización de Spira con selector q-ario, con una constante que depende de q.
- Lo que lo impide es la **reutilización**: un nodo deducido que alimenta varias deducciones posteriores convierte la fórmula en un circuito.
- Evaluar circuitos es P-completo (Ladner 1975). La consistencia de arcos, que DD implementa sobre restricciones ≠, es P-completa en general y está en NC sobre redes acíclicas (Kasif 1990).

**Medido** en instancias (4,7) con N = 2.000–32.000, 2 por celda, para cada nodo deducido:
- cuántos colores necesita de vecinos deducidos (fan-in computado);
- cuántos de esos colores llegan recién en la ronda anterior (colores críticos). Los nodos con t = 1 tienen trivialmente 3 colores críticos, todos de pistas, así que la columna cuenta sólo t ≥ 2;
- cuántas deducciones posteriores usan a cada nodo;
- la profundidad comprimiendo cadenas unarias;
- log₂ S del menor despliegue en fórmula del último nodo. Para cada color se eligió el proveedor, entre los deducidos estrictamente antes, con menos hojas. Sólo se minimiza sobre derivaciones que respetan el orden de DD, así que S es una **cota superior** del tamaño mínimo de fórmula.

| ρ | N | T | Fan-in computado 0/1/2/3 | Un solo color crítico (t ≥ 2) | Reusados ≥ 2 veces | T comprimiendo cadenas | log₂ S (cota) |
|---|---|---|---|---|---|---|---|
| mínimo | 2.000 | 189–242 | 0,06/0,27/0,45/0,23 | 98,8–99,2 % | 60–61 % | 177–229 | 32–36 |
| mínimo | 8.000 | 563–647 | 0,05/0,26/0,45/0,24 | 99,3 % | 59–61 % | 530–599 | 55–64 |
| mínimo | 32.000 | 1.836–1.927 | 0,05/0,26/0,45/0,24 | 99,3–99,4 % | 61 % | 1.733–1.792 | 113–116 |
| 0,22 | 32.000 | 1.066–1.301 | 0,08/0,33/0,43/0,16 | 99,0 % | 54 % | 977–1.194 | 64–73 |
| 0,26 | 32.000 | 361–372 | 0,11/0,38/0,40/0,12 | 98,3–98,4 % | 49 % | 320–336 | 28–29 |

**Lectura.**
- **La asociatividad casi no aplica.** Sólo el 25–40 % de las deducciones son unarias, la cadena unaria más larga tiene entre 5 y 13 eslabones, y comprimirlas baja T entre 5 y 14 %.
- **El camino crítico es casi siempre una cadena**: entre los nodos con t ≥ 2, el 97,6–99,4 % tiene un único color crítico. Pero cada eslabón tiene otras entradas deducidas, con sus propias cadenas, que llegaron antes. Es un circuito con mucho reuso: el 48–61 % de los nodos deducidos alimenta a dos o más.
- **Rebalancear sí bajaría la profundidad**: la cota log₂ S crece como T^0,55, así que la profundidad rebalanceada queda en O(T^0,55). Pero con el despliegue que encontramos, el trabajo sería S ≈ 2^116 ≈ 10^35 para el último nodo con N = 32.000. Como S es una cota superior, no probamos que no exista un despliegue mucho más chico. Es el intercambio profundidad–trabajo del problema (b) de §5, con números.

**Veredicto: NO-GO.**
- La composición reduce profundidad sólo en estructura de cadena o de árbol, y estas instancias son circuitos con reuso.
- El lenguaje categórico (el monoide de funciones [q] → [q], operads para fórmulas) describe ambos mecanismos, pero no aporta un algoritmo nuevo.
- Coincide con `monoides/CONCLUSIONES.md`: los monoides de CDL como guía de diseño quedaron en BAJO.

### 3.5 Lean: verificar los atajos (S5d + teoría)

**Qué pide.** Verificar la validez de los atajos descubiertos. Primero hay que decir qué es un atajo y qué significa verificarlo. Hay tres casos.

**1. Se propone la coloración completa.**
- Con la promesa del generador de que la solución es única, alcanza con chequear que la coloración es propia y respeta las pistas.
- Es un chequeo local: una ronda paralela con trabajo O(N·d). No hace falta Lean por instancia.

**2. Se proponen algunos colores intermedios** (lo que haría un proposer).
- Se verifican corriendo DD desde pistas más propuestas.
- Si DD completa una coloración propia, con la promesa de unicidad las propuestas eran correctas.
- Si alguna era errónea, aparece una contradicción, una coloración impropia o un estancamiento.
- En S5e se chequeó en cada ronda si había una arista monocromática entre nodos conocidos. Todas las tandas de propuestas con algún error terminaron en contradicción, pero a veces recién en la ronda 272 o 342, con T ≈ 400. En principio también puede haber estancamiento sin contradicción, que no decide nada y obliga a volver a DD desde cero.

**3. Se da un certificado: coloración y tiempos t_v.**
- Se chequea en una ronda: las pistas se respetan, la coloración es propia y cada nodo no-pista ve, entre los vecinos con t menor, los otros q−1 colores.
- Es correcto sin la promesa. Por inducción en t, si el chequeo pasa, la coloración es la única propia compatible con las pistas, así que el certificado prueba además la unicidad.
- S5d, 8 instancias: los certificados válidos se aceptan y se rechazan las tres corrupciones probadas (un color cambiado, un nodo declarado pista, un nodo profundo declarado inmediato). El color cambiado lo rechaza ya la condición de coloración propia, no el chequeo de deducción.
- El auditor agregó el control negativo que faltaba: 40 conjuntos de pistas que *no* fuerzan la solución y 7.520 certificados con la coloración verdadera y tiempos barridos, más tiempos parciales de DD. Aceptó 0. Con tiempos inflados (por ejemplo 2t) el chequeador acepta, y está bien: certifica una derivación, no su profundidad mínima.
- Producir el certificado cuesta T rondas; chequearlo, una. Es la asimetría de NP, pero dentro de P.

**Dónde aporta Lean.** En probar *una vez* los teoremas generales:
- la corrección de DD;
- la corrección del chequeador de certificados;
- el teorema de levantamiento de §3.2;
- el de localidad de §3.6.

Son formalizaciones acotadas: grafos finitos e inducción en rondas. No se empezaron; seguirían el flujo de Lean del proyecto.

**Dónde no aporta.**
- En encontrar atajos.
- En verificarlos instancia por instancia a escala: el kernel es caro, y un chequeador en C ya es de una ronda.
- Lo difícil no es verificar sino producir: toda la profundidad queda del lado del proposer.

**Veredicto.** Reformular "Lean verifica los atajos" como "Lean certifica el chequeador y la corrección de la regla". Eso es útil para un paper y barato, pero no es el cuello de botella.

### 3.6 NAS: arquitecturas que reduzcan dependencias secuenciales (S5)

**Qué pide.** Descubrir arquitecturas especializadas en reducir dependencias secuenciales.

**Proposición (localidad).** Una red de paso de mensajes anónima de r capas, sin identificadores ni rasgos aleatorios, ve en el nodo v a lo sumo su árbol de cómputo de profundidad r con las etiquetas de las pistas (cota 1-WL; Xu et al. 2019, Morris et al. 2019). En ese árbol, el color de v está lógicamente forzado (es el mismo en toda coloración propia del árbol compatible con las pistas) **si y sólo si t_v ≤ r**.

Prueba, en esquema:
- **(⇐)** La derivación de DD de v se despliega dentro del árbol con profundidad t_v.
- **(⇒)** En un árbol, la consistencia de arcos es completa. Con restricciones ≠, un hijo excluye un color del padre sólo si el hijo está forzado. Entonces forzar en el árbol es DD "de cavidad", y DD en el grafo, que ve a todos los vecinos, es al menos igual de rápida.

**S5a: verificación exacta.** BP con ceros exactos, en k = r − 1 iteraciones, da la marginal exacta de la raíz del árbol de profundidad r. Se comparó "forzado en el árbol" con "t_v ≤ r" en 8 instancias (N = 2.000 y 8.000, ρ mínima y 0,22), con 36 radios entre 1 y T cada una, para todos los nodos (1,44 millones de pares nodo–radio): **0 discrepancias**.

**Consecuencias.**
- **DD no es una regla "débil" para estas arquitecturas: es la óptima entre las sólidas.** Una red anónima de K capas que acierta un nodo con t_v > K está adivinando, porque hay colores alternativos compatibles con todo lo que ve. Ninguna búsqueda dentro de esa familia encuentra atajos sólidos.
- **Para ganar en serio, una arquitectura tiene que ver ciclos**: identificadores, codificaciones de posición, GNN de subgrafos, atención global.
  - S5b: el diámetro es 6–7 y la distancia máxima a una pista es 2–3, contra T de 150 a 650 en estas instancias. Con identificadores, la información está a 7 saltos.
  - El obstáculo es entonces de cómputo, no de información. La consistencia de arcos es P-completa en general (Kasif 1990), y los modelos de profundidad fija están en TC0.
  - Las reglas sólidas más fuertes que DD ganan sólo gracias a los ciclos. El sondeo de literal fallido es un ejemplo: sobre un árbol, todo color que sobrevive a la consistencia de arcos se extiende a una solución, así que ningún sondeo falla. Un sondeo falla sólo cuando su propagación cierra un ciclo.
- **La otra salida es adivinar y verificar.** S5c y S5e–f miden la línea de base sin aprendizaje: el adivino bayesiano local (la marginal exacta del árbol de profundidad r).

**Resultados de la línea de base.**
- **S5c, precisión del argmax en nodos no forzados** con r = 2–16: 0,46–0,60, contra 0,37–0,43 de elegir al azar entre los colores permitidos. Con r = 1 no hay ganancia.
- **S5e, los k más seguros** (N = 4.000, 3 instancias, r = 4 y 16):
  - con k = 4 aciertan el 75 o el 100 % (son 24 adivinanzas en total);
  - con k = 40, entre el 65 y el 95 %;
  - con k = 200, entre el 60 y el 82 %.
  
  Con r = 16, los 40 más seguros tienen confianza ≥ 0,9995 y aciertan sólo el 77,5–95 %: la medida uniforme sobre colores del árbol está mal calibrada para estas instancias. Una sola propuesta errónea basta para que la corrida termine en contradicción, detectada entre la ronda 0 y la 342.
- **S5f, aun revelando los colores *verdaderos* de los k más seguros**, T baja menos que revelando k nodos al azar. Con k = 40: 310/314/357 contra 272/230/280. Los nodos de los que el adivino local está seguro son los que DD deduce temprano: t/T ≈ 0,2–0,4 en 17 de 18 casos, contra 0,53 de un nodo oculto medio. La confianza local apunta a lo fácil.

**Lo que ya dejó `DECISION.md`.**
- Las tareas sintéticas como ranker quedaron en NO-GO: ρ entre −0,24 y 0,21 contra TinyStories.
- Los precedentes que funcionaron (MAD, Zoology) validaron primero contra modelos de lenguaje.

**Veredicto.**
- NAS sobre este benchmark sólo después de E1, y como diagnóstico con compuerta.
- La métrica correcta para NAS es la profundidad mínima K con la que el modelo acierta el 99 % de los nodos, en función de t_v, comparada contra DD (K = t_v) y contra el adivino local.
- Hay que buscar en familias que vean ciclos; las anónimas están acotadas por el teorema.

## 4. La evaluación anterior, actualizada

**Lo que se sostiene.**
- El resumen del paper que hace el jefe: los dos regímenes, el N^{3/4} en el mínimo voraz y "no importa sólo cuántas pistas sino cómo están distribuidas". S1 lo reproduce.
- El generador como laboratorio de profundidad. Ya existe y está validado (S0, S1).
- "No demuestran que una red aprenda los atajos": el paper no tiene experimentos con redes.
- Las citas del segundo mensaje: StepJEPA, DeepSeek-Prover-V2 y LEGO-Prover existen. Ordenar lemas por ahorro futuro es buena idea, aunque no nueva.

**Lo que hay que corregir en la lectura del paper.**
- **La profundidad O(1) sale de Min-T, que es un oráculo.** Usa colores de la solución, elige por búsqueda exhaustiva y sube la densidad. El paper lo prueba con N ≤ 12.912 y dice "appears compatible". Nosotros lo reproducimos sólo con un desempate por Σ t_v, que el paper no especifica. Con desempate al azar, T crece con N: en ρ = 0,24 va de 16,5 a 29 entre N = 1.000 y 8.000 (S1g).
- **No es la misma cantidad de pistas mejor ubicadas.** En la densidad del N^{3/4} (ρ ≈ 0,171) no existen instancias de profundidad ≤ 3: hace falta ρ ≥ 0,215 (Tabla VII). Lo que vale a igual densidad es la afirmación de entropía con profundidad acotada H.
- **Agregar colores correctos al azar ya baja mucho la profundidad.** Con N = 16.000, el 5 % de N agregado al azar (ρ = 0,22) lleva T de ~1.200 a ~75 y escala como log N, como dice el paper (S1e). Elegir con estrategia sólo aporta el paso de log N a O(1), y eso con el desempate adecuado.
- **El Apéndice F es un argumento informal** que necesita una fracción εN de pistas extra.
- **Los autores no proponen un proposer/verifier.** Dicen "conceivable" y hablan de adivinar un Ansatz.
- **El N^{3/4} es propiedad del generador voraz.** Nosotros medimos 0,72 en N = 10³–3,2·10⁴.
- **Autoría:** los primeros autores son Fajas Descamps, Koller y Sergo; Zdeborová es la última.
- **El repositorio no trae DD ni el generador.** Hubo que escribirlo (S0).

## 5. Los cuatro problemas de fondo y los experimentos

**a) Información contra cómputo.**
- Los colores extra aportan cero bits de Shannon; lo que cambia es el costo de cómputo.
- Experimentos: S3 lo muestra directamente. Las medidas acotadas sí distinguen estados, pero sólo los extremos y en el *dónde*, no en el *qué*.
- E1 y E2 lo llevan a modelos entrenados. La forma correcta de plantearlos es como V-information: cuánto de la solución extrae un modelo con presupuesto K.

**b) Profundidad contra trabajo.**
- T son rondas en paralelo, y el trabajo de DD es fijo (N menos las pistas).
- Experimentos:
  - S4 pone números al intercambio: el rebalanceo bajaría la profundidad a O(log S), pero con el despliegue que encontramos S ≈ 2^116 (cota superior).
  - S1e y S3b muestran el costo de Min-T: una corrida de DD por candidato y por paso, unas 400 veces el costo de un selector local con resultado parecido para m grande.
  - E0(a) tiene que reportar trabajo junto con profundidad para cada regla.
- "Saltos que reducen el trabajo total" sigue siendo falso. Lo defendible es reducir profundidad a cambio de trabajo.

**c) No hay almuerzo gratis.**
- La consistencia de arcos es P-completa en general (Kasif 1990). Para el caso ≠ de coloración no lo verificamos; la ref. [25] del paper lo sugiere.
- Verificar un certificado completo cuesta una ronda (S5d). Verificar propuestas parciales exige completarlas, y los errores pueden tardar cientos de rondas en aparecer (S5e).
- Experimentos: E0(b) mide la precisión mínima que necesita un proposer. E2 mide si uno aprendido la alcanza.
- La pregunta legítima es sobre instancias típicas, no sobre el peor caso. Según uno de los revisores, el pelado del k-core es el precedente: P-completo en general y O(log log n) rondas sobre hipergrafos aleatorios. No lo verificamos.

**d) La profundidad es relativa a la regla.**
- S5a afina esto. Para todo razonador que sólo ve el árbol de cómputo, DD es óptima entre las reglas sólidas.
- Toda regla sólida más fuerte que DD tiene que explotar ciclos. El sondeo del piloto del revisor (no auditado) bajaba T a la mitad a un trabajo 1.000–2.500 veces mayor, sin cambiar el exponente.
- Experimentos: E0(a) lo mide en serio y E4 cambia la representación.

## 6. Experimentos propuestos E0–E4 (no los corremos nosotros)

Cada uno con qué es, cómo se hace, qué decide, cuándo confirma y cuándo refuta. S0–S5 ya bajan el costo de E0 (el generador existe) y dan líneas de base para E1 y E2.

Los agregados marcados **[10/12]** salen de leer un paper (FormalGen, arXiv:2611.41809) y dos repositorios (`lxe/inference-optimization` y `Summer110622/Pixel`). Ninguno de los tres trata la profundidad del razonamiento, pero aportan métodos. Los informes están en `lecturas_2026-12-10/`.

### E0. Reglas más fuertes y proposer ruidoso (CPU, ~1 semana; menos con S0)

**(a) Profundidad según la regla.**
- **Qué.** Medir T_regla(N) para DD, para sondeo de literal fallido (consistencia singleton de arcos), para consistencia de caminos y para BP o warning propagation con decimación (estas dos no son sólidas).
- **Cómo.** Sobre instancias voraces en ρmin, 0,22 y 0,30, con N = 10³–3·10⁴, reportando profundidad y trabajo.
- **Decide** si "profundo" es una propiedad del problema o sólo de DD.
- **Confirma** que la fase profunda es robusta si con sondeo el exponente sigue cerca de 0,7.
- **Refuta** si con sondeo T pasa a ∝ log N: el eje de profundidad del paper estaría mal definido para cualquier uso con modelos.
- **S5a ya fija** que toda mejora sólida viene de ciclos. Conviene medir también cuántos ciclos usa cada sondeo exitoso.

**(b) Proposer ruidoso.**
- **Qué.** Inyectar εN colores con tasa de error e, elegidos con distintos selectores (al azar, `ac_greedy`, los más seguros del adivino local).
- **Cómo.** Medir la profundidad neta: rondas hasta completar, o hasta detectar el error y volver a DD.
- **Decide** la precisión mínima e*(ε) con la que un proposer reduce la profundidad neta.
- **S5e ya muestra** que el adivino local queda muy por debajo: con k = 40, entre el 65 y el 95 % de aciertos, y basta un error. A veces el error se detecta recién después de cientos de rondas.
- **[10/12] Predecir la precisión mínima antes de medirla.** Viene de la decodificación especulativa de los LLM: un borrador propone varios tokens y el modelo exacto los verifica en paralelo. Si cada token se acepta con probabilidad α, una ronda avanza en promedio (1−α^{γ+1})/(1−α) tokens, con γ tokens de borrador (Leviathan et al. 2023). Llevado a nuestro caso, con un modelo nuestro todavía sin medir:
  - k colores propuestos, cada uno correcto con probabilidad a, en forma independiente;
  - si todos son correctos, T baja ΔT = T₀ − T_k; si alguno falla, se pierden D rondas hasta la contradicción y se vuelve a DD;
  - proponer conviene sólo si a^k > D/(D+ΔT), es decir, si a ≥ a* = (D/(D+ΔT))^{1/k}.
  - Con k = 40, si D está entre ΔT y 3ΔT, hace falta a* = 0,983–0,993. El adivino local de S5e da 0,65–0,95.
  - **Cómo:** medir la distribución de D (no sólo la media) y de ΔT(k), calcular a* y contrastarlo con el barrido. Si la simulación lo contradice, la hipótesis de errores independientes es la que falla.
- **[10/12] Proponer trazas en lugar de colores.** En un LLM la verificación es por prefijo: el error se localiza en el primer token que falla. Acá un color mal propuesto se descubre tarde porque lo que depende de él es un cono. La variante es proponer ternas (v, color, ronda), un tramo de certificado S5d, y verificar cada una con los vecinos. Se mide cuántas rondas se aceptan por verificación y el trabajo. **Decide** si la detección tardía de S5e es del problema o del formato de la propuesta.
- **[10/12] Verificador incompleto.** Aceptar una propuesta si r rondas de DD no dan contradicción, y medir la profundidad neta en función de r. FormalGen muestra el riesgo: Lean aceptó un diseño que después falló la simulación por 53,8 %. **Decide** cuánto verificador hace falta. Si con r chico ya se filtran casi todos los errores, el cuello de botella es la precisión. Si hace falta r del orden de T, verificar cuesta tanto como resolver.

**(c) [10/12] El cono de premisas (CPU, horas, sin proposer).**
- **Qué.** Para cada deducción v, contar las afirmaciones m_j(v) de su cono hacia atrás dentro de j rondas, en función de j y ρ.
- **Cómo.** Sobre las instancias que ya genera S0, recorriendo hacia atrás qué vecinos conocidos forzaron cada deducción.
- **Decide** si adivinar y verificar puede funcionar en la fase profunda. Con un proposer de error ε, el horizonte útil j*(ε) cumple (1−ε)^{m_j} = ½.
- **Confirma** que es viable si m_j crece como j o como una potencia de j, que es lo que sugieren las cadenas unarias de S4. Es el régimen de los LLM.
- **Refuta** si m_j crece como (d−1)^j: entonces j* = O(log 1/ε), y ninguna precisión razonable gana más que unas pocas rondas por verificación.
- Conviene correrlo antes que E0(b) y E2, porque decide si vale la pena hacerlos.

### E1. ¿Un modelo entrenado supera la profundidad de su presupuesto? (50–150 GPU-h)

- **Qué.** GNN recurrente, transformer de grafos con bucle y modelos de profundidad fija.
- **Cómo.**
  - Medir la precisión por nodo en función de t_v / K, con K las iteraciones del modelo.
  - Entrenar con N ≤ 2.000 y probar hasta 50.000, con 3 semillas.
  - Variantes con y sin identificadores o codificación posicional.
- **Controles:**
  - instancias típicas, con pistas al azar y de Min-T a igual (ρ, t_v);
  - un clasificador que sólo ve dónde están las pistas;
  - el adivino bayesiano local de S5c (0,46–0,60 sobre una base de 0,37–0,43).
- **Decide** si existe un atajo aprendido en instancias típicas.
- **Lo que ya fija la teoría.** Para las variantes anónimas, el escalón en t_v = K es un teorema (S5a) en cuanto a inferencia sólida. E1 mide si la adivinanza estadística supera eso.
- **Confirma** un atajo sólo si en t_v > 2K la precisión supera por ≥ 5 puntos a DD_K, al sondeo con la misma profundidad y al adivino local, y si se sostiene al crecer N.
- **Refuta** si la precisión en t_v > K cae al nivel del adivino local.
- **[10/12] Control de parámetros.** En el catálogo de inferencia, la mejora de un modelo con bucle venía de los parámetros nuevos (un LoRA), no de la profundidad. Para separarlos: los mismos parámetros en una sola pasada contra el bucle, con una barra fijada de antemano y su intervalo de confianza.
- **[10/12] Piso de Bayes de la arquitectura.** Antes de entrenar, calcular la mejor precisión posible para cada clase de modelo y representación; para las MPNN anónimas, el adivino local de S5c es una primera aproximación. Separa lo que limita la arquitectura de lo que falta de aprendizaje. En Pixel, el piso de su modelo paralelo era 0,387 bits por byte y el modelo llegó a 0,752: casi todo el déficit era de aprendizaje.

### E2. Proposer aprendido (~50 GPU-h, sólo si E1 confirma)

- **Qué.** El modelo propone sus k colores más seguros, que se revelan antes de correr DD.
- **Cómo.** Comparar la T resultante con revelar k al azar, con `ac_greedy` (S3b) y con Min-T, para el mismo k.
- **Decide** si el modelo aporta el *qué* y no sólo el *dónde*.
- **Confirma** si supera a revelar al azar y a `ac_greedy` con precisión ≥ e* (de E0b).
- **Refuta** si sus nodos seguros tienen t_v ≤ K. Es lo que pasa con el adivino local (S5f): seguro en lo fácil.

### E3. V(ℓ) retrospectivo en Mathlib (~1 GPU-día)

- **Qué.** ¿Las aproximaciones de V(ℓ|L) predicen qué lemas extrajeron los humanos?
- **Cómo.** Quitar un lema a un prover y medir el cambio en pass@32 sobre los teoremas que lo usan.
- **Decide** si V sirve como criterio de biblioteca.
- **Confirma** si el V aproximado ordena los lemas mejor que la línea de base trivial (contar cuántas veces se usa cada lema), con Spearman ≥ 0,4 contra el cambio en tasa de éxito.
- **Refuta** si ese Spearman es < 0,2, o si contar usos ordena igual o mejor.
- No depende del Sudoku. Es la parte del segundo mensaje que tiene más chances de dar algo.
- **[10/12] Una base de comparación más exigente.** Además de contar usos, comparar contra usos × dificultad de re-derivar el lema (por ejemplo, el pass@32 del prover cuando el lema es la meta). Si V no le gana a esa base, no aporta.
- **[10/12] ¿V es submodular?** Quitar pares de lemas y comparar V({ℓ₁, ℓ₂}) con V(ℓ₁) + V(ℓ₂).
  - Si quitar los dos juntos cuesta menos que la suma, los lemas son sustitutos: V es submodular, y elegir una biblioteca en forma voraz tiene garantía 1 − 1/e.
  - Si cuesta más, son complementos y esa garantía no vale. En el registro de FormalGen, las leyes son complementos.
- **[10/12] Nulo combinatorio obligatorio.** Toda afirmación de "crecimiento acumulativo" se compara con lo que da la combinatoria sola, con medias y no medianas. FormalGen reporta que, de 8 a 32 mecanismos, las cadenas certificadas crecen ×27 y las leyes ×4. Pero los pares crecen como n², y un nulo con pares al azar da entre ×21 y ×29 con medianas.
- **[10/12] Lo que no se puede hacer:** un piloto de E3 sobre el banco de FormalGen. Su repo publica 2 de los 32 mecanismos y no trae las pruebas.

### E4. Cambiar la regla o la representación: los "magos" (CPU primero)

- **Qué.** Medir cuánto se corre ρc al cambiar la representación (Sudoku en hipergrafos, restricciones de bloque) o la regla (DD + sondeo).
- **Cómo.** Empíricamente con el generador. La versión de cavidad pide derivar las ecuaciones para la nueva regla.
- **Decide** si "la representación cambia la profundidad" tiene apoyo cuantitativo.
- **Confirma** si ρc se corre más que la incertidumbre de tamaño finito (en (4,7), más de ~0,02) con trabajo por ronda acotado, y el exponente de la fase profunda cambia.
- **Refuta** si ρc no se mueve, o si se mueve sólo con reglas cuyo trabajo por ronda crece con N.
- **[10/12] Un ejemplo chico de representación, fuera del Sudoku (menos de 1 h de CPU, con PyTorch).** La tarea de Pixel es copiar una palabra del prefijo. Empaquetada en tripletas de 3 bytes, la copia evaluada está desalineada con los cortes: arranca en el desplazamiento 23, que no es múltiplo de 3. La propuesta es repetirla con desplazamiento 0, 1 y 2 respecto de los cortes.
  - **Confirma** el problema (d) si el modelo RGB falla sólo con 1 y 2: con la información fija, el costo depende de la representación.
  - **Refuta** si falla igual con 0.
  - Es la misma lección que BPE: un cambio de representación ayuda cuando está alineado con las dependencias, como al fusionar las cadenas unarias de S4.

### [10/12] Protocolo para las formalizaciones en Lean (S5d y lo que salga de E0–E4)

FormalGen tiene buenas prácticas de proceso aunque sus teoremas sean pobres: el 71 % de los 246 del ejemplo no tiene contenido. Vale copiar:
- enunciados congelados por hash antes de pedir las pruebas;
- un agente que sólo repara pruebas, con una lista de tokens prohibidos (`sorry`, `axiom`, `native_decide`);
- `#print axioms` sobre cada teorema entregado;
- mutar la especificación como control de no vacuidad: cambiar una constante o invertir una desigualdad del enunciado y comprobar que la prueba deja de compilar.

La lección de su caso: Lean certifica lo que se le da como hipótesis. La desigualdad clave entró como hipótesis, y un diseño pasó Lean y falló la simulación.

**Orden sugerido.** E0(c) primero: son horas de CPU y decide si vale la pena E0(b) y E2. Después E0(a), y E0 → E1 → E2 para la línea del Sudoku. E3 corre en paralelo e independiente. E4 después de E0(a).

## 7. Cómo reformularle los pedidos al jefe

- **"Cuánta información tenemos"** → la solución ya está determinada; la profundidad depende de qué hechos se dan explícitamente y de dónde. El costo es de cómputo.
- **Física estadística** → laboratorio de profundidad validado (S1). Las transiciones existen para reglas locales sobre ensambles, no para "el razonamiento".
- **Fibraciones y categorías** → no reducen profundidad (S2, S4); quedan como lenguaje de especificación.
- **Geometría de la información** → un selector local de posiciones (S3b), útil para diseñar instancias.
- **Lean** → certificar el chequeador y la corrección de DD (S5d), una vez.
- **NAS** → después de E1, como diagnóstico con compuerta, en familias que vean ciclos (S5a).

## 8. Reproducción, límites y lo que no verificamos

**Reproducción.** Usar `/private/tmp/claude-501/s/407049703035/scratchpad/venv_np2/bin/python -I` (no el `.venv` de `gdl_info`) y correr desde `sudoku/`:
- `s1_fisica.py <repo de los autores>`, `s1f_mint.py N instancias [primera]` (Min-T en el rango del paper) y `s1g_desempate.py N instancias desempate [primera]`
- `s2_fibraciones.py`
- `s3_geometria.py`, después `s3_analisis.py`, `s3b_selectores.py` y `s3c_mint_desempate.py`
- `s4_composicion.py` y `s4b_critico.py`
- `s5_localidad.py`, `s5e_calibracion.py` y `s5f_confiados.py`

Las tablas salen de `tablas.py`, `tablas_s1f.py` y `tablas_s1g.py`. Los resultados quedan en `sudoku/results/`. Los logs quedan en `sudoku/logs/`, sólo en la copia local: el `.gitignore` del repo excluye `*.log`. La biblioteca `libsudoku.dylib` se compila sola la primera vez que se importa `core.py`.

**Lecturas del 10/12.** Los cuatro informes sobre FormalGen, `inference-optimization` y Pixel, y nuestros scripts de verificación, están en `lecturas_2026-12-10/` (ver su `README.md`).

**Límites.**
- El ensamble de coloración fall es plantado, no el de los autores. Coincide en la Tabla II, pero no lo comparamos en otras observables.
- Usamos N ≤ 32.000; el paper llega a 10⁵.
- Pocas instancias por celda: entre 2 y 16.
- Min-T exhaustivo sólo con N ≤ 8.000 (el paper llega a 12.912), con 3–6 instancias por N.
- S3 y S3b usan 3 instancias. S2c y S4, 2 por celda.
- BP sin amortiguar. Eso es deliberado, para que k iteraciones sean exactamente el árbol de profundidad k + 1.

**No verificado por nosotros.**
- Que DD sobre coloración (el caso ≠) sea P-completa. Kasif (1990) lo prueba para consistencia de arcos general; lo tomamos de fuentes secundarias.
- El piloto de sondeo del revisor.
- Los resúmenes de Aksenov et al. y He et al. (2026).

**Auditoría.** Un auditor adversarial independiente revisó el código y los números (sólo lectura, con chequeos propios; sus scripts están en `sudoku/auditoria/`). Veredicto: **PASS, sin hallazgos bloqueantes.**

Lo que intentó romper y resistió:
- DD contra una implementación ingenua independiente, en 48 casos, incluidos los que se traban: T y t idénticos.
- La minimalidad del voraz: sacar cualquier pista restante rompe DD, en 12 instancias.
- `lift()`: es un cubrimiento genuino.
- El teorema de localidad, con un forzado en árbol escrito desde cero, sin `bp.py`: 0 discrepancias en 18.000 pares (v, r).
- Las marginales de BP contra conteos exactos en el árbol: coinciden a 10⁻¹⁰.
- El chequeador de certificados con un control negativo real: 0 aceptados de 7.520.
- La compresión de cadenas de S4 con otra regla de proveedor: mismo resultado.

Encontró seis puntos de cifras o redacción, ya corregidos en este documento:
1. La fracción con un solo color crítico mezclaba los nodos con t = 1. Ahora se informa sólo t ≥ 2 (`s4b_critico.py`).
2. La compresión de cadenas es 5–14 %, no 6–10 %. S es una cota superior y faltaba la cita correcta para compuertas sobre [q].
3. El primer puesto de Min-T bajo las entropías de BP es casi tautológico.
4. El factor de velocidad de S3b es 390–450.
5. Al chequeador le faltaba el control negativo, que agregó el auditor.
6. S5e no detectaba conflictos entre nodos conocidos. Se corrigió y se volvió a correr: ahora todas las propuestas con error terminan en contradicción.

## Fuentes

- Paper: arXiv:2612.12049v1. Repositorio de los autores: github.com/SPOC-group/Phase-transitions-in-deductive-reasoning-the-Sudoku-problem-on-random-graphs (commit 929046b).
- Kasif, S. (1990), "On the parallel complexity of discrete relaxation in constraint satisfaction networks", *Artificial Intelligence* 45:275–286 ([registro](https://portal.mardi4nfdi.de/wiki/Publication:2638780); [revisión que lo cita](https://arxiv.org/pdf/1803.10981)).
- Spira (1971) y Brent (1974): rebalanceo de fórmulas. Ladner (1975): P-completitud del valor de circuitos. Ladner y Fischer (1980): prefijos en paralelo.
- Xu et al. (2019), "How powerful are graph neural networks?", y Morris et al. (2019): cota 1-WL. Xu et al. (2020): V-information.
- Leviathan, Kalman y Matias (2023), "Fast inference from transformers via speculative decoding", ICML ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)).
- Marom y Buehler (2026), "FormalGen: Agentic formalization and verification of physical mechanisms for compositional design" ([arXiv:2611.41809v1](https://arxiv.org/abs/2611.41809v1)); código en github.com/lamm-mit/FormalGen (commit 84c9d2a).
- github.com/lxe/inference-optimization (commit 65bb109) y github.com/Summer110622/Pixel (commit 9c9b829).
- Internos: `DECISION.md`, `monoides/CONCLUSIONES.md`, `../puente_gdl_cdl.md`.
