# FormalGen (Marom y Buehler, arXiv:2611.41809v1): lectura crítica y relación con el Sudoku

10/12/2026. Fuentes: `paper/src/main.tex`, citado `main.tex:línea` (cada línea es un párrafo); `SI.pdf`, citado
`SI p.N`; figuras 1–5. No miré el código: lo audita otro agente. Cuentas propias en `scripts/formalgen_paper/`:
`check_246.py` reproduce el 2,46 y `nullmodels.py` calcula los nulos del 97 % y del ×27.

## 0. Veredicto corto

- **Como ingeniería es prolijo.** Leyes físicas con interfaces tipadas y pre/poscondiciones, certificados Lean y FEM
  con criterios fijados antes de correr. Las fallas se reportan.
- **Los tres números del resumen están sobrevendidos.**
  - El 97 % es circular.
  - El ×27 es combinatoria de pares más una mediana.
  - El 2,46 contra 2,45 compara dos implementaciones del mismo modelo constitutivo.
- **La "categoría"** es la de subtipos y funciones, con leyes probadas por `rfl`. Lo que Lean certifica de la respuesta
  son monotonías bajo hipótesis que ya contienen la desigualdad clave.
- **Con el Sudoku.** No habla de profundidad. Sus datos confirman S4 (las categorías quedan como lenguaje de
  especificación) y S5d (Lean certifica derivaciones relativas a supuestos, no atajos). Su "reutilización de pruebas"
  es un conteo de usos, no un V(ℓ|L), pero su banco de certificados sirve para un piloto barato de E3.

## 1. Qué hace el paper

### 1.1 Pipeline

Corpus → compose → discover → test, alrededor de una verificación (main.tex:110, Fig. 1a).

- **Corpus.** Dos colecciones de Web of Science con 1.362 y 863 papers (main.tex:112, 348–353).
- **Compose.**
  - Un agente reconstruye leyes, supuestos y citas, y otro revisa las fuentes.
  - Se genera una "referencia matemática" con las entradas admisibles y la fórmula de la respuesta.
  - Un agente de composición, que **no ve** esas fórmulas, arma el diagrama (main.tex:114, 367–369).
  - Para aceptar hacen falta la revisión de fuentes y un certificado Lean. Si la prueba falla, un agente la repara con
    el enunciado fijo (main.tex:123, 404).
- **Discover.** Operadores "genéticos" (main.tex:125, 202–224).
- **Test.** FEM en CalculiX y un modelo de deformación finita en JAX (main.tex:452).
- Todos los agentes son un único LLM (`gpt-6-astra`) con esfuerzo máximo y hasta 128k tokens de salida por llamada.
  Lean 4.12.0 con mathlib (main.tex:361–363).

### 1.2 La "categoría"

- **Objetos:** un registro tipado X con dominio D_X ⊆ X. **Morfismos:** funciones con f(D_X) ⊆ D_Y
  (main.tex:116–121). En Lean, con parámetros fijos, son subtipos {x | D_A(p,x)} y funciones con su prueba de dominio
  (SI p.6, §5.2).
- **Es Set**, vista a través de subtipos, con estructura cartesiana: producto y diagonal (main.tex:182; SI p.6,
  ec. 14).
- **Identidad y asociatividad se prueban "por reducción definicional (rfl)"** (SI p.6; main.tex:403). Valen para
  cualquier función, así que no certifican nada del modelo.
- **Dyn**, de su trabajo previo: objetos (X, E, f) y morfismos con la condición de simulación
  dα_x f(x,e) = g(α(x), α_E(e)) (SI p.6, ec. 16). Ésta sí es una identidad no trivial que Lean chequea.
- **No hay functores explícitos.** El "compilador" (main.tex:379–386) chequea que coincidan src y dst a lo largo del
  camino. La realimentación del girasol (Fig. 2a) no se modela como traza.
- **Lo que realmente es.** La ec. 11 del SI, ∀p,x. V(p) ∧ D_A ⇒ D_B(f_p(x)), es una terna de Hoare, o un contrato
  asume-garantiza, y componer pruebas es la regla de secuencia. No citan la literatura de contratos.

### 1.3 Qué verifica Lean

main.tex:393–405 enumera cinco cosas:

1. preservación de dominio, dimensiones y definibilidad;
2. que la composición coincide con la referencia, y la conmutatividad de los caminos declarados iguales;
3. no vacuidad: existe un estado admisible (main.tex:400);
4. en Dyn, la condición de simulación;
5. afirmaciones sobre la respuesta.

El ejemplo central de (5) es SI p.2, ec. 9: E_o(c_A) > E_o(c_D), B_g,A > B_g,D y S_g,A > S_g,D.

- **La desigualdad decisiva es una hipótesis.** El dominio declarado incluye "la desigualdad de rigidización
  E_L(c_A) > E_L(c_D)" (SI p.2).
- **El resto se sigue en una línea.**
  - Con E_o = E_m + V_o(E_L − E_m) (SI ec. 8), la primera conclusión es la hipótesis multiplicada por V_o > 0.
  - Como E(r) = E_m + (E_o − E_m)g(r) con g ≥ 0, B_g = π∫E r³ dr crece con E_o, y S_g = c₂B_g/ℓ³.
- **Volumen y alcance.** Esas monotonías vienen envueltas en 246 teoremas (SI p.3). **El 2,46 no lo certifica Lean**:
  es evaluar las fórmulas en el diseño de referencia (main.tex:228).
- **Las tres mutaciones de la Fig. 3a también son monotonías de libro** (main.tex:204, 222, 224): un elemento de
  Maxwell en paralelo agrega disipación, mover el refuerzo hacia afuera sube ∫E r³, y un cruce invierte el signo de la
  curvatura.

### 1.4 Operadores "genéticos"

- Adición m∘(f×g)∘Δ, sustitución C[f′] y cruce C[b∘d∘a] (SI p.6, ec. 14–15). Son ediciones que propone el LLM.
- No hay población, aptitud, selección ni generaciones.
- No reportan cuántas mutaciones se propusieron ni cuántas se aceptaron. Hay 5 mutaciones registradas (SI p.4–5) más el
  diseño girasol–bambú.

### 1.5 Ranking por compatibilidad de interfaz y dominio

- **Universo.** 32 mecanismos y 33.631 pares dirigidos de objetos.
- **Línea de base, el "grafo de conocimiento" (KG).** Une campos con la misma etiqueta o con una relación registrada
  (main.tex:280, 424).
- **Tipado.** La firma es (etiqueta, dimensiones SI, tipo matemático), y elimina el 91,4 % de los pares de campos
  (main.tex:284, 425–434).
- **Pantalla conjunta.** El donante tiene que cubrir todas las entradas del receptor, y Z3 chequea la factibilidad
  lineal. Quedan 1.013 pares, el 3,0 % (main.tex:286, 437).
- **Estados factibles.** Se buscaron **sólo en esos 1.013** y se hallaron 220 (main.tex:445).
- **El "97 % menos".** Recuperar 100 de las 220 lleva hasta el rango 455 con la pantalla primero y hasta el 15.166 con
  la conectividad del KG (main.tex:290).

### 1.6 Reutilización de pruebas

- **Dentro de un certificado.** Las 794 cadenas de mapas se prueban ensamblando las pruebas locales; las tácticas
  por defecto, sin ellas, prueban 268 (main.tex:298). Esas tácticas prueban 122 de los 233 mapas sueltos (SI p.5).
- **Entre mecanismos.** De 8 a 32 mecanismos, las pruebas de leyes pasan de 58 a 234 (×4) y las cadenas de dos
  mecanismos de 175 a 4.766 (×27). Son medianas sobre 1.000 órdenes al azar (main.tex:300, 448).
- **En cada cadena, las juntas son hipótesis.** Lean prueba el dominio final "siempre que cada estado transferido
  satisfaga las condiciones del receptor" (main.tex:448).
- **Testigos.** De los testigos de no vacuidad, el 23 % no los chequeó Lean (SI p.6).

### 1.7 Girasol–bambú

- **La cadena** (SI p.2, ec. 3–8; Fig. 3b): flexión Θ_A → deslizamiento diferencial de dos fibras, Δq = 2aΘ_A →
  transmisión que gira el refuerzo de 53,13° a 0° → laminado adherido → perfil del bambú → B_g.
- **Números.** Se predice ×2,46 (6.049 → 14.882 N·m², main.tex:228); la FEM da ×2,447 (main.tex:249).
- **Cuatro pasadas** (SI p.3, Tabla S1):
  1. 14 intentos frenados por la revisión de fuentes.
  2. Pasó Lean y el investigador lo descartó porque la pared no cambiaba.
  3. Pasó Lean y falló la FEM: a 53° quedó un 53,8 % y un 12,3 % por encima de lo predicho; el cociente dio 0,90
     contra 1,35 (main.tex:226).
  4. Aceptado.

## 2. Evaluación crítica

### 2.1 El 2,46 contra el 2,45: el mismo modelo, implementado dos veces

- **Reproducción.** Con las fórmulas del SI obtuve B_D = 6.049,2 y B_A = 14.884,6 N·m², cociente 2,4606,
  χ = 1,104/1,167 y S = 35,44/87,21 N/mm. Coincide con main.tex:228 y SI p.3, Tabla S3.
- **La FEM usa la misma regla de mezclas.** Cada capa combina "la lámina rotada y la matriz a la fracción de fibra
  registrada" (main.tex:454): es A = (1−V)M + V·Q̄(c), la ley de pared (SI p.2, ec. 5).
- **Las constantes son elegidas.** Son "un objetivo elegido … no propiedades medidas" (SI p.3). Q66 está ajustado para
  que el acople de Poisson valga justo en los dos ángulos (verifiqué 3,6290 ≈ 3,6288). Según el SI, "sólo vale en los
  dos estados".
- **Qué prueba la FEM.** En flexión pura (B = ML/φ), el sólido 3D tiene que reproducir π∫E r³ dr salvo discretización.
  Es verificar código contra teoría de vigas, no validar el mecanismo. Lo confirma que 24 diseños, con cocientes de 1,7
  a 4,5, coinciden todos dentro del 1,8 % (main.tex:251).
- **El girasol no entra en el número.** La luz sólo aporta la condición x ≥ ΔL_R (SI p.2, ec. 3). El 2,46 es teoría
  clásica de laminados: E_L(0°)/E_L(53°) = 3,10, atenuado por la pared interna.
- **El acoplamiento nuevo falló en la única prueba que lo testea.** En una pared adherida, las fibras terminan entre
  16° y 18° y la matriz supera su resistencia (main.tex:256; SI p.4, "Fail").
- **No vale para piezas cortas.** Con ℓ/r_o = 5 el cociente cae a 1,95 (main.tex:255).

### 2.2 El 97 %: circular por construcción

- **El conjunto de búsqueda.** Las 220 verificadas sólo se buscaron dentro de la pantalla (main.tex:445; la leyenda lo
  admite, main.tex:321). Fuera de la pantalla no puede haber ninguna.
- **Comparación con el azar** (`nullmodels.py`):

  | Ranking | Si las 220 estuvieran al azar | Reportado |
  |---|---|---|
  | Pantalla primero (dentro de los 1.013) | 459 | 455 |
  | Tipado (dentro de los 7.379) | 3.339 | 3.148 |
  | Conectividad del KG (sobre los 33.631) | 15.218 | 15.166 |

- **Lectura.**
  - El ranking composicional no ordena nada dentro de la pantalla.
  - El KG equivale al azar, como ya muestra la Fig. 4c.
  - El "97 %" es 1 − 1.013/33.631, el tamaño de la pantalla.
- **Falta el recall** contra una verdad independiente (pares excluidos que sí son factibles).
- **El diseño estrella quedaría fuera.** Ningún enlace girasol→bambú pasa la pantalla (main.tex:284).

### 2.3 El ×27: combinatoria de pares y una mediana

- **No puede haber sinergia.** El conteo con n mecanismos es una suma, sobre los pares incluidos, de números fijos.
- **Esperanzas bajo muestreo al azar:**
  - leyes: ×4 (con n = 8 la media esperada es 58,5, y la mediana reportada es 58);
  - cadenas de dos mecanismos: ×(32·31)/(8·7) = ×17,7 (media esperada con n = 8: 269);
  - cadenas de tres y de cuatro: ×88,6 y ×514.
- **De ×17,7 a ×27.** Sale de dividir por la mediana (175) de una distribución concentrada (Fig. 4b). En una
  simulación de juguete con concentración moderada, total sobre mediana da entre ×21 y ×29.
- **"×4 contra ×27" es n contra n²**, no un "descubrimiento acumulativo".
- **El ensamblado no puede fallar.** Si las pruebas locales compilan, que Lean acepte las 59.653 (main.tex:300) estaba
  garantizado.

### 2.4 Otros resultados

- **794 contra 268.** Es honesto y útil, pero no se reporta cuánto costó la reparación con el LLM que produjo las
  pruebas locales (main.tex:298).
- **Banco de fallas.** Son 30 fallas sembradas que calcan los chequeos (SI p.5, §4.2).
  - Los chequeos que detectaron 28 son evaluaciones numéricas, no Lean.
  - "La pantalla de conectividad no detectó ninguna" es un hombre de paja.
  - El error real de la pasada 3 pasó Lean.
- **Sensibilidad.** Multiplicar un mapa por 1,01 rompe su prueba en 190 de 195 casos, con 12 fallas cruzadas en 1.581
  pares (SI p.5, §4.3).
  - Es buena evidencia de no vacuidad y de que las pruebas son locales.
  - No queda claro si falla el enunciado o el guion de prueba.
- **Autonomía.**
  - El supervisor reparó código y prompts y corrigió registros de modelos. Sólo 8 de las 21 corridas con registro
    completo no necesitaron cambios (main.tex:361).
  - "Los investigadores no editaron" (main.tex:369) es cierto porque editó otro agente.
  - 11 de los 32 mecanismos no tienen registro completo.
- **Inconsistencia.** "Sin respuesta objetivo" (main.tex:102) contra "la respuesta a establecer" (main.tex:410).
- **Novedad.** Se apoya en un tamiz de texto sobre 2.225 papers (main.tex:230). Que el ángulo de las microfibrillas
  controla la rigidez es clásico.
- **Falta la comparación decisiva, y la admiten** (main.tex:339): ¿la verificación mejora las propuestas?
  - No hay ablación, ni varianza, ni costos ni tiempos.
  - "Cost", "hour" y "ablation" no aparecen en el texto.

### 2.5 Clasificación

| Afirmación | Veredicto |
|---|---|
| Composición tipada, certificados, FEM con criterios fijados antes y fallas reportadas | Sólido como ingeniería |
| Tipado: −91,4 % de propuestas; la conectividad del KG no informa | Sólido (era esperable) |
| 794 contra 268; 190 de 195 sensibles a ×1,01 | Sólido, de alcance modesto |
| La verificación mejora el descubrimiento | Plausible, no demostrado |
| La luz rigidiza el tallo | Plausible entre ángulos prescritos; el giro de las fibras falló |
| 2,46 contra 2,45 como validación | Sobrevendido |
| 97 % menos candidatos | Sobrevendido: circular |
| ×4 contra ×27, "base acumulativa" | Sobrevendido: n contra n² |
| "Categórico", "genético" | Vocabulario |

## 3. Relación con el Sudoku

**No habla de profundidad secuencial.** No aparecen "depth", "shortcut", rondas ni costos; "sequential" sólo designa la
composición en serie de diagramas (main.tex:182, 189–190). Todo lo que sigue es una analogía de estructura.

### 3.1 "Componer para reducir profundidad" (S4)

- **Compone para construir y reusar, no para acortar cómputo.** Una cadena de cuatro mecanismos es más larga, no más
  corta.
- **Encapsulamiento.** Su "subcomposición como morfismo compuesto" (main.tex:96, 335) es el análogo de componer las f_v
  de una cadena unaria.
- **Reuso.** Usan la diagonal para copiar entradas (Fig. 2c). Ese reuso es justamente lo que en S4 impide rebalancear.
- **Apoyo a S4 y §7.** Un trabajo que adopta de lleno el lenguaje categórico obtiene chequeo de tipos, no un algoritmo.

### 3.2 "Lean: verificar los atajos" (S5d)

- **Usan Lean por instancia** (246 teoremas por diseño), al revés de lo que recomienda S5d. Les funciona porque cada
  instancia tiene decenas de mapas, no 32.000 nodos.
- **Sus propios datos confirman S5d:** Lean certifica la derivación relativa a los supuestos, no la verdad del atajo.
  - La pasada 3 pasó Lean y erró entre un 12 % y un 54 %.
  - La desigualdad decisiva es una hipótesis.
- **Un solo lema alcanza.** Las 59.653 pruebas ensambladas son instancias de un lema único: la preservación de dominio
  es cerrada por composición. Probado una vez, como S5d propone para el chequeador, hace redundantes los chequeos del
  kernel cadena por cadena.
- Es la misma forma que nuestro certificado de una ronda: chequeos locales más inducción sobre el orden.

### 3.3 E3 y V(ℓ|L)

- **Es un conteo de usos.** Cada cadena usa cada prueba de ley una vez y sin alternativas, así que su "reutilización"
  cuenta usos: justo la línea de base que E3 tiene que superar.
- **Lo más parecido a V es la ablación colectiva 794 contra 268**: V(pruebas locales | tácticas) ≈ 526/794. Pero no es
  por lema, y el lado "con biblioteca" es un compilador que ya conoce la descomposición, no un prover que busca.
- **Vínculo real:** es un banco de pruebas chico y controlado para E3 (X1), no un resultado sobre V.

### 3.4 E4 y el problema (c)

- **E4.** Su cambio de representación (el tipado) poda el espacio de búsqueda, no la profundidad. La relación es débil.
- **(c) "Proponer es caro, verificar es barato".** Se cumple en tres niveles:
  - composiciones: 11 de 21 aceptadas al primer intento, 8 al segundo y 2 al tercero (main.tex:369);
  - diseño estrella: 14 intentos frenados, 3 que pasaron Lean y 1 aceptado (SI p.3);
  - producir pruebas: las tácticas resuelven el 52 % de los mapas, y el resto lo repara el LLM (SI p.5).
- **El chequeo barato es un proxy.** Lo hace el kernel; el filtro que decide es la FEM, más cara.
- **No reportan costos**, así que la asimetría no se puede medir.
- **Lección para (c):** un verificador barato con falsos positivos respecto del objetivo real cambia la cuenta de e*.

## 4. Ideas y experimentos derivados

**X1. Piloto de E3 sobre su banco de certificados** (CPU, días)

- **Qué:** para cada ley ℓ, quitar su prueba y contar cuántas cadenas que pasan por ℓ siguen siendo demostrables con
  las tácticas por defecto, usando las demás pruebas como premisas. Eso es V(ℓ|L).
- **Comparación:** Spearman contra (i) los usos, (ii) usos·1[las tácticas no reprueban ℓ sola] y (iii) usos por
  dificultad.
- **Hipótesis:** V ≈ usos × dificultad de re-derivar ℓ.
- **Decide** si V agrega algo sobre contar usos. Si la hipótesis se confirma, E3 en Mathlib tiene que comparar contra
  "usos × dificultad", no sólo contra "usos".
- **Datos:** hace falta que el repo publique los certificados (lo dirá la auditoría); si no, un banco propio.

**X2. ¿V es submodular?** (una pregunta que se suma a E3)

- En un registro de cadenas las leyes son complementos (V supermodular). En Mathlib los lemas suelen ser sustitutos
  (submodular).
- De eso depende que elegir la biblioteca de forma voraz tenga garantía (1−1/e).
- **Qué:** medir V(ℓ|L) contra V(ℓ|L′), con L ⊂ L′, en ambos bancos.

**X3. Nulo combinatorio obligatorio** en el protocolo de E3

- Toda afirmación de que "la reutilización crece" se compara con la esperanza combinatoria (n², n³…).
- Se reportan medias, no medianas.

**X4. Verificador barato e incompleto en E0(b)**

- **El paralelo.** Aceptar propuestas si r rondas de DD no dan contradicción es un verificador incompleto, como su
  Lean frente a la FEM. En S5e hay errores que recién aparecen en la ronda 272–342.
- **Qué:** medir la profundidad neta en función de (e, ε, r).
- **Decide** si existe un r ≪ T que sirva.

**X5. Mutar las especificaciones** (copia de su §4.3)

- **Qué:** debilitar la regla en las formalizaciones que S5d propone (por ejemplo, que alcance con ver q−2 colores) y
  exigir que la prueba de corrección se rompa.
- **Para qué:** es un control de no vacuidad.

**Qué cambia en E0–E4:**

- E3 suma X1–X3.
- E0(b) suma el eje r.
- E1, E2 y E4 no cambian.

## 5. Banderas rojas

1. El 97 % es circular (§2.2).
2. El ×27 es combinatorio y se mide con medianas (§2.3).
3. El 2,46 contra 2,45 usa el mismo modelo constitutivo con constantes elegidas (§2.1).
4. La desigualdad que "certifica" Lean es una hipótesis (§1.3).
5. El mecanismo nuevo no se realizó en simulación (§2.1).
6. La autonomía incluye un supervisor que edita código y registros (§2.4).
7. No hay ablación, costos ni tasa de aceptación de mutaciones (§2.4).
8. "Categórico" y "genético" son vocabulario (§1.2, §1.4).

## 6. Pedidos para la auditoría del código

- Confirmar que E_L(c_A) > E_L(c_D) es una hipótesis del teorema.
- Calcular la media de las cadenas de dos mecanismos con n = 8; el nulo da ≈ 269.
- Ver si cada cadena se ensambla con un lema general.
- En §4.3, determinar si falla el enunciado o el guion.
- Ver si los 794 enunciados y las pruebas de los 233 mapas están publicados, que es lo que hace falta para X1.
