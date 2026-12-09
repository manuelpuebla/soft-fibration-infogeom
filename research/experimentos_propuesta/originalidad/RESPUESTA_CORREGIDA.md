# Protocolo para buscar leyes originales con agentes (v2, 8-dic-2026)

Versión corregida de la respuesta original (`respuesta_original.md`) después de tres críticas adversariales: matemática (`critica_matematica.md`, con chequeos en `checks/`), arte previo (`critica_arte_previo.md`) y viabilidad (`critica_viabilidad.md`). Al final hay una tabla con lo aceptado y lo descartado.

## Respuesta corta

Sí se puede armar, pero con menos alcance del que dije. Lo que un agente puede proponer y una máquina puede verificar es un objeto matemático: un monoide de transiciones con representación compacta, su regla de producto y su algoritmo por chunks. Eso no elimina la idea humana: la pasa al agente y la vuelve comprobable.

Que propongan agentes ya existe. El caso más cercano es 2610.28887 (oct-2026), un equipo de agentes que busca arquitecturas de atención lineal y supera a GDN2 a 1,3B; también ASI-Arch. Lo propio de este protocolo son dos cosas:
- certificados formales de que la forma por chunks equivale a la recurrencia (no encontramos ninguna prueba mecanizada para WY, UT ni SSD);
- un archivo cuyas celdas se definen por invariantes algebraicos.

## Qué es lo que hoy pide una persona

Toda recurrencia h_t = f(x_t)(h_{t−1}) se factoriza en dos partes:
- el mapa A* → M, que manda cada cadena al producto de sus transiciones en un monoide M;
- la acción de M sobre h₀.

La primera parte admite scan siempre (Blelloch 1990; en programación funcional, los homomorfismos de listas de Bird y el tercer teorema de homomorfismo de Gibbons, 1996). Lo lineal es el caso particular M ⊆ Aff(d). En CDL el fold es un morfismo de (1+A×−)-álgebras. Toda RNN lo es, lineal o no, y CDL no habla de scans.

El paso humano detrás de DeltaNet, Mamba-2 o Gated DeltaNet fue encontrar una representación del producto de C transiciones que se arme y se aplique con multiplicaciones de matrices. En DeltaNet, el producto de C factores I − βᵢkᵢkᵢᵀ es I − WKᵀ, con W de C×d. Se arma con un sistema triangular C×C y se aplica con GEMMs. **La representación crece linealmente con C**: el rango de I − WKᵀ es C, medido hasta C = d. Esa forma reutiliza WY (Bischof y Van Loan, 1987) y la transformada UT. Lo nuevo de 2024 fue el algoritmo por chunks. Una búsqueda de cierres probablemente reencontraría álgebra lineal numérica conocida.

Hay familias cerradas y de tamaño constante, como las monomiales de PD-SSM, que no tienen la forma por chunks de un nivel (tipo DLR). Sí tienen formas exactas de dos niveles o jerárquicas, y ya hay una implementación eficiente publicada (Flash PD-SSM, 2605.19150). Esto se corrigió el 8-dic; ver `../monoides/CONCLUSIONES.md`. Por eso el agente tiene que entregar **la terna completa**: familia, regla de producto y algoritmo por chunks. Si entrega sólo la familia, el eureka sigue faltando.

## Dónde puede haber originalidad

**1. Monoides con representación compacta, sobre todo fuera de lo afín.** Dentro de lo afín, el techo de expresividad ya está publicado:
- permutación-diagonal es NC¹-completo y DPLR es PNC¹-completo (2603.03612);
- 2609.32447 afirma que, en precisión finita y con seguimiento independiente del largo, una recurrencia afín realiza a lo sumo autómatas definidos, y propone una recurrencia no afín compatible con scan.

Lo segundo choca a primera vista con la paridad por autovalor −1, que es exacta en punto flotante. Depende de la definición de seguimiento robusto que usan, así que hay que leerlo antes de construir. Si se sostiene, el espacio abierto está en monoides fuera de Aff(d) que conserven scan y forma por chunks. Arte previo para leer antes:
- Farzan y Nicolet, PLDI 2017;
- ScanWeaver, 2606.00601;
- el programa de PLDI 1994.

**2. Menor costo a expresividad fija.** Las celdas vacías plausibles están en el costo, con dimensión y grupo fijos, más que en expresividad nueva dentro de lo afín. El costo no se puede ordenar por FLOPs: KDA por pares cuenta los mismos FLOPs y tarda unas 9 veces más. Se mide en el hardware de destino, y sólo para los sobrevivientes.

**Descartada: las cartas que linealizan.** En la carta ε_a(p) = N(p^a), el agregador escort es lineal con compuerta escalar en [0,1); eso estaba bien. Pero por Kolmogorov–Nagumo se obtiene la misma clase en otras coordenadas: misma celda y mismo monoide, nada nuevo.
- La nota misma (P3.6) dice que una carta fija queda absorbida por las proyecciones aprendidas.
- El límite que cité como "probado" está marcado [CITAR] en la nota.
- El scan en log-espacio ya existe (minGRU, Aaren, GOOM).

Queda como chequeo barato: si una propuesta es conjugada de una ley conocida, no es nueva.

## Expresividad: qué se puede certificar y qué no

**Atribución.** Que las diagonales en [0,1] dan lenguajes star-free es de Sarrof, Veitsman y Hahn (2024). Merrill y otros dan la cota TC⁰, que incluye paridad.

**Todo depende del modelo de cómputo.** En aritmética exacta, una sola coordenada s_t = (s_{t−1} + x_t)/2 codifica la cadena entera, y con ella paridad, S₅ o cualquier otra cosa. Lo verificamos: en float64 se pierde a partir de unos 60 tokens. Con precisión finita:
- autovalores en [0,1] dan a lo sumo star-free;
- la paridad pide algún autovalor fuera de [0,1];
- k capas diagonales complejas siguen exactamente los grupos con una serie subnormal de largo k con factores abelianos (2603.01959);
- S₅ pide alguna capa no conmutativa.

**Retiro la "optimalidad demostrable".** La cota "dimensión del estado ≥ dimensión de la representación fiel mínima" vale sólo cuando una capa realiza G mediante un morfismo ρ: G → GL_d(K). En general es falsa. Lo verificamos numéricamente en tres casos:

| Grupo | Cota fiel mínima | Se sigue con |
|---|---|---|
| A₅ | 3 | el icosaédrico binario, en dimensión 2 sobre ℂ |
| S₅ | 4 | capas de dimensión 3 y 1 |
| extraespecial 2^{1+8} | 16 | 9 capas de dimensión 1, con valores ±1 |

Además, dimensión no es costo. En general sólo valen dos cosas:
- el estado necesita al menos log₂|G| bits;
- con monoides finitos, cada factor simple no abeliano de G divide alguna capa (Krohn–Rhodes).

No se sabe si la complejidad de Krohn–Rhodes es decidible, así que tampoco "ordena el mapa" automáticamente.

**El certificado correcto.** Para cada token hay que dar un testigo ρ(g) en la imagen de la parametrización, con ρ fiel. Chequear un testigo es fácil; decidir si existe es ∃ℝ. Y es una cota de capacidad: que la ley pueda realizar G no significa que lo aprenda.

## El protocolo, corregido

0. **Fijar el modelo de cómputo** antes de certificar nada: número de capas, cuerpo (ℝ o ℂ), precisión y alfabeto.
1. **Lenguaje de leyes.** Cada ley tiene un monoide de transiciones con representación compacta, una acción sobre el estado, parámetros (Para) y el dominio que es imagen de la parametrización. La base es el IR del piloto del compilador, arreglado: compuertas en log-espacio y condiciones laterales explícitas.
2. **El agente propone la terna**: familia, regla de producto y algoritmo por chunks.
3. **Canonicalizar y deduplicar.** Se compara por el par (término, dominio de la parametrización), y además módulo conjugación, suma directa (⊕) y producto tensorial (⊗). Un e-graph no alcanza: con β simbólico, identifica DeltaNet con β ∈ (0,1) y con β ∈ (0,2), y sólo la segunda hace paridad. La familia tiene que ser indescomponible: diag(DeltaNet, PD-SSM) no es una ley nueva.
4. **Certificados.** Los enunciados los congela una persona antes de la búsqueda: el agente puede debilitar un enunciado, y `lean_run_code` con `import Mathlib` completo aprueba `1 = 2`. Se certifica:
   - el cierre y la forma por chunks, con un lema en Lean sobre el álgebra;
   - la equivalencia, con PIT sobre cuerpos finitos para la parte racional (con probabilidad) y pruebas diferenciales del **código ejecutado** en el dominio adverso. Dominio, desbordes y NaN van como condiciones laterales. En el piloto, el teorema usaba ∏ mientras el código corría en log-espacio y daba NaN;
   - la expresividad y la estabilidad **en el mismo dominio de parámetros**. Z₂ exacto pide β = 2, justo donde UT viola las tolerancias;
   - un puntaje graduado g(k), el tamaño de la representación tras k pasos, para que la señal no sea sólo sí o no.
5. **Archivo por invariantes algebraicos**: dominio de autovalores, grupos que realiza en el modelo fijado y crecimiento g(k).
   - Cada celda queda marcada como conocida, imposible o abierta, a partir de unas 40 leyes publicadas, antes de buscar.
   - Sin eje de costo en FLOPs: eso volvería a meter el mapa de Pareto que DECISION sacó.
   - Usar invariantes algebraicos como descriptores de calidad-diversidad parece nuevo, aunque es un aporte menor.
6. **Sólo lo nuevo pasa al embudo**, que la fase 0 todavía tiene que validar. La expresividad sola no justifica entrenar: certificar la paridad es certificar la misma sintética que no predijo la pérdida (ρ entre −0,24 y 0,21).

## Lo que esto compra y lo que no

**Compra:**
- una forma verificable de decir "esto no es una recombinación de DPLR";
- certificados formales que no tiene ningún sistema de agentes publicado;
- un mapa de celdas fijado antes de buscar.

**No compra:**
- saber si la expresividad mejora la métrica final (hay que preguntarle al jefe cuál es);
- garantía de que queden álgebras útiles por descubrir;
- inmunidad a la contaminación;
- cotas de optimalidad generales.

**Riesgo principal:** una recompensa casi binaria y un verificador explotable, que llena celdas "nuevas" con sumas directas o con dominios restringidos.

## Próximo paso

**Antes de construir:**
- preguntarle al jefe cuál es la métrica final;
- leer 2610.28887, PD-SSM (2509.22284), 2609.32447, 2603.03612, 2603.01959 y Farzan–Nicolet.

**Piloto.** Dos semanas, una persona, sin GPU. Va después de las etapas 0a y 0d de DECISION: un instrumento Lean confiable y el IR arreglado.
1. Un mapa de unas 40 leyes, con sus invariantes y el estado de cada celda.
2. Cien propuestas, canonicalizadas por invariantes y por ⊕.
3. Dos controles:
   - una enumeración sin LLM;
   - una ley publicada después del corte de conocimiento del modelo, para ver si la reencuentra.

**Éxito:** al menos una familia cerrada e indescomponible, fuera de DPLR ⊕ leyes conocidas, que la enumeración no encuentre y cuya forma por chunks se verifique en el dominio adverso.

**Parada:** 90 % o más de duplicados o de sumas directas, o que la enumeración cubra todos los aciertos.

Lean, sólo para los sobrevivientes.

**Costo y orden.** Si el piloto pasa, el protocolo completo cuesta:
- 10 a 15 semanas-persona;
- 2 a 8 semanas más por cada plantilla nueva en Lean;
- 10⁷ a 10⁸ tokens;
- 10 a 20 H100-h para calibrar el costo.

Va como etapa 0e del compilador, sujeta a la métrica del jefe y a la fase 0 del embudo.

## Qué acepté y qué no

| Corrección | Crítico | Decisión |
|---|---|---|
| "La representación no crece con el chunk" es falso (rango C) | los tres | Aceptada; verificada con c1 |
| El fold de CDL no es "homomorfismo de listas"; el scan es Blelloch/Bird/Gibbons/PLDI 1994 | matemática | Aceptada |
| Las cartas no amplían la clase; "probado" es falso | matemática, arte previo | Aceptada; fuente 2 descartada |
| Star-free es Sarrof et al., no Merrill | matemática, arte previo | Aceptada |
| La cota de representación fiel es falsa en general | matemática, viabilidad, arte previo | Aceptada; verificada con c1–c2 |
| Exacto vs. precisión finita | matemática | Aceptada; verificada con c3 |
| PIT no cubre log, sqrt, NaN ni flotantes | matemática | Aceptada |
| El e-graph no deduplica dominios, ⊕, ⊗ ni conjugación | matemática, viabilidad | Aceptada |
| Verificador explotable, señal binaria, MAP-Elites con FLOPs | viabilidad | Aceptada |
| Controles: enumeración sin LLM y ley posterior al corte | viabilidad | Aceptada |
| Preguntar la métrica final al jefe | viabilidad | Aceptada |
| 2610.28887 como competidor directo | arte previo | Aceptada; verifiqué título, fecha y "supera a GDN2 a 1,3B" en el abstract |
| Detalles de 2610.28887 (≤1,2× del tiempo de GDN2, revisor LLM de duplicados) | arte previo | No incluidos: no figuran en el abstract |
| PD-SSM: "N−1 con codificación única, dimensión 1 sin ella (Prop. 4)" | arte previo | No incluido: el abstract sólo da dimensión N. El punto de fondo queda cubierto por c3 |
| 2609.32447: lo afín da a lo sumo autómatas definidos | arte previo | Incluido como "afirma", con la tensión con la paridad por autovalor −1 señalada |
