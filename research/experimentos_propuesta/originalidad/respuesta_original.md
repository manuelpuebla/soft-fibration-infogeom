# Respuesta a criticar

**Pregunta del usuario.** Dentro del proyecto de su jefe (una especie de "autoresearch" para arquitecturas de LLM, inspirado en Categorical Deep Learning de Gavranović et al.), ¿se puede armar un protocolo o marco para que "probar una ley nueva dentro de la clase DPLR ya es barato; las que quedan fuera siguen pidiendo una idea humana" se transforme en "agentes proponen arquitecturas y las verificamos y comparamos contra otras buscando optimalidad"? ¿Cómo se busca originalidad?

**Respuesta dada (texto literal):**

---

Sí, creo que se puede, pero hay que cambiar qué les pedimos a los agentes. Si les pedimos "arquitecturas originales", no hay forma de verificar ni de medir la originalidad. Si les pedimos **objetos matemáticos comprobables**, la "idea humana" pasa a ser "propuesta de agente + verificación mecánica". Es el patrón que funcionó en FunSearch y AlphaEvolve.

## Qué es exactamente lo que hoy pide una persona

Toda recurrencia lineal S_t = S_{t-1}A_t + B_t se puede paralelizar en principio: cada token define una transformación afín del estado y la composición es asociativa, así que vale un scan. En lenguaje de CDL, el *fold* de la RNN es un homomorfismo de listas. El problema es el costo: componer matrices densas d×d cuesta 40–170 veces más FLOPs (lo medimos en el piloto).

Lo que aportaron WY (DeltaNet), SSD (Mamba-2) o UT (Gated DeltaNet) fue siempre lo mismo: **una familia de matrices cerrada bajo producto con representación compacta**, más un algoritmo por chunks que se reduce a multiplicaciones de matrices. Ése es el paso "humano". Y tiene dos propiedades que lo hacen apto para agentes:
- **Se puede verificar**: el cierre F·F ⊆ F, que la representación no crezca con el largo del chunk, y la equivalencia entre la forma por chunks y la recurrencia.
- **Se puede puntuar**: costo en FLOPs, forma de las operaciones y rango numérico estable.

## Tres fuentes de originalidad, cada una verificable

**1. Nuevas álgebras de transición, con su regla de cierre.** El agente propone una familia de matrices y su regla de multiplicación compacta. El sistema comprueba el cierre, deriva la plantilla por chunks y verifica la equivalencia con pruebas aleatorias sobre cuerpos finitos (como Mirage) más un lema en Lean. Así se habría llegado a DeltaNet en 2024. Es exactamente la "idea humana" que señalaste.

**2. Cartas que linealizan leyes no lineales.** El agente propone un cambio de coordenadas φ tal que la ley, vista a través de φ, sea afín. Acá nuestra nota aporta algo concreto: P3.6 mostró que el agregador escort es no lineal en p pero es un scan lineal en la carta de potencias, y las medias de Kolmogorov–Nagumo son justamente "lineal en una carta". Es una regla de cierre que amplía la clase más allá de lo lineal. Límite, también probado en P3.6: esa clase tiene autovalores en [0,1] y no hace *state tracking*.

**3. Nueva expresividad al menor costo.** Lo que una recurrencia puede seguir lo decide el monoide generado por sus transiciones:
- diagonal con autovalores en [0,1] da lo aperiódico (Merrill y otros 2024);
- para paridad o S₅ hacen falta componentes de grupo: autovalores negativos, productos de Householder o permutaciones (Grazzi y otros 2025, DeltaProduct, PD-SSM);
- la teoría de Krohn–Rhodes ordena ese mapa.

Esto da un certificado verificable: "esta familia realiza los generadores del grupo G con estado de dimensión d", que para grupos chicos se comprueba simbólicamente. Y da **optimalidad demostrable**: la teoría de representaciones fija cotas inferiores (un grupo G no se puede seguir con estado de dimensión menor que la de su representación fiel más chica). Se puede probar "no hay ley más barata en este lenguaje que siga G".

## El protocolo

1. **Lenguaje tipado de leyes**, basado en CDL: una ley es un álgebra para el funtor de listas, con parámetros vía Para, un tipo de estado y un monoide de transiciones. El IR del piloto del compilador sirve de base, arreglado: compuertas en log-espacio y condiciones laterales explícitas.
2. **El agente propone** una ley, una regla de cierre o una carta.
3. **Canonicalizar y deduplicar** con e-graphs (como OptiSat/TRZK). Acá la equivalencia es exacta, así que deduplicar es válido, a diferencia de las equivalencias aproximadas que descartamos. Si la ley cae en la forma DPLR con otros parámetros, no es nueva: es una recombinación, que es lo que hace ASI-Arch.
4. **Certificados**: cierre y forma por chunks; equivalencia; costo; estabilidad numérica (con la suite adversa del revisor); expresividad, como realización de grupos objetivo.
5. **Archivo de calidad-diversidad (MAP-Elites).** Las celdas se definen por invariantes algebraicos: dominio de autovalores, grupos que realiza, crecimiento de la representación al componer, clase de costo. Original es ocupar una celda vacía o dominar a una ley conocida dentro de su celda; óptimo es el frente de Pareto de cada celda, con cotas inferiores donde la teoría las da. Medir novedad por invariantes, y no por distancia entre salidas, importa: E1 mostró que la distancia entre salidas es casi sólo diferencia de pérdida.
6. **Sólo lo que es nuevo y Pareto pasa al embudo de entrenamiento**, el que validamos con la fase 0.

## Lo que esto compra y lo que no

**Compra:**
- El frente del embudo deja de usar indicadores ruidosos (sintéticas que no predicen) y pasa a usar propiedades certificadas: un sí o un no verificado es mucho más barato y más confiable.
- La originalidad se vuelve medible: las celdas del mapa se registran antes de buscar, a partir de la literatura.

**No compra:**
- Saber si más expresividad mejora la pérdida de un modelo de lenguaje. El *state tracking* importa en código y razonamiento, poco en perplejidad. Eso lo sigue decidiendo el embudo.
- Garantía de que queden muchas álgebras útiles sin descubrir. Si el espacio es chico, el resultado igual vale: un mapa con cotas inferiores ("no hay nada más barato para G") es un resultado negativo publicable.
- Inmunidad a la contaminación: los LLM conocen la literatura, así que redescubrir DeltaNet no prueba nada. La prueba tiene que ser llenar celdas que hoy están vacías.

## Próximo paso

Piloto de 3–4 semanas, casi sin GPU:
1. Construir el lenguaje, el canonicalizador, el verificador de cierre y el de realización de grupos (Z₂, Z_m, S₃, S₅, A₅).
2. Ubicar unas 15 leyes publicadas en el mapa y dejarlo fijado antes de buscar.
3. Correr un ciclo de agentes con unas cuantas centenas de propuestas y medir qué fracción son duplicados, cuántas tienen cierre válido y cuántas llenan celdas vacías.

Criterio de éxito: al menos una ley verificada, con plantilla certificada en Lean, que ocupe una celda vacía o domine a una conocida.

---

## Contexto que la respuesta da por sabido

- Evaluación previa de la propuesta del jefe: `/Users/manuelpuebla/Documents/claudio/gdl_info/research/eval_propuesta/README.md`.
- Pilotos y revisiones adversariales del 8-dic: `/Users/manuelpuebla/Documents/claudio/gdl_info/research/experimentos_propuesta/DECISION.md`, y en particular `compilador/INFORME.md` y `compilador/REVISION.md` (IR, plantilla DLR, 9/13 leyes, FLA DPLR/IPLR, FlexLinearAttention, NaN con compuertas 0/negativas, Lean que no compilaba, "reglas de cierre" = PLDI 1994, Mirage).
- La nota: `/Users/manuelpuebla/Documents/claudio/gdl_info/research/puente_gdl_cdl.md`. P3.6 (agregadores coherentes como recurrencias; escort lineal en la carta; autovalores en [0,1]) está alrededor de la línea 679; P3.1 (Kolmogorov–Nagumo) en §5.4. Leé con offset/limit (archivo de ~1440 líneas).
- Los papers de CDL y HilbNets están en `/Users/manuelpuebla/Documents/claudio/cdl - atoaa/` (si hace falta, leé PDFs por páginas).
