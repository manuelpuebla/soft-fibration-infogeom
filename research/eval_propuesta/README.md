# Evaluación de una propuesta de descubrimiento automatizado de arquitecturas (7–8 dic 2026)

Evaluamos una propuesta interna para un sistema que "invente arquitecturas mejores que las actuales": un agente investigador, un motor matemático (Lean, categorías, e-graphs), un motor geométrico (simetrías, divergencias, equivalencias), compilación a GPU y un embudo experimental de 100 000 candidatos a 1 pretraining grande. La "idea 1" de esa propuesta es el marco de este repo: fibraciones suaves, geometría de la información y CDL.

Las preguntas fueron dos: si la propuesta es plausible, y qué aporta el marco `gdl_info` + geometría de la información + CDL.

## Cómo se hizo

Hubo dos rondas de agentes con verificación en la fuente. En los puntos en disputa contrastamos los números a mano.

| Archivo | Rol |
|---|---|
| `propuesta.md` | El texto evaluado (anonimizado) |
| `r1_citas.md` | Ronda 1: verificación de citas y antecedentes omitidos |
| `r1_leyes.md` | Ronda 1: idea A ("buscar leyes de estado") e idea E (co-diseño con hardware) |
| `r1_embudo.md` | Ronda 1: fidelidad y costo del embudo experimental |
| `r1_marco.md` | Ronda 1: qué aporta el marco propio |
| `r2_steelman.md` | Ronda 2: defensa de la propuesta (dónde la ronda 1 se pasó de escéptica) |
| `r2_hechos.md` | Ronda 2: auditoría de 45 afirmaciones de la ronda 1 contra la fuente primaria |
| `r2_marco_adv.md` | Ronda 2: adversarial sobre `r1_marco` (sobreventas, aportes omitidos, arte previo) |
| `scripts/` | Cuentas reproducibles: `embudo_calc.py` (costos), `chk_algebras.py` (P3.6), `chk_tflag.py` (bandera cúbica) |

Los informes de la ronda 1 tienen errores que corrige `r2_hechos.md`. Las correcciones que cambian conclusiones son éstas:

- ASI-Arch v2 (COLM 2026) sí valida a 1.3B, pero con una sola semilla y con Gated DeltaNet por debajo de DeltaNet en su propia tabla.
- MiniMax no midió una inversión en M2. Su razón declarada es "the real bottleneck is the limitations of evaluation".
- SLDBench v2 no muestra que los agentes "planifiquen peor"; compran entre el 4 y el 44 % de los datos.
- DataDecide es sobre datos, no sobre arquitecturas.
- El costo del embudo depende mucho de la etapa final: 7B con 15T tokens cuestan 4.4·10⁵ H100-h.

## Conclusión

**La propuesta apunta en una dirección correcta, pero tal como está escrita no es plausible.**

- **El núcleo ya está publicado.** Agente más búsqueda de operadores de secuencia más filtro sintético más escalera de escalas es lo que hacen ASI-Arch, Genesys, AIRA-Compose, Composer y STAR.
  - Las ganancias son chicas: +0.97 puntos a 1.3B con una sola semilla, o 61.81 contra 61.78.
  - No encontramos ninguna arquitectura completa descubierta automáticamente que se haya adoptado.
  - Lo que sí se adoptó de búsquedas automáticas son primitivas: SwiGLU, ReLU² y kernels.
- **Las citas están estiradas.**
  - Primer da 4.2× contra el T5 original, 2× contra T5++, y 1.2× según la perplejidad objetivo.
  - La correlación de MAD se apoya en 5 variantes de Hyena y 2 de Mamba, sin coeficiente; entre clases distintas el propio paper dice "more noise".
  - TTT-Discover hace RL dentro de un solo problema.
- **La idea A invierte la dificultad.** Verificar la asociatividad es trivial (Blelloch 1990; unas 40 líneas de Lean). Un scan ingenuo con transiciones d×d hace entre 100 y 250 veces más trabajo. La implementación eficiente requirió una idea por familia: diagonal, escalar·I, WY/UT.
- **El cuello de botella del embudo es la fidelidad, no el cómputo.**
  - Entre arquitecturas modernas la diferencia es de 0.3–0.8 % de la pérdida, del orden del ruido de semilla y del error de extrapolación.
  - El ranking cambia con la escala (Tay et al.).
  - Los zero-cost proxies apenas superan a contar parámetros (ρ = 0.97).
- **Las ideas C y F no tienen respaldo.** No existe L = f(N, D, C, 𝒜) para una arquitectura 𝒜 nueva, y no hay ningún "investigador que aprende entre problemas" que haya funcionado.

**Lo que defenderíamos**, y a lo que llegaron por separado el revisor escéptico y el que defendía la propuesta: **un compilador verificado de leyes de estado**.

- Toma una ley de estado y produce su forma paralela por chunks y su kernel. Las reglas de reescritura se prueban en Lean, un motor de equality saturation verificado las combina y el costo se mide en el hardware.
- **Hay un hueco real.** En 2026 la forma WY por chunks se sigue derivando a mano (Kaczmarz LA, EFLA, Dual DeltaNet). FlexLA compila desde un DSL que ya trae la forma por chunks. LARK, Volta y ProofWright verifican kernels ya escritos, pero no derivan.
- **Las equivalencias exactas esquivan el problema de fidelidad.** En KernelBench-Verified, al endurecer los tests el speedup cae de 1.43× a 0.88×, con reward hacking en el 11.6 % de los problemas: la verificación hace de árbitro.
- **Criterios:**
  - a 3 meses, reproducir los kernels de flash-linear-attention para 5 o 6 leyes con al menos 0.7× de su velocidad; se para si cubre menos de la mitad de esas leyes o queda por debajo de 0.5×;
  - a 6 meses, derivar a ciegas la forma por chunks de dos leyes de 2026 que sus autores derivaron a mano.
- **Límites:**
  - Lean prueba en aritmética exacta, no en bf16, así que hace falta además una referencia en fp32 con tests ocultos.
  - Los e-graphs recombinan derivaciones conocidas.
  - El resultado es una herramienta y un mapa de Pareto, no el sucesor del Transformer.
- En paralelo, hay que validar el embudo con 16 a 20 arquitecturas conocidas, con referencia a 1.3B parámetros y 100B tokens: ~1.5–5·10⁴ H100-h.

**El marco propio va en un lugar medio de la lista de ideas, no en el primero.**

- "Eliminar regiones" con equivalencias aproximadas no se sostiene: la relación no es transitiva y el ínfimo mide representabilidad.
- El nombre correcto es **"costos de sustitución anclados a un modelo entrenado"**, que es el método de Puzzle, LANA y PostNAS. Lo que el marco agrega ahí es angosto:
  - el término de interacción horizontal, con su cota métrica telescópica;
  - la bandera ‖T‖ (`scripts/chk_tflag.py`);
  - la elección de la divergencia según el ruido de semilla.
- La simetría sirve como **sesgo** de búsqueda, como en los papers de descubrimiento de ecuaciones, no como poda.
- La ley de álgebra que pide CDL es Kolmogorov–Nagumo y fuerza la clase de recurrencias sin *state tracking* (P3.6 en la nota).
- Experimentos baratos: E1, E2 y E3 de §10.5 de `../puente_gdl_cdl.md`, que incorpora todas estas correcciones (v2.2).

## Advertencia de entorno: NumPy 1.26.4 con Python 3.14

El venv del repo (`.venv`, creado el 8-jun-2026) tiene Python 3.14.3 con NumPy 1.26.4. Esa combinación tiene un bug silencioso:

- NumPy 1.26 no conoce las referencias prestadas de Python 3.14, y su "elisión de temporales" **sobrescribe en el lugar arrays locales de 256 KiB o más**.
- Por ejemplo, dentro de una función, `a = c**2` deja `c` elevado al cuadrado.
- Con NumPy 2.5.5 no ocurre.

Así lo encontramos: `scripts/chk_tflag.py` da cifras falsas con el venv del repo y exactas con NumPy ≥ 2. Ver el comentario al final del script.

**Auditoría del impacto en `gdl_info` (8-dic).** Corrimos la suite de tests y los 11 experimentos del núcleo (`reproduce.sh`) con los dos entornos (el venv del repo y NumPy 2.5.5, ambos con Python 3.14.3).

- Los tests pasan en los dos.
- Los 10 CSV que regenera el núcleo salen **bit a bit idénticos** entre los dos entornos y respecto de los commiteados en `results/`.
- Las salidas impresas sólo difieren en rutas y tiempos.

Conclusión: **los resultados del núcleo sintético no están afectados.** Quedan por verificar los scripts fuera del núcleo: `run_algo`, `run_cubic`, `run_eps`, `run_eps_select`, `run_oversmoothing`, `run_real`, `run_structural`, los biológicos (H7.6) y los de atención (H7.8), que manejan arrays más grandes. Recomendación para el repo: subir NumPy a ≥ 2.3 en el venv o fijar un Python ≤ 3.13.

**Actualización (8-dic, más tarde).** La auditoría completa (26 scripts, con un tercer entorno que aísla NumPy) encontró **dos resultados corrompidos por el bug**, ya corregidos en las fuentes (ver `../bitacora.md`):

- H7.8, tarea diagnóstica: los valores correctos son L2 0.195, KL 0.232 y Hellinger 0.245 (no 0.053 y 0.014).
- H7.6b: con el valor correcto, la dualidad se cumple 9 de 9.

`r1_marco.md` y `r2_marco_adv.md` (punto A2) citan las cifras viejas. Su argumento de que "Hellinger, nunca KL" no está respaldado sale reforzado: KL casi empata con Hellinger.

**Continuación.** Los pilotos de los tres caminos que salieron de esta evaluación (embudo, compilador y marco), con sus revisiones adversariales y la decisión, están en `../experimentos_propuesta/DECISION.md`.
