**Arte previo y novedad.** [L] = abstract leído; [B] = sólo resultado de búsqueda. No repito lo que ya está en REVISION §4.

| Pieza | Arte previo | Qué queda nuevo |
|---|---|---|
| Agentes proponen (paso 2) | **2610.28887** (oct-2026) [L]: equipo de agentes que cambia la memoria, la actualización y la lectura del mezclador. Exige una forma paralelizable y un tiempo por paso ≤ 1,2× el de GDN2; descarta duplicados con un revisor LLM; supera a GDN2 a 1,3B. STAR 2411.17800 [L]: genoma de sistemas LIV. | Proponer, nada. Ninguno certifica cierre, forma por chunks ni expresividad. |
| Fuente 1: reglas de cierre | Farzan–Nicolet, PLDI 2017 (1701.08345) [L; lo de lifting y Dafny, B]; PLDI 2007, inversión automática [B]; SYMPLE, SOSP 2015 [B]; ScanWeaver 2606.00601 [L]: recurrencia afín → scan, sin matrices ni chunks; WY 1985–87 [B]; SLiCE 2505.17761 [L]. | Lifting de transiciones matriciales con plantilla en matmuls: una recombinación angosta. |
| Fuente 2: cartas | 2311.06281 [B]; 2405.13956 [L]; GOOM 2510.03426 [L]: scan logarítmico sobre matrices no diagonales; DEER/ParaRNN [B]. La nota misma (P3.6, l. 711) dice que la carta queda absorbida. | Nada. |
| Fuente 3: expresividad y dimensión | 2405.17394, 2411.12537, 2502.10297 [L]; **PD-SSM 2509.22284** [L]: cota N−1 con codificación única, y dimensión 1 sin ella (Prop. 4); 2603.01959 [L]: caracterización exacta para k capas diagonales; 2603.03612 [L]: NC¹ y PNC¹; 2611.03094 [L]: jerarquía; 2609.32447 [L]: en precisión finita, lo afín llega a lo sumo a autómatas definidos. | Una tabla grupo × dimensión × costo con cotas verificadas en Lean (el lema es casi folclore). |
| Deduplicación exacta (paso 3) | 2606.02418 [L]: forma canónica (BLISS) y equivalencia local-Clifford dentro de una búsqueda guiada por LLM. | Canonicalizar módulo reparametrización y conjugación. Un e-graph no es canonicalizador completo. |
| Calidad-diversidad (paso 5) | LLMatic 2306.01102 [B]: MAP-Elites por FLOPs; OpenEvolve y AlphaEvolve: complejidad y diversidad [B]. Con invariantes algebraicos no encontré nada. | Probablemente nuevo, pero menor. |
| Lean (paso 4) | POPL 2014: un solo test basta para un scan genérico [B]; VerCors CUDA [B]; TorchLean 2602.22631 [L, parcial]: los scans son contratos, sin prueba. | **Sí.** No hay prueba mecanizada de que WY, UT o SSD equivalgan a la recurrencia. |

**Correcciones al texto**

1. "que la representación no crezca con el largo del chunk" → "que crezca a lo sumo linealmente (el rango de I−WYᵀ llega a C) y que se reduzca a matmuls". Tal como está, DeltaNet no pasa su propio criterio.
2. "Así se habría llegado a DeltaNet" → "DeltaNet reutiliza WY (1985–87) y la transformada UT. Una búsqueda de cierres reencontraría álgebra lineal numérica conocida."
3. Fuente 2 → "Una carta fija no da leyes nuevas: queda absorbida por las proyecciones (P3.6), y el scan logarítmico ya existe (minGRU, Aaren, GOOM). Sirve como chequeo."
4. "(Merrill y otros 2024)" → "(Sarrof y otros 2024; Grazzi y otros 2025)". Merrill y otros prueban TC⁰, no la caracterización aperiódica.
5. Optimalidad → "Con una capa, codificación única y aritmética exacta, seguir G exige dimensión ≥ la de su representación fiel mínima (sobre ℝ o ℂ). Sin codificación única alcanza la dimensión 1 (PD-SSM, Prop. 4), y con profundidad y MLP alcanza menos (DeltaProduct, Teo. 1). En precisión finita, 2609.32447 afirma que lo afín no sigue grupos a cualquier largo. Dimensión no es costo."
6. "Krohn–Rhodes ordena ese mapa" → "El mapa ya está publicado en buena parte. El techo lineal es conocido (PNC¹); las celdas vacías están en costo a dimensión fija."
7. "el que validamos con la fase 0" → "que la fase 0 todavía tiene que validar". Certificar la paridad es certificar la sintética que no predijo la pérdida (ρ ≤ 0,21).
8. Agregar: "Frente a 2610.28887 y ASI-Arch, lo propio son los certificados formales, no que propongan agentes."

**Competidor más directo:** 2610.28887. Para la fuente 3, PD-SSM y 2603.01959.
**Lo que sobrevive:** el certificado en Lean de la forma por chunks y las celdas por invariantes. Es una recombinación, no tres fuentes de originalidad.
**Lectura obligatoria:** 2610.28887, PD-SSM (Props. 2–4), 2609.32447, 2603.03612, PLDI 2017.
