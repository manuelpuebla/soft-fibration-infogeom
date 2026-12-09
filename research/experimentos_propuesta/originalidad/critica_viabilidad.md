## Hallazgos

**BLOQUEANTES**

**B1. El certificado de compacidad clasifica mal los dos casos conocidos.**
- "Que la representación no crezca con el chunk" rechaza a DeltaNet: el rango de P_k − I crece como k (R4). Lo medí con d = 64: rango 1, 8, 32 y 64 para k = 1, 8, 32 y 64.
- La monomial (PD-SSM) es cerrada y de tamaño constante, pero no tiene forma por chunks con matmul (INFORME §2.1).
- El informe dice que "la máquina no la descubrió" y que "fuera de DLR, cada clase nueva pide un eureka".

El protocolo no transforma la idea humana: la presupone.

**B2. La señal es rala.** El cierre y los grupos son binarios, y lo que cae en DPLR vale cero. FunSearch usa puntajes graduados y muchísimas más muestras. Con unos cientos de propuestas binarias salen recombinaciones o ningún acierto, y sin controles ninguna de las dos cosas informa.

**B3. El verificador repite las fallas del piloto y se puede explotar.**
- `lean_run_code` aprueba `1 = 2`, y el agente puede debilitar el enunciado.
- Lo que se certifica en exacto (PIT o Lean) es el álgebra, no el código: el teorema usaba ∏, el código corría en log-espacio y daba NaN.
- Z₂ exacto necesita β = 2, justo donde UT viola las tolerancias (×8–18). Puntuadas por separado, el agente certifica la expresividad con β ∈ (0,2) y la estabilidad con β ∈ (0,1).
- diag(DeltaNet, PD-SSM) llena celdas vacías. El e-graph no deduplica conjugación, ⊕ ni ⊗.
- KernelBench-Verified: el speedup cae de 1,43× a 0,88× y 11,6 % de hacking.

**B4. Vuelve a meter lo que DECISION sacó.** El compilador sigue "sin el mapa de Pareto (que reintroduce el problema de fidelidad)", y MAP-Elites es ese mapa, con el costo en FLOPs. Pero KDA por pares cuenta los mismos FLOPs y tarda ~9× más, y "ni la CPU ni MPS predicen H100".

**IMPORTANTES**
- **I1.** Las sintéticas, paridad incluida, no predicen la pérdida (ρ entre −0,24 y 0,21). Antes de construir, hay que preguntarle al jefe qué métrica final le importa.
- **I2.** La representación fiel mínima acota el estado, no el costo, y sólo con una capa y un cuerpo fijo.
- **I3.** Con 15 leyes no alcanza. Cada celda tiene que quedar marcada como conocida, imposible o abierta.
- **I4.** El plan son 10–15 semanas-persona, más 2–8 por cada plantilla nueva en Lean (la etapa B estimó 2 meses sólo para UT), unos 10⁷–10⁸ tokens y 10–20 H100-h para calibrar el costo.
- **I5.** El criterio es laxo y estricto a la vez: lo cumple una suma directa, y el Lean lo puede hacer fallar por ingeniería. Faltan dos controles: una enumeración sin LLM y una ley posterior al corte de conocimiento del modelo.

**MENORES**
- El embudo todavía no está validado.
- WY es de 1987; lo nuevo de 2024 fueron los chunks.
- El scan denso es un hombre de paja.

## Correcciones al texto

**Verificar y puntuar:** «…si el agente entrega la terna completa: familia, regla de producto y algoritmo por chunks. La equivalencia se comprueba con PIT y pruebas diferenciales del código ejecutado, en el dominio que exige la expresividad. El puntaje graduado es g(k), el tamaño de la representación tras k pasos. Los FLOPs filtran; no ordenan.»

**Próximo paso:** «Dos semanas, 1 persona, sin GPU, después de 0a y 0d:
1. un mapa de ~40 leyes con sus invariantes y el estado de cada celda;
2. 100 propuestas canonicalizadas por invariantes y ⊕, comparadas con la enumeración sin LLM y con una ley posterior al corte de conocimiento.

Éxito: al menos una familia cerrada e indescomponible, fuera de DPLR ⊕ leyes conocidas, que la enumeración no encuentre y cuya forma por chunks se verifique en el dominio adverso.
Parada: 90 % o más de duplicados o de sumas directas, o que la enumeración cubra todos los aciertos.
Lean, sólo para los que sobrevivan.»

**Riesgo principal:** recompensa binaria y verificador explotable: celdas "nuevas" por suma directa o dominio restringido.
**Versión mínima:** mapa de 40 leyes y 100 propuestas contra la enumeración sin LLM, 2 semanas, sin GPU.
**Orden:** después de la etapa 0 del compilador, como 0e, sujeto a la métrica del jefe y a la fase 0 del embudo.
