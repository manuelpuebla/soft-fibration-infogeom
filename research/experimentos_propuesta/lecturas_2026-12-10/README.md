# Lecturas del 10/12/2026: FormalGen, inference-optimization y Pixel frente al Sudoku

Cuatro agentes leyeron en paralelo un paper y tres repositorios para ver cómo se relacionan con
`../experimentos_sudoku.md`. Las ideas que salieron se incorporaron a la sección 6 (E0–E4) de ese documento.

| Informe | Qué leyó | Versión |
|---|---|---|
| `formalgen_paper.md` | "FormalGen: Agentic formalization and verification of physical mechanisms for compositional design" (Marom y Buehler, arXiv:2611.41809v1): texto, SI y figuras | v1, 30/11/2026 |
| `formalgen_codigo.md` | El código del paper, `github.com/lamm-mit/FormalGen` | commit `84c9d2a` (1/12/2026); también `4e5fe71`, anterior a la poda |
| `inference_optimization.md` | `github.com/lxe/inference-optimization`, un catálogo de técnicas de inferencia de LLM | commit `65bb109` (9/12/2026) |
| `pixel.md` | `github.com/Summer110622/Pixel`, un modelo de lenguaje que empaqueta 3 bytes por posición | commit `9c9b829` (10/12/2026) |

## Cómo leerlos

- Los informes los escribieron agentes. Cada uno cita `archivo:línea` del repo o `main.tex:línea` / `SI p.N` del paper.
- Verifiqué a mano en el `.tex` lo central de FormalGen:
  - el 97 % es 1 − 1.013/33.631 = la fracción que descarta su filtro, y las 220 conexiones se buscaron sólo dentro de ese filtro (`main.tex:286,290,318`);
  - la falla de la rotación de fibras (`main.tex:256`);
  - las medianas del ×27 (`main.tex:300`).
- Dos agentes independientes (paper y código) llegaron a las mismas conclusiones sobre FormalGen.
- Nadie compiló los Lean de FormalGen ni de Pixel: piden Mathlib y habría que bajar gigabytes. El análisis de los `.lean` es estático.
- No se ejecutó código de los repos salvo dos benchmarks de FormalGen sin red ni LLM (ver `formalgen_codigo.md`). No se instaló PyTorch.

## Scripts propios

Todos se corren con `python3 -I`, sin dependencias fuera de la biblioteca estándar salvo donde se indica.

- `scripts/formalgen_paper/check_246.py`: reproduce el 2,46 desde las constantes del SI (sin argumentos).
- `scripts/formalgen_paper/nullmodels.py`: modelos nulos del 97 % y del ×27 (sin argumentos).
- `scripts/formalgen_codigo/*.py`: clasificador de teoremas Lean y evaluadores de los JSON del repo. Reciben como argumentos rutas dentro de un clon de FormalGen en `84c9d2a`, por ejemplo `classify.py <clon>/examples/sunflower_bamboo/certificate.lean`.
- `scripts/pixel/pixel_verif.py`: reimplementación sin torch del codec y de los pisos de entropía. Argumento opcional: la raíz de un clon de Pixel en `9c9b829`, para contrastar con sus JSON. La salida está en `pixel_verif_salida.txt`; sin el argumento sale igual, salvo las dos líneas que leen los JSON del repo.

No se copiaron los textos extraídos del SI (el paper es CC BY-NC-ND 4.0) ni las salidas de los benchmarks de FormalGen, que se regeneran con su repo.
