# Código, datos y modelos de terceros

Este repositorio **no redistribuye** código ni datos ajenos. Todo lo de terceros se obtiene
con los scripts incluidos, en su versión original y bajo su propia licencia.

## Repositorios de referencia (cross-checks) — `scripts/setup_external.sh`

Clonados solo para validar nuestra implementación; **no se versionan aquí** (`external/` está en `.gitignore`).

| repo | commit pin | uso en este proyecto |
|---|---|---|
| [margheritaberte/Fibration_symmetries_cluster_synchronization](https://github.com/margheritaberte/Fibration_symmetries_cluster_synchronization) | `3c7ac20` | cross-check de `src/balanced_coloring.py` (coloreo balanceado) |
| [OsvaVelarde/FibrationSymm-GDL](https://github.com/OsvaVelarde/FibrationSymm-GDL) | `346b155` | setup de referencia del paper de Velarde et al. |

## Datos — `data/download.sh`

| dataset | fuente | uso |
|---|---|---|
| Redes de regulación génica (*E. coli*, levadura, *B. subtilis*) | [makselab/fibrationData](https://github.com/makselab/fibrationData) (`rawData.zip`) | sustrato real, H7.6 (`src/biodata.py`) |

## Modelos (se descargan solos vía HuggingFace `transformers`)

| modelo | uso |
|---|---|
| `distilbert-base-uncased`, `bert-base-uncased`, `gpt2` | atención real, H7.8 (`src/attention.py`) |

## Atribución y dependencias

- Donde **adaptamos** (no importamos) lógica de un repo de referencia, hay un comentario
  `# adaptado de <repo>@<commit>` en el código.
- Las librerías por **pip** (networkx, numpy, scipy, scikit-learn, pandas, matplotlib, torch,
  transformers) se usan vía import normal; ver `requirements*.txt`.
