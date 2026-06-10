#!/usr/bin/env bash
# Reproduce los experimentos. NÚCLEO (sintético) sin descargas; sustrato real opcional.
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1. Entorno =="
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -r requirements.txt

echo "== 2. Puerta de correctitud (infra, 83 tests) =="
pytest tests/ -q

echo "== 3. Experimentos NÚCLEO (sintéticos, sin descargas) =="
for s in run_main run_duality run_alpha run_phase run_real_multinoise run_kepsilon run_ot run_otbary run_topo run_sync run_eps_noise; do
  echo "--- src/$s.py ---"
  python "src/$s.py"
done

cat <<'EOF'

== Núcleo listo. Para el SUSTRATO REAL: ==
  bash data/download.sh                   # redes biológicas (H7.6)
  pip install -r requirements-llm.txt     # torch + transformers (H7.8)
  python src/run_bio.py  && python src/run_bio2.py
  python src/run_attn.py && python src/run_attn_beta_null.py
  python src/run_attn2.py && python src/run_attn3.py
  python src/run_attn_prune.py && python src/run_attn_down.py
EOF
