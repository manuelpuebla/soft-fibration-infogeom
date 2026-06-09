#!/usr/bin/env bash
# Descarga las redes biológicas de Makse (NO se redistribuyen en este repo).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p makse
echo "Descargando redes de regulación génica de Makse (github.com/makselab/fibrationData)..."
curl -fsSL https://raw.githubusercontent.com/makselab/fibrationData/master/rawData.zip -o makse_rawData.zip
( cd makse && unzip -oq ../makse_rawData.zip )
echo "OK: data/makse/  (Ecoli.txt, full_yeast_TF-G.txt, B_subtilis_..., etc.)"
