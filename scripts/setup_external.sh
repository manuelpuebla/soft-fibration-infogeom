#!/usr/bin/env bash
# Clona los repos de referencia (cross-checks) a su commit exacto.
# NO se redistribuyen en este repo (external/ está en .gitignore). Ver THIRD_PARTY.md.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p external

clone() {  # url  dir  commit
  [ -d "external/$2/.git" ] || git clone "$1" "external/$2"
  git -C "external/$2" checkout -q "$3"
}

echo "Clonando repos de referencia..."
clone https://github.com/margheritaberte/Fibration_symmetries_cluster_synchronization.git berte-fibration 3c7ac20
clone https://github.com/OsvaVelarde/FibrationSymm-GDL.git FibrationSymm-GDL 346b155
echo "OK: external/  (cross-checks de balanced_coloring y setup de Velarde)"
