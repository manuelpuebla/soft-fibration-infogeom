#!/bin/zsh
# Corre el piloto completo con dos trabajadores concurrentes (1 hilo cada uno = 2 hilos en total) sobre MPS.
# Cola dinamica en el orden: sinteticas -> LM chico -> barrido de LR -> LM grande. Reanudable.
PY=/private/tmp/claude-501/s/407049703035/scratchpad/venv_np2/bin/python
cd "$(dirname "$0")"
mkdir -p logs results
PLANS=${1:-syn,lmS,lr,lmL}
rm -f results/claims.txt results/claims.txt.lock  # reclamos de una corrida anterior
echo "== inicio $(date)"
OMP_NUM_THREADS=1 TORCH_THREADS=1 $PY train.py --worker $PLANS > logs/worker_a.log 2>&1 &
OMP_NUM_THREADS=1 TORCH_THREADS=1 $PY train.py --worker $PLANS > logs/worker_b.log 2>&1 &
wait
rm -f results/claims.txt results/claims.txt.lock
echo "== fin $(date)"
$PY program_costs.py > logs/program_costs.log 2>&1
$PY analyze.py > logs/analyze.log 2>&1
