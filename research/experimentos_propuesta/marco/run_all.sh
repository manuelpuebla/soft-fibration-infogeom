#!/bin/zsh
# Reproduce los pilotos E1 y E3-lite (ver INFORME.md §6). NO correr dos trabajos de GPU (MPS) a la vez:
# con dos procesos MPS concurrentes Metal abortó con un error interno.
# Modelos -> caché de HF (~8 GB); texto, divergencias y temporales -> $MARCO_DATA (por defecto ~/.cache/gdl_info_marco).
# Tiempos medidos en una M1 de 16 GB con la GPU compartida con otros dos pilotos y la máquina en swap.
set -e
PY=${PY:-/private/tmp/claude-501/s/407049703035/scratchpad/venv_np2/bin/python}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$(dirname "$0")"
$PY download_models.py                       # una vez
$PY e3_lite.py --check                       # forward propio == HF (dif. máx. ~3e-4 en log-prob)
$PY e3_lite.py --phase iso   --nwin 4        # 201 s
$PY e3_lite.py --phase combo --nwin 4        # 2247 s
$PY e3_lite.py --phase mip   --nwin 4        # 496 s
$PY e3_mip_extra.py --nwin 4                 # 38 s: reglas dhp y kl_int
$PY e3_holdout.py                            # 143 s: re-mide las selecciones en las ventanas 4-7
$PY e3_analysis.py > e3_analysis.txt
$PY e1_pilot.py --nsc 5 --wpsc 4 --keep-tmp  # 2235 s; deja ~10 GB de log-probs en $MARCO_DATA/e1_tmp
$PY e1_validate.py                           # contra float64 en 12 posiciones x 300 pares
$PY e1_live_aitchison.py > e1_live_aitchison.txt   # ~35 min de CPU
rm -f ${MARCO_DATA:-$HOME/.cache/gdl_info_marco}/e1_tmp/lp_*.bin
$PY e1_analysis.py > e1_analysis.txt         # 34 s
