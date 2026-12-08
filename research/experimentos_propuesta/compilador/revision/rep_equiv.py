"""rep_equiv.py -- reproduce run_equiv.py (sin modificarlo) sobre un SUBCONJUNTO de leyes.
Uso: python rep_equiv.py salida.csv
Muta familias.FAMILIAS en memoria antes de ejecutar run_equiv.py con runpy."""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path.insert(0, SRC)
import torch  # noqa: E402

torch.set_num_threads(2)
import familias  # noqa: E402

KEEP = ["escalar (Mamba-2/SSD)", "DeltaNet beta en (0,2) (autovalores negativos)", "KDA (diag*Householder)",
        "DeltaProduct n_h=2", "DPLR (RWKV-7)", "rotacion+escalar (tipo Mamba-3)"]
for k in list(familias.FAMILIAS):
    if k not in KEEP:
        del familias.FAMILIAS[k]
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "rep_equiv.csv")
sys.argv = ["run_equiv.py", out]
runpy.run_path(os.path.join(SRC, "run_equiv.py"), run_name="__main__")
