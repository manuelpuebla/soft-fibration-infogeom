"""rep_script.py -- ejecuta un script del piloto (sin modificarlo) con salida redirigida.
Uso: python rep_script.py run_grad.py salida.txt"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path.insert(0, SRC)
script, out = sys.argv[1], sys.argv[2]
sys.argv = [script, out] + sys.argv[3:]
runpy.run_path(os.path.join(SRC, script), run_name="__main__")
