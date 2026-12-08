"""Re-corre analyze.py del piloto SIN tocar results/: apunta RES a revision/repro_results (copia de runs.csv)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import analyze  # noqa: E402
analyze.RES = os.path.join(HERE, "repro_results")
analyze.main()
