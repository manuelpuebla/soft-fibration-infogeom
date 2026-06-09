import sys
from pathlib import Path

# make src/ importable in tests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
