import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")          # no display needed
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
