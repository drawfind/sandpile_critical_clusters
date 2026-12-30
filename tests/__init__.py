"""Test package; importing it makes `sandpile` and the scripts importable."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
