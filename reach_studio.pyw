"""Windowless desktop launcher for Reach Studio."""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from fsp.desktop.app import run_desktop  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_desktop())
