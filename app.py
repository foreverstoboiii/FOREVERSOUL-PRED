"""Root entrypoint for Hugging Face Spaces / Streamlit Community Cloud."""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import fsp.app.streamlit_app  # noqa: F401, E402
