"""Root entrypoint for Hugging Face Spaces / Streamlit Community Cloud."""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from fsp.app.streamlit_app import main  # noqa: E402

main()
