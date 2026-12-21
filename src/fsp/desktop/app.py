from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from fsp.config import PROJECT_ROOT
from fsp.desktop.icon import ICON_PATH, generate_icon
from fsp.desktop.splash import build_splash_html
from fsp.desktop.win32 import (
    WINDOW_TITLE,
    SingleInstanceGuard,
    apply_window_chrome,
    focus_existing_window,
    set_app_user_model_id,
)

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 820
MIN_WIDTH = 960
MIN_HEIGHT = 640
MAX_LOG_BYTES = 1_048_576

STATE_PATH = PROJECT_ROOT / ".desktop_state.json"
LOG_PATH = PROJECT_ROOT / "logs" / "desktop.log"

_log_handle: Any = None


def _setup_logging(log_path: Path = LOG_PATH) -> Path:
    """Redirect stdout/stderr to a rotating UTF-8 log file when running under pythonw.exe."""
    global _log_handle
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists() and log_path.stat().st_size > MAX_LOG_BYTES:
        try:
            log_path.write_text("", encoding="utf-8")
        except OSError:
            pass

    if _log_handle is None:
        _log_handle = log_path.open("a", encoding="utf-8", buffering=1)

    if sys.stdout is None:
        sys.stdout = _log_handle
    if sys.stderr is None:
        sys.stderr = _log_handle
    return log_path


def _log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}\n"
    try:
        if _log_handle is not None:
            _log_handle.write(line)
            _log_handle.flush()
        elif sys.stderr is not None:
            sys.stderr.write(line)
            sys.stderr.flush()
    except Exception:
        pass


def find_free_port(host: str = "127.0.0.1") -> int:
    """Return an available ephemeral TCP port on loopback."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def load_window_state(path: Path = STATE_PATH) -> dict[str, int]:
    """Load and clamp persisted window geometry."""
    default = {"width": DEFAULT_WIDTH, "height": DEFAULT_HEIGHT}
    if not path.exists():
        return default
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return default
        width = max(MIN_WIDTH, int(raw.get("width", DEFAULT_WIDTH)))
        height = max(MIN_HEIGHT, int(raw.get("height", DEFAULT_HEIGHT)))
        state: dict[str, int] = {"width": width, "height": height}
        x = raw.get("x")
        y = raw.get("y")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if x >= -20 and y >= -20:
                state["x"] = int(x)
                state["y"] = int(y)
        return state
    except Exception:
        return default


def save_window_state(path: Path = STATE_PATH, state: dict[str, int] | None = None) -> None:
    """Persist clamped window geometry safely."""
    if not state:
        return
    try:
        payload: dict[str, int] = {
            "width": max(MIN_WIDTH, int(state.get("width", DEFAULT_WIDTH))),
            "height": max(MIN_HEIGHT, int(state.get("height", DEFAULT_HEIGHT))),
        }
        x = state.get("x")
        y = state.get("y")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if x >= -20 and y >= -20:
                payload["x"] = int(x)
                payload["y"] = int(y)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass


def _wait_for_port(host: str, port: int, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.25):
                return True
        except OSError:
            time.sleep(0.05)
    return False


def _safe_eval_js(window: Any, script: str) -> None:
    try:
        window.evaluate_js(script)
    except Exception:
        pass


def run_desktop() -> int:
    """Run Reach Studio as a single-instance native window owning its embedded server."""
    _setup_logging()

    guard = SingleInstanceGuard()
    if guard.already_running:
        _log("Existing instance detected; focusing window.")
        focus_existing_window(WINDOW_TITLE)
        guard.release()
        return 0

    set_app_user_model_id()

    if not ICON_PATH.exists():
        generate_icon(ICON_PATH)

    import uvicorn
    import webview

    from fsp.web.server import _get_bundle, app as fastapi_app, warmup_embedder

    host = "127.0.0.1"
    port = find_free_port(host)
    url = f"http://{host}:{port}/"

    config = uvicorn.Config(
        fastapi_app,
        host=host,
        port=port,
        log_config=None,
        access_log=False,
    )
    server = uvicorn.Server(config)

    server_thread: threading.Thread | None = None
    closing_flag = threading.Event()

    geom = load_window_state()
    window = webview.create_window(
        WINDOW_TITLE,
        html=build_splash_html(),
        width=geom["width"],
        height=geom["height"],
        x=geom.get("x"),
        y=geom.get("y"),
        min_size=(MIN_WIDTH, MIN_HEIGHT),
        background_color="#08080a",
    )

    def _capture_geometry() -> None:
        try:
            save_window_state(
                STATE_PATH,
                {
                    "x": int(window.x),
                    "y": int(window.y),
                    "width": int(window.width),
                    "height": int(window.height),
                },
            )
        except Exception:
            pass

    def _shutdown_server() -> None:
        if closing_flag.is_set():
            return
        closing_flag.set()
        _log("Window closing; shutting down embedded server.")
        server.should_exit = True
        if server_thread is not None and server_thread.is_alive():
            server_thread.join(timeout=2.0)

    def _on_closing() -> None:
        _capture_geometry()
        _shutdown_server()

    def _on_closed() -> None:
        _shutdown_server()

    window.events.closing += _on_closing
    window.events.closed += _on_closed

    def _apply_chrome_with_retry() -> None:
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and not closing_flag.is_set():
            if apply_window_chrome(WINDOW_TITLE, ICON_PATH):
                return
            time.sleep(0.05)

    def _startup_sequence(win: Any) -> None:
        nonlocal server_thread
        threading.Thread(target=_apply_chrome_with_retry, daemon=True).start()

        try:
            _log(f"Starting embedded uvicorn on {host}:{port}")
            server_thread = threading.Thread(target=server.run, daemon=True, name="fsp-uvicorn")
            server_thread.start()

            if not _wait_for_port(host, port, timeout=15.0):
                raise TimeoutError(f"Сервер не ответил на порту {port}")

            if closing_flag.is_set():
                return

            _safe_eval_js(win, "window.__setStatus('Загрузка модели')")
            _log("Loading model bundle...")
            bundle = _get_bundle()

            if closing_flag.is_set():
                return

            _safe_eval_js(win, "window.__setStatus('Прогрев анализатора текста')")
            _log("Warming up embedding model...")
            warmup_embedder(bundle)

            if closing_flag.is_set():
                return

            _log("Warm-up complete; opening studio UI.")
            _safe_eval_js(win, "window.__finish()")
            time.sleep(0.14)
            win.load_url(url)
        except Exception as exc:
            _log(f"Startup failed: {exc}\n{traceback.format_exc()}")
            short_msg = str(exc).replace("\\", "/").replace("'", "")[:140]
            _safe_eval_js(win, f"window.__setError('Ошибка запуска: {short_msg}')")

    try:
        webview.start(_startup_sequence, window, gui="edgechromium")
    finally:
        _shutdown_server()
        guard.release()
        _log("Reach Studio exited cleanly.")

    # Ensure ONNX Runtime / fastembed native worker threads cannot leave a ghost pythonw.exe.
    os._exit(0)
