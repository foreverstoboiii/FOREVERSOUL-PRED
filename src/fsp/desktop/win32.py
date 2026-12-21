from __future__ import annotations

import ctypes
import sys
from pathlib import Path

WINDOW_TITLE = "Reach Studio"
MUTEX_NAME = "Local\\ReachStudio_SingleInstance_v1"
APP_USER_MODEL_ID = "ReachStudio.Desktop.1"

_IS_WINDOWS = sys.platform == "win32"

_ERROR_ALREADY_EXISTS = 183
_SW_SHOW = 5
_SW_RESTORE = 9
_HWND_TOPMOST = -1
_HWND_NOTOPMOST = -2
_SWP_NOMOVE = 0x0002
_SWP_NOSIZE = 0x0001
_SWP_SHOWWINDOW = 0x0040
_IMAGE_ICON = 1
_LR_LOADFROMFILE = 0x0010
_WM_SETICON = 0x0080
_ICON_SMALL = 0
_ICON_BIG = 1
_DWMWA_USE_IMMERSIVE_DARK_MODE = 20
_DWMWA_USE_IMMERSIVE_DARK_MODE_LEGACY = 19


class SingleInstanceGuard:
    """Windows named mutex guard ensuring only one Reach Studio instance runs."""

    def __init__(self, mutex_name: str = MUTEX_NAME) -> None:
        self.mutex_name = mutex_name
        self._handle: int | None = None
        self.already_running = False

        if not _IS_WINDOWS:
            return

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.CreateMutexW(None, False, self.mutex_name)
        last_error = kernel32.GetLastError()
        if handle:
            self._handle = int(handle)
        if last_error == _ERROR_ALREADY_EXISTS:
            self.already_running = True

    def release(self) -> None:
        if not _IS_WINDOWS or not self._handle:
            return
        try:
            ctypes.windll.kernel32.CloseHandle(self._handle)
        finally:
            self._handle = None

    def __enter__(self) -> "SingleInstanceGuard":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()


def set_app_user_model_id(app_id: str = APP_USER_MODEL_ID) -> None:
    """Assign explicit AppUserModelID so Windows taskbar binds the custom app icon."""
    if not _IS_WINDOWS:
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


def focus_existing_window(title: str = WINDOW_TITLE) -> bool:
    """Restore and bring an already-running Reach Studio window to the foreground."""
    if not _IS_WINDOWS:
        return False
    user32 = ctypes.windll.user32
    hwnd = user32.FindWindowW(None, title)
    if not hwnd:
        return False

    cmd = _SW_RESTORE if user32.IsIconic(hwnd) else _SW_SHOW
    user32.ShowWindow(hwnd, cmd)
    user32.BringWindowToTop(hwnd)
    user32.SetForegroundWindow(hwnd)
    # Brief topmost nudge reliably bypasses Windows foreground lock from a launcher click.
    user32.SetWindowPos(
        hwnd,
        _HWND_TOPMOST,
        0,
        0,
        0,
        0,
        _SWP_NOMOVE | _SWP_NOSIZE | _SWP_SHOWWINDOW,
    )
    user32.SetWindowPos(
        hwnd,
        _HWND_NOTOPMOST,
        0,
        0,
        0,
        0,
        _SWP_NOMOVE | _SWP_NOSIZE | _SWP_SHOWWINDOW,
    )
    return True


def apply_window_chrome(title: str = WINDOW_TITLE, icon_path: Path | None = None) -> bool:
    """Enable Windows dark titlebar and bind custom small/big icons to the window."""
    if not _IS_WINDOWS:
        return False

    user32 = ctypes.windll.user32
    hwnd = user32.FindWindowW(None, title)
    if not hwnd:
        return False

    # Native dark titlebar (Windows 11 / 10 20H1+, fallback to legacy attr 19).
    try:
        dwmapi = ctypes.windll.dwmapi
        enabled = ctypes.c_int(1)
        res = dwmapi.DwmSetWindowAttribute(
            hwnd,
            _DWMWA_USE_IMMERSIVE_DARK_MODE,
            ctypes.byref(enabled),
            ctypes.sizeof(enabled),
        )
        if res != 0:
            dwmapi.DwmSetWindowAttribute(
                hwnd,
                _DWMWA_USE_IMMERSIVE_DARK_MODE_LEGACY,
                ctypes.byref(enabled),
                ctypes.sizeof(enabled),
            )
    except Exception:
        pass

    # Explicit window + taskbar icons (WM_SETICON).
    if icon_path is not None and Path(icon_path).exists():
        path_str = str(Path(icon_path).resolve())
        try:
            h_big = user32.LoadImageW(None, path_str, _IMAGE_ICON, 32, 32, _LR_LOADFROMFILE)
            h_small = user32.LoadImageW(None, path_str, _IMAGE_ICON, 16, 16, _LR_LOADFROMFILE)
            if h_big:
                user32.SendMessageW(hwnd, _WM_SETICON, _ICON_BIG, h_big)
            if h_small:
                user32.SendMessageW(hwnd, _WM_SETICON, _ICON_SMALL, h_small)
        except Exception:
            pass

    return True
