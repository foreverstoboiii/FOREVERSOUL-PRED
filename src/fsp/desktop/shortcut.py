from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fsp.config import PROJECT_ROOT
from fsp.desktop.icon import ICON_PATH, generate_icon


def _resolve_pythonw() -> Path:
    venv_pythonw = PROJECT_ROOT / ".venv" / "Scripts" / "pythonw.exe"
    if venv_pythonw.exists():
        return venv_pythonw
    exe = Path(sys.executable)
    sibling = exe.with_name("pythonw.exe")
    return sibling if sibling.exists() else exe


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def create_desktop_shortcut(shortcut_name: str = "Reach Studio.lnk") -> Path:
    """Generate the app icon and create a Windows Desktop shortcut launching Reach Studio silently."""
    icon_file = generate_icon(ICON_PATH)
    pythonw = _resolve_pythonw()
    launcher = PROJECT_ROOT / "reach_studio.pyw"

    launcher_arg = f'"{launcher}"'
    icon_arg = f"{icon_file},0"

    script = "\n".join(
        [
            "$desktop = [Environment]::GetFolderPath('Desktop')",
            f"$lnkPath = Join-Path $desktop {_ps_quote(shortcut_name)}",
            "$ws = New-Object -ComObject WScript.Shell",
            "$sc = $ws.CreateShortcut($lnkPath)",
            f"$sc.TargetPath = {_ps_quote(str(pythonw))}",
            f"$sc.Arguments = {_ps_quote(launcher_arg)}",
            f"$sc.WorkingDirectory = {_ps_quote(str(PROJECT_ROOT))}",
            f"$sc.IconLocation = {_ps_quote(icon_arg)}",
            "$sc.Description = 'Reach Studio'",
            "$sc.Save()",
            "Write-Output $lnkPath",
        ]
    )

    proc = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        check=True,
        capture_output=True,
        text=True,
    )
    out = proc.stdout.strip().splitlines()[-1]
    return Path(out)
