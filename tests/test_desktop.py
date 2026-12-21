from __future__ import annotations

import uuid
from pathlib import Path

from PIL import Image

from fsp.desktop.app import (
    MIN_HEIGHT,
    MIN_WIDTH,
    find_free_port,
    load_window_state,
    save_window_state,
)
from fsp.desktop.icon import generate_icon
from fsp.desktop.splash import build_splash_html
from fsp.desktop.win32 import SingleInstanceGuard


def test_generate_icon_creates_multisize_ico(tmp_path: Path) -> None:
    out = tmp_path / "reach_studio.ico"
    result = generate_icon(out)
    assert result == out
    assert out.exists()
    assert out.stat().st_size > 1000

    with Image.open(out) as img:
        assert img.format == "ICO"
        sizes = img.info.get("sizes", set())
        assert (16, 16) in sizes
        assert (32, 32) in sizes
        assert (256, 256) in sizes


def test_single_instance_guard_blocks_second_copy() -> None:
    mutex_name = f"Local\\ReachStudio_Test_{uuid.uuid4().hex}"
    first = SingleInstanceGuard(mutex_name)
    try:
        assert first.already_running is False
        second = SingleInstanceGuard(mutex_name)
        try:
            assert second.already_running is True
        finally:
            second.release()
    finally:
        first.release()

    # After release, a new guard can acquire the mutex cleanly.
    third = SingleInstanceGuard(mutex_name)
    try:
        assert third.already_running is False
    finally:
        third.release()


def test_splash_html_matches_rules_and_hooks() -> None:
    html = build_splash_html()
    assert "Reach Studio" in html
    assert "__setStatus" in html
    assert "__setError" in html
    assert "__finish" in html
    assert "Запуск сервера" in html
    assert "v2.5" not in html
    assert "ML FILTER" not in html


def test_window_state_roundtrip_and_clamp(tmp_path: Path) -> None:
    state_file = tmp_path / "state.json"
    save_window_state(state_file, {"x": 120, "y": 80, "width": 1440, "height": 900})
    loaded = load_window_state(state_file)
    assert loaded == {"x": 120, "y": 80, "width": 1440, "height": 900}

    # Tiny / off-screen values get clamped or dropped safely.
    save_window_state(state_file, {"x": -500, "y": -500, "width": 200, "height": 150})
    clamped = load_window_state(state_file)
    assert clamped["width"] == MIN_WIDTH
    assert clamped["height"] == MIN_HEIGHT
    assert "x" not in clamped
    assert "y" not in clamped


def test_find_free_port_returns_valid_ephemeral_port() -> None:
    port = find_free_port()
    assert isinstance(port, int)
    assert port > 1024
