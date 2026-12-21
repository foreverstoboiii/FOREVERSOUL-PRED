from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reach Studio desktop shell")
    parser.add_argument(
        "--install-shortcut",
        action="store_true",
        help="Generate the Reach Studio icon and create a Desktop shortcut.",
    )
    args = parser.parse_args(argv)

    if args.install_shortcut:
        from fsp.desktop.shortcut import create_desktop_shortcut

        path = create_desktop_shortcut()
        print(f"Shortcut created: {path}")
        return 0

    from fsp.desktop.app import run_desktop

    return run_desktop()


if __name__ == "__main__":
    raise SystemExit(main())
