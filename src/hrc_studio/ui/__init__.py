"""Optional native desktop application; headless CLI does not import Qt."""
from __future__ import annotations

import sys
from pathlib import Path


def launch(config_path: str | Path) -> int:
    try:
        from .window import run_application
    except ImportError as exc:
        print(f"Desktop dependencies unavailable: {exc}. Install the pinned desktop runtime.", file=sys.stderr)
        return 2
    return run_application(config_path)
