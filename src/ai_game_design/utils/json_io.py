"""json_io.py — Thin wrappers for safe JSON read/write."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def load_json_safe(path: Path, default: Any = None) -> Any:
    """Load JSON from *path*; return *default* on missing file or parse error."""
    if not path.exists():
        return default if default is not None else {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("JSON load failed for %s: %s", path, exc)
        return default if default is not None else {}


def save_json(path: Path, data: Any) -> None:
    """Write *data* as pretty-printed JSON to *path* (creates parent dirs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
