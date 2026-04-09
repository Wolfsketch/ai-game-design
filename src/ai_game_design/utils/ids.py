"""ids.py — ID generation and filename utilities."""
from __future__ import annotations

import re
import time
import uuid
from pathlib import Path


def short_id() -> str:
    """Return a 6-char hex fragment (collision-safe for project scale)."""
    return uuid.uuid4().hex[:6]


def safe_filename(name: str) -> str:
    """Return a filesystem-safe version of *name* (alphanumeric + -_. only)."""
    name = name.strip()
    name = re.sub(r"[^\w.\-]", "_", name)
    name = re.sub(r"_+", "_", name)
    return name[:200]


def timestamped_stem(prefix: str = "") -> str:
    """Return a unique stem like ``manifest_20260409_123456_1712668516000``."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    millis = int(time.time() * 1000)
    parts = [p for p in [prefix, stamp, str(millis)] if p]
    return "_".join(parts)


def unique_path(directory: Path, filename: str) -> Path:
    """Return a non-colliding path under *directory*, appending _2, _3… to the stem."""
    target = directory / filename
    if not target.exists():
        return target
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 2
    while True:
        candidate = directory / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def new_asset_id(category: str, stem: str) -> str:
    return f"{category}_{safe_filename(stem[:30])}_{short_id()}"


def new_transform_id() -> str:
    return f"tx_{time.strftime('%Y%m%d_%H%M%S')}_{short_id()}"


def new_tile_id() -> str:
    return f"tile_{time.strftime('%Y%m%d_%H%M%S')}_{short_id()}"


def new_job_id() -> str:
    return f"job_{time.strftime('%Y%m%d_%H%M%S')}_{short_id()}"
