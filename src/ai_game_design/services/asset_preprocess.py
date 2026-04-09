"""services/asset_preprocess.py — Asset preprocessing service.

Thin wrapper around utils.images so callers don't need to import utils directly.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

from ai_game_design.utils.images import normalize_asset_image


def preprocess_asset(
    file_bytes: bytes,
    *,
    run_normalization: bool = True,
    canvas_size: int = 512,
    padding_fraction: float = 0.08,
) -> Tuple[bytes, Dict[str, Any]]:
    """Normalize *file_bytes* and return ``(result_bytes, info_dict)``.

    When *run_normalization* is False the original bytes are returned unchanged
    with ``{"normalized": False, "reason": "skipped"}`` as the info dict.
    """
    if not run_normalization:
        return file_bytes, {"normalized": False, "reason": "skipped"}
    return normalize_asset_image(
        file_bytes,
        canvas_size=canvas_size,
        padding_fraction=padding_fraction,
    )
