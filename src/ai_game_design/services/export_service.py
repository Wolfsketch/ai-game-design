"""services/export_service.py — Build and save dataset export manifests.

Provides higher-level helpers that combine storage/exports_store with
training job orchestration.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from ai_game_design.paths import DATA_DIR, EXPORTS_DIR
from ai_game_design.storage.exports_store import (
    build_export_manifest,
    save_export_manifest,
    get_dataset_stats,
)
from ai_game_design.utils.ids import timestamped_stem
from ai_game_design.utils.json_io import save_json

log = logging.getLogger(__name__)


def export_transform_dataset(
    output_dir: Optional[Path] = None,
    min_rating: int = 60,
    require_approved: bool = True,
    label: Optional[str] = None,
    name_stem: Optional[str] = None,
) -> Path:
    """Build a transform-only manifest and write it to exports/ (or output_dir).

    Returns the manifest path.
    """
    manifest = build_export_manifest(
        label=label,
        min_rating=min_rating,
        tags_filter=["approved_asset_variant", "lora_candidate", "export_ready"]
        if require_approved else None,
    )
    # Keep only transform-type items
    manifest["items"] = [i for i in manifest["items"] if i["type"] == "transform"]
    manifest["stats"]["total_items"] = len(manifest["items"])

    stem = name_stem or f"transform_export_{timestamped_stem()}"
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{stem}.json"
        save_json(out_path, manifest)
        return out_path
    return save_export_manifest(manifest, stem)


def export_tile_dataset(
    output_dir: Optional[Path] = None,
    min_rating: int = 60,
    label: Optional[str] = None,
    name_stem: Optional[str] = None,
) -> Path:
    """Build a tile-only manifest and write it to exports/.

    Returns the manifest path.
    """
    manifest = build_export_manifest(label=label, min_rating=min_rating)
    manifest["items"] = [i for i in manifest["items"] if i["type"] == "tile"]
    manifest["stats"]["total_items"] = len(manifest["items"])

    stem = name_stem or f"tile_export_{timestamped_stem()}"
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{stem}.json"
        save_json(out_path, manifest)
        return out_path
    return save_export_manifest(manifest, stem)


def export_lora_dataset(
    output_dir: Path,
    min_rating: int = 70,
    captions: bool = True,
) -> Dict[str, Any]:
    """Copy approved transform variants to output_dir as a LoRA training set.

    output_dir/
        images/
            {asset_id}_{variant_index}.png
            {asset_id}_{variant_index}.txt   ← caption if captions=True
        manifest.json

    Returns a summary dict.
    """
    manifest = build_export_manifest(
        min_rating=min_rating,
        tags_filter=["lora_candidate", "approved_asset_variant"],
    )
    items = [i for i in manifest["items"] if i["type"] == "transform"]

    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for item in items:
        src = DATA_DIR / item["path"]
        if not src.exists():
            continue
        stem      = f"{item.get('asset_id', 'asset')}_{item['variant_index']:03d}"
        dst       = images_dir / f"{stem}.png"
        shutil.copy2(str(src), str(dst))
        if captions:
            (images_dir / f"{stem}.txt").write_text(
                item.get("prompt", "game asset, post-apocalyptic style"), encoding="utf-8"
            )
        copied += 1

    summary = {"copied": copied, "output_dir": str(output_dir), "manifest_items": len(items)}
    save_json(output_dir / "manifest.json", {**manifest, "items": items})
    return summary


def export_classifier_labels(output_dir: Path, min_rating: int = 0) -> Dict[str, Any]:
    """Write good/ and bad/ directories for a binary image classifier.

    Returns a summary dict.
    """
    good_dir = output_dir / "good"
    bad_dir  = output_dir / "bad"
    good_dir.mkdir(parents=True, exist_ok=True)
    bad_dir.mkdir(parents=True, exist_ok=True)

    good_manifest = build_export_manifest(label="good", min_rating=min_rating)
    bad_manifest  = build_export_manifest(label="bad",  min_rating=min_rating)

    copied = {"good": 0, "bad": 0}
    for item in good_manifest["items"]:
        src = DATA_DIR / item["path"]
        if src.exists():
            shutil.copy2(str(src), str(good_dir / src.name))
            copied["good"] += 1
    for item in bad_manifest["items"]:
        src = DATA_DIR / item["path"]
        if src.exists():
            shutil.copy2(str(src), str(bad_dir / src.name))
            copied["bad"] += 1

    return {"good_copied": copied["good"], "bad_copied": copied["bad"],
            "output_dir": str(output_dir)}
