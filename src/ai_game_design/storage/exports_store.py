"""storage/exports_store.py — Export manifests and training-set copy helpers."""
from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ai_game_design.paths import (
    DATA_DIR, ASSETS_DIR, TILE_PROJECTS_DIR,
    EXPORTS_DIR, TRAINING_GOOD_DIR, TRAINING_BAD_DIR,
)
from ai_game_design.utils.ids import timestamped_stem
from ai_game_design.utils.json_io import load_json_safe, save_json


def copy_to_training(src_path: Path, label: str) -> str:
    """Copy a file to training_good/ or training_bad/.  Returns relative dest path."""
    if label not in ("good", "bad"):
        raise ValueError(f"label must be 'good' or 'bad', got {label!r}")
    dest_dir = TRAINING_GOOD_DIR if label == "good" else TRAINING_BAD_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src_path.name
    shutil.copy2(str(src_path), str(dest))
    return str(dest.relative_to(DATA_DIR))


def build_export_manifest(
    label: Optional[str] = None,
    min_rating: int = 0,
    tags_filter: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Scan tile_projects + assets to build an export manifest.

    Parameters
    ----------
    label:       "good" | "bad" | None → no filter
    min_rating:  minimum overall_score required
    tags_filter: if set, each item must have at least one of these tags

    Returns a manifest dict with ``items`` list and ``stats``.
    """
    items: List[Dict[str, Any]] = []
    tags_filter = tags_filter or []

    # ── Tile projects ──────────────────────────────────────────────────
    if TILE_PROJECTS_DIR.exists():
        for d in sorted(TILE_PROJECTS_DIR.iterdir()):
            if not d.is_dir():
                continue
            pf = d / "project.json"
            if not pf.exists():
                continue
            p = load_json_safe(pf, {})
            rating = p.get("rating") or p.get("scores", {}).get("overall_score", 0) or 0
            if rating < min_rating:
                continue
            tags = p.get("tags", [])
            if tags_filter and not any(t in tags for t in tags_filter):
                continue
            quick_label = p.get("quick_label", "")
            if label == "good" and quick_label not in ("good", "almost_good"):
                continue
            if label == "bad" and quick_label not in ("bad", "almost_bad"):
                continue
            selected = p.get("selected_variant") or (p["variants"][0] if p.get("variants") else None)
            if not selected:
                continue
            img_path = d / "variants" / selected
            if not img_path.exists():
                continue
            items.append({
                "type":        "tile",
                "tile_id":     p["tile_id"],
                "path":        str(img_path.relative_to(DATA_DIR)),
                "label":       quick_label,
                "rating":      rating,
                "tags":        tags,
                "archetype_id": p.get("archetype_id"),
            })

    # ── Asset transform approved variants ─────────────────────────────
    if ASSETS_DIR.exists():
        for cat_dir in ASSETS_DIR.iterdir():
            if not cat_dir.is_dir():
                continue
            for asset_dir in cat_dir.iterdir():
                if not asset_dir.is_dir():
                    continue
                for t_dir in (asset_dir / "transformed").glob("*/"):
                    tf = t_dir / "transform.json"
                    if not tf.exists():
                        continue
                    rec = load_json_safe(tf, {})
                    for v in rec.get("variants", []):
                        if not v.get("approved"):
                            continue
                        rating = v.get("scores", {}).get("overall_score", 0) or 0
                        if rating < min_rating:
                            continue
                        vtags = v.get("export_tags", [])
                        if tags_filter and not any(t in vtags for t in tags_filter):
                            continue
                        img_path = DATA_DIR / v["path"]
                        if not img_path.exists():
                            continue
                        items.append({
                            "type":         "transform",
                            "asset_id":     rec.get("asset_id"),
                            "transform_id": rec.get("transform_id"),
                            "variant_index": v["variant_index"],
                            "path":         v["path"],
                            "label":        v.get("quick_label", ""),
                            "rating":       rating,
                            "tags":         vtags,
                        })

    stats: Dict[str, Any] = {
        "total_items":  len(items),
        "tile_items":   sum(1 for i in items if i["type"] == "tile"),
        "asset_items":  sum(1 for i in items if i["type"] == "transform"),
        "exported_at":  time.time(),
    }

    return {
        "version":     "1",
        "label_filter": label,
        "min_rating":   min_rating,
        "tags_filter":  tags_filter,
        "stats":        stats,
        "items":        items,
    }


def save_export_manifest(manifest: Dict[str, Any], name_stem: Optional[str] = None) -> Path:
    """Write manifest JSON to exports/ and return the path."""
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = name_stem or f"export_{timestamped_stem()}"
    path = EXPORTS_DIR / f"{stem}.json"
    save_json(path, manifest)
    return path


def _count_assets(status_filter: Optional[tuple] = None) -> int:
    """Count asset metadata.json files, optionally filtered by status."""
    if not ASSETS_DIR.exists():
        return 0
    count = 0
    for meta_path in ASSETS_DIR.glob("*/*/metadata.json"):
        if status_filter is None:
            count += 1
        else:
            m = load_json_safe(meta_path, {})
            if m.get("status") in status_filter:
                count += 1
    return count


def get_dataset_stats() -> Dict[str, int]:
    """Headcount of training files, tile projects, and golden sets."""
    from ai_game_design.paths import (
        TILE_PROJECTS_DIR, GOLDEN_TILES_DIR, GOLDEN_ASSETS_DIR,
    )
    from ai_game_design.utils.json_io import load_json_safe

    good_count = len(list(TRAINING_GOOD_DIR.glob("*.png"))) if TRAINING_GOOD_DIR.exists() else 0
    bad_count  = len(list(TRAINING_BAD_DIR.glob("*.png")))  if TRAINING_BAD_DIR.exists() else 0

    total_projects = rated = approved = lora_candidates = 0
    if TILE_PROJECTS_DIR.exists():
        for d in TILE_PROJECTS_DIR.iterdir():
            pj = d / "project.json"
            if not (d.is_dir() and pj.exists()):
                continue
            p = load_json_safe(pj, {})
            if not p:
                continue
            total_projects += 1
            if p.get("rating") is not None:
                rated += 1
            if p.get("status") in ("approved", "exported"):
                approved += 1
            ef = p.get("export_flags", {})
            if ef.get("include_in_lora") or ef.get("lora_approved"):
                lora_candidates += 1

    golden_tiles  = len(list(GOLDEN_TILES_DIR.glob("*.png")))  if GOLDEN_TILES_DIR.exists() else 0
    golden_assets = len(list(GOLDEN_ASSETS_DIR.glob("*.png"))) if GOLDEN_ASSETS_DIR.exists() else 0

    return {
        # legacy keys
        "good":  good_count,
        "bad":   bad_count,
        "total": good_count + bad_count,
        # tile project counts
        "total_projects":  total_projects,
        "rated":           rated,
        "approved":        approved,
        "lora_candidates": lora_candidates,
        # training files
        "training_good": good_count,
        "training_bad":  bad_count,
        # golden sets
        "golden_tiles":  golden_tiles,
        "golden_assets": golden_assets,
        # asset counts (legacy smoke-test keys)
        "total_assets":    _count_assets(),
        "approved_assets": _count_assets(status_filter=("approved", "transformed", "golden")),
    }
