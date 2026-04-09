"""storage/assets_store.py — Asset library CRUD.

Manages the assets/ sub-tree under DATA_DIR.  Every asset is stored as:
    assets/{category}/{asset_id}/
        source.{ext}      ← original upload bytes
        normalized/       ← 512×512 PNG after normalization
        transformed/      ← img2img result PNGs (flat, not per-run)
        previews/
        metadata.json     ← AssetMetadata.to_dict()
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ai_game_design.paths import DATA_DIR, ASSETS_DIR, GOLDEN_ASSETS_DIR
from ai_game_design.utils.ids import new_asset_id, short_id, safe_filename
from ai_game_design.utils.json_io import load_json_safe, save_json
from ai_game_design.utils.images import normalize_asset_image
from ai_game_design.schemas.assets import AssetMetadata


# ── Path helpers ───────────────────────────────────────────────────────────

def _asset_dir(category: str, asset_id: str) -> Path:
    return ASSETS_DIR / category / asset_id

def _asset_meta_path(category: str, asset_id: str) -> Path:
    return _asset_dir(category, asset_id) / "metadata.json"


# ── Create ─────────────────────────────────────────────────────────────────

def save_asset(
    file_bytes: bytes,
    original_name: str,
    category: str,
    tags: List[str],
    style_notes: str,
    scale_hint: str = "small_prop",
    allowed_archetypes: Optional[List[str]] = None,
    allowed_tile_roles: Optional[List[str]] = None,
    run_normalization: bool = True,
) -> str:
    """Save an uploaded asset into a per-asset subfolder.  Returns asset_id."""
    stem   = safe_filename(Path(original_name).stem)
    suffix = Path(original_name).suffix.lower()
    asset_id = new_asset_id(category, stem)

    asset_dir = _asset_dir(category, asset_id)
    asset_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("transformed", "approved", "rejected", "previews", "normalized"):
        (asset_dir / sub).mkdir(exist_ok=True)

    source_path = asset_dir / ("source" + suffix)
    source_path.write_bytes(file_bytes)

    norm_info: Dict[str, Any] = {"normalized": False}
    norm_rel: Optional[str] = None
    if run_normalization:
        norm_bytes, norm_info = normalize_asset_image(file_bytes)
        norm_path = asset_dir / "normalized" / "normalized.png"
        norm_path.write_bytes(norm_bytes)
        norm_rel = str(norm_path.relative_to(DATA_DIR))

    meta = AssetMetadata(
        asset_id               = asset_id,
        display_name           = stem.replace("_", " ").title(),
        category               = category,
        original_filename      = original_name,
        safe_stem              = stem,
        source_path            = str(source_path.relative_to(DATA_DIR)),
        normalized_source_path = norm_rel,
        normalization_info     = norm_info,
        tags                   = tags,
        style_notes            = style_notes,
        scale_hint             = scale_hint,
        allowed_archetypes     = allowed_archetypes or [],
        allowed_tile_roles     = allowed_tile_roles or ["any"],
    )
    save_json(_asset_meta_path(category, asset_id), meta.to_dict())
    return asset_id


# ── Read ───────────────────────────────────────────────────────────────────

def load_asset_metadata(asset_id: str, category: str) -> Dict[str, Any]:
    """Return the raw metadata dict (compatible with tile_data.py callers)."""
    return load_json_safe(_asset_meta_path(category, asset_id), {})


def load_asset(asset_id: str, category: str) -> Optional[AssetMetadata]:
    """Return a typed AssetMetadata object, or None if not found."""
    raw = load_asset_metadata(asset_id, category)
    return AssetMetadata.from_dict(raw) if raw else None


def list_asset_ids(category: Optional[str] = None) -> List[Tuple[str, str]]:
    """Return [(asset_id, category), …].

    Scans ASSETS_DIR.  If category is supplied, only returns that category.
    """
    results: List[Tuple[str, str]] = []
    if not ASSETS_DIR.exists():
        return results
    cats = [category] if category else [d.name for d in ASSETS_DIR.iterdir() if d.is_dir()]
    for cat in cats:
        cat_dir = ASSETS_DIR / cat
        if not cat_dir.is_dir():
            continue
        for asset_dir in sorted(cat_dir.iterdir()):
            if asset_dir.is_dir() and (asset_dir / "metadata.json").exists():
                results.append((asset_dir.name, cat))
    return results


def load_all_assets(category: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return all asset metadata dicts, optionally filtered by category."""
    assets = []
    for aid, cat in list_asset_ids(category):
        meta = load_asset_metadata(aid, cat)
        if meta:
            assets.append(meta)
    return assets


def get_asset_source_path(meta: Dict[str, Any]) -> Optional[Path]:
    """Resolve the source image path from a metadata dict."""
    rel = meta.get("normalized_source_path") or meta.get("source_path")
    if not rel:
        return None
    return DATA_DIR / rel


# ── Update ─────────────────────────────────────────────────────────────────

def add_transformed_to_asset(
    asset_id: str, category: str, image_bytes: bytes, style: str
) -> str:
    """Save a transformed variant; update metadata.  Returns relative path."""
    asset_dir = _asset_dir(category, asset_id)
    filename  = f"transformed_{style}_{short_id()}.png"
    out_path  = asset_dir / "transformed" / filename
    out_path.write_bytes(image_bytes)

    meta = load_asset_metadata(asset_id, category)
    relative = str(out_path.relative_to(DATA_DIR))
    if relative not in meta.get("transformed_paths", []):
        meta.setdefault("transformed_paths", []).append(relative)
    meta["updated_timestamp"] = time.time()
    if meta.get("status") == "raw":
        meta["status"] = "transformed"
    save_json(_asset_meta_path(category, asset_id), meta)
    return relative


def approve_asset(asset_id: str, category: str) -> None:
    meta = load_asset_metadata(asset_id, category)
    if not meta:
        return
    meta["status"]            = "approved"
    meta["updated_timestamp"] = time.time()
    save_json(_asset_meta_path(category, asset_id), meta)


def mark_asset_as_golden(asset_id: str, category: str) -> str:
    """Copy source image to golden/assets/.  Returns relative path or ''."""
    meta = load_asset_metadata(asset_id, category)
    src  = get_asset_source_path(meta)
    if not src or not src.exists():
        return ""
    GOLDEN_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    dst = GOLDEN_ASSETS_DIR / f"{asset_id}_{src.name}"
    dst.write_bytes(src.read_bytes())
    if "golden_reference" not in meta.get("tags", []):
        meta.setdefault("tags", []).append("golden_reference")
    meta["updated_timestamp"] = time.time()
    save_json(_asset_meta_path(category, asset_id), meta)
    return str(dst.relative_to(DATA_DIR))


def list_golden_assets() -> List[Dict[str, Any]]:
    return [m for m in load_all_assets() if "golden_reference" in m.get("tags", [])]
