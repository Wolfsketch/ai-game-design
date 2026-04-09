"""storage/transforms_store.py — Transform run CRUD.

Each transform run is stored as:
    assets/{category}/{asset_id}/transformed/{transform_id}/
        transform.json    ← TransformRecord.to_dict()
        variants/         ← variant_000.png, variant_001.png, …
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ai_game_design.paths import DATA_DIR, ASSETS_DIR
from ai_game_design.utils.ids import new_transform_id
from ai_game_design.utils.json_io import load_json_safe, save_json
from ai_game_design.schemas.transforms import (
    TransformRecord,
    TransformVariant,
    default_transform_scores,
)


# ── Path helpers ───────────────────────────────────────────────────────────

def _asset_dir(category: str, asset_id: str) -> Path:
    return ASSETS_DIR / category / asset_id

def _transform_run_dir(category: str, asset_id: str, transform_id: str) -> Path:
    return _asset_dir(category, asset_id) / "transformed" / transform_id


# ── Create ─────────────────────────────────────────────────────────────────

def create_transform_record(
    asset_id: str,
    category: str,
    prompt: str,
    negative_prompt: str,
    target_style: str,
    target_view: str,
    preset_id: str,
    strength: float,
    steps: int,
    guidance: float,
    num_variants_requested: int,
    backend_name: str = "sd15_img2img",
    backend_params_used: Optional[Dict[str, Any]] = None,
) -> str:
    """Create a transform run folder + transform.json.  Returns transform_id."""
    transform_id = new_transform_id()
    t_dir = _transform_run_dir(category, asset_id, transform_id)
    t_dir.mkdir(parents=True, exist_ok=True)
    (t_dir / "variants").mkdir(exist_ok=True)

    record = TransformRecord(
        transform_id           = transform_id,
        asset_id               = asset_id,
        category               = category,
        prompt                 = prompt,
        negative_prompt        = negative_prompt,
        target_style           = target_style,
        target_view            = target_view,
        preset_id              = preset_id,
        strength               = strength,
        steps                  = steps,
        guidance               = guidance,
        num_variants_requested = num_variants_requested,
        backend_name           = backend_name,
        backend_params_used    = backend_params_used or {},
    )
    save_json(t_dir / "transform.json", record.to_dict())
    return transform_id


def save_transform_variant(
    asset_id: str,
    category: str,
    transform_id: str,
    variant_index: int,
    image_bytes: bytes,
    backend_name: Optional[str] = None,
    backend_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write a variant PNG; append its entry to transform.json.  Returns variant dict."""
    t_dir    = _transform_run_dir(category, asset_id, transform_id)
    filename = f"variant_{variant_index:03d}.png"
    var_path = t_dir / "variants" / filename
    var_path.write_bytes(image_bytes)

    variant = TransformVariant(
        variant_index  = variant_index,
        filename       = filename,
        path           = str(var_path.relative_to(DATA_DIR)),
        backend_name   = backend_name,
        backend_params = backend_params or {},
    )

    record = load_transform_record(asset_id, category, transform_id)
    record.setdefault("variants", []).append(variant.to_dict())
    record["updated_timestamp"] = time.time()
    save_json(t_dir / "transform.json", record)
    return variant.to_dict()


# ── Read ───────────────────────────────────────────────────────────────────

def load_transform_record(asset_id: str, category: str, transform_id: str) -> Dict[str, Any]:
    path = _transform_run_dir(category, asset_id, transform_id) / "transform.json"
    return load_json_safe(path, {})


def list_transform_records(asset_id: str, category: str) -> List[Dict[str, Any]]:
    """Return all transform records for an asset, newest first."""
    t_base = _asset_dir(category, asset_id) / "transformed"
    if not t_base.exists():
        return []
    records = []
    for t_dir in sorted(t_base.iterdir(), reverse=True):
        if t_dir.is_dir() and (t_dir / "transform.json").exists():
            rec = load_json_safe(t_dir / "transform.json", {})
            if rec:
                records.append(rec)
    return records


# ── Update ─────────────────────────────────────────────────────────────────

def save_transform_record(
    asset_id: str, category: str, transform_id: str, record: Dict[str, Any]
) -> None:
    record["updated_timestamp"] = time.time()
    save_json(_transform_run_dir(category, asset_id, transform_id) / "transform.json", record)


def update_variant_review(
    asset_id: str,
    category: str,
    transform_id: str,
    variant_index: int,
    scores: Dict[str, int],
    quick_label: str,
    reason_tags: List[str],
    notes: str,
    export_tags: List[str],
) -> None:
    record = load_transform_record(asset_id, category, transform_id)
    for v in record.get("variants", []):
        if v["variant_index"] == variant_index:
            v["scores"]        = scores
            v["quick_label"]   = quick_label
            v["reason_tags"]   = reason_tags
            v["notes"]         = notes
            v["export_tags"]   = export_tags
            v["review_status"] = "reviewed"
            break
    save_transform_record(asset_id, category, transform_id, record)


def approve_transform_variant(
    asset_id: str, category: str, transform_id: str, variant_index: int
) -> None:
    record = load_transform_record(asset_id, category, transform_id)
    for v in record.get("variants", []):
        if v["variant_index"] == variant_index:
            v["approved"]       = True
            v["review_status"]  = "approved"
        else:
            v["approved"] = False   # only one approved per run
    record["review_status"]          = "approved"
    record["approved_variant_index"] = variant_index
    save_transform_record(asset_id, category, transform_id, record)


def reject_transform_variant(
    asset_id: str, category: str, transform_id: str, variant_index: int
) -> None:
    record = load_transform_record(asset_id, category, transform_id)
    for v in record.get("variants", []):
        if v["variant_index"] == variant_index:
            v["review_status"] = "rejected"
            v["approved"]      = False
            break
    save_transform_record(asset_id, category, transform_id, record)


def archive_transform_variant(
    asset_id: str, category: str, transform_id: str
) -> None:
    record = load_transform_record(asset_id, category, transform_id)
    record["review_status"] = "archived"
    save_transform_record(asset_id, category, transform_id, record)
