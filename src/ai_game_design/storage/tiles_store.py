"""storage/tiles_store.py — Tile project CRUD.

Each project is stored as:
    tile_projects/{tile_id}/
        project.json      ← TileProject.to_dict()
        variants/         ← v001.png, v002.png, …
        refs/             ← reference assets used at generation time
        masks/
        exports/
        notes/
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ai_game_design.paths import DATA_DIR, TILE_PROJECTS_DIR, GOLDEN_TILES_DIR
from ai_game_design.utils.ids import timestamped_stem, short_id
from ai_game_design.utils.json_io import load_json_safe, save_json
from ai_game_design.schemas.tiles import (
    TileProject,
    default_composition,
    default_mask_data,
    default_export_flags,
    default_tile_scores,
)


# ── Path helpers ───────────────────────────────────────────────────────────

def tile_project_dir(tile_id: str) -> Path:
    return TILE_PROJECTS_DIR / tile_id

def _tile_project_json(tile_id: str) -> Path:
    return tile_project_dir(tile_id) / "project.json"

def _new_tile_id() -> str:
    return f"tile_{timestamped_stem()}_{short_id()}"

def _default_placement_slots() -> List[Dict[str, Any]]:
    return [
        {"slot_id": f"slot_{i:02d}", "role": "prop", "asset_id": None,
         "position": {"x": 0.5, "y": 0.5}, "scale": 1.0, "rotation": 0}
        for i in range(6)
    ]


# ── Create ─────────────────────────────────────────────────────────────────

def create_tile_project(
    archetype_id: str,
    prompt: str,
    negative_prompt: str,
    generation_params: Dict[str, Any],
    reference_asset_ids: List[str],
    reference_asset_paths: List[str],
    mode: str = "txt2img",
    tile_role: str = "center",
    edge_n: str = "open",
    edge_e: str = "open",
    edge_s: str = "open",
    edge_w: str = "open",
    composition: Optional[Dict[str, Any]] = None,
    allowed_asset_categories: Optional[List[str]] = None,
    backend_name: str = "sd15_img2img",
    backend_params_used: Optional[Dict[str, Any]] = None,
) -> str:
    """Create a tile project folder + project.json.  Returns tile_id."""
    tile_id  = _new_tile_id()
    proj_dir = tile_project_dir(tile_id)
    for sub in ("variants", "refs", "masks", "exports", "notes"):
        (proj_dir / sub).mkdir(parents=True, exist_ok=True)

    project = TileProject(
        tile_id                  = tile_id,
        archetype_id             = archetype_id,
        tile_role                = tile_role,
        edge_n                   = edge_n,
        edge_e                   = edge_e,
        edge_s                   = edge_s,
        edge_w                   = edge_w,
        composition              = composition or default_composition(),
        allowed_asset_categories = allowed_asset_categories or [],
        placement_slots          = _default_placement_slots(),
        mode                     = mode,
        prompt                   = prompt,
        negative_prompt          = negative_prompt,
        generation_params        = generation_params,
        reference_asset_ids      = reference_asset_ids,
        reference_asset_paths    = reference_asset_paths,
        backend_name             = backend_name,
        backend_params_used      = backend_params_used or {},
    )
    save_json(_tile_project_json(tile_id), project.to_dict())
    return tile_id


def add_variant_to_project(tile_id: str, image_bytes: bytes, variant_index: int) -> str:
    """Save a variant PNG.  Returns filename."""
    filename = f"v{variant_index:03d}.png"
    (tile_project_dir(tile_id) / "variants" / filename).write_bytes(image_bytes)
    project = load_tile_project(tile_id)
    if filename not in project.get("variants", []):
        project.setdefault("variants", []).append(filename)
    project["updated_timestamp"] = time.time()
    save_json(_tile_project_json(tile_id), project)
    return filename


# ── Read ───────────────────────────────────────────────────────────────────

def load_tile_project(tile_id: str) -> Dict[str, Any]:
    return load_json_safe(_tile_project_json(tile_id), {})


def list_tile_projects(
    status_filter: Optional[str] = None,
    archetype_filter: Optional[str] = None,
    role_filter: Optional[str] = None,
    tag_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return all projects, newest first, with optional filters."""
    if not TILE_PROJECTS_DIR.exists():
        return []
    projects = []
    for d in sorted(TILE_PROJECTS_DIR.iterdir(), reverse=True):
        if d.is_dir() and (d / "project.json").exists():
            p = load_json_safe(d / "project.json", {})
            if not p:
                continue
            if status_filter and p.get("status") != status_filter:
                continue
            if archetype_filter and p.get("archetype_id") != archetype_filter:
                continue
            if role_filter and p.get("tile_role") != role_filter:
                continue
            if tag_filter and tag_filter not in p.get("tags", []):
                continue
            projects.append(p)
    return projects


def get_variant_path(tile_id: str, filename: str) -> Path:
    return tile_project_dir(tile_id) / "variants" / filename


# ── Update ─────────────────────────────────────────────────────────────────

def save_tile_project(tile_id: str, project: Dict[str, Any]) -> None:
    project["updated_timestamp"] = time.time()
    save_json(_tile_project_json(tile_id), project)


def update_tile_scores(tile_id: str, scores: Dict[str, int]) -> None:
    project          = load_tile_project(tile_id)
    project["scores"] = scores
    project["rating"] = scores.get("overall_score", project.get("rating"))
    save_tile_project(tile_id, project)


def mark_tile_as_golden(tile_id: str) -> str:
    """Copy selected variant to golden/tiles/.  Returns relative path or ''."""
    project  = load_tile_project(tile_id)
    variants = project.get("variants", [])
    var      = project.get("selected_variant") or (variants[0] if variants else None)
    if not var:
        return ""
    src = get_variant_path(tile_id, var)
    if not src.exists():
        return ""
    GOLDEN_TILES_DIR.mkdir(parents=True, exist_ok=True)
    dst = GOLDEN_TILES_DIR / f"{tile_id}_{var}"
    dst.write_bytes(src.read_bytes())
    if "golden_reference" not in project.get("tags", []):
        project.setdefault("tags", []).append("golden_reference")
    save_tile_project(tile_id, project)
    return str(dst.relative_to(DATA_DIR))


def list_golden_tiles() -> List[Dict[str, Any]]:
    return [p for p in list_tile_projects() if "golden_reference" in p.get("tags", [])]
