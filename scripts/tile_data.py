"""tile_data.py — Compatibility shim.

This module's original logic has been refactored into the
``src/ai_game_design`` package.  This shim re-exports every public symbol so
that ``tile_ai_mvp.py``, ``smoke_test.py``, and any other legacy callers keep
working without modification.

New code should import directly from ``ai_game_design.*``.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make the src-layout package importable when running scripts directly
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
from ai_game_design.paths import (
    DATA_DIR,
    ASSETS_DIR,
    TILE_PROJECTS_DIR,
    ARCHETYPES_DIR,
    EXPORTS_DIR,
    TRAINING_GOOD_DIR,
    TRAINING_BAD_DIR,
    GOLDEN_DIR,
    GOLDEN_TILES_DIR,
    GOLDEN_ASSETS_DIR,
    GENERATIONS_DIR,
    FEEDBACK_DIR,
    UPLOADED_GOOD_DIR,
    UPLOADED_BAD_DIR,
    CONFIG_PATH,
    ensure_data_dirs,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
from ai_game_design.constants import (
    ASSET_CATEGORIES,
    ASSET_STATUSES,
    SCALE_HINTS,
    ASSET_TRANSFORM_STYLES,
    ASSET_TRANSFORM_VIEWS,
    TRANSFORM_REASON_TAGS,
    TRANSFORM_QUICK_LABELS,
    TRANSFORM_EXPORT_TAGS,
    TILE_ROLES,
    EDGE_TYPES,
    TILE_STATUSES,
    FEEDBACK_REASONS,
    DATASET_TAGS,
    DENSITY_LEVELS,
    QUICK_LABELS,
    TILE_REASON_TAGS,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
from ai_game_design.config import DEFAULT_CONFIG, load_config, save_config

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
from ai_game_design.utils.ids import (
    safe_filename,
    timestamped_stem,
    short_id,
    unique_path,
    new_asset_id,
    new_transform_id,
    new_tile_id,
    new_job_id,
)
from ai_game_design.utils.json_io import load_json_safe, save_json
from ai_game_design.utils.images import normalize_asset_image, try_load_image

# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------
from ai_game_design.presets.asset_types import ASSET_TYPE_PRESETS
from ai_game_design.presets.archetypes import (
    BUILTIN_ARCHETYPES,
    seed_archetypes,
    list_archetypes,
    get_archetype,
    build_prompt_from_archetype,
)

# ---------------------------------------------------------------------------
# Storage — assets
# ---------------------------------------------------------------------------
from ai_game_design.storage.assets_store import (
    _asset_dir,
    save_asset,
    load_asset_metadata,
    load_asset,
    list_asset_ids,
    load_all_assets,
    get_asset_source_path,
    add_transformed_to_asset,
    approve_asset,
    mark_asset_as_golden,
    list_golden_assets,
)

# ---------------------------------------------------------------------------
# Storage — transforms
# ---------------------------------------------------------------------------
from ai_game_design.storage.transforms_store import (
    _transform_run_dir,
    default_transform_scores,
    create_transform_record,
    save_transform_variant,
    load_transform_record,
    list_transform_records,
    save_transform_record,
    update_variant_review,
    approve_transform_variant,
    reject_transform_variant,
    archive_transform_variant,
)

# ---------------------------------------------------------------------------
# Storage — tiles
# ---------------------------------------------------------------------------
from ai_game_design.storage.tiles_store import (
    tile_project_dir,
    _tile_project_json,
    default_composition,
    default_tile_scores,
    default_mask_data,
    default_export_flags,
    create_tile_project,
    add_variant_to_project,
    load_tile_project,
    list_tile_projects,
    get_variant_path,
    save_tile_project,
    update_tile_scores,
    mark_tile_as_golden,
    list_golden_tiles,
)

# ---------------------------------------------------------------------------
# Storage — exports + training
# ---------------------------------------------------------------------------
from ai_game_design.storage.exports_store import (
    copy_to_training,
    build_export_manifest,
    save_export_manifest,
    get_dataset_stats,
)
from ai_game_design.storage.training_store import (
    create_training_job,
    load_job_config,
    load_job_status,
    list_training_jobs,
    save_job_status,
    update_job_status,
)

# ---------------------------------------------------------------------------
# Backward-compat alias (MODEL_ID_DEFAULT used in some legacy scripts)
# ---------------------------------------------------------------------------
MODEL_ID_DEFAULT = "runwayml/stable-diffusion-v1-5"
