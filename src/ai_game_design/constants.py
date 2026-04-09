"""constants.py — Domain constants for the tile-generation pipeline.

Pure data, no imports from within the package.
"""
from __future__ import annotations

from typing import Dict, List

# ── Asset ──────────────────────────────────────────────────────────────────

ASSET_CATEGORIES: List[str] = [
    "barrels", "crates", "cars", "vehicles", "buildings", "bunker_parts",
    "fences", "ruins", "settlement_props", "industrial", "roads",
    "debris", "rocks", "other",
]

ASSET_STATUSES: List[str] = ["raw", "cleaned", "transformed", "approved"]

SCALE_HINTS: List[str] = [
    "tiny_prop", "small_prop", "medium_prop", "large_prop", "structure", "fill_tile",
]

ASSET_TRANSFORM_STYLES: List[str] = [
    "semi_isometric_prop", "ruined_prop", "industrial_prop",
    "settlement_prop", "fallout_like_small_asset", "fallout_like_structure",
]

ASSET_TRANSFORM_VIEWS: List[str] = [
    "angled_game_asset", "semi_top_down", "tile_compatible_prop",
]

# ── Transform review ───────────────────────────────────────────────────────

TRANSFORM_REASON_TAGS: List[str] = [
    "lost_reference_identity", "wrong_shape", "wrong_material_palette",
    "too_illustrative", "too_photo_like", "artifact_heavy",
    "random_drawn_details", "wrong_angle", "not_tile_ready",
    "not_fallout_style", "not_readable", "too_much_noise",
    "bad_centering", "unusable_output", "extra_details_not_requested",
    "poor_game_asset_conversion",
]

TRANSFORM_QUICK_LABELS: List[str] = ["bad", "almost_bad", "neutral", "almost_good", "good"]

TRANSFORM_EXPORT_TAGS: List[str] = [
    "transformed_good", "transformed_bad", "lora_candidate",
    "export_ready", "ranking_candidate", "approved_asset_variant",
]

# ── Tile ───────────────────────────────────────────────────────────────────

TILE_ROLES: List[str] = [
    "center", "edge", "corner", "transition",
    "poi", "road", "settlement", "special",
]

EDGE_TYPES: List[str] = [
    "open", "road_out", "cliff_low", "cliff_high",
    "blocked", "settlement_band", "industrial_edge", "wasteland_plain",
]

TILE_STATUSES: List[str] = ["draft", "rated", "approved", "exported"]

TILE_REASON_TAGS: List[str] = [
    "wrong_style", "not_modular", "unreadable_layout", "cube_base_visible",
    "too_much_clutter", "wrong_edge_type", "bad_center_composition",
    "vegetation_or_plants", "photorealistic", "off_theme",
    "cropped_object", "bad_perspective", "poor_tile_compatibility",
    "not_fallout_style", "too_dark", "too_bright",
]

DENSITY_LEVELS: List[str] = ["sparse", "low", "medium", "high", "dense"]

QUICK_LABELS: List[str] = ["bad", "almost_bad", "neutral", "almost_good", "good"]

FEEDBACK_REASONS: List[str] = [
    "0_percent_total_miss", "wrong_theme", "vegetation_or_plants", "too_much_clutter",
    "unreadable_layout", "off_center", "cropped", "visible_thickness", "cube_base",
    "pedestal_effect", "bad_stitching_edges", "style_good_but_not_modular",
    "good_readability", "flat_perimeter", "good_composition", "good_theme_match",
]

DATASET_TAGS: List[str] = [
    "approved", "needs_rework", "export_ready",
    "tile_good", "tile_bad", "approved_tile", "rejected_tile",
    "transformed_good", "transformed_bad", "approved_asset_ref",
    "golden_reference",
    "lora_candidate", "ranking_candidate", "ranked_good", "ranked_bad",
]

# ── Training jobs ──────────────────────────────────────────────────────────

TRAINING_JOB_TYPES: List[str] = [
    "lora_text2img",
    "lora_asset_style",
    "transform_ranking_export",
    "tile_ranking_export",
    "classifier_export",
    "transform_good_bad_export",
    "tile_good_bad_export",
    "golden_set_export",
]

TRAINING_JOB_STATUSES: List[str] = [
    "queued", "exporting", "ready_to_train", "running", "completed", "failed", "cancelled",
]

# ── Generation backends ────────────────────────────────────────────────────

BACKEND_NAMES: List[str] = [
    "sd15_img2img",
    "flux2",
    "ip_adapter_sd15",
    "controlnet_sd15",
    "zero123",
    "comfyui",
    "lora_sd15",
]

DEFAULT_BACKEND = "sd15_img2img"

# ── Model defaults ─────────────────────────────────────────────────────────

MODEL_ID_SD15 = "runwayml/stable-diffusion-v1-5"
MODEL_ID_FLUX2_DEV = "black-forest-labs/FLUX.1-dev"
MODEL_ID_FLUX2_SCHNELL = "black-forest-labs/FLUX.1-schnell"
MODEL_ID_IP_ADAPTER = "h94/IP-Adapter"
MODEL_ID_CONTROLNET_CANNY = "lllyasviel/control_v11p_sd15_canny"
MODEL_ID_CONTROLNET_DEPTH = "lllyasviel/control_v11f1p_sd15_depth"
MODEL_ID_ZERO123 = "kxic/zero123-165000"
