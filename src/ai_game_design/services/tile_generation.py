"""services/tile_generation.py — Orchestrate backend + storage for tile generation."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from ai_game_design.backends.registry import create_backend_for_request
from ai_game_design.schemas.generation import GenerationRequest, GenerationResult
from ai_game_design.storage import tiles_store
from ai_game_design.utils.images import try_load_image
from ai_game_design.paths import DATA_DIR

log = logging.getLogger(__name__)


def run_tile_generation(
    archetype_id:             str,
    prompt:                   str,
    negative_prompt:          str,
    generation_params:        Dict[str, Any],
    reference_asset_ids:      List[str],
    reference_asset_paths:    List[str],
    config:                   Dict[str, Any],
    mode:                     str = "txt2img",
    tile_role:                str = "center",
    edge_n:                   str = "open",
    edge_e:                   str = "open",
    edge_s:                   str = "open",
    edge_w:                   str = "open",
    composition:              Optional[Dict[str, Any]] = None,
    allowed_asset_categories: Optional[List[str]] = None,
    num_variants:             int = 1,
    seed:                     Optional[int] = None,
    width:                    int = 512,
    height:                   int = 512,
    source_image_bytes:       Optional[bytes] = None,
    structural_ref_bytes:     Optional[bytes] = None,
) -> Tuple[str, GenerationResult]:
    """Generate tile variants and persist a tile project.

    Returns (tile_id, GenerationResult).
    """
    steps    = int(generation_params.get("steps",          25))
    guidance = float(generation_params.get("guidance_scale", 7.5))
    strength = float(generation_params.get("strength",       0.7))

    request = GenerationRequest(
        prompt               = prompt,
        negative_prompt      = negative_prompt,
        source_image_bytes   = source_image_bytes,
        structural_ref_bytes = structural_ref_bytes,
        width                = width,
        height               = height,
        steps                = steps,
        guidance_scale       = guidance,
        strength             = strength,
        num_images           = num_variants,
        seed                 = seed,
    )

    backend = create_backend_for_request(request, config)
    ok, reason = backend.can_run()
    if not ok:
        log.warning("Backend %s cannot run: %s", backend.name, reason)

    result = backend._timed_generate(request)

    tile_id = tiles_store.create_tile_project(
        archetype_id             = archetype_id,
        prompt                   = prompt,
        negative_prompt          = negative_prompt,
        generation_params        = generation_params,
        reference_asset_ids      = reference_asset_ids,
        reference_asset_paths    = reference_asset_paths,
        mode                     = mode,
        tile_role                = tile_role,
        edge_n                   = edge_n,
        edge_e                   = edge_e,
        edge_s                   = edge_s,
        edge_w                   = edge_w,
        composition              = composition,
        allowed_asset_categories = allowed_asset_categories,
        backend_name             = backend.name,
        backend_params_used      = result.backend_params_used,
    )

    for idx, img_bytes in enumerate(result.images):
        tiles_store.add_variant_to_project(tile_id, img_bytes, idx)

    if result.error:
        log.error("Tile generation failed [%s] backend=%s: %s",
                  tile_id, backend.name, result.error)

    return tile_id, result
