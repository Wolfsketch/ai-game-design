"""services/asset_transform.py — Orchestrate backend + storage for asset transforms.

This is the main entry point for the Asset Transformer tab.  It:
  1. Loads the requested backend
  2. Builds a GenerationRequest from UI params
  3. Calls backend.generate()
  4. Persists each returned image via transforms_store
  5. Returns the transform_id and per-variant results
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from ai_game_design.backends.registry import get_backend, create_backend_for_request
from ai_game_design.schemas.generation import GenerationRequest, GenerationResult
from ai_game_design.storage.assets_store import get_asset_source_path, load_asset_metadata
from ai_game_design.storage import transforms_store
from ai_game_design.utils.images import try_load_image

log = logging.getLogger(__name__)


def run_asset_transform(
    asset_id:             str,
    category:             str,
    prompt:               str,
    negative_prompt:      str,
    target_style:         str,
    target_view:          str,
    preset_id:            str,
    strength:             float,
    steps:                int,
    guidance:             float,
    num_variants:         int,
    config:               Dict[str, Any],
    seed:                 Optional[int] = None,
    style_ref_bytes:      Optional[bytes] = None,
    structural_ref_bytes: Optional[bytes] = None,
) -> Tuple[str, GenerationResult]:
    """Run an img2img transform for one asset.

    Returns (transform_id, GenerationResult).
    The transform record is saved to disk regardless of success/failure so
    it can be reviewed and retried from the UI.
    """
    # ── Resolve source image ───────────────────────────────────────────
    meta      = load_asset_metadata(asset_id, category)
    src_path  = get_asset_source_path(meta)
    src_bytes = try_load_image(src_path) if src_path and src_path.exists() else None

    # ── Build request ──────────────────────────────────────────────────
    request = GenerationRequest(
        prompt               = prompt,
        negative_prompt      = negative_prompt,
        source_image_bytes   = src_bytes,
        style_ref_bytes      = style_ref_bytes,
        structural_ref_bytes = structural_ref_bytes,
        steps                = steps,
        guidance_scale       = guidance,
        strength             = strength,
        num_images           = num_variants,
        seed                 = seed,
    )

    # ── Pick + run backend ─────────────────────────────────────────────
    backend = create_backend_for_request(request, config)
    ok, reason = backend.can_run()
    if not ok:
        log.warning("Backend %s cannot run: %s", backend.name, reason)

    result = backend._timed_generate(request)

    # ── Persist transform record ───────────────────────────────────────
    transform_id = transforms_store.create_transform_record(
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
        num_variants_requested = num_variants,
        backend_name           = backend.name,
        backend_params_used    = result.backend_params_used,
    )

    for idx, img_bytes in enumerate(result.images):
        transforms_store.save_transform_variant(
            asset_id     = asset_id,
            category     = category,
            transform_id = transform_id,
            variant_index = idx,
            image_bytes  = img_bytes,
            backend_name  = backend.name,
            backend_params = result.backend_params_used,
        )

    if result.error:
        log.error("Transform failed [%s/%s] backend=%s: %s",
                  category, asset_id, backend.name, result.error)

    return transform_id, result
