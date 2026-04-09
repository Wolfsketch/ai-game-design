"""presets/asset_types.py — Per-asset-type generation presets.

Each preset encodes sensible defaults for img2img strength, guidance, steps,
and default prompt templates for one category of reference asset.

New field added vs tile_data.py:
  recommended_backends:  ordered list of backend names that work well for this type.
    Primary backend first.  Falls back to sd15_img2img if others are unavailable.

Strength guide:
  0.18–0.35  → identity-critical (barrels, small props)
  0.36–0.50  → moderate freedom (fences, industrial)
  0.50–0.60  → structural only (large ruins, buildings)
"""
from __future__ import annotations

from typing import Any, Dict, List

ASSET_TYPE_PRESETS: Dict[str, Dict[str, Any]] = {
    "barrel_small_prop": {
        "display_name": "Barrel (small prop)",
        "description": "Rusted steel barrel — cylindrical shape, identity preservation critical",
        "positive_template": (
            "rusted steel barrel, cylindrical game prop, Fallout-like post-apocalyptic style, "
            "semi-isometric angled view, tile-ready asset, preserved cylindrical silhouette, "
            "muted rusty metal colors, single centered isolated object, readable shape, "
            "no background, painterly game asset style"
        ),
        "negative_template": (
            "distorted shape, wrong silhouette, extra rings, extra handles, extra bolts, "
            "extra mechanical details, pedestal, cube base, floor block, scene, environment, "
            "clutter, blurry, cropped, line-art scribbles, unrealistic decorative details, "
            "wrong color palette, photorealistic photo, rough sketch, concept art, "
            "random objects, multiple barrels, arms, legs, face, background clutter"
        ),
        "default_strength": 0.28,
        "default_strength_min": 0.18,
        "default_strength_max": 0.38,
        "default_guidance": 8.5,
        "default_steps": 28,
        "identity_preservation_priority": "critical",
        "num_variants": 3,
        "notes": "USE LOW STRENGTH (0.18–0.35). Higher values cause shape hallucination.",
        "recommended_backends": ["ip_adapter_sd15", "controlnet_sd15_canny", "sd15_img2img"],
    },
    "crate_small_prop": {
        "display_name": "Crate (small prop)",
        "description": "Wooden or metal crate — box shape, minimal ornamentation",
        "positive_template": (
            "wooden crate game prop, Fallout-like post-apocalyptic style, "
            "semi-isometric angled view, tile-ready asset, preserved crate silhouette, "
            "weathered wood or battered metal texture, single centered isolated object, "
            "readable box shape, no background, painterly game asset"
        ),
        "negative_template": (
            "distorted box shape, broken silhouette, extra details, pedestal, cube base, "
            "floor block, scene, environment, blurry, cropped, multiple crates, "
            "photorealistic photo, wrong proportions, rough sketch, wrong colors"
        ),
        "default_strength": 0.30,
        "default_strength_min": 0.22,
        "default_strength_max": 0.42,
        "default_guidance": 8.0,
        "default_steps": 28,
        "identity_preservation_priority": "high",
        "num_variants": 3,
        "notes": "Keep strength low. Box silhouette must be preserved exactly.",
        "recommended_backends": ["ip_adapter_sd15", "controlnet_sd15_canny", "sd15_img2img"],
    },
    "fence_piece": {
        "display_name": "Fence piece",
        "description": "Metal or wire fence section — modular edge-compatible prop",
        "positive_template": (
            "metal fence section game prop, Fallout-like post-apocalyptic style, "
            "semi-isometric angled view, modular edge-compatible piece, "
            "rusty chain-link or bent metal bars, preserved fence silhouette, "
            "centered composition, tile-ready asset, no background"
        ),
        "negative_template": (
            "distorted fence, broken silhouette, vegetation growing on fence, pedestal, "
            "cube base, blurry, cropped, scene, multiple fences, photorealistic, "
            "rough sketch, wrong proportions, floating elements"
        ),
        "default_strength": 0.35,
        "default_strength_min": 0.25,
        "default_strength_max": 0.48,
        "default_guidance": 7.5,
        "default_steps": 25,
        "identity_preservation_priority": "high",
        "num_variants": 2,
        "notes": "Fence shapes are complex. Lower strength preserves the fence structure.",
        "recommended_backends": ["controlnet_sd15_canny", "controlnet_sd15_depth", "sd15_img2img"],
    },
    "car_wreck_prop": {
        "display_name": "Car wreck (medium prop)",
        "description": "Destroyed vehicle — medium-scale ruined prop",
        "positive_template": (
            "destroyed car wreck game prop, Fallout-like post-apocalyptic style, "
            "semi-isometric angled view, rusty crushed vehicle body, preserved car silhouette, "
            "tile-ready asset, muted oxidized metal colors, single isolated object, "
            "readable shape, no background, painterly Fallout game art"
        ),
        "negative_template": (
            "distorted car shape, wrong vehicle proportions, pedestal, cube base, scene, "
            "environment, vegetation, people, driver, intact windows, photorealistic photo, "
            "rough sketch, multiple cars, fine decorative painting details"
        ),
        "default_strength": 0.40,
        "default_strength_min": 0.28,
        "default_strength_max": 0.52,
        "default_guidance": 8.0,
        "default_steps": 28,
        "identity_preservation_priority": "medium",
        "num_variants": 3,
        "notes": "Cars tolerate slightly higher strength. Keep vehicle silhouette recognizable.",
        "recommended_backends": ["zero123", "controlnet_sd15_depth", "ip_adapter_sd15", "sd15_img2img"],
    },
    "small_building_part": {
        "display_name": "Small building ruin fragment",
        "description": "Fragment of a ruined structure — modular building component",
        "positive_template": (
            "ruined building fragment game prop, Fallout-like post-apocalyptic style, "
            "semi-isometric angled view, crumbled concrete or scrap metal structure piece, "
            "preserved ruin silhouette, tile-compatible, centered readable shape, "
            "no background, single isolated object, muted post-apocalyptic colors"
        ),
        "negative_template": (
            "full complete building, pedestal, cube base, scene, environment, vegetation, "
            "people, photorealistic photo, rough sketch, blurry, cropped, wrong scale"
        ),
        "default_strength": 0.44,
        "default_strength_min": 0.30,
        "default_strength_max": 0.56,
        "default_guidance": 8.0,
        "default_steps": 28,
        "identity_preservation_priority": "medium",
        "num_variants": 3,
        "notes": "Building fragments tolerate moderate strength. Preserve mass and silhouette.",
        "recommended_backends": ["controlnet_sd15_depth", "ip_adapter_sd15", "sd15_img2img"],
    },
    "industrial_prop": {
        "display_name": "Industrial prop",
        "description": "Industrial equipment — pipes, tanks, machinery fragments",
        "positive_template": (
            "industrial machinery game prop, Fallout-like post-apocalyptic style, "
            "semi-isometric angled view, rusty industrial equipment fragment, pipe or tank, "
            "preserved object silhouette, tile-ready asset, muted oxidized industrial colors, "
            "single isolated object, no background, readable shape, painterly game asset"
        ),
        "negative_template": (
            "distorted industrial shape, pedestal, cube base, scene, environment, "
            "vegetation, people, photorealistic photo, rough sketch, blurry, cropped, "
            "random extra objects, wrong proportions, decorative line art"
        ),
        "default_strength": 0.36,
        "default_strength_min": 0.26,
        "default_strength_max": 0.50,
        "default_guidance": 8.5,
        "default_steps": 28,
        "identity_preservation_priority": "high",
        "num_variants": 3,
        "notes": "Industrial shapes vary. Match strength to object complexity.",
        "recommended_backends": ["controlnet_sd15_canny", "controlnet_sd15_depth", "sd15_img2img"],
    },
    "bunker_piece": {
        "display_name": "Bunker piece / concrete structure",
        "description": "Concrete bunker fragment or modular defence structure",
        "positive_template": (
            "concrete bunker piece game prop, Fallout-like post-apocalyptic style, "
            "semi-isometric angled view, weathered concrete military structure, "
            "preserved bunker silhouette, tile-compatible defence piece, "
            "centered readable shape, no background, single isolated object, "
            "muted grey military post-apocalyptic colors"
        ),
        "negative_template": (
            "distorted bunker shape, pedestal, cube base, scene, environment, "
            "vegetation, people, photorealistic photo, rough sketch, blurry, cropped, "
            "random decorative details, wrong proportions, interior fully visible"
        ),
        "default_strength": 0.40,
        "default_strength_min": 0.28,
        "default_strength_max": 0.54,
        "default_guidance": 8.5,
        "default_steps": 28,
        "identity_preservation_priority": "high",
        "num_variants": 2,
        "notes": "Concrete structures are forgiving. Keep the mass and scale intact.",
        "recommended_backends": ["controlnet_sd15_depth", "ip_adapter_sd15", "sd15_img2img"],
    },
}


def get_preset(preset_id: str) -> Dict[str, Any]:
    """Return a preset by ID, or an empty dict if not found."""
    return ASSET_TYPE_PRESETS.get(preset_id, {})


def preset_ids() -> List[str]:
    return list(ASSET_TYPE_PRESETS.keys())
