"""tile_data.py — Business logic, disk I/O, constants, and schemas for the
Post-Apocalyptic Tile Generation System.

All Streamlit-free code lives here.  tile_ai_mvp.py imports everything from
this module so the UI layer stays thin.

Project folder layout:
  scripts/app_data/
    config.json
    assets/{category}/{asset_id}/
      source.png            ← original upload
      metadata.json         ← full asset schema
      transformed/          ← stylized variants from Asset Transformer
      previews/             ← thumbnails
    archetypes/{id}.json    ← editable archetype definitions
    tile_projects/{tile_id}/
      project.json          ← full tile schema including roles + edges
      variants/             ← generated images (v001.png …)
      refs/                 ← reference snaps used at generation time
      masks/                ← future: buildable/blocked/nav/poi masks
      exports/              ← approved exported copies
      notes/                ← free-text notes or sketchpad images
    training_good/          ← classifier positives
    training_bad/           ← classifier negatives
    exports/                ← dataset export manifests
    generations/            ← legacy flat images (backward compat)
    feedback/               ← legacy feedback JSON (backward compat)
"""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

# ============================================================================
# Paths
# ============================================================================

APP_DIR           = Path(__file__).parent
DATA_DIR          = APP_DIR / "app_data"
ASSETS_DIR        = DATA_DIR / "assets"
TILE_PROJECTS_DIR = DATA_DIR / "tile_projects"
ARCHETYPES_DIR    = DATA_DIR / "archetypes"
EXPORTS_DIR       = DATA_DIR / "exports"
TRAINING_GOOD_DIR = DATA_DIR / "training_good"
TRAINING_BAD_DIR  = DATA_DIR / "training_bad"
GOLDEN_DIR        = DATA_DIR / "golden"
GOLDEN_TILES_DIR  = GOLDEN_DIR / "tiles"
GOLDEN_ASSETS_DIR = GOLDEN_DIR / "assets"
# legacy
GENERATIONS_DIR   = DATA_DIR / "generations"
FEEDBACK_DIR      = DATA_DIR / "feedback"
UPLOADED_GOOD_DIR = DATA_DIR / "uploaded_good"
UPLOADED_BAD_DIR  = DATA_DIR / "uploaded_bad"

CONFIG_PATH = DATA_DIR / "config.json"

# ============================================================================
# Domain constants
# ============================================================================

MODEL_ID_DEFAULT = "runwayml/stable-diffusion-v1-5"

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
    "semi_isometric_prop",
    "ruined_prop",
    "industrial_prop",
    "settlement_prop",
    "fallout_like_small_asset",
    "fallout_like_structure",
]

ASSET_TRANSFORM_VIEWS: List[str] = [
    "angled_game_asset",
    "semi_top_down",
    "tile_compatible_prop",
]

# Tags used to explain WHY a transformation failed or succeeded
TRANSFORM_REASON_TAGS: List[str] = [
    "lost_reference_identity",
    "wrong_shape",
    "wrong_material_palette",
    "too_illustrative",
    "too_photo_like",
    "artifact_heavy",
    "random_drawn_details",
    "wrong_angle",
    "not_tile_ready",
    "not_fallout_style",
    "not_readable",
    "too_much_noise",
    "bad_centering",
    "unusable_output",
    "extra_details_not_requested",
    "poor_game_asset_conversion",
]

TRANSFORM_QUICK_LABELS: List[str] = ["bad", "almost_bad", "neutral", "almost_good", "good"]

TRANSFORM_EXPORT_TAGS: List[str] = [
    "transformed_good", "transformed_bad", "lora_candidate",
    "export_ready", "ranking_candidate", "approved_asset_variant",
]

# Tags used to explain WHY a tile output is bad or good
TILE_REASON_TAGS: List[str] = [
    "wrong_style",
    "not_modular",
    "unreadable_layout",
    "cube_base_visible",
    "too_much_clutter",
    "wrong_edge_type",
    "bad_center_composition",
    "vegetation_or_plants",
    "photorealistic",
    "off_theme",
    "cropped_object",
    "bad_perspective",
    "poor_tile_compatibility",
    "not_fallout_style",
    "too_dark",
    "too_bright",
]

# Presets define sensible defaults per asset type — especially strength.
# Low strength (0.18–0.35) preserves identity; high strength (0.5+) hallucinates.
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
    },
}

TILE_ROLES: List[str] = [
    "center", "edge", "corner", "transition",
    "poi", "road", "settlement", "special",
]

EDGE_TYPES: List[str] = [
    "open", "road_out", "cliff_low", "cliff_high",
    "blocked", "settlement_band", "industrial_edge", "wasteland_plain",
]

TILE_STATUSES: List[str] = ["draft", "rated", "approved", "exported"]

FEEDBACK_REASONS: List[str] = [
    "0_percent_total_miss", "wrong_theme", "vegetation_or_plants", "too_much_clutter",
    "unreadable_layout", "off_center", "cropped", "visible_thickness", "cube_base",
    "pedestal_effect", "bad_stitching_edges", "style_good_but_not_modular",
    "good_readability", "flat_perimeter", "good_composition", "good_theme_match",
]

DATASET_TAGS: List[str] = [
    # pipeline status
    "approved", "needs_rework", "export_ready",
    # tile quality
    "tile_good", "tile_bad", "approved_tile", "rejected_tile",
    # asset quality
    "transformed_good", "transformed_bad", "approved_asset_ref",
    # golden set
    "golden_reference",
    # training signals
    "lora_candidate", "ranking_candidate", "ranked_good", "ranked_bad",
]

DENSITY_LEVELS: List[str] = ["sparse", "low", "medium", "high", "dense"]

QUICK_LABELS: List[str] = ["bad", "almost_bad", "neutral", "almost_good", "good"]

DEFAULT_CONFIG: Dict[str, Any] = {
    "model_id": MODEL_ID_DEFAULT,
    "default_positive_prompt": (
        "square modular post-apocalyptic game tile, clear readable layout, "
        "semi-isometric strategy game asset, one main structure, low clutter, "
        "large open ground space, centered composition, clean outer edges, "
        "readable from distance, Fallout-art-style"
    ),
    "default_negative_prompt": (
        "visible underside, pedestal, cube base, cropped object, clutter, noisy composition, "
        "tiny unreadable props everywhere, text, watermark, ui, border clipping, vegetation, "
        "plants, jungle, lush environment, bright tropical colors, chaotic scrap field"
    ),
    "width": 768,
    "height": 768,
    "steps": 30,
    "guidance_scale": 8.0,
    "num_variants": 1,
    "img2img_strength": 0.75,
    "transformer_steps": 25,
    "transformer_guidance": 7.5,
    "transformer_strength": 0.80,
}

# ============================================================================
# Built-in archetypes — 12 archetypes seeded to disk on first launch
# ============================================================================

BUILTIN_ARCHETYPES: List[Dict[str, Any]] = [
    {
        "archetype_id": "dry_plain",
        "display_name": "Droge vlakte",
        "tile_category": "terrain",
        "prompt_template": (
            "square modular post-apocalyptic game tile, open wasteland, cracked dry ground, "
            "semi-isometric view, minimal props, dust and ash, Fallout-art-style, {extra}"
        ),
        "negative_prompt": "buildings, vegetation, water, fences, text, watermark, cropped",
        "composition_notes": "Mostly open ground. Max 2 small props. No centre structures.",
        "reference_categories": ["rocks", "debris", "barrels"],
        "default_density": "sparse",
        "default_clutter_level": 1,
        "open_center": True,
        "road_role": "none",
        "poi_role": "none",
        "allowed_edge_patterns": {
            "north": ["open", "wasteland_plain"],
            "east": ["open", "wasteland_plain"],
            "south": ["open", "wasteland_plain"],
            "west": ["open", "wasteland_plain"],
        },
        "tile_role_suggestions": ["center", "transition"],
        "default_tags": ["terrain", "open", "wasteland"],
    },
    {
        "archetype_id": "road_straight",
        "display_name": "Rechte weg",
        "tile_category": "road",
        "prompt_template": (
            "square modular post-apocalyptic game tile, cracked asphalt road running left to right, "
            "semi-isometric view, tileable edges, minimal roadside props, Fallout-art-style, {extra}"
        ),
        "negative_prompt": "buildings, vegetation, pedestal, noise, watermark, cropped, border clipping",
        "composition_notes": "Road left-to-right. Tileable edges. 1-2 roadside props max.",
        "reference_categories": ["roads", "cars", "barrels"],
        "default_density": "low",
        "default_clutter_level": 2,
        "open_center": True,
        "road_role": "primary",
        "poi_role": "none",
        "allowed_edge_patterns": {
            "north": ["open", "wasteland_plain"],
            "east": ["road_out"],
            "south": ["open", "wasteland_plain"],
            "west": ["road_out"],
        },
        "tile_role_suggestions": ["road", "edge"],
        "default_tags": ["road", "straight", "modular"],
    },
    {
        "archetype_id": "road_crossing",
        "display_name": "Wegkruising",
        "tile_category": "road",
        "prompt_template": (
            "square modular post-apocalyptic game tile, crossroads intersection, "
            "cracked asphalt, semi-isometric view, post-apocalyptic, "
            "roads connecting on all four sides, Fallout-art-style, {extra}"
        ),
        "negative_prompt": "buildings, vegetation, dead end, text, watermark, cropped",
        "composition_notes": "Four-way crossing. All four edge exits must be road_out.",
        "reference_categories": ["roads", "barrels", "debris"],
        "default_density": "low",
        "default_clutter_level": 2,
        "open_center": True,
        "road_role": "primary",
        "poi_role": "none",
        "allowed_edge_patterns": {
            "north": ["road_out"],
            "east": ["road_out"],
            "south": ["road_out"],
            "west": ["road_out"],
        },
        "tile_role_suggestions": ["road"],
        "default_tags": ["road", "crossing", "modular"],
    },
    {
        "archetype_id": "road_edge",
        "display_name": "Weg rand",
        "tile_category": "road",
        "prompt_template": (
            "square modular post-apocalyptic game tile, road along one edge, "
            "open wasteland on the opposite side, semi-isometric view, "
            "Fallout-art-style, readable, {extra}"
        ),
        "negative_prompt": "vegetation, text, watermark, cropped, pedestal",
        "composition_notes": "Road on one side, open wasteland on other. Good transition tile.",
        "reference_categories": ["roads", "barrels", "debris", "rocks"],
        "default_density": "low",
        "default_clutter_level": 1,
        "open_center": True,
        "road_role": "secondary",
        "poi_role": "none",
        "allowed_edge_patterns": {
            "north": ["road_out"],
            "east": ["open", "wasteland_plain"],
            "south": ["open", "wasteland_plain"],
            "west": ["road_out"],
        },
        "tile_role_suggestions": ["edge", "transition"],
        "default_tags": ["road", "edge", "transition"],
    },
    {
        "archetype_id": "ruined_settlement",
        "display_name": "Verwoeste nederzetting",
        "tile_category": "settlement",
        "prompt_template": (
            "square modular post-apocalyptic game tile, ruined settlement, "
            "collapsed scrap buildings, fences, debris, semi-isometric view, "
            "post-apocalyptic camp, open playable ground, Fallout-art-style, {extra}"
        ),
        "negative_prompt": "vegetation, lush, cube base, pedestal, text, watermark, tiny unreadable details",
        "composition_notes": "1-2 ruined structures. Scattered props. Open play area in center.",
        "reference_categories": ["buildings", "fences", "barrels", "ruins", "settlement_props"],
        "default_density": "medium",
        "default_clutter_level": 3,
        "open_center": True,
        "road_role": "optional",
        "poi_role": "none",
        "allowed_edge_patterns": {
            "north": ["open", "settlement_band", "road_out"],
            "east": ["open", "settlement_band", "road_out"],
            "south": ["open", "settlement_band", "road_out"],
            "west": ["open", "settlement_band", "road_out"],
        },
        "tile_role_suggestions": ["edge", "corner", "transition"],
        "default_tags": ["settlement", "ruin", "camp"],
    },
    {
        "archetype_id": "industrial_ruins",
        "display_name": "Industriële ruïnes",
        "tile_category": "industrial",
        "prompt_template": (
            "square modular post-apocalyptic game tile, ruined industrial zone, "
            "collapsed factory structures, pipes, tanks, debris, semi-isometric view, "
            "Fallout-art-style, readable layout, {extra}"
        ),
        "negative_prompt": "vegetation, lush, cube base, text, watermark, tiny unreadable mess",
        "composition_notes": "Industrial structures center. Pipes and tanks as props. Open corners.",
        "reference_categories": ["industrial", "ruins", "barrels", "crates", "debris"],
        "default_density": "medium",
        "default_clutter_level": 4,
        "open_center": False,
        "road_role": "optional",
        "poi_role": "secondary",
        "allowed_edge_patterns": {
            "north": ["industrial_edge", "open", "road_out"],
            "east": ["industrial_edge", "open", "road_out"],
            "south": ["industrial_edge", "open", "road_out"],
            "west": ["industrial_edge", "open", "road_out"],
        },
        "tile_role_suggestions": ["center", "edge", "special"],
        "default_tags": ["industrial", "ruins", "factory"],
    },
    {
        "archetype_id": "fortified_outpost",
        "display_name": "Versterkte uitpost",
        "tile_category": "settlement",
        "prompt_template": (
            "square modular post-apocalyptic game tile, fortified outpost, "
            "sandbag walls, watchtower, scrap fences, semi-isometric view, "
            "defensive position, open entrance, Fallout-art-style, {extra}"
        ),
        "negative_prompt": "vegetation, lush, pedestal, cube base, text, watermark, clutter chaos",
        "composition_notes": "Fortified perimeter. 1 clear entrance edge. Watchtower optional center.",
        "reference_categories": ["fences", "buildings", "settlement_props", "barrels"],
        "default_density": "high",
        "default_clutter_level": 3,
        "open_center": False,
        "road_role": "optional",
        "poi_role": "secondary",
        "allowed_edge_patterns": {
            "north": ["blocked", "settlement_band", "road_out"],
            "east": ["blocked", "settlement_band", "road_out"],
            "south": ["blocked", "settlement_band", "road_out"],
            "west": ["blocked", "settlement_band"],
        },
        "tile_role_suggestions": ["corner", "edge", "settlement"],
        "default_tags": ["outpost", "fortified", "settlement"],
    },
    {
        "archetype_id": "bunker_poi",
        "display_name": "Bunker / POI",
        "tile_category": "poi",
        "prompt_template": (
            "square modular post-apocalyptic game tile, underground bunker entrance, "
            "main point of interest, concrete structure, hatch, semi-isometric view, "
            "clear readable landmark, Fallout-art-style, {extra}"
        ),
        "negative_prompt": "vegetation, pedestal, cube base, text, watermark, tiny unreadable details, clutter",
        "composition_notes": "Bunker hatch center. Clear entrance. Open perimeter for approach.",
        "reference_categories": ["bunker_parts", "buildings", "fences"],
        "default_density": "low",
        "default_clutter_level": 2,
        "open_center": False,
        "road_role": "access",
        "poi_role": "primary",
        "allowed_edge_patterns": {
            "north": ["open", "road_out"],
            "east": ["open", "road_out"],
            "south": ["open", "road_out"],
            "west": ["open", "road_out"],
        },
        "tile_role_suggestions": ["poi", "center"],
        "default_tags": ["bunker", "poi", "landmark"],
    },
    {
        "archetype_id": "scrapyard",
        "display_name": "Schroothoop",
        "tile_category": "industrial",
        "prompt_template": (
            "square modular post-apocalyptic game tile, scrapyard, rusted cars stacked, "
            "metal debris piles, semi-isometric view, cluttered but readable, "
            "Fallout-art-style, {extra}"
        ),
        "negative_prompt": "vegetation, lush, text, watermark, tiny unreadable details, cube base",
        "composition_notes": "Dense props, but clear overall read. Cars and metal stacks as focal points.",
        "reference_categories": ["cars", "vehicles", "debris", "industrial", "barrels"],
        "default_density": "dense",
        "default_clutter_level": 5,
        "open_center": False,
        "road_role": "none",
        "poi_role": "secondary",
        "allowed_edge_patterns": {
            "north": ["industrial_edge", "open"],
            "east": ["industrial_edge", "open"],
            "south": ["industrial_edge", "open"],
            "west": ["industrial_edge", "open"],
        },
        "tile_role_suggestions": ["center", "special"],
        "default_tags": ["scrapyard", "industrial", "vehicles"],
    },
    {
        "archetype_id": "crater_zone",
        "display_name": "Kratergebied",
        "tile_category": "terrain",
        "prompt_template": (
            "square modular post-apocalyptic game tile, bomb crater zone, "
            "scorched earth, debris scattered around craters, semi-isometric view, "
            "Fallout-art-style, desolate, {extra}"
        ),
        "negative_prompt": "buildings, vegetation, fences, water, text, watermark, cube base",
        "composition_notes": "1-2 craters visible. Scorched terrain. Debris around edges of craters.",
        "reference_categories": ["debris", "rocks"],
        "default_density": "sparse",
        "default_clutter_level": 2,
        "open_center": True,
        "road_role": "none",
        "poi_role": "none",
        "allowed_edge_patterns": {
            "north": ["open", "wasteland_plain"],
            "east": ["open", "wasteland_plain"],
            "south": ["open", "wasteland_plain"],
            "west": ["open", "wasteland_plain"],
        },
        "tile_role_suggestions": ["center", "transition"],
        "default_tags": ["crater", "terrain", "wasteland"],
    },
    {
        "archetype_id": "frontier_tile",
        "display_name": "Frontiergebied",
        "tile_category": "terrain",
        "prompt_template": (
            "square modular post-apocalyptic game tile, frontier borderland, "
            "sparse ruined structures, open ground, distant horizon feel, "
            "semi-isometric view, Fallout-art-style, {extra}"
        ),
        "negative_prompt": "dense clutter, lush, text, watermark, cube base, pedestal",
        "composition_notes": "Open feel. 1 landmark structure optional. Good for map edges.",
        "reference_categories": ["ruins", "rocks", "debris", "barrels"],
        "default_density": "low",
        "default_clutter_level": 2,
        "open_center": True,
        "road_role": "optional",
        "poi_role": "none",
        "allowed_edge_patterns": {
            "north": ["open", "wasteland_plain", "cliff_low"],
            "east": ["open", "wasteland_plain", "cliff_low"],
            "south": ["open", "wasteland_plain", "road_out"],
            "west": ["open", "wasteland_plain", "road_out"],
        },
        "tile_role_suggestions": ["edge", "corner", "transition"],
        "default_tags": ["frontier", "terrain", "edge"],
    },
    {
        "archetype_id": "mixed_settlement_industrial",
        "display_name": "Gemengd settlement/industrieel",
        "tile_category": "mixed",
        "prompt_template": (
            "square modular post-apocalyptic game tile, settlement mixed with industrial ruins, "
            "scrap shelters next to collapsed factory pieces, semi-isometric view, "
            "Fallout-art-style, readable layout, {extra}"
        ),
        "negative_prompt": "vegetation, lush, cube base, pedestal, text, watermark, incomprehensible clutter",
        "composition_notes": "Half industrial, half settlement character. Clear distinction zones.",
        "reference_categories": ["buildings", "industrial", "barrels", "fences", "ruins", "settlement_props"],
        "default_density": "medium",
        "default_clutter_level": 3,
        "open_center": True,
        "road_role": "optional",
        "poi_role": "none",
        "allowed_edge_patterns": {
            "north": ["industrial_edge", "settlement_band", "open"],
            "east": ["industrial_edge", "settlement_band", "open", "road_out"],
            "south": ["settlement_band", "open", "road_out"],
            "west": ["settlement_band", "industrial_edge", "open"],
        },
        "tile_role_suggestions": ["transition", "center", "mixed"],
        "default_tags": ["mixed", "settlement", "industrial"],
    },
]

# ============================================================================
# File utilities
# ============================================================================

def safe_filename(name: str) -> str:
    """Return a filesystem-safe version of *name* (alphanumeric + -_. only)."""
    name = name.strip()
    name = re.sub(r"[^\w.\-]", "_", name)
    name = re.sub(r"_+", "_", name)
    return name[:200]


def timestamped_stem(prefix: str = "") -> str:
    """Return a unique stem like ``gen_20260409_123456_1712668516000``."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    millis = int(time.time() * 1000)
    parts = [p for p in [prefix, stamp, str(millis)] if p]
    return "_".join(parts)


def short_id() -> str:
    """Return a 6-char hex unique ID fragment."""
    return uuid.uuid4().hex[:6]


def unique_path(directory: Path, filename: str) -> Path:
    """Return a non-colliding path, appending _2, _3… to the stem."""
    target = directory / filename
    if not target.exists():
        return target
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 2
    while True:
        candidate = directory / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def load_json_safe(path: Path, default: Any = None) -> Any:
    """Load JSON from *path*; return *default* on missing file or parse error."""
    if not path.exists():
        return default if default is not None else {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("JSON load failed for %s: %s", path, exc)
        return default if default is not None else {}


def save_json(path: Path, data: Any) -> None:
    """Write *data* as pretty-printed JSON to *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def try_load_image(path: Path):  # type: ignore[return]
    """Load a PIL Image from *path*; return None on any error."""
    try:
        from PIL import Image, UnidentifiedImageError
        return Image.open(path)
    except Exception as exc:
        log.warning("Image load failed %s: %s", path, exc)
        return None


# ============================================================================
# Directory setup
# ============================================================================

def ensure_data_dirs() -> None:
    """Create all required data directories."""
    dirs: List[Path] = [
        DATA_DIR, ASSETS_DIR, TILE_PROJECTS_DIR, ARCHETYPES_DIR,
        EXPORTS_DIR, TRAINING_GOOD_DIR, TRAINING_BAD_DIR,
        GOLDEN_TILES_DIR, GOLDEN_ASSETS_DIR,
        GENERATIONS_DIR, FEEDBACK_DIR, UPLOADED_GOOD_DIR, UPLOADED_BAD_DIR,
        *[ASSETS_DIR / cat for cat in ASSET_CATEGORIES],
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Config
# ============================================================================

def load_config() -> Dict[str, Any]:
    """Load app config from disk, merging with DEFAULT_CONFIG."""
    config = dict(DEFAULT_CONFIG)
    on_disk = load_json_safe(CONFIG_PATH, {})
    if isinstance(on_disk, dict):
        config.update(on_disk)
    return config


def save_config(config: Dict[str, Any]) -> None:
    save_json(CONFIG_PATH, config)


# ============================================================================
# Asset Library — per-asset subfolder structure
#
# assets/{category}/{safe_stem}_{short_id}/
#   source.png
#   metadata.json
#   normalized/          ← preprocessed: cropped + centered + padded
#   transformed/
#   approved/
#   rejected/
#   previews/
# ============================================================================

def _asset_dir(category: str, asset_id: str) -> Path:
    return ASSETS_DIR / category / asset_id


def _asset_meta_path(category: str, asset_id: str) -> Path:
    return _asset_dir(category, asset_id) / "metadata.json"


def new_asset_id(category: str, stem: str) -> str:
    """Generate a unique asset ID like ``barrels_barrel_001_abc123``."""
    return f"{category}_{safe_filename(stem[:30])}_{short_id()}"


def normalize_asset_image(
    file_bytes: bytes,
    canvas_size: int = 512,
    padding_fraction: float = 0.08,
) -> Tuple[bytes, Dict[str, Any]]:
    """Auto-crop, center, and scale an uploaded asset image onto a square canvas.

    Returns (normalized_png_bytes, normalization_info_dict).
    Falls back to a plain resize if PIL is unavailable or image is corrupt.
    """
    info: Dict[str, Any] = {
        "canvas_size": canvas_size,
        "padding_fraction": padding_fraction,
        "had_alpha": False,
        "crop_box": None,
        "original_size": None,
        "normalized": False,
    }
    try:
        from PIL import Image  # type: ignore[import]
        import io as _io

        img = Image.open(_io.BytesIO(file_bytes)).convert("RGBA")
        info["original_size"] = list(img.size)
        info["had_alpha"] = True  # always RGBA after convert

        # --- auto-crop: find bounding box of non-transparent pixels.
        #     If the image has no alpha (e.g. JPG), fall back to bbox of non-white.
        alpha = img.split()[3]
        bbox = alpha.getbbox()  # (left, upper, right, lower) or None if fully transparent
        if bbox is None:
            # No transparency — try to crop white/light background
            gray = img.convert("L")
            # threshold: pixels darker than 240 are "content"
            import struct
            pixels = gray.tobytes()
            w, h = gray.size
            min_x, min_y, max_x, max_y = w, h, 0, 0
            for idx, pv in enumerate(pixels):
                if pv < 240:
                    x, y = idx % w, idx // w
                    if x < min_x: min_x = x
                    if y < min_y: min_y = y
                    if x > max_x: max_x = x
                    if y > max_y: max_y = y
            if max_x > min_x and max_y > min_y:
                bbox = (min_x, min_y, max_x + 1, max_y + 1)
            else:
                bbox = (0, 0, img.width, img.height)

        info["crop_box"] = list(bbox)
        cropped = img.crop(bbox)

        # --- place on square canvas with padding
        pad = int(canvas_size * padding_fraction)
        inner = canvas_size - 2 * pad
        cw, ch = cropped.size
        scale = inner / max(cw, ch)
        new_w, new_h = max(1, int(cw * scale)), max(1, int(ch * scale))
        resized = cropped.resize((new_w, new_h), Image.LANCZOS)

        canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
        offset_x = (canvas_size - new_w) // 2
        offset_y = (canvas_size - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y), resized)

        buf = _io.BytesIO()
        canvas.save(buf, format="PNG")
        info["normalized"] = True
        return buf.getvalue(), info

    except Exception as exc:
        log.warning("normalize_asset_image failed: %s — returning original bytes", exc)
        return file_bytes, info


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
    """Save an uploaded asset into a per-asset subfolder in the library.

    Returns the new asset_id.
    """
    stem = safe_filename(Path(original_name).stem)
    suffix = Path(original_name).suffix.lower()
    asset_id = new_asset_id(category, stem)

    asset_dir = _asset_dir(category, asset_id)
    asset_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("transformed", "approved", "rejected", "previews", "normalized"):
        (asset_dir / sub).mkdir(exist_ok=True)

    source_path = asset_dir / ("source" + suffix)
    source_path.write_bytes(file_bytes)

    # Normalization
    norm_info: Dict[str, Any] = {"normalized": False}
    norm_rel: Optional[str] = None
    if run_normalization:
        norm_bytes, norm_info = normalize_asset_image(file_bytes)
        norm_path = asset_dir / "normalized" / "normalized.png"
        norm_path.write_bytes(norm_bytes)
        norm_rel = str(norm_path.relative_to(DATA_DIR))

    metadata: Dict[str, Any] = {
        "asset_id": asset_id,
        "display_name": stem.replace("_", " ").title(),
        "category": category,
        "original_filename": original_name,
        "safe_stem": stem,
        "source_filename": source_path.name,
        "source_path": str(source_path.relative_to(DATA_DIR)),
        "normalized_source_path": norm_rel,
        "normalization_info": norm_info,
        "transformed_paths": [],
        "approved_paths": [],
        "preview_paths": [],
        "tags": tags,
        "style_notes": style_notes,
        "scale_hint": scale_hint,
        "allowed_archetypes": allowed_archetypes or [],
        "allowed_tile_roles": allowed_tile_roles or ["any"],
        "status": "raw",
        "source": "uploaded",
        "added_timestamp": time.time(),
        "updated_timestamp": time.time(),
    }
    save_json(_asset_meta_path(category, asset_id), metadata)
    return asset_id


def add_transformed_to_asset(
    asset_id: str, category: str, image_bytes: bytes, style: str
) -> str:
    """Save a transformed image into the asset's transformed/ folder.

    Updates the asset metadata.  Returns the relative path string.
    """
    asset_dir = _asset_dir(category, asset_id)
    filename = f"transformed_{style}_{short_id()}.png"
    out_path = asset_dir / "transformed" / filename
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
    """Mark an asset as approved in its metadata."""
    meta = load_asset_metadata(asset_id, category)
    meta["status"] = "approved"
    meta["updated_timestamp"] = time.time()
    save_json(_asset_meta_path(category, asset_id), meta)


def load_asset_metadata(asset_id: str, category: str) -> Dict[str, Any]:
    """Load an asset's metadata; returns {} if absent or corrupt."""
    return load_json_safe(_asset_meta_path(category, asset_id), {})


def list_asset_ids(category: Optional[str] = None) -> List[Tuple[str, str]]:
    """Return list of (category, asset_id) tuples for all known assets.

    Scans assets/{category}/{asset_id}/metadata.json files.
    """
    result: List[Tuple[str, str]] = []
    cats = [category] if category else ASSET_CATEGORIES
    for cat in cats:
        cat_dir = ASSETS_DIR / cat
        if not cat_dir.exists():
            continue
        for asset_dir in sorted(cat_dir.iterdir()):
            if asset_dir.is_dir() and (asset_dir / "metadata.json").exists():
                result.append((cat, asset_dir.name))
    return result


def load_all_assets(category: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return a list of all asset metadata dicts, newest-first."""
    result = []
    for cat, asset_id in list_asset_ids(category):
        meta = load_asset_metadata(asset_id, cat)
        if meta:
            result.append(meta)
    result.sort(key=lambda m: m.get("added_timestamp", 0), reverse=True)
    return result


def get_asset_source_path(meta: Dict[str, Any]) -> Optional[Path]:
    """Return the absolute source image path for an asset metadata dict."""
    src = meta.get("source_path")
    if not src:
        return None
    p = DATA_DIR / src
    return p if p.exists() else None


# ============================================================================
# Transform record management
#
# assets/{category}/{asset_id}/
#   transformed/
#     {transform_id}/          ← one folder per run
#       transform.json          ← full record with per-variant review data
#       variants/
#         variant_001.png
#         variant_002.png …
#   approved/                   ← promoted variants (copies)
#   rejected/                   ← rejected variants (copies for audit)
# ============================================================================

def _transform_run_dir(category: str, asset_id: str, transform_id: str) -> Path:
    return _asset_dir(category, asset_id) / "transformed" / transform_id


def new_transform_id() -> str:
    """Return a unique transform run ID like ``tx_20260409_123456_abc123``."""
    return f"tx_{time.strftime('%Y%m%d_%H%M%S')}_{short_id()}"


def default_transform_scores() -> Dict[str, int]:
    """Return default scoring dimensions for a new transform variant."""
    return {
        "identity_preservation_score": 50,
        "style_match_score": 50,
        "tile_compatibility_score": 50,
        "readability_score": 50,
        "silhouette_score": 50,
        "overall_score": 50,
    }


def default_tile_scores() -> Dict[str, int]:
    """Return default scoring dimensions for a generated tile."""
    return {
        "overall_score": 50,
        "style_match_score": 50,
        "modularity_score": 50,
        "tile_readability_score": 50,
        "placement_quality_score": 50,
        "edge_compatibility_score": 50,
    }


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
) -> str:
    """Create a transform run folder + transform.json.  Returns transform_id."""
    transform_id = new_transform_id()
    t_dir = _transform_run_dir(category, asset_id, transform_id)
    t_dir.mkdir(parents=True, exist_ok=True)
    (t_dir / "variants").mkdir(exist_ok=True)

    record: Dict[str, Any] = {
        "transform_id": transform_id,
        "asset_id": asset_id,
        "category": category,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "target_style": target_style,
        "target_view": target_view,
        "preset_id": preset_id,
        "strength": strength,
        "steps": steps,
        "guidance": guidance,
        "num_variants_requested": num_variants_requested,
        "variants": [],
        "review_status": "pending",   # pending | reviewed | approved | rejected | archived
        "approved_variant_index": None,
        "timestamp": time.time(),
        "updated_timestamp": time.time(),
    }
    save_json(t_dir / "transform.json", record)
    return transform_id


def save_transform_variant(
    asset_id: str,
    category: str,
    transform_id: str,
    variant_index: int,
    image_bytes: bytes,
) -> Dict[str, Any]:
    """Write a variant PNG into the run's variants/ folder.

    Appends a variant entry to transform.json and returns it.
    """
    t_dir = _transform_run_dir(category, asset_id, transform_id)
    filename = f"variant_{variant_index:03d}.png"
    var_path = t_dir / "variants" / filename
    var_path.write_bytes(image_bytes)

    variant: Dict[str, Any] = {
        "variant_index": variant_index,
        "filename": filename,
        "path": str(var_path.relative_to(DATA_DIR)),
        "review_status": "pending",
        "scores": default_transform_scores(),
        "quick_label": "neutral",
        "reason_tags": [],
        "notes": "",
        "export_tags": [],
        "approved": False,
    }

    record = load_transform_record(asset_id, category, transform_id)
    record.setdefault("variants", []).append(variant)
    record["updated_timestamp"] = time.time()
    save_json(t_dir / "transform.json", record)
    return variant


def load_transform_record(asset_id: str, category: str, transform_id: str) -> Dict[str, Any]:
    path = _transform_run_dir(category, asset_id, transform_id) / "transform.json"
    return load_json_safe(path, {})


def save_transform_record(asset_id: str, category: str, transform_id: str, record: Dict[str, Any]) -> None:
    record["updated_timestamp"] = time.time()
    path = _transform_run_dir(category, asset_id, transform_id) / "transform.json"
    save_json(path, record)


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
    """Persist review data for one variant.  Does not change approval status."""
    record = load_transform_record(asset_id, category, transform_id)
    for v in record.get("variants", []):
        if v["variant_index"] == variant_index:
            v["scores"]       = scores
            v["quick_label"]  = quick_label
            v["reason_tags"]  = reason_tags
            v["notes"]        = notes
            v["export_tags"]  = export_tags
            v["review_status"] = "reviewed"
            break
    save_transform_record(asset_id, category, transform_id, record)


def approve_transform_variant(
    asset_id: str,
    category: str,
    transform_id: str,
    variant_index: int,
) -> str:
    """Approve a variant: copy to approved/ folder, update record + asset metadata.

    Returns the relative path (from DATA_DIR) of the approved copy, or "".
    """
    record = load_transform_record(asset_id, category, transform_id)
    approved_dir = _asset_dir(category, asset_id) / "approved"
    approved_dir.mkdir(exist_ok=True)

    for v in record.get("variants", []):
        if v["variant_index"] == variant_index:
            src = DATA_DIR / v["path"]
            if not src.exists():
                log.warning("approve_transform_variant: variant image missing: %s", src)
                return ""
            filename = f"approved_{transform_id}_v{variant_index:03d}.png"
            dst = approved_dir / filename
            dst.write_bytes(src.read_bytes())

            rel = str(dst.relative_to(DATA_DIR))
            v["approved"] = True
            v["review_status"] = "approved"
            v["approved_path"] = rel
            record["approved_variant_index"] = variant_index
            record["review_status"] = "approved"
            save_transform_record(asset_id, category, transform_id, record)

            # Update the asset's metadata so the library shows this approved variant
            asset_meta = load_asset_metadata(asset_id, category)
            if rel not in asset_meta.get("transformed_paths", []):
                asset_meta.setdefault("transformed_paths", []).append(rel)
            # Also track approved variants separately in approved_paths
            if rel not in asset_meta.get("approved_paths", []):
                asset_meta.setdefault("approved_paths", []).append(rel)
            # Escalate asset status: raw → approved, transformed → approved
            if asset_meta.get("status") in ("raw", "transformed"):
                asset_meta["status"] = "approved"
            asset_meta["updated_timestamp"] = time.time()
            save_json(_asset_meta_path(category, asset_id), asset_meta)
            return rel
    return ""


def reject_transform_variant(
    asset_id: str,
    category: str,
    transform_id: str,
    variant_index: int,
) -> None:
    """Mark a variant as rejected; copy to rejected/ folder for audit trail."""
    record = load_transform_record(asset_id, category, transform_id)
    rejected_dir = _asset_dir(category, asset_id) / "rejected"
    rejected_dir.mkdir(exist_ok=True)

    for v in record.get("variants", []):
        if v["variant_index"] == variant_index:
            src = DATA_DIR / v["path"]
            if src.exists():
                filename = f"rejected_{transform_id}_v{variant_index:03d}.png"
                dst = rejected_dir / filename
                dst.write_bytes(src.read_bytes())
                v["review_status"] = "rejected"
                v["rejected_path"] = str(dst.relative_to(DATA_DIR))
            else:
                v["review_status"] = "rejected"
            break

    # If every variant is now resolved, mark the run as reviewed
    all_resolved = all(
        v.get("review_status") in ("rejected", "approved", "archived")
        for v in record.get("variants", [])
    )
    if all_resolved and record.get("review_status") == "pending":
        record["review_status"] = "reviewed"

    save_transform_record(asset_id, category, transform_id, record)


def archive_transform_variant(
    asset_id: str,
    category: str,
    transform_id: str,
    variant_index: int,
) -> None:
    """Mark a variant as archived (soft-delete; file stays on disk)."""
    record = load_transform_record(asset_id, category, transform_id)
    for v in record.get("variants", []):
        if v["variant_index"] == variant_index:
            v["review_status"] = "archived"
            break
    save_transform_record(asset_id, category, transform_id, record)


# ============================================================================
# Tile Archetypes
# ============================================================================

def seed_archetypes() -> None:
    """Write built-in archetype JSON files to disk if they don't exist yet."""
    for arch in BUILTIN_ARCHETYPES:
        path = ARCHETYPES_DIR / f"{arch['archetype_id']}.json"
        if not path.exists():
            save_json(path, arch)


def list_archetypes() -> List[Dict[str, Any]]:
    """Return all archetype definitions sorted by archetype_id."""
    return [
        data
        for path in sorted(ARCHETYPES_DIR.glob("*.json"))
        if (data := load_json_safe(path))
    ]


def get_archetype(archetype_id: str) -> Optional[Dict[str, Any]]:
    """Return a single archetype or None if not found."""
    data = load_json_safe(ARCHETYPES_DIR / f"{archetype_id}.json")
    return data if data else None


def build_prompt_from_archetype(
    archetype: Dict[str, Any],
    extra: str,
    composition: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a final prompt from the archetype template + extra + composition hints."""
    template: str = archetype.get("prompt_template", "{extra}")
    prompt = template.replace("{extra}", extra.strip()).strip().rstrip(", ")

    if composition:
        hints: List[str] = []
        if composition.get("open_center"):
            hints.append("large open playable center area")
        clutter = composition.get("clutter_amount", 3)
        if clutter <= 1:
            hints.append("very minimal props")
        elif clutter >= 5:
            hints.append("dense props")
        if composition.get("allow_road") and composition.get("road_direction"):
            hints.append(f"road running {composition['road_direction'].replace('_', ' ')}")
        if composition.get("allow_poi"):
            hints.append("clear point of interest")
        if hints:
            prompt = prompt.rstrip(", ") + ", " + ", ".join(hints)

    return prompt


# ============================================================================
# Tile Projects
# ============================================================================

def _new_tile_id() -> str:
    return f"tile_{time.strftime('%Y%m%d_%H%M%S')}_{short_id()}"


def tile_project_dir(tile_id: str) -> Path:
    return TILE_PROJECTS_DIR / tile_id


def _tile_project_json(tile_id: str) -> Path:
    return tile_project_dir(tile_id) / "project.json"


def default_composition() -> Dict[str, Any]:
    """Return a default composition settings dict."""
    return {
        "center_openness": 0.7,        # 0.0 full structure → 1.0 fully open
        "clutter_amount": 2,           # 1-5
        "num_main_structures": 1,
        "open_center": True,
        "allow_road": False,
        "road_direction": "east_west",  # east_west | north_south | all
        "allow_settlement": False,
        "settlement_density": "low",
        "allow_poi": False,
        "poi_zone": None,              # center | north | east | south | west
        "playable_area_priority": True,
        "preferred_prop_categories": [],
        "forbidden_categories": [],
        "industrial_intensity": 0,     # 0-5
        "ruined_intensity": 2,         # 0-5
    }


def default_mask_data() -> Dict[str, Any]:
    """Return a placeholder mask data structure — for future editor support."""
    return {
        "buildable_mask": None,    # future: relative path to mask PNG
        "blocked_mask": None,
        "poi_anchor_mask": None,
        "navigation_mask": None,
    }


def default_export_flags() -> Dict[str, Any]:
    return {
        "include_in_classifier": False,
        "include_in_lora": False,
        "include_in_ranking": False,
        "caption": "",
    }


def _default_placement_slots() -> List[Dict[str, Any]]:
    """Return an empty placement-slot list for a new tile project.

    Slots are anchor positions for approved assets on a tile grid.
    Each slot is a dict with keys: slot_id, asset_category, asset_id (optional),
    grid_x, grid_y, scale_hint, rotation_hint, locked.
    """
    return []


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
) -> str:
    """Create a new tile project folder with all required sub-folders and project.json.

    Returns the tile_id.
    """
    tile_id = _new_tile_id()
    proj_dir = tile_project_dir(tile_id)
    for sub in ("variants", "refs", "masks", "exports", "notes"):
        (proj_dir / sub).mkdir(parents=True, exist_ok=True)

    project: Dict[str, Any] = {
        "tile_id": tile_id,
        "archetype_id": archetype_id,
        "tile_role": tile_role,
        "edge_n": edge_n,
        "edge_e": edge_e,
        "edge_s": edge_s,
        "edge_w": edge_w,
        "composition": composition or default_composition(),
        "allowed_asset_categories": allowed_asset_categories or [],
        "placement_slots": _default_placement_slots(),
        "mode": mode,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "generation_params": generation_params,
        "reference_asset_ids": reference_asset_ids,
        "reference_asset_paths": reference_asset_paths,
        "variants": [],
        "selected_variant": None,
        "rating": None,
        "quick_label": None,
        "feedback_reasons": [],
        "notes": "",
        "tags": [],
        "status": "draft",
        "mask_data": default_mask_data(),
        "export_flags": default_export_flags(),
        "scores": default_tile_scores(),
        "timestamp": time.time(),
        "updated_timestamp": time.time(),
    }
    save_json(_tile_project_json(tile_id), project)
    return tile_id


def add_variant_to_project(tile_id: str, image_bytes: bytes, variant_index: int) -> str:
    """Save a variant PNG into the tile's variants/ folder.  Returns filename."""
    filename = f"v{variant_index:03d}.png"
    (tile_project_dir(tile_id) / "variants" / filename).write_bytes(image_bytes)
    project = load_tile_project(tile_id)
    if filename not in project.get("variants", []):
        project.setdefault("variants", []).append(filename)
    project["updated_timestamp"] = time.time()
    save_json(_tile_project_json(tile_id), project)
    return filename


def load_tile_project(tile_id: str) -> Dict[str, Any]:
    return load_json_safe(_tile_project_json(tile_id), {})


def save_tile_project(tile_id: str, project: Dict[str, Any]) -> None:
    project["updated_timestamp"] = time.time()
    save_json(_tile_project_json(tile_id), project)


def update_tile_scores(tile_id: str, scores: Dict[str, int]) -> None:
    """Persist structured tile score dimensions into a tile project."""
    project = load_tile_project(tile_id)
    project["scores"] = scores
    # Keep legacy rating field in sync with overall_score
    project["rating"] = scores.get("overall_score", project.get("rating"))
    save_tile_project(tile_id, project)


def mark_tile_as_golden(tile_id: str) -> str:
    """Copy a tile's selected variant to golden/tiles/.

    Adds ``golden_reference`` tag to the project.  Returns relative path or "".
    """
    project = load_tile_project(tile_id)
    variants = project.get("variants", [])
    var = project.get("selected_variant") or (variants[0] if variants else None)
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


def mark_asset_as_golden(asset_id: str, category: str) -> str:
    """Copy an asset's source image to golden/assets/.

    Adds ``golden_reference`` tag to the asset.  Returns relative path or "".
    """
    meta = load_asset_metadata(asset_id, category)
    src_path = get_asset_source_path(meta)
    if not src_path or not src_path.exists():
        return ""
    GOLDEN_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    dst = GOLDEN_ASSETS_DIR / f"{asset_id}_{src_path.name}"
    dst.write_bytes(src_path.read_bytes())
    if "golden_reference" not in meta.get("tags", []):
        meta.setdefault("tags", []).append("golden_reference")
    meta["updated_timestamp"] = time.time()
    save_json(_asset_meta_path(category, asset_id), meta)
    return str(dst.relative_to(DATA_DIR))


def list_golden_tiles() -> List[Path]:
    """Return all golden tile images sorted newest-first."""
    if not GOLDEN_TILES_DIR.exists():
        return []
    return sorted(GOLDEN_TILES_DIR.glob("*.png"), reverse=True)


def list_golden_assets() -> List[Path]:
    """Return all golden asset images sorted newest-first."""
    if not GOLDEN_ASSETS_DIR.exists():
        return []
    return sorted(GOLDEN_ASSETS_DIR.glob("*.png"), reverse=True)


def list_tile_projects(
    status_filter: Optional[str] = None,
    archetype_filter: Optional[str] = None,
    role_filter: Optional[str] = None,
    tag_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return all tile projects matching the optional filters, newest-first."""
    projects = [
        data
        for path in sorted(TILE_PROJECTS_DIR.glob("*/project.json"), reverse=True)
        if (data := load_json_safe(path))
    ]
    if status_filter and status_filter != "alle":
        projects = [p for p in projects if p.get("status") == status_filter]
    if archetype_filter and archetype_filter != "alle":
        projects = [p for p in projects if p.get("archetype_id") == archetype_filter]
    if role_filter and role_filter != "alle":
        projects = [p for p in projects if p.get("tile_role") == role_filter]
    if tag_filter and tag_filter != "alle":
        projects = [p for p in projects if tag_filter in p.get("tags", [])]
    return projects


def get_variant_path(tile_id: str, variant_filename: str) -> Path:
    return tile_project_dir(tile_id) / "variants" / variant_filename


# ============================================================================
# Training-set helpers
# ============================================================================

def _save_image_to(image_bytes: bytes, directory: Path, filename: str) -> Path:
    target = unique_path(directory, filename)
    target.write_bytes(image_bytes)
    return target


def copy_to_training(
    image_bytes: bytes, image_name: str, rating_percent: int
) -> Tuple[bool, str]:
    """Copy tile image to training_good (≥70) or training_bad (≤30)."""
    if rating_percent >= 70:
        target = _save_image_to(image_bytes, TRAINING_GOOD_DIR, image_name)
        return True, f"Gekopieerd naar training_good/{target.name}"
    if rating_percent <= 30:
        target = _save_image_to(image_bytes, TRAINING_BAD_DIR, image_name)
        return True, f"Gekopieerd naar training_bad/{target.name}"
    return False, "Alleen ratings ≥ 70 of ≤ 30 worden automatisch naar training gekopieerd."


# ============================================================================
# Dataset export
# ============================================================================

def build_export_manifest(
    export_type: str,
    min_rating: int = 60,
    require_tags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Build an in-memory export manifest for all qualifying tiles.

    export_type: "lora_dataset" | "classifier" | "ranking_pairs"
    """
    projects = list_tile_projects()
    tiles = []
    for p in projects:
        if p.get("rating") is None:
            continue
        if p["rating"] < min_rating:
            continue
        if require_tags:
            if not any(t in p.get("tags", []) for t in require_tags):
                continue

        var = p.get("selected_variant") or (p.get("variants") or [None])[0]
        if not var:
            continue

        var_path = get_variant_path(p["tile_id"], var)
        tiles.append({
            "tile_id": p["tile_id"],
            "archetype_id": p.get("archetype_id", ""),
            "tile_role": p.get("tile_role", ""),
            "edge_n": p.get("edge_n", "open"),
            "edge_e": p.get("edge_e", "open"),
            "edge_s": p.get("edge_s", "open"),
            "edge_w": p.get("edge_w", "open"),
            "variant_filename": var,
            "variant_path": str(var_path.relative_to(DATA_DIR)) if var_path.exists() else "",
            "prompt": p.get("prompt", ""),
            "rating": p["rating"],
            "scores": p.get("scores", {}),
            "tags": p.get("tags", []),
            "caption": p.get("export_flags", {}).get("caption", ""),
            "export_flags": p.get("export_flags", {}),
            "status": p.get("status", ""),
        })

    manifest: Dict[str, Any] = {
        "manifest_id": timestamped_stem("manifest"),
        "export_type": export_type,
        "generated_at": time.time(),
        "min_rating": min_rating,
        "require_tags": require_tags or [],
        "total_count": len(tiles),
        "tiles": tiles,
    }
    return manifest


def save_export_manifest(manifest: Dict[str, Any]) -> Path:
    """Write an export manifest to exports/ and return the path."""
    filename = f"{manifest['manifest_id']}.json"
    path = EXPORTS_DIR / filename
    save_json(path, manifest)
    return path


def get_dataset_stats() -> Dict[str, Any]:
    """Return a summary dict for the Training & Dataset tab."""
    projects = list_tile_projects()
    return {
        "total_projects": len(projects),
        "rated": sum(1 for p in projects if p.get("rating") is not None),
        "approved": sum(1 for p in projects if p.get("status") == "approved"),
        "lora_candidates": sum(1 for p in projects if "lora_candidate" in p.get("tags", [])),
        "export_ready": sum(1 for p in projects if "export_ready" in p.get("tags", [])),
        "training_good": len(list(TRAINING_GOOD_DIR.glob("*.png"))),
        "training_bad": len(list(TRAINING_BAD_DIR.glob("*.png"))),
        "total_assets": sum(1 for _ in list_asset_ids()),
        "approved_assets": sum(
            1 for cat, aid in list_asset_ids()
            if load_asset_metadata(aid, cat).get("status") == "approved"
        ),
        "existing_manifests": len(list(EXPORTS_DIR.glob("manifest_*.json"))),
        "golden_tiles": len(list_golden_tiles()),
        "golden_assets": len(list_golden_assets()),
    }
