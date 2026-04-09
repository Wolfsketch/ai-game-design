"""presets/archetypes.py — 12 built-in tile archetypes + archetype helpers."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ai_game_design.paths import ARCHETYPES_DIR
from ai_game_design.utils.json_io import load_json_safe, save_json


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


# ── Archetype management ───────────────────────────────────────────────────

def seed_archetypes() -> None:
    """Write built-in archetype JSON files to disk if they don't exist yet."""
    ARCHETYPES_DIR.mkdir(parents=True, exist_ok=True)
    for arch in BUILTIN_ARCHETYPES:
        path = ARCHETYPES_DIR / f"{arch['archetype_id']}.json"
        if not path.exists():
            save_json(path, arch)


def list_archetypes() -> List[Dict[str, Any]]:
    """Return all archetype definitions sorted by archetype_id."""
    results = []
    for path in sorted(ARCHETYPES_DIR.glob("*.json")):
        data = load_json_safe(path)
        if data:
            results.append(data)
    return results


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
