"""schemas/tiles.py — Tile project schema dataclasses.

A TileProject tracks one tile generation session: prompts, variants,
composition, edge types, scores, and review state.

These are read/written by storage/tiles_store.py.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def default_tile_scores() -> Dict[str, int]:
    return {
        "style_match":         0,   # 0–100: Fallout / post-apoc aesthetic match
        "modular_edges":       0,   # 0–100: edges tile cleanly
        "composition":         0,   # 0–100: focal point + density balance
        "theme_accuracy":      0,   # 0–100: role correct (road, poi, etc.)
        "overall_score":       0,   # 0–100: aggregate quality signal
    }


def default_composition() -> Dict[str, Any]:
    return {
        # ── legacy / UI fields ──────────────────────────────────────────
        "center_openness":           0.5,
        "clutter_amount":            2,
        "num_main_structures":       1,
        "open_center":               True,
        "allow_road":                False,
        "road_direction":            "east_west",
        "allow_settlement":          False,
        "settlement_density":        "low",
        "allow_poi":                 False,
        "poi_zone":                  None,
        "playable_area_priority":    True,
        "preferred_prop_categories": [],
        "forbidden_categories":      [],
        "industrial_intensity":      0,
        "ruined_intensity":          2,
        # ── additional schema fields ────────────────────────────────────
        "focal_point":               "center",
        "density":                   "medium",
        "border_clear":              True,
        "theme_elements":            [],
        "notes":                     "",
    }


def default_mask_data() -> Dict[str, Any]:
    return {
        "buildable":  None,   # future: binary mask path
        "blocked":    None,
        "nav":        None,
        "poi":        None,
    }


def default_export_flags() -> Dict[str, bool]:
    return {
        "export_ready":  False,
        "lora_approved": False,
        "rank_approved": False,
    }


@dataclass
class TileProject:
    """Full record for one tile generation project."""

    tile_id: str
    archetype_id: str
    tile_role: str = "center"
    edge_n: str = "open"
    edge_e: str = "open"
    edge_s: str = "open"
    edge_w: str = "open"

    composition: Dict[str, Any] = field(default_factory=default_composition)
    allowed_asset_categories: List[str] = field(default_factory=list)
    placement_slots: List[Dict[str, Any]] = field(default_factory=list)

    mode: str = "txt2img"          # txt2img | img2img
    prompt: str = ""
    negative_prompt: str = ""
    generation_params: Dict[str, Any] = field(default_factory=dict)

    reference_asset_ids:   List[str] = field(default_factory=list)
    reference_asset_paths: List[str] = field(default_factory=list)

    variants: List[str] = field(default_factory=list)   # filenames in variants/
    selected_variant: Optional[str] = None

    # Review
    rating: Optional[int] = None
    quick_label: Optional[str] = None    # bad | almost_bad | neutral | almost_good | good
    feedback_reasons: List[str] = field(default_factory=list)
    notes: str = ""
    tags: List[str] = field(default_factory=list)
    status: str = "draft"                # draft | rated | approved | exported

    mask_data:    Dict[str, Any]  = field(default_factory=default_mask_data)
    export_flags: Dict[str, bool] = field(default_factory=default_export_flags)
    scores:       Dict[str, int]  = field(default_factory=default_tile_scores)

    backend_name: str = "sd15_img2img"
    backend_params_used: Dict[str, Any] = field(default_factory=dict)

    timestamp:         float = field(default_factory=time.time)
    updated_timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tile_id":                  self.tile_id,
            "archetype_id":             self.archetype_id,
            "tile_role":                self.tile_role,
            "edge_n":                   self.edge_n,
            "edge_e":                   self.edge_e,
            "edge_s":                   self.edge_s,
            "edge_w":                   self.edge_w,
            "composition":              self.composition,
            "allowed_asset_categories": self.allowed_asset_categories,
            "placement_slots":          self.placement_slots,
            "mode":                     self.mode,
            "prompt":                   self.prompt,
            "negative_prompt":          self.negative_prompt,
            "generation_params":        self.generation_params,
            "reference_asset_ids":      self.reference_asset_ids,
            "reference_asset_paths":    self.reference_asset_paths,
            "variants":                 self.variants,
            "selected_variant":         self.selected_variant,
            "rating":                   self.rating,
            "quick_label":              self.quick_label,
            "feedback_reasons":         self.feedback_reasons,
            "notes":                    self.notes,
            "tags":                     self.tags,
            "status":                   self.status,
            "mask_data":                self.mask_data,
            "export_flags":             self.export_flags,
            "scores":                   self.scores,
            "backend_name":             self.backend_name,
            "backend_params_used":      self.backend_params_used,
            "timestamp":                self.timestamp,
            "updated_timestamp":        self.updated_timestamp,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TileProject":
        return cls(
            tile_id                  = d["tile_id"],
            archetype_id             = d.get("archetype_id", ""),
            tile_role                = d.get("tile_role", "center"),
            edge_n                   = d.get("edge_n", "open"),
            edge_e                   = d.get("edge_e", "open"),
            edge_s                   = d.get("edge_s", "open"),
            edge_w                   = d.get("edge_w", "open"),
            composition              = d.get("composition", default_composition()),
            allowed_asset_categories = d.get("allowed_asset_categories", []),
            placement_slots          = d.get("placement_slots", []),
            mode                     = d.get("mode", "txt2img"),
            prompt                   = d.get("prompt", ""),
            negative_prompt          = d.get("negative_prompt", ""),
            generation_params        = d.get("generation_params", {}),
            reference_asset_ids      = d.get("reference_asset_ids", []),
            reference_asset_paths    = d.get("reference_asset_paths", []),
            variants                 = d.get("variants", []),
            selected_variant         = d.get("selected_variant"),
            rating                   = d.get("rating"),
            quick_label              = d.get("quick_label"),
            feedback_reasons         = d.get("feedback_reasons", []),
            notes                    = d.get("notes", ""),
            tags                     = d.get("tags", []),
            status                   = d.get("status", "draft"),
            mask_data                = d.get("mask_data", default_mask_data()),
            export_flags             = d.get("export_flags", default_export_flags()),
            scores                   = d.get("scores", default_tile_scores()),
            backend_name             = d.get("backend_name", "sd15_img2img"),
            backend_params_used      = d.get("backend_params_used", {}),
            timestamp                = d.get("timestamp", 0.0),
            updated_timestamp        = d.get("updated_timestamp", 0.0),
        )
