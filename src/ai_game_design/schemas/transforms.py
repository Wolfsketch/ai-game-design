"""schemas/transforms.py — Transform run + variant schema dataclasses.

Transform records track one img2img inference run for an asset:
  - which prompts / params were used
  - each generated variant (PNG path, review scores, tags)
  - overall approval status

These are read/written by storage/transforms_store.py.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def default_transform_scores() -> Dict[str, int]:
    return {
        "style_match":         0,  # 0–100: how well the style was applied
        "identity_preserved":  0,  # 0–100: how intact the source object shape is
        "tile_readiness":      0,  # 0–100: whether this could go on a tile
        "overall_score":       0,  # 0–100: aggregated quality signal
    }


@dataclass
class TransformVariant:
    """One generated variant from a transform run."""

    variant_index: int
    filename: str
    path: str                          # relative to DATA_DIR
    review_status: str = "pending"     # pending | reviewed | approved | rejected
    scores: Dict[str, int] = field(default_factory=default_transform_scores)
    quick_label: str = "neutral"       # bad | almost_bad | neutral | almost_good | good
    reason_tags: List[str] = field(default_factory=list)
    notes: str = ""
    export_tags: List[str] = field(default_factory=list)
    approved: bool = False
    backend_name: Optional[str] = None
    backend_params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant_index":  self.variant_index,
            "filename":       self.filename,
            "path":           self.path,
            "review_status":  self.review_status,
            "scores":         self.scores,
            "quick_label":    self.quick_label,
            "reason_tags":    self.reason_tags,
            "notes":          self.notes,
            "export_tags":    self.export_tags,
            "approved":       self.approved,
            "backend_name":   self.backend_name,
            "backend_params": self.backend_params,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TransformVariant":
        return cls(
            variant_index  = d["variant_index"],
            filename       = d["filename"],
            path           = d["path"],
            review_status  = d.get("review_status", "pending"),
            scores         = d.get("scores", default_transform_scores()),
            quick_label    = d.get("quick_label", "neutral"),
            reason_tags    = d.get("reason_tags", []),
            notes          = d.get("notes", ""),
            export_tags    = d.get("export_tags", []),
            approved       = d.get("approved", False),
            backend_name   = d.get("backend_name"),
            backend_params = d.get("backend_params", {}),
        )


@dataclass
class TransformRecord:
    """One img2img transform run for an asset (may produce multiple variants)."""

    transform_id: str
    asset_id: str
    category: str

    prompt: str
    negative_prompt: str
    target_style: str
    target_view: str
    preset_id: str

    strength: float
    steps: int
    guidance: float
    num_variants_requested: int

    variants: List[TransformVariant] = field(default_factory=list)
    review_status: str = "pending"           # pending | reviewed | approved | rejected | archived
    approved_variant_index: Optional[int] = None

    backend_name: str = "sd15_img2img"
    backend_params_used: Dict[str, Any] = field(default_factory=dict)

    timestamp: float = field(default_factory=time.time)
    updated_timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transform_id":              self.transform_id,
            "asset_id":                  self.asset_id,
            "category":                  self.category,
            "prompt":                    self.prompt,
            "negative_prompt":           self.negative_prompt,
            "target_style":              self.target_style,
            "target_view":               self.target_view,
            "preset_id":                 self.preset_id,
            "strength":                  self.strength,
            "steps":                     self.steps,
            "guidance":                  self.guidance,
            "num_variants_requested":    self.num_variants_requested,
            "variants":                  [v.to_dict() for v in self.variants],
            "review_status":             self.review_status,
            "approved_variant_index":    self.approved_variant_index,
            "backend_name":              self.backend_name,
            "backend_params_used":       self.backend_params_used,
            "timestamp":                 self.timestamp,
            "updated_timestamp":         self.updated_timestamp,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TransformRecord":
        variants = [TransformVariant.from_dict(v) for v in d.get("variants", [])]
        return cls(
            transform_id           = d["transform_id"],
            asset_id               = d["asset_id"],
            category               = d.get("category", "other"),
            prompt                 = d.get("prompt", ""),
            negative_prompt        = d.get("negative_prompt", ""),
            target_style           = d.get("target_style", ""),
            target_view            = d.get("target_view", ""),
            preset_id              = d.get("preset_id", ""),
            strength               = d.get("strength", 0.28),
            steps                  = d.get("steps", 25),
            guidance               = d.get("guidance", 7.5),
            num_variants_requested = d.get("num_variants_requested", 1),
            variants               = variants,
            review_status          = d.get("review_status", "pending"),
            approved_variant_index = d.get("approved_variant_index"),
            backend_name           = d.get("backend_name", "sd15_img2img"),
            backend_params_used    = d.get("backend_params_used", {}),
            timestamp              = d.get("timestamp", 0.0),
            updated_timestamp      = d.get("updated_timestamp", 0.0),
        )
