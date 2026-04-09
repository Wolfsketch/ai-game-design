"""schemas/assets.py — Asset metadata schema as dataclasses.

The on-disk format is JSON (flat dict from AssetMetadata.to_dict()).
These are read/written by storage/assets_store.py.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class AssetMetadata:
    """Full metadata for one uploaded reference asset."""

    asset_id: str
    display_name: str
    category: str
    original_filename: str
    safe_stem: str

    # Relative paths (relative to DATA_DIR)
    source_path: str
    normalized_source_path: Optional[str] = None
    normalization_info: Dict[str, Any] = field(default_factory=dict)

    transformed_paths: List[str] = field(default_factory=list)
    approved_paths:    List[str] = field(default_factory=list)
    preview_paths:     List[str] = field(default_factory=list)

    tags:              List[str] = field(default_factory=list)
    style_notes:       str = ""
    scale_hint:        str = "small_prop"
    allowed_archetypes:  List[str] = field(default_factory=list)
    allowed_tile_roles:  List[str] = field(default_factory=lambda: ["any"])

    status:  str = "raw"     # raw | cleaned | transformed | approved
    source:  str = "uploaded"

    added_timestamp:   float = field(default_factory=time.time)
    updated_timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "asset_id":               self.asset_id,
            "display_name":           self.display_name,
            "category":               self.category,
            "original_filename":      self.original_filename,
            "safe_stem":              self.safe_stem,
            "source_path":            self.source_path,
            "normalized_source_path": self.normalized_source_path,
            "normalization_info":     self.normalization_info,
            "transformed_paths":      self.transformed_paths,
            "approved_paths":         self.approved_paths,
            "preview_paths":          self.preview_paths,
            "tags":                   self.tags,
            "style_notes":            self.style_notes,
            "scale_hint":             self.scale_hint,
            "allowed_archetypes":     self.allowed_archetypes,
            "allowed_tile_roles":     self.allowed_tile_roles,
            "status":                 self.status,
            "source":                 self.source,
            "added_timestamp":        self.added_timestamp,
            "updated_timestamp":      self.updated_timestamp,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AssetMetadata":
        return cls(
            asset_id               = d["asset_id"],
            display_name           = d.get("display_name", d["asset_id"]),
            category               = d["category"],
            original_filename      = d.get("original_filename", ""),
            safe_stem              = d.get("safe_stem", ""),
            source_path            = d["source_path"],
            normalized_source_path = d.get("normalized_source_path"),
            normalization_info     = d.get("normalization_info", {}),
            transformed_paths      = d.get("transformed_paths", []),
            approved_paths         = d.get("approved_paths", []),
            preview_paths          = d.get("preview_paths", []),
            tags                   = d.get("tags", []),
            style_notes            = d.get("style_notes", ""),
            scale_hint             = d.get("scale_hint", "small_prop"),
            allowed_archetypes     = d.get("allowed_archetypes", []),
            allowed_tile_roles     = d.get("allowed_tile_roles", ["any"]),
            status                 = d.get("status", "raw"),
            source                 = d.get("source", "uploaded"),
            added_timestamp        = d.get("added_timestamp", 0.0),
            updated_timestamp      = d.get("updated_timestamp", 0.0),
        )
