"""schemas/generation.py — GenerationRequest and GenerationResult dataclasses.

These are the DTOs passed to and returned from every GenerationBackend.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GenerationRequest:
    """Input to any generation backend."""

    prompt: str
    negative_prompt: str = ""

    # --- Image conditioning ---
    # source_image_bytes: the object whose identity must be preserved (img2img / IP-Adapter)
    source_image_bytes: Optional[bytes] = None
    # style_ref_bytes: target visual style reference (IP-Adapter style branch)
    style_ref_bytes: Optional[bytes] = None
    # structural_ref_bytes: edges/depth/canny for ControlNet guidance
    structural_ref_bytes: Optional[bytes] = None

    # --- Geometry ---
    width: int = 512
    height: int = 512

    # --- Inference ---
    steps: int = 25
    guidance_scale: float = 7.5
    # strength is only meaningful for img2img-style inference
    strength: float = 0.28
    num_images: int = 1
    seed: Optional[int] = None

    # --- View change (Zero123) ---
    elevation_delta: float = 0.0   # degrees
    azimuth_delta: float = 30.0    # degrees

    # --- Backend-specific overrides ---
    # Anything not covered above goes here and is forwarded verbatim.
    backend_params: Dict[str, Any] = field(default_factory=dict)

    def uses_source_image(self) -> bool:
        return self.source_image_bytes is not None

    def uses_style_ref(self) -> bool:
        return self.style_ref_bytes is not None

    def uses_structural_ref(self) -> bool:
        return self.structural_ref_bytes is not None


@dataclass
class GenerationResult:
    """Output from any generation backend."""

    images: List[bytes]            # PNG bytes, one per requested image
    backend_name: str
    backend_params_used: Dict[str, Any]
    generation_time_s: float = 0.0
    seed_used: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None and len(self.images) > 0

    @classmethod
    def failure(cls, backend_name: str, error: str) -> "GenerationResult":
        return cls(
            images=[],
            backend_name=backend_name,
            backend_params_used={},
            generation_time_s=0.0,
            error=error,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialisable summary (no image bytes)."""
        return {
            "backend_name": self.backend_name,
            "success": self.success,
            "num_images": len(self.images),
            "generation_time_s": round(self.generation_time_s, 2),
            "seed_used": self.seed_used,
            "error": self.error,
            "metadata": self.metadata,
        }
