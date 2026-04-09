"""backends/base.py — Abstract base class for every generation backend.

To add a new backend:
  1. Subclass GenerationBackend
  2. Implement all abstract properties and generate()
  3. Register it in backends/registry.py
"""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from ai_game_design.schemas.generation import GenerationRequest, GenerationResult

log = logging.getLogger(__name__)


class GenerationBackend(ABC):
    """Pluggable image-generation backend.

    Every backend follows the same contract:
    - report its capabilities honestly via properties
    - refuse gracefully when required libraries are not installed
    - refuse gracefully when CUDA is required but not available
    - persist all relevant parameters in GenerationResult.backend_params_used
    """

    # ── Abstract identity ──────────────────────────────────────────────

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this backend (used in logs and manifests)."""

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Human-readable name for UI display."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Short description of what this backend does and when to use it."""

    # ── Hardware requirements ──────────────────────────────────────────

    @property
    @abstractmethod
    def requires_cuda(self) -> bool:
        """True if this backend cannot run on CPU-only hardware at usable speed."""

    @property
    def cuda_recommended(self) -> bool:
        """True if CUDA is strongly recommended even if CPU fallback exists."""
        return self.requires_cuda

    # ── Capability flags ───────────────────────────────────────────────

    @property
    @abstractmethod
    def supports_txt2img(self) -> bool:
        """Can generate from text prompt alone (no source image)."""

    @property
    @abstractmethod
    def supports_img2img(self) -> bool:
        """Can generate from a source image + prompt (identity-preserving)."""

    @property
    @abstractmethod
    def supports_style_ref(self) -> bool:
        """Can condition on a style-reference image (e.g. IP-Adapter style branch)."""

    @property
    @abstractmethod
    def supports_structural_ref(self) -> bool:
        """Can condition on a structural-reference image (e.g. ControlNet canny/depth)."""

    @property
    def supports_view_change(self) -> bool:
        """Can shift object viewpoint (e.g. Zero123)."""
        return False

    # ── Availability ───────────────────────────────────────────────────

    @abstractmethod
    def is_available(self) -> bool:
        """Return True iff the required Python packages are installed."""

    def cuda_available(self) -> bool:
        """Return True iff CUDA is present at runtime."""
        try:
            import torch  # type: ignore[import]
            return torch.cuda.is_available()
        except ImportError:
            return False

    def can_run(self) -> tuple[bool, str]:
        """Return (can_run, reason_if_not).

        Checks both package availability and (if needed) CUDA availability.
        """
        if not self.is_available():
            return False, f"{self.display_name} requires packages that are not installed."
        if self.requires_cuda and not self.cuda_available():
            return False, (
                f"{self.display_name} requires a CUDA GPU. "
                "CPU inference is too slow to be practical."
            )
        return True, ""

    # ── Lifecycle ──────────────────────────────────────────────────────

    @abstractmethod
    def load(self, model_id: str, **kwargs: Any) -> None:
        """Load / initialise the underlying model pipeline."""

    @abstractmethod
    def unload(self) -> None:
        """Release GPU memory and cached model state."""

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    _pipeline: Optional[Any] = None  # subclasses set this in load()

    # ── Generation ─────────────────────────────────────────────────────

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Run generation.  Must return a GenerationResult even on failure."""

    def _timed_generate(self, request: GenerationRequest) -> GenerationResult:
        """Wrap generate() with timing and error capture."""
        ok, reason = self.can_run()
        if not ok:
            return GenerationResult.failure(self.name, reason)
        t0 = time.perf_counter()
        try:
            result = self.generate(request)
            result.generation_time_s = time.perf_counter() - t0
            return result
        except Exception as exc:
            log.exception("Backend %s raised during generate()", self.name)
            return GenerationResult.failure(self.name, str(exc))

    # ── Introspection ──────────────────────────────────────────────────

    def capability_summary(self) -> Dict[str, Any]:
        ok, reason = self.can_run()
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "requires_cuda": self.requires_cuda,
            "cuda_available": self.cuda_available(),
            "supports_txt2img": self.supports_txt2img,
            "supports_img2img": self.supports_img2img,
            "supports_style_ref": self.supports_style_ref,
            "supports_structural_ref": self.supports_structural_ref,
            "supports_view_change": self.supports_view_change,
            "is_available": self.is_available(),
            "can_run": ok,
            "blocked_reason": reason,
            "is_loaded": self.is_loaded,
        }

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r} loaded={self.is_loaded}>"
