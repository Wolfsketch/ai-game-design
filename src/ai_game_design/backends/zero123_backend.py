"""backends/zero123_backend.py — Zero-1-to-3 novel-view synthesis backend.

Zero-1-to-3 generates a new view of a 3D object from a single source image
by conditioning on elevation, azimuth, and scale deltas.

Use case in this pipeline:
  - Push a front-facing barrel photo toward a semi-isometric game-asset angle
  - Generate a different viewpoint of a prop for tile placement diversity

Hardware note:
  Requires CUDA.  Model is ~3 GB.

Installation:
  pip install 'ai-game-design[sd15]'  (Zero123 is in diffusers)
"""
from __future__ import annotations

import io
import logging
from typing import Any, List, Optional

from ai_game_design.backends.base import GenerationBackend
from ai_game_design.schemas.generation import GenerationRequest, GenerationResult
from ai_game_design.constants import MODEL_ID_ZERO123

log = logging.getLogger(__name__)

_INSTALL_HINT = (
    "Zero123 requires: pip install 'ai-game-design[sd15]'  "
    "(diffusers>=0.27 which includes Zero1To3StableDiffusionPipeline)"
)


def _has_zero123() -> bool:
    try:
        from diffusers import Zero1To3StableDiffusionPipeline  # noqa: F401
        import torch  # noqa: F401
        return True
    except (ImportError, AttributeError):
        return False


class Zero123Backend(GenerationBackend):
    """Zero-1-to-3 novel-view synthesis via diffusers.

    Generates a new viewing angle of a 3D-consistent source image.
    Controlled by elevation_delta and azimuth_delta in the GenerationRequest.

    Typical use for game assets:
      azimuth_delta = 30–45 degrees (shift from front to 3/4 view)
      elevation_delta = 15–25 degrees (add slight top-down tilt)
    """

    def __init__(self) -> None:
        self._pipeline: Optional[Any] = None
        self._model_id: str = MODEL_ID_ZERO123

    # ── Identity ───────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "zero123"

    @property
    def display_name(self) -> str:
        return "Zero-1-to-3 (view shift)"

    @property
    def description(self) -> str:
        return (
            "Zero-1-to-3.  Novel-view synthesis: generate a new angle of a 3D object "
            "from a single source photo.  Useful for pushing front-facing prop photos "
            "toward semi-isometric game-asset angles."
        )

    # ── Capabilities ───────────────────────────────────────────────────

    @property
    def requires_cuda(self) -> bool:
        return True

    @property
    def supports_txt2img(self) -> bool:
        return False   # needs a source image

    @property
    def supports_img2img(self) -> bool:
        return True    # view-change is the primary mode

    @property
    def supports_style_ref(self) -> bool:
        return False

    @property
    def supports_structural_ref(self) -> bool:
        return False

    @property
    def supports_view_change(self) -> bool:
        return True    # this is what Zero123 is designed for

    # ── Availability ───────────────────────────────────────────────────

    def is_available(self) -> bool:
        return _has_zero123()

    # ── Lifecycle ──────────────────────────────────────────────────────

    def load(self, model_id: Optional[str] = None, **kwargs: Any) -> None:
        if not _has_zero123():
            raise ImportError(_INSTALL_HINT)
        if not self.cuda_available():
            raise RuntimeError(f"{self.display_name} requires a CUDA GPU.")

        import torch
        from diffusers import Zero1To3StableDiffusionPipeline  # type: ignore[import]

        mid = model_id or self._model_id
        log.info("Loading Zero123 pipeline: %s", mid)

        pipe = Zero1To3StableDiffusionPipeline.from_pretrained(
            mid,
            torch_dtype=torch.float16,
        ).to("cuda")
        pipe.enable_attention_slicing()
        self._pipeline = pipe
        self._model_id = mid

    def unload(self) -> None:
        if self._pipeline is not None:
            try:
                import torch
                del self._pipeline
                torch.cuda.empty_cache()
            except Exception:
                pass
            self._pipeline = None

    # ── Generation ─────────────────────────────────────────────────────

    def generate(self, request: GenerationRequest) -> GenerationResult:
        ok, reason = self.can_run()
        if not ok:
            return GenerationResult.failure(self.name, reason)
        if self._pipeline is None:
            return GenerationResult.failure(self.name, "Pipeline not loaded. Call backend.load() first.")
        if not request.uses_source_image():
            return GenerationResult.failure(
                self.name,
                "Zero123 requires source_image_bytes in GenerationRequest."
            )

        elevation = request.elevation_delta
        azimuth   = request.azimuth_delta
        scale     = float(request.backend_params.get("scale_delta", 0.0))

        params_used = {
            "backend": self.name,
            "model_id": self._model_id,
            "elevation_delta": elevation,
            "azimuth_delta": azimuth,
            "scale_delta": scale,
            "steps": request.steps,
            "guidance_scale": request.guidance_scale,
            "num_images": request.num_images,
            "seed": request.seed,
        }

        images: List[bytes] = []
        try:
            import torch
            from PIL import Image as _PIL  # type: ignore[import]

            generator = None
            if request.seed is not None:
                generator = torch.Generator("cuda").manual_seed(request.seed)

            source = _PIL.open(io.BytesIO(request.source_image_bytes)).convert("RGB")  # type: ignore[arg-type]

            for _ in range(request.num_images):
                out = self._pipeline(
                    input_imgs=source,
                    prompt_imgs=source,
                    elevation_cond=torch.tensor([[elevation]]).to("cuda"),
                    azimuth_cond=torch.tensor([[azimuth]]).to("cuda"),
                    scale_cond=torch.tensor([[scale]]).to("cuda"),
                    num_inference_steps=request.steps,
                    guidance_scale=request.guidance_scale,
                    generator=generator,
                )
                images.append(_pil_to_png(out.images[0]))

        except Exception as exc:
            log.exception("Zero123Backend.generate failed")
            return GenerationResult.failure(self.name, str(exc))

        return GenerationResult(
            images=images,
            backend_name=self.name,
            backend_params_used=params_used,
            seed_used=request.seed,
        )


def _pil_to_png(pil_img) -> bytes:  # type: ignore[type-arg]
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()
