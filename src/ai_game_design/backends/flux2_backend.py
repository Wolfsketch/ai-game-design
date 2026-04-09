"""backends/flux2_backend.py — FLUX.2 [dev] / [schnell] backend.

FLUX.2 is the preferred modern generation backend.
- Much better image quality than SD1.5
- FLUX.1-dev: high quality, slower (50 steps guidance-distilled)
- FLUX.1-schnell: fast, 4 steps, no guidance

Hardware note:
  FLUX.2 requires ~16 GB VRAM for bfloat16.
  CPU inference is technically possible but takes hours per image.
  This backend marks requires_cuda = True.

Installation:
  pip install 'ai-game-design[flux2]'
"""
from __future__ import annotations

import io
import logging
from typing import Any, List, Optional

from ai_game_design.backends.base import GenerationBackend
from ai_game_design.schemas.generation import GenerationRequest, GenerationResult
from ai_game_design.constants import MODEL_ID_FLUX2_DEV, MODEL_ID_FLUX2_SCHNELL

log = logging.getLogger(__name__)

_INSTALL_HINT = (
    "FLUX.2 requires: pip install 'ai-game-design[flux2]'  "
    "(torch>=2.2, diffusers>=0.30, sentencepiece)"
)


def _has_flux() -> bool:
    try:
        import diffusers
        import torch
        # FluxPipeline was added in diffusers 0.29+
        from diffusers import FluxPipeline  # noqa: F401
        return True
    except (ImportError, AttributeError):
        return False


class Flux2Backend(GenerationBackend):
    """FLUX.2 [dev] or [schnell] via diffusers FluxPipeline / FluxImg2ImgPipeline.

    This is the preferred generation backend for new runs.
    Use FLUX.1-schnell for rapid iteration (4 steps, no CFG).
    Use FLUX.1-dev for final-quality outputs (50 steps, guidance distillation).
    """

    def __init__(self, variant: str = "dev") -> None:
        """
        Args:
            variant: "dev" or "schnell"
        """
        if variant not in ("dev", "schnell"):
            raise ValueError("variant must be 'dev' or 'schnell'")
        self._variant = variant
        self._pipeline: Optional[Any] = None
        self._model_id: str = MODEL_ID_FLUX2_DEV if variant == "dev" else MODEL_ID_FLUX2_SCHNELL

    # ── Identity ───────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return f"flux2_{self._variant}"

    @property
    def display_name(self) -> str:
        return f"FLUX.2 [{self._variant}]"

    @property
    def description(self) -> str:
        if self._variant == "dev":
            return (
                "FLUX.1-dev — high-quality modern diffusion model.  "
                "Much better detail, coherence, and style control than SD1.5.  "
                "~50 inference steps.  Requires ≥16 GB VRAM."
            )
        return (
            "FLUX.1-schnell — fast 4-step distilled model.  "
            "Good for rapid iteration and preview generation.  "
            "Requires ≥12 GB VRAM."
        )

    # ── Capabilities ───────────────────────────────────────────────────

    @property
    def requires_cuda(self) -> bool:
        return True   # FLUX.2 on CPU takes many hours

    @property
    def supports_txt2img(self) -> bool:
        return True

    @property
    def supports_img2img(self) -> bool:
        return True   # via FluxImg2ImgPipeline

    @property
    def supports_style_ref(self) -> bool:
        # FLUX IP-Adapter is experimental (not stable in diffusers yet)
        return False

    @property
    def supports_structural_ref(self) -> bool:
        # FLUX ControlNet is emerging but not stable in diffusers yet
        return False

    # ── Availability ───────────────────────────────────────────────────

    def is_available(self) -> bool:
        return _has_flux()

    # ── Lifecycle ──────────────────────────────────────────────────────

    def load(self, model_id: Optional[str] = None, **kwargs: Any) -> None:
        if not _has_flux():
            raise ImportError(_INSTALL_HINT)
        if self.requires_cuda and not self.cuda_available():
            raise RuntimeError(
                f"{self.display_name} requires a CUDA GPU (≥16 GB VRAM for dev, ≥12 GB for schnell)."
            )

        import torch
        from diffusers import FluxPipeline  # type: ignore[import]

        mid = model_id or self._model_id
        log.info("Loading FLUX.2 [%s] pipeline: %s", self._variant, mid)

        pipe = FluxPipeline.from_pretrained(
            mid,
            torch_dtype=torch.bfloat16,
            **{k: v for k, v in kwargs.items()},
        )
        pipe.enable_model_cpu_offload()   # keeps VRAM manageable on 16 GB cards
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

        params_used = {
            "backend": self.name,
            "model_id": self._model_id,
            "variant": self._variant,
            "steps": request.steps,
            "guidance_scale": request.guidance_scale,
            "num_images": request.num_images,
            "seed": request.seed,
        }

        try:
            import torch
            from PIL import Image as _PIL  # type: ignore[import]

            generator = None
            if request.seed is not None:
                generator = torch.Generator("cuda").manual_seed(request.seed)

            # FLUX schnell ignores guidance_scale (set to 0.0 internally)
            guidance = 0.0 if self._variant == "schnell" else request.guidance_scale
            steps = request.steps if self._variant != "schnell" else min(request.steps, 4)

            images: List[bytes] = []

            if request.uses_source_image():
                # img2img path
                from diffusers import FluxImg2ImgPipeline  # type: ignore[import]
                if not isinstance(self._pipeline, FluxImg2ImgPipeline):
                    # Reload as img2img variant if needed
                    img_pipe = FluxImg2ImgPipeline.from_pretrained(
                        self._model_id, torch_dtype=torch.bfloat16
                    )
                    img_pipe.enable_model_cpu_offload()
                else:
                    img_pipe = self._pipeline

                init_image = _PIL.open(io.BytesIO(request.source_image_bytes)).convert("RGB")  # type: ignore[arg-type]
                for _ in range(request.num_images):
                    out = img_pipe(
                        prompt=request.prompt,
                        image=init_image,
                        strength=request.strength,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        generator=generator,
                    )
                    images.append(_pil_to_png(out.images[0]))
            else:
                # txt2img path
                for _ in range(request.num_images):
                    out = self._pipeline(
                        prompt=request.prompt,
                        height=request.height,
                        width=request.width,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        generator=generator,
                    )
                    images.append(_pil_to_png(out.images[0]))

        except Exception as exc:
            log.exception("Flux2Backend.generate failed")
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
