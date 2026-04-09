"""backends/sd15_backend.py — Stable Diffusion 1.5 txt2img + img2img backend.

Baseline / fallback backend.  Decent on CPU but very slow.
SD1.5 img2img at strength ≤ 0.35 is the current identity-preserving workhorse
until FLUX.2 or IP-Adapter are wired in.
"""
from __future__ import annotations

import io
import logging
from typing import Any, List, Optional

from ai_game_design.backends.base import GenerationBackend
from ai_game_design.schemas.generation import GenerationRequest, GenerationResult

log = logging.getLogger(__name__)

_INSTALL_HINT = (
    "Install SD1.5 dependencies: "
    "pip install 'ai-game-design[sd15]'"
)


def _has_diffusers() -> bool:
    try:
        import diffusers  # noqa: F401
        import torch      # noqa: F401
        return True
    except ImportError:
        return False


class SD15Backend(GenerationBackend):
    """Stable Diffusion 1.5 via diffusers StableDiffusionPipeline / Img2ImgPipeline."""

    # ── Identity ───────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "sd15_img2img"

    @property
    def display_name(self) -> str:
        return "SD 1.5 (img2img)"

    @property
    def description(self) -> str:
        return (
            "Stable Diffusion 1.5 via diffusers.  Baseline / fallback backend.  "
            "Use strength ≤ 0.35 for identity-preserving asset transforms.  "
            "Runs on CPU but is very slow; CUDA strongly recommended."
        )

    # ── Capabilities ───────────────────────────────────────────────────

    @property
    def requires_cuda(self) -> bool:
        return False   # runs on CPU; just painfully slow

    @property
    def cuda_recommended(self) -> bool:
        return True

    @property
    def supports_txt2img(self) -> bool:
        return True

    @property
    def supports_img2img(self) -> bool:
        return True

    @property
    def supports_style_ref(self) -> bool:
        return False   # use ip_adapter_sd15 for style conditioning

    @property
    def supports_structural_ref(self) -> bool:
        return False   # use controlnet_sd15 for structural conditioning

    # ── Availability ───────────────────────────────────────────────────

    def is_available(self) -> bool:
        return _has_diffusers()

    # ── Lifecycle ──────────────────────────────────────────────────────

    def load(self, model_id: str = "runwayml/stable-diffusion-v1-5", **kwargs: Any) -> None:
        if not _has_diffusers():
            raise ImportError(_INSTALL_HINT)
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline  # type: ignore[import]

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("Loading SD1.5 pipeline: %s on %s", model_id, device)

        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            safety_checker=None,
            **{k: v for k, v in kwargs.items() if k not in ("safety_checker",)},
        )
        pipe = pipe.to(device)
        if device == "cuda":
            pipe.enable_attention_slicing()
        self._pipeline = pipe
        self._model_id = model_id

    def unload(self) -> None:
        if self._pipeline is not None:
            try:
                import torch
                del self._pipeline
                if torch.cuda.is_available():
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

        images: List[bytes] = []
        params_used = {
            "backend": self.name,
            "model_id": getattr(self, "_model_id", "unknown"),
            "steps": request.steps,
            "guidance_scale": request.guidance_scale,
            "strength": request.strength if request.uses_source_image() else None,
            "num_images": request.num_images,
            "seed": request.seed,
        }

        try:
            import torch
            from PIL import Image as _PIL  # type: ignore[import]

            generator = None
            if request.seed is not None:
                generator = torch.Generator().manual_seed(request.seed)

            if request.uses_source_image():
                # img2img path
                init_image = _PIL.open(io.BytesIO(request.source_image_bytes)).convert("RGB")  # type: ignore[arg-type]
                for _ in range(request.num_images):
                    out = self._pipeline(
                        prompt=request.prompt,
                        negative_prompt=request.negative_prompt or None,
                        image=init_image,
                        strength=request.strength,
                        num_inference_steps=request.steps,
                        guidance_scale=request.guidance_scale,
                        generator=generator,
                    )
                    images.append(_pil_to_png(out.images[0]))
            else:
                # txt2img path (using the img2img pipeline in full-noise mode)
                from diffusers import StableDiffusionPipeline  # type: ignore[import]
                import torch as _torch
                dtype = _torch.float16 if _torch.cuda.is_available() else _torch.float32
                device = "cuda" if _torch.cuda.is_available() else "cpu"
                txt_pipe = StableDiffusionPipeline.from_pretrained(
                    getattr(self, "_model_id", "runwayml/stable-diffusion-v1-5"),
                    torch_dtype=dtype, safety_checker=None,
                ).to(device)
                out = txt_pipe(
                    prompt=request.prompt,
                    negative_prompt=request.negative_prompt or None,
                    width=request.width,
                    height=request.height,
                    num_inference_steps=request.steps,
                    guidance_scale=request.guidance_scale,
                    num_images_per_prompt=request.num_images,
                    generator=generator,
                )
                images = [_pil_to_png(img) for img in out.images]

        except Exception as exc:
            log.exception("SD15Backend.generate failed")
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
