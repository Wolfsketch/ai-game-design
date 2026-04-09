"""backends/ip_adapter_backend.py — IP-Adapter conditioning backend.

IP-Adapter adds image-based conditioning on top of SD1.5 (or SDXL).
It has two conditioning channels:
  - content / identity branch: drives WHAT the generated image looks like
  - style branch: drives HOW it looks (palette, texture, style)

This backend is the best current option for identity-preserving asset transforms:
  source_image_bytes  →  IP-Adapter identity conditioning (content branch)
  style_ref_bytes     →  IP-Adapter style conditioning (style branch)
  prompt              →  text guidance (still matters for composition)

Hardware: Requires CUDA.  SD1.5 IP-Adapter loads alongside the base pipeline.

Installation:
  pip install 'ai-game-design[ip_adapter]'
"""
from __future__ import annotations

import io
import logging
from typing import Any, List, Optional

from ai_game_design.backends.base import GenerationBackend
from ai_game_design.schemas.generation import GenerationRequest, GenerationResult
from ai_game_design.constants import MODEL_ID_SD15, MODEL_ID_IP_ADAPTER

log = logging.getLogger(__name__)

_INSTALL_HINT = (
    "IP-Adapter requires: pip install 'ai-game-design[ip_adapter]'  "
    "(torch>=2.0, diffusers>=0.27, transformers>=4.38)"
)


def _has_ip_adapter() -> bool:
    try:
        import diffusers
        import torch
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


class IPAdapterBackend(GenerationBackend):
    """SD1.5 + IP-Adapter — image-conditioned generation with identity + style steering.

    Best use cases:
    - Transform a barrel photo into a Fallout-style game prop while preserving shape
    - Condition on a target reference to steer toward a specific visual style

    Content scale (ip_adapter_scale):
      Higher → output looks more like the source image
      Lower  → text prompt dominates, source image is only a hint
      Recommended for asset transforms: 0.5–0.7 for identity, 0.3–0.5 for style
    """

    def __init__(self) -> None:
        self._pipeline: Optional[Any] = None
        self._model_id: str = MODEL_ID_SD15

    # ── Identity ───────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "ip_adapter_sd15"

    @property
    def display_name(self) -> str:
        return "IP-Adapter (SD1.5)"

    @property
    def description(self) -> str:
        return (
            "SD1.5 + IP-Adapter.  Image-conditioned generation: condition on source "
            "identity and/or target style reference.  Best current option for "
            "identity-preserving asset transforms without ControlNet pre-processing."
        )

    # ── Capabilities ───────────────────────────────────────────────────

    @property
    def requires_cuda(self) -> bool:
        return True

    @property
    def supports_txt2img(self) -> bool:
        return True   # IP-Adapter with no ref image degrades to SD1.5 txt2img

    @property
    def supports_img2img(self) -> bool:
        return True   # can also use StyleAligned / img2img + IP-Adapter

    @property
    def supports_style_ref(self) -> bool:
        return True   # IP-Adapter style branch

    @property
    def supports_structural_ref(self) -> bool:
        return False   # combine with controlnet_sd15 for structural conditioning

    # ── Availability ───────────────────────────────────────────────────

    def is_available(self) -> bool:
        return _has_ip_adapter()

    # ── Lifecycle ──────────────────────────────────────────────────────

    def load(self, model_id: Optional[str] = None, **kwargs: Any) -> None:
        if not _has_ip_adapter():
            raise ImportError(_INSTALL_HINT)
        if not self.cuda_available():
            raise RuntimeError(f"{self.display_name} requires a CUDA GPU.")

        import torch
        from diffusers import StableDiffusionPipeline  # type: ignore[import]

        mid = model_id or self._model_id
        log.info("Loading IP-Adapter pipeline: %s", mid)

        pipe = StableDiffusionPipeline.from_pretrained(
            mid,
            torch_dtype=torch.float16,
            safety_checker=None,
        ).to("cuda")

        # Load IP-Adapter weights for SD1.5
        ip_adapter_repo = kwargs.get("ip_adapter_repo", MODEL_ID_IP_ADAPTER)
        ip_adapter_subfolder = kwargs.get("ip_adapter_subfolder", "models")
        ip_adapter_weight = kwargs.get("ip_adapter_weight_name", "ip-adapter_sd15.bin")
        pipe.load_ip_adapter(
            ip_adapter_repo,
            subfolder=ip_adapter_subfolder,
            weight_name=ip_adapter_weight,
        )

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

        # IP-Adapter scale: how strongly the reference image drives the output
        identity_scale = float(request.backend_params.get("ip_adapter_identity_scale", 0.6))
        style_scale    = float(request.backend_params.get("ip_adapter_style_scale", 0.4))

        params_used = {
            "backend": self.name,
            "model_id": self._model_id,
            "steps": request.steps,
            "guidance_scale": request.guidance_scale,
            "strength": request.strength if request.uses_source_image() else None,
            "ip_adapter_identity_scale": identity_scale,
            "ip_adapter_style_scale": style_scale,
            "has_style_ref": request.uses_style_ref(),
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

            # Build IP-Adapter image inputs
            # If we have BOTH identity and style refs, use both separately
            ip_images: List[Any] = []
            if request.uses_source_image():
                ip_images.append(_PIL.open(io.BytesIO(request.source_image_bytes)).convert("RGB"))  # type: ignore[arg-type]
            if request.uses_style_ref():
                ip_images.append(_PIL.open(io.BytesIO(request.style_ref_bytes)).convert("RGB"))  # type: ignore[arg-type]

            # Set IP-Adapter scale(s)
            if len(ip_images) == 2:
                self._pipeline.set_ip_adapter_scale([identity_scale, style_scale])
            elif len(ip_images) == 1:
                self._pipeline.set_ip_adapter_scale(identity_scale)
            else:
                self._pipeline.set_ip_adapter_scale(0.0)

            ip_input = ip_images if ip_images else None

            for _ in range(request.num_images):
                out = self._pipeline(
                    prompt=request.prompt,
                    negative_prompt=request.negative_prompt or None,
                    ip_adapter_image=ip_input,
                    num_inference_steps=request.steps,
                    guidance_scale=request.guidance_scale,
                    width=request.width,
                    height=request.height,
                    generator=generator,
                )
                images.append(_pil_to_png(out.images[0]))

        except Exception as exc:
            log.exception("IPAdapterBackend.generate failed")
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
