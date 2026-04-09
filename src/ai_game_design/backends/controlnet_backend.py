"""backends/controlnet_backend.py — ControlNet structural guidance backend.

ControlNet adds spatial/structural conditioning to SD1.5 generation.
The structural_ref_bytes in GenerationRequest can be:
  - a pre-processed canny edge map
  - a depth map
  - a raw image (auto-preprocessed if controlnet_aux is installed)

Use cases in this pipeline:
  - Tile generation with enforced edge structure
  - Asset transforms where silhouette must be preserved exactly
  - Tile grid-pattern enforcement

Recommended ControlNet models:
  - lllyasviel/control_v11p_sd15_canny    (edge-guided)
  - lllyasviel/control_v11f1p_sd15_depth  (depth-guided)

Installation:
  pip install 'ai-game-design[controlnet]'
  # controlnet_aux is optional but needed for auto-preprocessing
"""
from __future__ import annotations

import io
import logging
from typing import Any, List, Optional

from ai_game_design.backends.base import GenerationBackend
from ai_game_design.schemas.generation import GenerationRequest, GenerationResult
from ai_game_design.constants import MODEL_ID_SD15, MODEL_ID_CONTROLNET_CANNY, MODEL_ID_CONTROLNET_DEPTH

log = logging.getLogger(__name__)

_INSTALL_HINT = (
    "ControlNet requires: pip install 'ai-game-design[controlnet]'  "
    "(torch>=2.0, diffusers>=0.27, controlnet_aux>=0.0.7)"
)


def _has_controlnet() -> bool:
    try:
        import diffusers
        import torch
        from diffusers import ControlNetModel  # noqa: F401
        return True
    except (ImportError, AttributeError):
        return False


class ControlNetBackend(GenerationBackend):
    """SD1.5 + ControlNet — structural-guidance-driven generation.

    Accepts structural_ref_bytes as a condition image.
    Auto-preprocesses via canny edge detection if controlnet_aux is installed,
    otherwise expects a pre-processed edge/depth map.
    """

    _CONDITIONING_MODES = ("canny", "depth")

    def __init__(self, conditioning: str = "canny") -> None:
        """
        Args:
            conditioning: "canny" | "depth"
        """
        if conditioning not in self._CONDITIONING_MODES:
            raise ValueError(f"conditioning must be one of {self._CONDITIONING_MODES}")
        self._conditioning = conditioning
        self._pipeline: Optional[Any] = None
        self._controlnet_model: Optional[Any] = None
        self._model_id: str = MODEL_ID_SD15

    # ── Identity ───────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return f"controlnet_sd15_{self._conditioning}"

    @property
    def display_name(self) -> str:
        return f"ControlNet SD1.5 ({self._conditioning})"

    @property
    def description(self) -> str:
        return (
            f"SD1.5 + ControlNet ({self._conditioning}).  "
            "Structural guidance via edge/depth condition image.  "
            "Best for tile generation with enforced structure or exact-silhouette asset transforms."
        )

    # ── Capabilities ───────────────────────────────────────────────────

    @property
    def requires_cuda(self) -> bool:
        return True

    @property
    def supports_txt2img(self) -> bool:
        return True

    @property
    def supports_img2img(self) -> bool:
        return False   # use it as txt2img + structural conditioning

    @property
    def supports_style_ref(self) -> bool:
        return False

    @property
    def supports_structural_ref(self) -> bool:
        return True   # this is the whole point of this backend

    # ── Availability ───────────────────────────────────────────────────

    def is_available(self) -> bool:
        return _has_controlnet()

    # ── Lifecycle ──────────────────────────────────────────────────────

    def load(self, model_id: Optional[str] = None, **kwargs: Any) -> None:
        if not _has_controlnet():
            raise ImportError(_INSTALL_HINT)
        if not self.cuda_available():
            raise RuntimeError(f"{self.display_name} requires a CUDA GPU.")

        import torch
        from diffusers import ControlNetModel, StableDiffusionControlNetPipeline  # type: ignore[import]

        cn_model_id = (
            kwargs.get("controlnet_model_id") or
            (MODEL_ID_CONTROLNET_CANNY if self._conditioning == "canny" else MODEL_ID_CONTROLNET_DEPTH)
        )
        base_mid = model_id or self._model_id
        log.info("Loading ControlNet (%s) on %s", cn_model_id, base_mid)

        controlnet = ControlNetModel.from_pretrained(cn_model_id, torch_dtype=torch.float16)
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            base_mid,
            controlnet=controlnet,
            torch_dtype=torch.float16,
            safety_checker=None,
        ).to("cuda")
        pipe.enable_attention_slicing()

        self._controlnet_model = controlnet
        self._pipeline = pipe
        self._model_id = base_mid

    def unload(self) -> None:
        if self._pipeline is not None:
            try:
                import torch
                del self._pipeline
                del self._controlnet_model
                torch.cuda.empty_cache()
            except Exception:
                pass
            self._pipeline = None
            self._controlnet_model = None

    # ── Generation ─────────────────────────────────────────────────────

    def generate(self, request: GenerationRequest) -> GenerationResult:
        ok, reason = self.can_run()
        if not ok:
            return GenerationResult.failure(self.name, reason)
        if self._pipeline is None:
            return GenerationResult.failure(self.name, "Pipeline not loaded. Call backend.load() first.")
        if not request.uses_structural_ref():
            return GenerationResult.failure(
                self.name,
                "ControlNet backend requires structural_ref_bytes in the GenerationRequest."
            )

        cn_scale = float(request.backend_params.get("controlnet_conditioning_scale", 0.8))
        params_used = {
            "backend": self.name,
            "conditioning": self._conditioning,
            "model_id": self._model_id,
            "controlnet_conditioning_scale": cn_scale,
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

            # Build / auto-preprocess the control image
            control_image = _prepare_control_image(
                request.structural_ref_bytes,  # type: ignore[arg-type]
                self._conditioning,
            )

            for _ in range(request.num_images):
                out = self._pipeline(
                    prompt=request.prompt,
                    negative_prompt=request.negative_prompt or None,
                    image=control_image,
                    controlnet_conditioning_scale=cn_scale,
                    num_inference_steps=request.steps,
                    guidance_scale=request.guidance_scale,
                    width=request.width,
                    height=request.height,
                    generator=generator,
                )
                images.append(_pil_to_png(out.images[0]))

        except Exception as exc:
            log.exception("ControlNetBackend.generate failed")
            return GenerationResult.failure(self.name, str(exc))

        return GenerationResult(
            images=images,
            backend_name=self.name,
            backend_params_used=params_used,
            seed_used=request.seed,
        )


def _prepare_control_image(image_bytes: bytes, conditioning: str):  # type: ignore[return]
    """Convert raw image bytes into a control image for ControlNet.

    If controlnet_aux is available, applies the appropriate preprocessor.
    Otherwise, treats the input as already-preprocessed.
    """
    from PIL import Image as _PIL  # type: ignore[import]
    img = _PIL.open(io.BytesIO(image_bytes)).convert("RGB")

    if conditioning == "canny":
        try:
            from controlnet_aux import CannyDetector  # type: ignore[import]
            processor = CannyDetector()
            return processor(img)
        except ImportError:
            # Fall back to basic PIL edge detection
            from PIL import ImageFilter
            return img.filter(ImageFilter.FIND_EDGES).convert("RGB")
    elif conditioning == "depth":
        try:
            from controlnet_aux import MidasDetector  # type: ignore[import]
            processor = MidasDetector.from_pretrained("lllyasviel/Annotators")
            return processor(img)
        except ImportError:
            # No depth preprocessor available — return original
            log.warning("MidasDetector not available; using raw image as depth condition.")
            return img
    return img


def _pil_to_png(pil_img) -> bytes:  # type: ignore[type-arg]
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()
