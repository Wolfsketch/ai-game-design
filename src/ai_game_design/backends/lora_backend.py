"""backends/lora_backend.py — LoRA-on-SD1.5 backend.

Loads a LoRA checkpoint on top of Stable Diffusion 1.5 and runs img2img
(or txt2img) inference.

Use case:
  After a LoRA has been trained on your approved assets / tile variants,
  fine-tune generation to match your specific asset style.

Configuration:
  lora_path    — path to .safetensors or directory of LoRA weights
  lora_scale   — blending scale (0.0 = base model only, 1.0 = full LoRA)

Both can be passed via:
  config["lora_path"] / config["lora_scale"]   (loaded at load() time)
  request.backend_params["lora_path"] / ["lora_scale"]  (per-request override)

Installation:
  pip install 'ai-game-design[sd15]'
"""
from __future__ import annotations

import io
import logging
from typing import Any, List, Optional

from ai_game_design.backends.base import GenerationBackend
from ai_game_design.schemas.generation import GenerationRequest, GenerationResult
from ai_game_design.constants import MODEL_ID_SD15

log = logging.getLogger(__name__)

_INSTALL_HINT = "LoRA backend requires: pip install 'ai-game-design[sd15]'"


def _has_sd15() -> bool:
    try:
        import diffusers  # noqa: F401
        import torch      # noqa: F401
        return True
    except ImportError:
        return False


class LoRABackend(GenerationBackend):
    """Stable Diffusion 1.5 with a LoRA adapter fused at load time.

    The base pipeline is identical to SD15Backend, but after loading
    the base weights, lora_weights are applied via load_lora_weights()
    and optionally fused via fuse_lora(lora_scale).
    """

    def __init__(self, lora_path: Optional[str] = None, lora_scale: float = 1.0) -> None:
        self._lora_path   = lora_path
        self._lora_scale  = lora_scale
        self._pipeline: Optional[Any] = None
        self._pipe_txt: Optional[Any] = None
        self._model_id = MODEL_ID_SD15

    # ── Identity ───────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "lora_sd15"

    @property
    def display_name(self) -> str:
        return "SD1.5 + LoRA"

    @property
    def description(self) -> str:
        return (
            "Stable Diffusion 1.5 with a fine-tuned LoRA adapter.  "
            "Train a LoRA on your approved asset transforms to lock in your "
            "project's colour palette and style before generating new variants."
        )

    # ── Capabilities ───────────────────────────────────────────────────

    @property
    def requires_cuda(self) -> bool:
        return False   # slow on CPU but technically works

    @property
    def supports_txt2img(self) -> bool:
        return True

    @property
    def supports_img2img(self) -> bool:
        return True

    @property
    def supports_style_ref(self) -> bool:
        return False

    @property
    def supports_structural_ref(self) -> bool:
        return False

    # ── Availability ───────────────────────────────────────────────────

    def is_available(self) -> bool:
        return _has_sd15()

    # ── Lifecycle ──────────────────────────────────────────────────────

    def load(self, model_id: Optional[str] = None, **kwargs: Any) -> None:  # type: ignore[override]
        if not _has_sd15():
            raise ImportError(_INSTALL_HINT)

        import torch
        from diffusers import (  # type: ignore[import]
            StableDiffusionImg2ImgPipeline,
            StableDiffusionPipeline,
        )

        lora_path  = kwargs.get("lora_path",  self._lora_path)
        lora_scale = float(kwargs.get("lora_scale", self._lora_scale))
        mid        = model_id or self._model_id

        device  = "cuda" if self.cuda_available() else "cpu"
        dtype   = torch.float16 if self.cuda_available() else torch.float32

        log.info("Loading LoRA base pipeline: %s  (lora_path=%s, scale=%.2f)", mid, lora_path, lora_scale)

        # --- img2img pipeline ---
        pipe_img = StableDiffusionImg2ImgPipeline.from_pretrained(mid, torch_dtype=dtype)
        if lora_path:
            pipe_img.load_lora_weights(lora_path)
            pipe_img.fuse_lora(lora_scale=lora_scale)
        pipe_img = pipe_img.to(device)
        pipe_img.enable_attention_slicing()
        self._pipeline = pipe_img

        # --- txt2img pipeline (shares VAE / text_encoder for minimal VRAM overhead) ---
        pipe_txt = StableDiffusionPipeline.from_pretrained(mid, torch_dtype=dtype)
        if lora_path:
            pipe_txt.load_lora_weights(lora_path)
            pipe_txt.fuse_lora(lora_scale=lora_scale)
        pipe_txt = pipe_txt.to(device)
        pipe_txt.enable_attention_slicing()
        self._pipe_txt = pipe_txt

        self._lora_path  = lora_path
        self._lora_scale = lora_scale
        self._model_id   = mid

    def unload(self) -> None:
        for attr in ("_pipeline", "_pipe_txt"):
            p = getattr(self, attr, None)
            if p is not None:
                try:
                    import torch
                    del p
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                setattr(self, attr, None)

    # ── Generation ─────────────────────────────────────────────────────

    def generate(self, request: GenerationRequest) -> GenerationResult:
        ok, reason = self.can_run()
        if not ok:
            return GenerationResult.failure(self.name, reason)
        if self._pipeline is None:
            return GenerationResult.failure(self.name, "Pipeline not loaded. Call backend.load() first.")

        # Allow per-request lora_scale override (informational only — LoRA already fused)
        lora_scale = float(request.backend_params.get("lora_scale", self._lora_scale))

        params_used: dict[str, Any] = {
            "backend": self.name,
            "model_id": self._model_id,
            "lora_path": self._lora_path,
            "lora_scale": lora_scale,
            "steps": request.steps,
            "guidance_scale": request.guidance_scale,
            "strength": request.strength,
            "num_images": request.num_images,
            "seed": request.seed,
        }

        images: List[bytes] = []
        try:
            import torch
            from PIL import Image as _PIL  # type: ignore[import]

            device = "cuda" if self.cuda_available() else "cpu"
            generator = None
            if request.seed is not None:
                generator = torch.Generator(device).manual_seed(request.seed)

            if request.uses_source_image():
                pipe = self._pipeline
                source = _PIL.open(io.BytesIO(request.source_image_bytes)).convert("RGB")  # type: ignore[arg-type]
                source = source.resize((request.width, request.height))
                out = pipe(
                    prompt=request.prompt,
                    negative_prompt=request.negative_prompt or None,
                    image=source,
                    strength=request.strength,
                    guidance_scale=request.guidance_scale,
                    num_inference_steps=request.steps,
                    num_images_per_prompt=request.num_images,
                    generator=generator,
                )
            else:
                pipe = self._pipe_txt
                out = pipe(
                    prompt=request.prompt,
                    negative_prompt=request.negative_prompt or None,
                    width=request.width,
                    height=request.height,
                    guidance_scale=request.guidance_scale,
                    num_inference_steps=request.steps,
                    num_images_per_prompt=request.num_images,
                    generator=generator,
                )

            for img in out.images:
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                images.append(buf.getvalue())

        except Exception as exc:
            log.exception("LoRABackend.generate failed")
            return GenerationResult.failure(self.name, str(exc))

        return GenerationResult(
            images=images,
            backend_name=self.name,
            backend_params_used=params_used,
            seed_used=request.seed,
        )
