"""backends/comfyui_backend.py — ComfyUI HTTP API backend.

Delegates all inference to a running ComfyUI server (localhost or remote).
No diffusers or torch required on *this* machine — the GPU lives on the
ComfyUI server.

Requirements (this side):
  pip install requests websocket-client

ComfyUI server must be reachable and have a compatible workflow installed.

Workflow format:
  Pass a ComfyUI API-format workflow dict via
    request.backend_params["workflow_json"]
  The backend will POST it to /prompt, poll /history/{prompt_id},
  then fetch the first output image from /view.

If no custom workflow is supplied, a minimal txt2img workflow is built
automatically and submitted to the server.
"""
from __future__ import annotations

import io
import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional

from ai_game_design.backends.base import GenerationBackend
from ai_game_design.schemas.generation import GenerationRequest, GenerationResult

log = logging.getLogger(__name__)

_POLL_INTERVAL_S = 1.0
_POLL_TIMEOUT_S  = 300.0  # 5 minutes

_INSTALL_HINT = "ComfyUI backend requires: pip install requests websocket-client"


def _has_requests() -> bool:
    try:
        import requests  # noqa: F401
        return True
    except ImportError:
        return False


def _build_minimal_workflow(
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg: float,
    seed: int,
    model_name: str = "v1-5-pruned-emaonly.ckpt",
) -> Dict[str, Any]:
    """Return a minimal ComfyUI API-format workflow for txt2img."""
    return {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed, "steps": steps, "cfg": cfg,
                "sampler_name": "euler", "scheduler": "normal",
                "denoise": 1.0,
                "model": ["4", 0], "positive": ["6", 0],
                "negative": ["7", 0], "latent_image": ["5", 0],
            },
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": model_name},
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": width, "height": height, "batch_size": 1},
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["4", 1]},
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": negative_prompt, "clip": ["4", 1]},
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "comfyui_out", "images": ["8", 0]},
        },
    }


class ComfyUIBackend(GenerationBackend):
    """Generation backend that forwards requests to a local / remote ComfyUI server.

    The backend itself is CPU-only ('requires_cuda = False') because the
    GPU compute happens inside ComfyUI.  The local process only sends HTTP
    requests and receives image bytes.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 8188) -> None:
        self._host = host
        self._port = port
        self._base_url = f"http://{host}:{port}"
        self._pipeline = None   # not a real pipeline; used for is_loaded tracking
        self._connected_ok: Optional[bool] = None

    # ── Identity ───────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "comfyui"

    @property
    def display_name(self) -> str:
        return f"ComfyUI ({self._host}:{self._port})"

    @property
    def description(self) -> str:
        return (
            "HTTP API bridge to a running ComfyUI server.  "
            "All GPU work happens on the ComfyUI side.  "
            "Supports any workflow that the server has installed."
        )

    # ── Capabilities ───────────────────────────────────────────────────

    @property
    def requires_cuda(self) -> bool:
        return False   # GPU is on the ComfyUI server, not here

    @property
    def supports_txt2img(self) -> bool:
        return True

    @property
    def supports_img2img(self) -> bool:
        return True    # with the right ComfyUI workflow

    @property
    def supports_style_ref(self) -> bool:
        return True    # ComfyUI supports IP-Adapter nodes etc.

    @property
    def supports_structural_ref(self) -> bool:
        return True    # ComfyUI supports ControlNet nodes etc.

    # ── Availability ───────────────────────────────────────────────────

    def is_available(self) -> bool:
        return _has_requests()

    def is_server_reachable(self) -> bool:
        """Ping the ComfyUI /system_stats endpoint."""
        if not _has_requests():
            return False
        try:
            import requests as _req
            r = _req.get(f"{self._base_url}/system_stats", timeout=3.0)
            return r.status_code == 200
        except Exception:
            return False

    # ── Lifecycle ──────────────────────────────────────────────────────

    def load(self, model_id: Optional[str] = None, **kwargs: Any) -> None:  # type: ignore[override]
        if not _has_requests():
            raise ImportError(_INSTALL_HINT)
        if not self.is_server_reachable():
            raise ConnectionError(
                f"ComfyUI server not reachable at {self._base_url}.  "
                "Start ComfyUI with --listen and ensure the port is accessible."
            )
        self._connected_ok = True
        log.info("ComfyUI backend connected: %s", self._base_url)

    def unload(self) -> None:
        self._connected_ok = None

    # ── Generation ─────────────────────────────────────────────────────

    def generate(self, request: GenerationRequest) -> GenerationResult:
        ok, reason = self.can_run()
        if not ok:
            return GenerationResult.failure(self.name, reason)
        if not self.is_server_reachable():
            return GenerationResult.failure(
                self.name,
                f"ComfyUI server not reachable at {self._base_url}."
            )

        import requests as _req

        seed = request.seed if request.seed is not None else int(time.time()) % (2 ** 31)
        workflow = request.backend_params.get("workflow_json") or _build_minimal_workflow(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            width=request.width,
            height=request.height,
            steps=request.steps,
            cfg=request.guidance_scale,
            seed=seed,
            model_name=request.backend_params.get("model_name", "v1-5-pruned-emaonly.ckpt"),
        )

        params_used: Dict[str, Any] = {
            "backend": self.name,
            "host": self._host,
            "port": self._port,
            "seed": seed,
            "steps": request.steps,
            "guidance_scale": request.guidance_scale,
            "num_images": request.num_images,
        }

        images: List[bytes] = []
        try:
            client_id = str(uuid.uuid4())
            payload = {"prompt": workflow, "client_id": client_id}
            resp = _req.post(f"{self._base_url}/prompt", json=payload, timeout=30.0)
            resp.raise_for_status()
            prompt_id: str = resp.json()["prompt_id"]

            image_bytes = self._poll_and_fetch(prompt_id, _req)
            if image_bytes is not None:
                for _ in range(request.num_images):
                    images.append(image_bytes)
            else:
                return GenerationResult.failure(
                    self.name, "ComfyUI generation timed out or returned no images."
                )

        except Exception as exc:
            log.exception("ComfyUIBackend.generate failed")
            return GenerationResult.failure(self.name, str(exc))

        return GenerationResult(
            images=images,
            backend_name=self.name,
            backend_params_used=params_used,
            seed_used=seed,
        )

    # ── Internal helpers ───────────────────────────────────────────────

    def _poll_and_fetch(self, prompt_id: str, _req: Any) -> Optional[bytes]:
        """Poll /history/{prompt_id} until done, then fetch the first output image."""
        deadline = time.time() + _POLL_TIMEOUT_S
        while time.time() < deadline:
            time.sleep(_POLL_INTERVAL_S)
            try:
                resp = _req.get(f"{self._base_url}/history/{prompt_id}", timeout=10.0)
                if resp.status_code != 200:
                    continue
                history = resp.json()
                if prompt_id not in history:
                    continue
                outputs = history[prompt_id].get("outputs", {})
                for node_out in outputs.values():
                    images_list = node_out.get("images", [])
                    if images_list:
                        img_info = images_list[0]
                        img_resp = _req.get(
                            f"{self._base_url}/view",
                            params={
                                "filename": img_info["filename"],
                                "subfolder": img_info.get("subfolder", ""),
                                "type": img_info.get("type", "output"),
                            },
                            timeout=30.0,
                        )
                        if img_resp.status_code == 200:
                            return img_resp.content
            except Exception:
                pass
        return None
