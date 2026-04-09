"""backends/registry.py — Backend factory and capability discovery.

Usage:
    from ai_game_design.backends.registry import get_backend, list_available_backends

    backend = get_backend("sd15_img2img")
    result  = backend.generate(request)

    available = list_available_backends()
    for info in available:
        print(info["display_name"], "— available:", info["can_run"])
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ai_game_design.backends.base import GenerationBackend

log = logging.getLogger(__name__)

# ── Registry definition ────────────────────────────────────────────────────
# Each entry is a zero-argument callable that returns a fresh backend instance.
# Imports are deferred inside the lambdas so that missing optional dependencies
# do NOT raise ImportError at registry import time.

def _sd15() -> GenerationBackend:
    from ai_game_design.backends.sd15_backend import SD15Backend
    return SD15Backend()

def _flux2_dev() -> GenerationBackend:
    from ai_game_design.backends.flux2_backend import Flux2Backend
    return Flux2Backend(variant="dev")

def _flux2_schnell() -> GenerationBackend:
    from ai_game_design.backends.flux2_backend import Flux2Backend
    return Flux2Backend(variant="schnell")

def _ip_adapter() -> GenerationBackend:
    from ai_game_design.backends.ip_adapter_backend import IPAdapterBackend
    return IPAdapterBackend()

def _controlnet_canny() -> GenerationBackend:
    from ai_game_design.backends.controlnet_backend import ControlNetBackend
    return ControlNetBackend(conditioning="canny")

def _controlnet_depth() -> GenerationBackend:
    from ai_game_design.backends.controlnet_backend import ControlNetBackend
    return ControlNetBackend(conditioning="depth")

def _zero123() -> GenerationBackend:
    from ai_game_design.backends.zero123_backend import Zero123Backend
    return Zero123Backend()

def _comfyui(host: str = "127.0.0.1", port: int = 8188) -> GenerationBackend:
    from ai_game_design.backends.comfyui_backend import ComfyUIBackend
    return ComfyUIBackend(host=host, port=port)

def _lora(lora_path: Optional[str] = None, lora_scale: float = 1.0) -> GenerationBackend:
    from ai_game_design.backends.lora_backend import LoRABackend
    return LoRABackend(lora_path=lora_path, lora_scale=lora_scale)


# Name → constructor mapping (all names that can be passed to get_backend())
_FACTORY: Dict[str, Any] = {
    "sd15_img2img":          _sd15,
    "flux2_dev":             _flux2_dev,
    "flux2_schnell":         _flux2_schnell,
    "ip_adapter_sd15":       _ip_adapter,
    "controlnet_sd15_canny": _controlnet_canny,
    "controlnet_sd15_depth": _controlnet_depth,
    "zero123":               _zero123,
    "comfyui":               _comfyui,
    "lora_sd15":             _lora,
}

# ── Public API ─────────────────────────────────────────────────────────────

def backend_names() -> List[str]:
    """Return all registered backend names."""
    return list(_FACTORY.keys())


def get_backend(name: str, **kwargs: Any) -> GenerationBackend:
    """Instantiate a backend by name.

    kwargs are forwarded to the constructor (e.g. lora_path, lora_scale,
    comfyui host/port, or flux2 variant).

    Raises:
        KeyError — unknown backend name
    """
    if name not in _FACTORY:
        raise KeyError(
            f"Unknown backend '{name}'.  "
            f"Available: {', '.join(_FACTORY)}"
        )
    factory = _FACTORY[name]
    try:
        return factory(**kwargs) if kwargs else factory()
    except TypeError:
        # If factory doesn't accept kwargs, fall back to no-arg call
        return factory()


def list_available_backends() -> List[Dict[str, Any]]:
    """Return capability summaries for every registered backend.

    A backend is 'can_run' iff its packages are installed and CUDA is
    available when required.  This does NOT load any models.
    """
    results: List[Dict[str, Any]] = []
    for name, factory in _FACTORY.items():
        try:
            backend = factory()
            ok, reason = backend.can_run()
            results.append({
                **backend.capability_summary(),
                "can_run":     ok,
                "block_reason": reason,
            })
        except Exception as exc:
            results.append({
                "name":        name,
                "display_name": name,
                "can_run":     False,
                "block_reason": str(exc),
            })
    return results


def create_backend_for_request(request: "Any", config: Dict[str, Any]) -> GenerationBackend:
    """Choose and instantiate a backend based on config and request capabilities.

    Priority order:
     1. config["active_backend"] if explicitly set
     2. ip_adapter_sd15   if request has style_ref and backend is available
     3. controlnet_sd15_canny if request has structural_ref and backend is available
     4. lora_sd15         if lora_path is configured and backend is available
     5. sd15_img2img      as the always-available fallback
    """
    explicit = config.get("active_backend")
    if explicit:
        kwargs: Dict[str, Any] = {}
        if explicit == "lora_sd15":
            kwargs = {
                "lora_path":  config.get("lora_path"),
                "lora_scale": config.get("lora_scale", 1.0),
            }
        elif explicit == "comfyui":
            kwargs = {
                "host": config.get("comfyui_host", "127.0.0.1"),
                "port": config.get("comfyui_port", 8188),
            }
        return get_backend(explicit, **kwargs)

    # Auto-select based on request fields
    has_style  = getattr(request, "uses_style_ref",      lambda: False)()
    has_struct = getattr(request, "uses_structural_ref", lambda: False)()

    if has_style:
        b = get_backend("ip_adapter_sd15")
        if b.can_run()[0]:
            return b

    if has_struct:
        b = get_backend("controlnet_sd15_canny")
        if b.can_run()[0]:
            return b

    if config.get("lora_path"):
        b = get_backend("lora_sd15",
                        lora_path=config["lora_path"],
                        lora_scale=config.get("lora_scale", 1.0))
        if b.can_run()[0]:
            return b

    return get_backend("sd15_img2img")
