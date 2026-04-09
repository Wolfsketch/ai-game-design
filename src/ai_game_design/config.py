"""config.py — App configuration: defaults, load/save."""
from __future__ import annotations

from typing import Any, Dict

from ai_game_design.constants import MODEL_ID_SD15

DEFAULT_CONFIG: Dict[str, Any] = {
    "model_id": MODEL_ID_SD15,
    "active_backend": "sd15_img2img",
    "default_positive_prompt": (
        "square modular post-apocalyptic game tile, clear readable layout, "
        "semi-isometric strategy game asset, one main structure, low clutter, "
        "large open ground space, centered composition, clean outer edges, "
        "readable from distance, Fallout-art-style"
    ),
    "default_negative_prompt": (
        "visible underside, pedestal, cube base, cropped object, clutter, noisy composition, "
        "tiny unreadable props everywhere, text, watermark, ui, border clipping, vegetation, "
        "plants, jungle, lush environment, bright tropical colors, chaotic scrap field"
    ),
    "width": 768,
    "height": 768,
    "steps": 30,
    "guidance_scale": 8.0,
    "num_variants": 1,
    "img2img_strength": 0.75,
    "transformer_steps": 25,
    "transformer_guidance": 7.5,
    "transformer_strength": 0.80,
    # ComfyUI settings (used only when active_backend == "comfyui")
    "comfyui_host": "127.0.0.1",
    "comfyui_port": 8188,
    # LoRA settings
    "lora_path": "",
    "lora_scale": 1.0,
}


def load_config() -> Dict[str, Any]:
    from ai_game_design.utils.json_io import load_json_safe
    from ai_game_design.paths import CONFIG_PATH

    config = dict(DEFAULT_CONFIG)
    on_disk = load_json_safe(CONFIG_PATH, {})
    if isinstance(on_disk, dict):
        config.update(on_disk)
    return config


def save_config(config: Dict[str, Any]) -> None:
    from ai_game_design.utils.json_io import save_json
    from ai_game_design.paths import CONFIG_PATH

    save_json(CONFIG_PATH, config)
