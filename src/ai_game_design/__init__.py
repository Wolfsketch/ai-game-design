"""ai_game_design — Post-apocalyptic tile & asset generation pipeline.

Package layout:
  config        — app configuration dataclass + I/O
  paths         — all Path constants (single source of truth)
  constants     — domain constants (categories, statuses, labels)
  utils/        — json_io, ids, images (leaf utilities, no internal imports)
  schemas/      — dataclasses for assets, transforms, tiles, training jobs, generation
  backends/     — pluggable generation backends (SD1.5, FLUX.2, IP-Adapter, ControlNet, …)
  storage/      — disk-backed CRUD for every entity type
  services/     — orchestration layer (preprocess, transform, review, export, training)
  presets/      — asset-type presets and tile archetypes (JSON-serialisable)
"""

from importlib.metadata import version, PackageNotFoundError

try:
    __version__ = version("ai-game-design")
except PackageNotFoundError:
    __version__ = "0.1.0-dev"

__all__ = ["__version__"]
