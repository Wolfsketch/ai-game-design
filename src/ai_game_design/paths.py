"""paths.py — Single source of truth for every on-disk path in the project.

All other modules import from here.  Never hard-code DATA_DIR anywhere else.
"""
from __future__ import annotations

from pathlib import Path

# Repo root = four levels up from this file:
# src/ai_game_design/paths.py → src/ai_game_design/ → src/ → repo root
REPO_ROOT = Path(__file__).parent.parent.parent

# ── Primary data root ──────────────────────────────────────────────────────
# All persistent app state lives under scripts/app_data/ so it sits next to
# the Streamlit entry-point and is excluded from git via .gitignore.
DATA_DIR          = REPO_ROOT / "scripts" / "app_data"

# ── Entity stores ──────────────────────────────────────────────────────────
ASSETS_DIR        = DATA_DIR / "assets"
TILE_PROJECTS_DIR = DATA_DIR / "tile_projects"
ARCHETYPES_DIR    = DATA_DIR / "archetypes"
EXPORTS_DIR       = DATA_DIR / "exports"
TRAINING_JOBS_DIR = DATA_DIR / "training_jobs"

# ── Training signal sets ───────────────────────────────────────────────────
TRAINING_GOOD_DIR = DATA_DIR / "training_good"
TRAINING_BAD_DIR  = DATA_DIR / "training_bad"

# ── Golden reference set ───────────────────────────────────────────────────
GOLDEN_DIR        = DATA_DIR / "golden"
GOLDEN_TILES_DIR  = GOLDEN_DIR / "tiles"
GOLDEN_ASSETS_DIR = GOLDEN_DIR / "assets"

# ── App config ─────────────────────────────────────────────────────────────
CONFIG_PATH = DATA_DIR / "config.json"

# ── Legacy / backward-compat ───────────────────────────────────────────────
GENERATIONS_DIR   = DATA_DIR / "generations"
FEEDBACK_DIR      = DATA_DIR / "feedback"
UPLOADED_GOOD_DIR = DATA_DIR / "uploaded_good"
UPLOADED_BAD_DIR  = DATA_DIR / "uploaded_bad"

# ── Source tree ────────────────────────────────────────────────────────────
SRC_DIR     = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
PRESETS_DIR = SRC_DIR / "ai_game_design" / "presets"


def ensure_data_dirs() -> None:
    """Create all required data/storage directories."""
    from ai_game_design.constants import ASSET_CATEGORIES
    dirs = [
        DATA_DIR, ASSETS_DIR, TILE_PROJECTS_DIR, ARCHETYPES_DIR,
        EXPORTS_DIR, TRAINING_JOBS_DIR,
        TRAINING_GOOD_DIR, TRAINING_BAD_DIR,
        GOLDEN_TILES_DIR, GOLDEN_ASSETS_DIR,
        GENERATIONS_DIR, FEEDBACK_DIR, UPLOADED_GOOD_DIR, UPLOADED_BAD_DIR,
        *[ASSETS_DIR / cat for cat in ASSET_CATEGORIES],
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
