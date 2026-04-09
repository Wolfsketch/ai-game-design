#!/usr/bin/env python3
"""run_app.py — Launch the Streamlit UI.

Adds src/ to sys.path so the ai_game_design package is importable without
requiring `pip install -e .` (though that is recommended for production).

Usage:
    python scripts/run_app.py
    python scripts/run_app.py --port 8502
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# ── Add src/ to sys.path ───────────────────────────────────────────────────
_repo_root = Path(__file__).parent.parent
_src_dir   = _repo_root / "src"
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

# ── Ensure data directories exist ─────────────────────────────────────────
from ai_game_design.paths import ensure_data_dirs  # noqa: E402 (must come after sys.path)
ensure_data_dirs()

# ── Seed archetypes ────────────────────────────────────────────────────────
from ai_game_design.presets.archetypes import seed_archetypes  # noqa: E402
seed_archetypes()

# ── Launch Streamlit ───────────────────────────────────────────────────────
_app_file = _repo_root / "scripts" / "tile_ai_mvp.py"

_port = "8501"
for i, arg in enumerate(sys.argv[1:]):
    if arg in ("--port", "-p") and i + 1 < len(sys.argv) - 1:
        _port = sys.argv[i + 2]

cmd = [
    sys.executable, "-m", "streamlit", "run", str(_app_file),
    "--server.port", _port,
    "--server.headless", "true",
]

print(f"Starting app on http://localhost:{_port}")
print(f"App file: {_app_file}")
print()

sys.exit(subprocess.call(cmd))
