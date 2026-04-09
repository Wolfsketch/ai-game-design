#!/usr/bin/env python3
"""export_tile_dataset.py — CLI to export reviewed tile variants.

Builds an export manifest of rated/approved tile projects.

Usage:
    python scripts/export_tile_dataset.py
    python scripts/export_tile_dataset.py --min-rating 65 --label good
    python scripts/export_tile_dataset.py --output-dir outputs/tiles --copy-files
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_src = Path(__file__).parent.parent / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from ai_game_design.services.export_service import export_tile_dataset
from ai_game_design.utils.json_io import load_json_safe


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export rated tile variants to a dataset manifest."
    )
    parser.add_argument("--min-rating", type=int, default=60, metavar="N")
    parser.add_argument("--label", choices=["good", "bad", "all"], default="all")
    parser.add_argument("--output-dir", type=Path, default=None, metavar="DIR")
    parser.add_argument("--copy-files", action="store_true", default=False)
    args = parser.parse_args()

    label = None if args.label == "all" else args.label

    print(f"Exporting tile dataset (min_rating={args.min_rating}, label={label or 'all'}) …")
    manifest_path = export_tile_dataset(
        output_dir = args.output_dir,
        min_rating = args.min_rating,
        label      = label,
    )

    manifest = load_json_safe(manifest_path, {})
    stats    = manifest.get("stats", {})
    print(f"  Manifest saved: {manifest_path}")
    print(f"  Items: {stats.get('total_items', 0)}")

    if args.copy_files:
        if not args.output_dir:
            print("ERROR: --copy-files requires --output-dir.", file=sys.stderr)
            return 1
        import shutil
        from ai_game_design.paths import DATA_DIR
        images_dir = args.output_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for item in manifest.get("items", []):
            src = DATA_DIR / item["path"]
            if src.exists():
                shutil.copy2(str(src), str(images_dir / src.name))
                copied += 1
        print(f"  Copied {copied} PNG files to {images_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
