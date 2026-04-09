#!/usr/bin/env python3
"""export_transform_dataset.py — CLI to export approved transform variants.

Builds an export manifest of approved asset transforms and optionally copies
PNG files to an output directory for downstream training use.

Usage:
    python scripts/export_transform_dataset.py
    python scripts/export_transform_dataset.py --min-rating 70 --output-dir outputs/transforms
    python scripts/export_transform_dataset.py --label good --copy-files
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ── sys.path setup ─────────────────────────────────────────────────────────
_src = Path(__file__).parent.parent / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

# ── Imports ────────────────────────────────────────────────────────────────
from ai_game_design.services.export_service import export_transform_dataset
from ai_game_design.utils.json_io import load_json_safe


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export approved asset transform variants to a dataset manifest."
    )
    parser.add_argument(
        "--min-rating", type=int, default=60, metavar="N",
        help="Minimum overall_score for inclusion (0–100, default 60)."
    )
    parser.add_argument(
        "--label", choices=["good", "bad", "all"], default="all",
        help="Filter by quick_label: 'good', 'bad', or 'all' (default)."
    )
    parser.add_argument(
        "--require-approved", action="store_true", default=False,
        help="Only include variants with export_tag 'approved_asset_variant' or 'lora_candidate'."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None, metavar="DIR",
        help="Write manifest to this directory instead of scripts/app_data/exports/."
    )
    parser.add_argument(
        "--copy-files", action="store_true", default=False,
        help="Copy the PNG files into output-dir/images/ (requires --output-dir)."
    )
    args = parser.parse_args()

    label = None if args.label == "all" else args.label

    print(f"Exporting transform dataset (min_rating={args.min_rating}, label={label or 'all'}) …")
    manifest_path = export_transform_dataset(
        output_dir       = args.output_dir,
        min_rating       = args.min_rating,
        require_approved = args.require_approved,
        label            = label,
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
