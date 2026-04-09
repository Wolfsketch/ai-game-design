#!/usr/bin/env python3
"""export_lora_dataset.py — Export an image+caption LoRA training set.

Copies approved transform variants into output-dir/images/ with optional
.txt caption files for DreamBooth / LoRA training.

Usage:
    python scripts/export_lora_dataset.py --output-dir outputs/lora_dataset
    python scripts/export_lora_dataset.py --output-dir outputs/lora --min-rating 70 --no-captions
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_src = Path(__file__).parent.parent / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from ai_game_design.services.export_service import export_lora_dataset


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export a LoRA-ready image+caption dataset from approved transform variants."
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, metavar="DIR",
        help="Destination directory.  Will be created if it doesn't exist."
    )
    parser.add_argument(
        "--min-rating", type=int, default=70, metavar="N",
        help="Minimum overall_score for inclusion (0–100, default 70)."
    )
    parser.add_argument(
        "--no-captions", action="store_true", default=False,
        help="Skip writing .txt caption files alongside images."
    )
    args = parser.parse_args()

    print(f"Building LoRA dataset → {args.output_dir}  (min_rating={args.min_rating}) …")
    summary = export_lora_dataset(
        output_dir = args.output_dir,
        min_rating = args.min_rating,
        captions   = not args.no_captions,
    )
    print(f"  Copied {summary['copied']} images")
    print(f"  Manifest: {args.output_dir / 'manifest.json'}")
    if summary["copied"] == 0:
        print(
            "\n  No images exported.  "
            "Approve transform variants (add 'lora_candidate' or 'approved_asset_variant' "
            "export tag) and set a rating >= min_rating."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
