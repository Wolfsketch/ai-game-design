#!/usr/bin/env python3
"""export_classifier_labels.py — Export binary good/bad classifier training data.

Creates output-dir/good/ and output-dir/bad/ directories with PNG images
labelled from tile quick_labels and transform quick_labels.

Usage:
    python scripts/export_classifier_labels.py --output-dir outputs/classifier
    python scripts/export_classifier_labels.py --output-dir outputs/classifier --min-rating 50
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_src = Path(__file__).parent.parent / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from ai_game_design.services.export_service import export_classifier_labels


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export binary classifier labels (good/bad) from tile and transform reviews."
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, metavar="DIR",
        help="Destination directory; good/ and bad/ subdirs will be created."
    )
    parser.add_argument(
        "--min-rating", type=int, default=0, metavar="N",
        help="Minimum overall_score to include in the export (default 0)."
    )
    args = parser.parse_args()

    print(f"Building classifier split → {args.output_dir}  (min_rating={args.min_rating}) …")
    summary = export_classifier_labels(
        output_dir = args.output_dir,
        min_rating = args.min_rating,
    )
    print(f"  good: {summary['good_copied']} images → {args.output_dir / 'good'}")
    print(f"  bad:  {summary['bad_copied']} images → {args.output_dir / 'bad'}")
    total = summary["good_copied"] + summary["bad_copied"]
    if total == 0:
        print(
            "\n  No images exported.  "
            "Review tiles and transform variants with 'good' or 'bad' quick_labels first."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
