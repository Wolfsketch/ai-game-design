"""services/transform_review.py — Human-review actions on transform variants.

Thin wrapper over transforms_store so UI code calls a service, not storage directly.
"""
from __future__ import annotations

from typing import Optional

from ai_game_design.storage.transforms_store import (
    approve_transform_variant,
    reject_transform_variant,
    archive_transform_variant,
    update_variant_review,
)


def approve_variant(
    asset_id: str,
    category: str,
    transform_id: str,
    variant_index: int,
) -> str:
    """Copy variant to approved/ and update status. Returns rel path of approved file."""
    return approve_transform_variant(asset_id, category, transform_id, variant_index)


def reject_variant(
    asset_id: str,
    category: str,
    transform_id: str,
    variant_index: int,
    reason: Optional[str] = None,
) -> None:
    """Mark a variant as rejected. Optionally record a human-readable *reason*."""
    reject_transform_variant(
        asset_id, category, transform_id, variant_index, reason=reason
    )


def archive_run(
    asset_id: str,
    category: str,
    transform_id: str,
) -> None:
    """Archive an entire transform run (all variants). Hides it from active review queues."""
    archive_transform_variant(asset_id, category, transform_id)


def review_variant(
    asset_id: str,
    category: str,
    transform_id: str,
    variant_index: int,
    scores: dict,
    quick_label: str = "neutral",
    reason_tags: Optional[list] = None,
    notes: str = "",
    export_tags: Optional[list] = None,
) -> None:
    """Persist human scores + labels for a single variant without approving/rejecting."""
    update_variant_review(
        asset_id=asset_id,
        category=category,
        transform_id=transform_id,
        variant_index=variant_index,
        scores=scores,
        quick_label=quick_label,
        reason_tags=reason_tags or [],
        notes=notes,
        export_tags=export_tags or [],
    )
