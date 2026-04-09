"""schemas/training_jobs.py — Training job dataclasses."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ai_game_design.constants import TRAINING_JOB_TYPES, TRAINING_JOB_STATUSES


@dataclass
class TrainingJobConfig:
    """Immutable configuration snapshot for one training job.

    Created once when the job is queued; never modified after that.
    """

    job_id: str
    job_type: str                       # one of TRAINING_JOB_TYPES
    created_at: float = field(default_factory=time.time)

    # --- Dataset source ---
    dataset_manifest_path: Optional[str] = None   # rel path from DATA_DIR
    min_rating: int = 60
    require_tags: List[str] = field(default_factory=list)

    # --- Training hyper-params (only meaningful for actual training jobs) ---
    base_model_id: str = "runwayml/stable-diffusion-v1-5"
    lora_rank: int = 16
    lora_alpha: int = 16
    train_batch_size: int = 1
    max_train_steps: int = 1000
    learning_rate: float = 1e-4
    mixed_precision: str = "fp16"       # fp16 | bf16 | no
    resolution: int = 512

    # --- Output ---
    output_dir: str = ""                # rel path from DATA_DIR

    # --- Notes ---
    notes: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> List[str]:
        """Return list of validation error strings (empty = valid)."""
        errors = []
        if self.job_type not in TRAINING_JOB_TYPES:
            errors.append(f"Unknown job_type: {self.job_type!r}")
        if self.lora_rank <= 0:
            errors.append("lora_rank must be > 0")
        if self.max_train_steps <= 0:
            errors.append("max_train_steps must be > 0")
        return errors

    def is_export_only(self) -> bool:
        """Export jobs build dataset manifests; they don't launch GPU training."""
        return self.job_type.endswith("_export")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "created_at": self.created_at,
            "dataset_manifest_path": self.dataset_manifest_path,
            "min_rating": self.min_rating,
            "require_tags": self.require_tags,
            "base_model_id": self.base_model_id,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "train_batch_size": self.train_batch_size,
            "max_train_steps": self.max_train_steps,
            "learning_rate": self.learning_rate,
            "mixed_precision": self.mixed_precision,
            "resolution": self.resolution,
            "output_dir": self.output_dir,
            "notes": self.notes,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainingJobConfig":
        return cls(
            job_id=d["job_id"],
            job_type=d["job_type"],
            created_at=d.get("created_at", time.time()),
            dataset_manifest_path=d.get("dataset_manifest_path"),
            min_rating=d.get("min_rating", 60),
            require_tags=d.get("require_tags", []),
            base_model_id=d.get("base_model_id", "runwayml/stable-diffusion-v1-5"),
            lora_rank=d.get("lora_rank", 16),
            lora_alpha=d.get("lora_alpha", 16),
            train_batch_size=d.get("train_batch_size", 1),
            max_train_steps=d.get("max_train_steps", 1000),
            learning_rate=d.get("learning_rate", 1e-4),
            mixed_precision=d.get("mixed_precision", "fp16"),
            resolution=d.get("resolution", 512),
            output_dir=d.get("output_dir", ""),
            notes=d.get("notes", ""),
            extra=d.get("extra", {}),
        )


@dataclass
class TrainingJobStatus:
    """Mutable runtime state for one training job."""

    job_id: str
    status: str = "queued"              # one of TRAINING_JOB_STATUSES
    started_at: Optional[float] = None
    completed_at: Optional[float] = None
    dataset_item_count: int = 0         # populated after export phase
    last_log_line: str = ""
    error_message: str = ""
    output_checkpoint: str = ""         # rel path from DATA_DIR once training finishes
    updated_at: float = field(default_factory=time.time)

    @property
    def is_terminal(self) -> bool:
        return self.status in ("completed", "failed", "cancelled")

    @property
    def duration_s(self) -> Optional[float]:
        if self.started_at is None:
            return None
        end = self.completed_at or time.time()
        return round(end - self.started_at, 1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "dataset_item_count": self.dataset_item_count,
            "last_log_line": self.last_log_line,
            "error_message": self.error_message,
            "output_checkpoint": self.output_checkpoint,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainingJobStatus":
        return cls(
            job_id=d["job_id"],
            status=d.get("status", "queued"),
            started_at=d.get("started_at"),
            completed_at=d.get("completed_at"),
            dataset_item_count=d.get("dataset_item_count", 0),
            last_log_line=d.get("last_log_line", ""),
            error_message=d.get("error_message", ""),
            output_checkpoint=d.get("output_checkpoint", ""),
            updated_at=d.get("updated_at", time.time()),
        )
