"""storage/training_store.py — Training job CRUD.

Jobs are stored as:
    training_jobs/{job_id}/
        config.json     ← TrainingJobConfig.to_dict()
        status.json     ← TrainingJobStatus.to_dict()
        logs/
        outputs/
        dataset_manifest.json   ← copied from exports/ when job starts
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ai_game_design.paths import TRAINING_JOBS_DIR
from ai_game_design.utils.ids import new_job_id
from ai_game_design.utils.json_io import load_json_safe, save_json
from ai_game_design.schemas.training_jobs import TrainingJobConfig, TrainingJobStatus
from ai_game_design.constants import TRAINING_JOB_STATUSES


# ── Path helpers ───────────────────────────────────────────────────────────

def _job_dir(job_id: str) -> Path:
    return TRAINING_JOBS_DIR / job_id

def _job_config_path(job_id: str) -> Path:
    return _job_dir(job_id) / "config.json"

def _job_status_path(job_id: str) -> Path:
    return _job_dir(job_id) / "status.json"


# ── Create ─────────────────────────────────────────────────────────────────

def create_training_job(
    job_type: str,
    dataset_manifest_path: Optional[str] = None,
    min_rating: int = 60,
    require_tags: Optional[List[str]] = None,
    base_model_id: str = "runwayml/stable-diffusion-v1-5",
    lora_rank: int = 16,
    lora_alpha: int = 16,
    train_batch_size: int = 1,
    max_train_steps: int = 1000,
    learning_rate: float = 1e-4,
    mixed_precision: str = "fp16",
    resolution: int = 512,
    notes: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Create a job directory + config.json + initial status.json.  Returns job_id."""
    job_id  = new_job_id()
    job_dir = _job_dir(job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "logs").mkdir(exist_ok=True)
    (job_dir / "outputs").mkdir(exist_ok=True)

    config = TrainingJobConfig(
        job_id                 = job_id,
        job_type               = job_type,
        dataset_manifest_path  = dataset_manifest_path,
        min_rating             = min_rating,
        require_tags           = require_tags or [],
        base_model_id          = base_model_id,
        lora_rank              = lora_rank,
        lora_alpha             = lora_alpha,
        train_batch_size       = train_batch_size,
        max_train_steps        = max_train_steps,
        learning_rate          = learning_rate,
        mixed_precision        = mixed_precision,
        resolution             = resolution,
        output_dir             = str(job_dir / "outputs"),
        notes                  = notes,
        extra                  = extra or {},
    )
    status = TrainingJobStatus(job_id=job_id, status="queued")

    save_json(_job_config_path(job_id), config.to_dict())
    save_json(_job_status_path(job_id), status.to_dict())
    return job_id


# ── Read ───────────────────────────────────────────────────────────────────

def load_job_config(job_id: str) -> Optional[TrainingJobConfig]:
    raw = load_json_safe(_job_config_path(job_id), {})
    return TrainingJobConfig.from_dict(raw) if raw else None


def load_job_status(job_id: str) -> Optional[TrainingJobStatus]:
    raw = load_json_safe(_job_status_path(job_id), {})
    return TrainingJobStatus.from_dict(raw) if raw else None


def list_training_jobs(status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return all job summaries (config + status merged), newest first."""
    if not TRAINING_JOBS_DIR.exists():
        return []
    results = []
    for job_dir in sorted(TRAINING_JOBS_DIR.iterdir(), reverse=True):
        if not job_dir.is_dir():
            continue
        cfg = load_json_safe(job_dir / "config.json", {})
        sts = load_json_safe(job_dir / "status.json", {})
        if not cfg:
            continue
        if status_filter and sts.get("status") != status_filter:
            continue
        results.append({**cfg, **sts})
    return results


# ── Update ─────────────────────────────────────────────────────────────────

def save_job_status(status: TrainingJobStatus) -> None:
    status.updated_at = time.time()
    save_json(_job_status_path(status.job_id), status.to_dict())


def update_job_status(
    job_id: str,
    new_status: str,
    last_log_line: Optional[str] = None,
    error_message: Optional[str] = None,
    output_checkpoint: Optional[str] = None,
    dataset_item_count: Optional[int] = None,
) -> TrainingJobStatus:
    """Load current status, apply updates, persist, and return updated object."""
    if new_status not in TRAINING_JOB_STATUSES:
        raise ValueError(f"Unknown status {new_status!r}. Valid: {TRAINING_JOB_STATUSES}")

    current = load_job_status(job_id)
    if current is None:
        current = TrainingJobStatus(job_id=job_id, status="queued")

    current.status = new_status
    if last_log_line is not None:
        current.last_log_line = last_log_line
    if error_message is not None:
        current.error_message = error_message
    if output_checkpoint is not None:
        current.output_checkpoint = output_checkpoint
    if dataset_item_count is not None:
        current.dataset_item_count = dataset_item_count

    if new_status == "running" and current.started_at is None:
        current.started_at = time.time()
    if new_status in ("completed", "failed", "cancelled"):
        current.completed_at = time.time()

    save_job_status(current)
    return current
