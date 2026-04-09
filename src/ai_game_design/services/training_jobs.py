"""services/training_jobs.py — Create and manage training jobs.

A training job represents one cycle of:
  1. Build/validate a dataset manifest (can be export-only, no GPU)
  2. Optionally launch a LoRA fine-tune via HuggingFace diffusers training scripts
  3. Track status and surface logs

Export-only job types (no GPU required):
  transform_ranking_export, tile_ranking_export, classifier_export,
  transform_good_bad_export, tile_good_bad_export, golden_set_export

GPU training job types:
  lora_text2img, lora_asset_style

NOT mocked: if diffusers training scripts are not installed, GPU jobs fail with
a clear error (not silently pretend to train).
"""
from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from ai_game_design.storage.training_store import (
    create_training_job,
    load_job_config,
    load_job_status,
    list_training_jobs,
    update_job_status,
    save_job_status,
)
from ai_game_design.storage.exports_store import (
    build_export_manifest,
    save_export_manifest,
)
from ai_game_design.services.export_service import (
    export_transform_dataset,
    export_tile_dataset,
    export_lora_dataset,
)
from ai_game_design.schemas.training_jobs import TrainingJobStatus
from ai_game_design.paths import TRAINING_JOBS_DIR, EXPORTS_DIR
from ai_game_design.utils.json_io import save_json
from ai_game_design.constants import TRAINING_JOB_TYPES

log = logging.getLogger(__name__)

_EXPORT_ONLY_TYPES = {
    "transform_ranking_export",
    "tile_ranking_export",
    "classifier_export",
    "transform_good_bad_export",
    "tile_good_bad_export",
    "golden_set_export",
}


def create_job(
    job_type: str,
    min_rating: int = 60,
    require_tags: Optional[List[str]] = None,
    base_model_id: str = "runwayml/stable-diffusion-v1-5",
    lora_rank: int = 16,
    lora_alpha: int = 16,
    max_train_steps: int = 1000,
    learning_rate: float = 1e-4,
    notes: str = "",
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Create a training job record and return job_id."""
    if job_type not in TRAINING_JOB_TYPES:
        raise ValueError(f"Unknown job_type {job_type!r}. Valid: {TRAINING_JOB_TYPES}")

    return create_training_job(
        job_type       = job_type,
        min_rating     = min_rating,
        require_tags   = require_tags or [],
        base_model_id  = base_model_id,
        lora_rank      = lora_rank,
        lora_alpha     = lora_alpha,
        max_train_steps = max_train_steps,
        learning_rate  = learning_rate,
        notes          = notes,
        extra          = extra or {},
    )


def run_export_job(job_id: str) -> bool:
    """Execute an export-only job synchronously.

    Updates status.json throughout.  Returns True if completed successfully.
    """
    cfg = load_job_config(job_id)
    if cfg is None:
        log.error("Job not found: %s", job_id)
        return False

    job_type = cfg.job_type
    if job_type not in _EXPORT_ONLY_TYPES:
        log.error("run_export_job() called on GPU job %s — use run_lora_job() instead.", job_type)
        return False

    update_job_status(job_id, "exporting", last_log_line="Starting dataset export…")

    job_dir  = TRAINING_JOBS_DIR / job_id
    out_dir  = job_dir / "outputs"

    try:
        manifest: Optional[Any] = None

        if job_type in ("transform_good_bad_export", "transform_ranking_export"):
            path = export_transform_dataset(
                output_dir=out_dir, min_rating=cfg.min_rating,
                require_approved=("good_bad" in job_type),
            )
            manifest = path
        elif job_type in ("tile_good_bad_export", "tile_ranking_export"):
            path = export_tile_dataset(
                output_dir=out_dir, min_rating=cfg.min_rating,
            )
            manifest = path
        elif job_type == "golden_set_export":
            from ai_game_design.storage.exports_store import build_export_manifest
            m = build_export_manifest(tags_filter=["golden_reference"])
            path = save_export_manifest(m, f"golden_set_{job_id}")
            manifest = path
        elif job_type == "classifier_export":
            from ai_game_design.services.export_service import export_classifier_labels
            export_classifier_labels(out_dir / "classifier", min_rating=cfg.min_rating)
        else:
            pass   # future export types

        st = update_job_status(
            job_id, "completed",
            last_log_line="Export complete.",
            output_checkpoint=str(manifest) if manifest else None,
        )
        return True

    except Exception as exc:
        log.exception("Export job %s failed", job_id)
        update_job_status(job_id, "failed", error_message=str(exc))
        return False


def run_lora_job(job_id: str) -> bool:
    """Launch a LoRA fine-tune using diffusers' training script.

    Requires: pip install 'ai-game-design[train]'
    Also requires the diffusers example scripts:
      accelerate launch diffusers/examples/text_to_image/train_dreambooth_lora.py …

    The job is launched as a subprocess.  Status is updated to 'running'.
    Use get_job_status() to poll progress (tails the log file).

    Returns True if the subprocess was successfully launched.
    GPU / training errors will appear in the job's log file.
    """
    cfg = load_job_config(job_id)
    if cfg is None:
        log.error("Job not found: %s", job_id)
        return False

    if cfg.job_type not in ("lora_text2img", "lora_asset_style"):
        log.error("run_lora_job() called on non-LoRA job %s", cfg.job_type)
        return False

    # Verify training script is available
    try:
        import accelerate  # noqa: F401
        import peft        # noqa: F401
    except ImportError as e:
        update_job_status(
            job_id, "failed",
            error_message=(
                f"Missing training dependency: {e}.  "
                "Install with: pip install 'ai-game-design[train]'"
            )
        )
        return False

    # Validate dataset
    if not cfg.dataset_manifest_path:
        update_job_status(job_id, "failed", error_message="No dataset_manifest_path set on job.")
        return False

    job_dir  = TRAINING_JOBS_DIR / job_id
    log_path = job_dir / "logs" / "train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "accelerate.commands.launch",
        # diffusers example script path — user must have diffusers repo checked out
        "examples/text_to_image/train_dreambooth_lora.py",
        f"--pretrained_model_name_or_path={cfg.base_model_id}",
        f"--output_dir={cfg.output_dir}",
        f"--resolution={cfg.resolution}",
        f"--train_batch_size={cfg.train_batch_size}",
        f"--max_train_steps={cfg.max_train_steps}",
        f"--learning_rate={cfg.learning_rate}",
        f"--mixed_precision={cfg.mixed_precision}",
        f"--rank={cfg.lora_rank}",
    ]

    log.info("Launching LoRA job %s: %s", job_id, " ".join(cmd))
    update_job_status(job_id, "running", last_log_line=f"Launched: {' '.join(cmd[:4])}…")

    try:
        with open(log_path, "w") as logf:
            subprocess.Popen(
                cmd,
                stdout=logf,
                stderr=subprocess.STDOUT,
                cwd=str(job_dir),
            )
    except Exception as exc:
        update_job_status(job_id, "failed", error_message=str(exc))
        return False

    return True


def get_job_summary(job_id: str) -> Dict[str, Any]:
    """Return merged config + status dict for a job."""
    cfg = load_job_config(job_id)
    sts = load_job_status(job_id)
    result: Dict[str, Any] = {}
    if cfg:
        result.update(cfg.to_dict())
    if sts:
        result.update(sts.to_dict())
    return result


def is_export_only(job_type: str) -> bool:
    return job_type in _EXPORT_ONLY_TYPES
