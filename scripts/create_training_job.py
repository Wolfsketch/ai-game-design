#!/usr/bin/env python3
"""create_training_job.py — CLI to create and optionally run a training job.

Training jobs record the intent to either:
  a) Export a dataset (no GPU) — runs immediately
  b) Fine-tune a LoRA (requires GPU + diffusers) — launches a subprocess

Usage:
    # Create an export-only job and run it immediately:
    python scripts/create_training_job.py --type transform_good_bad_export --run

    # Create a LoRA job (does not run automatically):
    python scripts/create_training_job.py --type lora_asset_style \
        --base-model runwayml/stable-diffusion-v1-5 \
        --max-steps 1000 --lora-rank 16

    # List all jobs:
    python scripts/create_training_job.py --list

    # Run an existing queued export job:
    python scripts/create_training_job.py --run-job job_20260410_123456_abc123
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_src = Path(__file__).parent.parent / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from ai_game_design.services.training_jobs import (
    create_job,
    run_export_job,
    run_lora_job,
    is_export_only,
    get_job_summary,
)
from ai_game_design.storage.training_store import list_training_jobs
from ai_game_design.constants import TRAINING_JOB_TYPES


def _list_jobs(args: argparse.Namespace) -> int:
    jobs = list_training_jobs(status_filter=args.status)
    if not jobs:
        print("No training jobs found.")
        return 0
    for j in jobs:
        status   = j.get("status", "?")
        job_type = j.get("job_type", "?")
        job_id   = j.get("job_id", "?")
        ts       = j.get("created_at", 0)
        notes    = j.get("notes", "")
        print(f"  [{status:16}]  {job_id}  type={job_type}  {notes[:40]}")
    print(f"\n{len(jobs)} job(s) listed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create and manage training jobs for the tile pipeline."
    )
    sub = parser.add_subparsers(dest="command")

    # ── create ────────────────────────────────────────────────────────
    create_p = sub.add_parser("create", help="Create a new training job.")
    create_p.add_argument(
        "--type", dest="job_type", required=True, choices=TRAINING_JOB_TYPES,
        help="Job type."
    )
    create_p.add_argument("--min-rating", type=int, default=60)
    create_p.add_argument("--tags", nargs="*", default=[],
                          help="Require these tags on exported items.")
    create_p.add_argument("--base-model", default="runwayml/stable-diffusion-v1-5")
    create_p.add_argument("--lora-rank", type=int, default=16)
    create_p.add_argument("--lora-alpha", type=int, default=16)
    create_p.add_argument("--max-steps", type=int, default=1000)
    create_p.add_argument("--lr", type=float, default=1e-4)
    create_p.add_argument("--notes", default="")
    create_p.add_argument("--run", action="store_true",
                          help="Run immediately after creation (export-only jobs only).")

    # ── run ───────────────────────────────────────────────────────────
    run_p = sub.add_parser("run", help="Run an existing queued job.")
    run_p.add_argument("job_id", help="Job ID to run.")

    # ── list ──────────────────────────────────────────────────────────
    list_p = sub.add_parser("list", help="List all jobs.")
    list_p.add_argument("--status", default=None,
                        help="Filter by status (queued, running, completed, failed, …).")

    # ── status ────────────────────────────────────────────────────────
    status_p = sub.add_parser("status", help="Show details for one job.")
    status_p.add_argument("job_id")

    # ── backward compat: top-level --type for create ──────────────────
    parser.add_argument("--type", dest="job_type_compat", choices=TRAINING_JOB_TYPES,
                        help=argparse.SUPPRESS)
    parser.add_argument("--run", dest="run_compat", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--list", dest="list_compat", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--run-job", dest="run_job_compat", default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--status-filter", default=None, help=argparse.SUPPRESS)

    args = parser.parse_args()

    # ── Routing ───────────────────────────────────────────────────────
    cmd = args.command

    # Legacy flat-args compat
    if not cmd:
        if args.list_compat:
            args.status = args.status_filter
            return _list_jobs(args)
        if args.run_job_compat:
            job_id = args.run_job_compat
            cfg    = get_job_summary(job_id)
            if not cfg:
                print(f"ERROR: Job {job_id} not found.", file=sys.stderr)
                return 1
            if is_export_only(cfg.get("job_type", "")):
                ok = run_export_job(job_id)
            else:
                ok = run_lora_job(job_id)
            print("OK" if ok else "FAILED")
            return 0 if ok else 1
        if args.job_type_compat:
            args.job_type  = args.job_type_compat
            args.min_rating = 60
            args.tags = []
            args.base_model = "runwayml/stable-diffusion-v1-5"
            args.lora_rank = 16
            args.lora_alpha = 16
            args.max_steps = 1000
            args.lr = 1e-4
            args.notes = ""
            args.run = args.run_compat
            cmd = "create"
        else:
            parser.print_help()
            return 0

    if cmd == "list":
        return _list_jobs(args)

    if cmd == "status":
        summary = get_job_summary(args.job_id)
        if not summary:
            print(f"Job {args.job_id} not found.", file=sys.stderr)
            return 1
        print(json.dumps(summary, indent=2))
        return 0

    if cmd == "run":
        cfg = get_job_summary(args.job_id)
        if not cfg:
            print(f"ERROR: Job {args.job_id} not found.", file=sys.stderr)
            return 1
        if is_export_only(cfg.get("job_type", "")):
            ok = run_export_job(args.job_id)
        else:
            ok = run_lora_job(args.job_id)
        print("Completed." if ok else "Failed — check job status.")
        return 0 if ok else 1

    if cmd == "create":
        job_id = create_job(
            job_type       = args.job_type,
            min_rating     = args.min_rating,
            require_tags   = args.tags,
            base_model_id  = args.base_model,
            lora_rank      = args.lora_rank,
            lora_alpha     = args.lora_alpha,
            max_train_steps = args.max_steps,
            learning_rate  = args.lr,
            notes          = args.notes,
        )
        print(f"Created job: {job_id}")

        if getattr(args, "run", False):
            if is_export_only(args.job_type):
                ok = run_export_job(job_id)
                print("Export complete." if ok else "Export failed.")
                return 0 if ok else 1
            else:
                print("NOTE: LoRA jobs require GPU and are not auto-started. Use:")
                print(f"  python scripts/create_training_job.py run {job_id}")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
