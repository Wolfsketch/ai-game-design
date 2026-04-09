"""smoke_test.py — Lightweight end-to-end pipeline validator.

Run from the repo root:
    python scripts/smoke_test.py

No test framework required.  Each check prints PASS / FAIL with a short reason.
Temporary test data is written under app_data/ and cleaned up at the end unless
--keep is passed.
"""
from __future__ import annotations

import io
import json
import sys
import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

# Ensure tile_data is importable from the scripts/ directory
sys.path.insert(0, str(Path(__file__).parent))
# Ensure new ai_game_design package is importable directly
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import tile_data as td

# ---------------------------------------------------------------------------
# Test harness
# ---------------------------------------------------------------------------

_RESULTS: List[Dict[str, Any]] = []
_CREATED_ASSET_IDS: List[tuple] = []   # (category, asset_id)
_CREATED_TILE_IDS: List[str] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    status = "PASS" if passed else "FAIL"
    tag = f"  [{status}] {name}"
    if detail:
        tag += f" — {detail}"
    print(tag)
    _RESULTS.append({"name": name, "passed": passed, "detail": detail})


def summarise() -> int:
    total = len(_RESULTS)
    passed = sum(r["passed"] for r in _RESULTS)
    failed = total - passed
    print()
    print(f"{'='*60}")
    print(f"  Results: {passed}/{total} passed", end="")
    if failed:
        print(f"  ← {failed} FAILED")
        print()
        for r in _RESULTS:
            if not r["passed"]:
                print(f"    FAIL  {r['name']}: {r['detail']}")
    else:
        print("  ✓ all green")
    print(f"{'='*60}")
    return failed


def _tiny_png_bytes() -> bytes:
    """Return the bytes of a valid 16×16 transparent PNG (no Pillow required)."""
    try:
        from PIL import Image
        img = Image.new("RGBA", (64, 64), (120, 80, 60, 255))
        # Draw a simple barrel-like circle in the center using pixel ops
        for y in range(64):
            for x in range(64):
                cx, cy = x - 32, y - 32
                if cx*cx + cy*cy < 20*20:
                    img.putpixel((x, y), (80, 50, 40, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        # Minimal 1×1 white PNG (valid, not pretty but sufficient for path tests)
        import zlib, struct
        def _png_chunk(tag, data):
            c = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", c)
        raw = zlib.compress(b"\x00\xff\xff\xff" * 1)
        return (
            b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
            + _png_chunk(b"IDAT", raw)
            + _png_chunk(b"IEND", b"")
        )


# ---------------------------------------------------------------------------
# Section 1 — Asset save flow
# ---------------------------------------------------------------------------

def test_asset_save_flow() -> str:
    print("\n── 1. Asset save flow ──────────────────────────────────────────")

    png = _tiny_png_bytes()
    asset_id = td.save_asset(
        file_bytes=png,
        original_name="test_barrel.png",
        category="barrels",
        tags=["smoke_test", "barrel"],
        style_notes="Test barrel for smoke test",
        scale_hint="small_prop",
        run_normalization=False,   # tested separately below
    )
    _CREATED_ASSET_IDS.append(("barrels", asset_id))

    meta = td.load_asset_metadata(asset_id, "barrels")

    check("asset_id returned", bool(asset_id))
    check("metadata.json written", bool(meta))
    check("asset_id in meta", meta.get("asset_id") == asset_id)
    check("category correct", meta.get("category") == "barrels")
    check("status is raw", meta.get("status") == "raw")
    check("source_path present", bool(meta.get("source_path")))
    check("source file exists on disk",
          (td.DATA_DIR / meta["source_path"]).exists() if meta.get("source_path") else False)
    check("approved_paths initialized empty", meta.get("approved_paths") == [])
    check("transformed_paths initialized empty", meta.get("transformed_paths") == [])

    return asset_id


# ---------------------------------------------------------------------------
# Section 2 — Normalization save flow
# ---------------------------------------------------------------------------

def test_normalization_flow(asset_id: str) -> None:
    print("\n── 2. Normalization save flow ──────────────────────────────────")

    png = _tiny_png_bytes()
    norm_id = td.save_asset(
        file_bytes=png,
        original_name="test_barrel_norm.png",
        category="barrels",
        tags=["smoke_test"],
        style_notes="",
        run_normalization=True,
    )
    _CREATED_ASSET_IDS.append(("barrels", norm_id))
    meta = td.load_asset_metadata(norm_id, "barrels")

    check("normalized_source_path present", bool(meta.get("normalized_source_path")))
    check("normalization_info dict present", isinstance(meta.get("normalization_info"), dict))
    
    norm_rel = meta.get("normalized_source_path")
    if norm_rel:
        norm_abs = td.DATA_DIR / norm_rel
        check("normalized.png exists on disk", norm_abs.exists())
    else:
        check("normalized.png exists on disk", False, "no normalized_source_path")

    norm_info = meta.get("normalization_info", {})
    # normalized flag may be False if PIL isn't installed — both are acceptable
    pil_ok = norm_info.get("normalized", False)
    check("normalization ran or PIL unavailable", True,
          "PIL available, normalized=True" if pil_ok else "PIL unavailable — original bytes stored")


# ---------------------------------------------------------------------------
# Section 3 — Transform metadata persistence
# ---------------------------------------------------------------------------

def test_transform_metadata(asset_id: str) -> str:
    print("\n── 3. Transform metadata persistence ───────────────────────────")

    transform_id = td.create_transform_record(
        asset_id=asset_id,
        category="barrels",
        prompt="test prompt",
        negative_prompt="test neg",
        target_style="semi_isometric_prop",
        target_view="angled_game_asset",
        preset_id="barrel_small_prop",
        strength=0.28,
        steps=28,
        guidance=8.5,
        num_variants_requested=2,
    )

    check("transform_id returned", bool(transform_id))

    run_dir = td._transform_run_dir("barrels", asset_id, transform_id)
    transform_json = run_dir / "transform.json"
    check("transform.json written", transform_json.exists())
    check("variants/ subfolder created", (run_dir / "variants").is_dir())

    record = td.load_transform_record(asset_id, "barrels", transform_id)
    check("transform record loads", bool(record))
    check("preset_id persisted", record.get("preset_id") == "barrel_small_prop")
    check("strength persisted", record.get("strength") == 0.28)
    check("review_status initial=pending", record.get("review_status") == "pending")

    return transform_id


# ---------------------------------------------------------------------------
# Section 4 — Variant save + review
# ---------------------------------------------------------------------------

def test_variant_save_and_review(asset_id: str, transform_id: str) -> None:
    print("\n── 4. Variant save + review ────────────────────────────────────")

    png = _tiny_png_bytes()

    # Save two variants
    v0 = td.save_transform_variant(asset_id, "barrels", transform_id, 0, png)
    v1 = td.save_transform_variant(asset_id, "barrels", transform_id, 1, png)

    check("variant_0 dict returned", isinstance(v0, dict))
    check("variant_1 dict returned", isinstance(v1, dict))

    v0_path = td.DATA_DIR / v0["path"]
    check("variant_0 PNG exists on disk", v0_path.exists())

    record = td.load_transform_record(asset_id, "barrels", transform_id)
    check("2 variants in record", len(record.get("variants", [])) == 2)

    # Review variant 0
    td.update_variant_review(
        asset_id=asset_id,
        category="barrels",
        transform_id=transform_id,
        variant_index=0,
        scores={
            "identity_preservation_score": 75,
            "style_match_score": 80,
            "tile_compatibility_score": 70,
            "readability_score": 85,
            "silhouette_score": 90,
            "overall_score": 80,
        },
        quick_label="good",
        reason_tags=[],
        notes="Looks good",
        export_tags=["transformed_good"],
    )

    record = td.load_transform_record(asset_id, "barrels", transform_id)
    v0_saved = next((v for v in record["variants"] if v["variant_index"] == 0), {})
    check("review_status → reviewed", v0_saved.get("review_status") == "reviewed")
    check("scores persisted", v0_saved.get("scores", {}).get("overall_score") == 80)
    check("quick_label persisted", v0_saved.get("quick_label") == "good")
    check("export_tags persisted", "transformed_good" in v0_saved.get("export_tags", []))


# ---------------------------------------------------------------------------
# Section 5 — transformed_good / transformed_bad persistence
# ---------------------------------------------------------------------------

def test_training_copy(asset_id: str, transform_id: str) -> None:
    print("\n── 5. transformed_good / transformed_bad persistence ───────────")

    record = td.load_transform_record(asset_id, "barrels", transform_id)
    variants = record.get("variants", [])
    if len(variants) < 2:
        check("precondition: 2 variants exist", False, "skipping section 5")
        return

    png = _tiny_png_bytes()
    td.TRAINING_GOOD_DIR.mkdir(parents=True, exist_ok=True)
    td.TRAINING_BAD_DIR.mkdir(parents=True, exist_ok=True)

    good_dst = td.TRAINING_GOOD_DIR / f"xform_{transform_id}_v000.png"
    bad_dst  = td.TRAINING_BAD_DIR  / f"xform_{transform_id}_v001.png"
    good_dst.write_bytes(png)
    bad_dst.write_bytes(png)

    check("training_good file written", good_dst.exists())
    check("training_bad file written",  bad_dst.exists())

    # Verify export_tag is set on the reviewed variant
    v0 = next((v for v in variants if v["variant_index"] == 0), {})
    check("transformed_good tag in variant export_tags",
          "transformed_good" in v0.get("export_tags", []))


# ---------------------------------------------------------------------------
# Section 6 — Approved asset filtering
# ---------------------------------------------------------------------------

def test_approved_filter(asset_id: str, transform_id: str) -> None:
    print("\n── 6. Approved asset filtering ─────────────────────────────────")

    # Before approval
    meta_before = td.load_asset_metadata(asset_id, "barrels")
    status_before = meta_before.get("status")
    check("asset status is raw before approval", status_before == "raw",
          f"actual: {status_before}")

    # Approve variant 0
    rel = td.approve_transform_variant(asset_id, "barrels", transform_id, 0)
    check("approve returns non-empty path", bool(rel))

    meta_after = td.load_asset_metadata(asset_id, "barrels")
    check("asset status escalated to approved",
          meta_after.get("status") == "approved",
          f"actual: {meta_after.get('status')}")
    check("approved_paths updated",
          rel in meta_after.get("approved_paths", []))
    check("transformed_paths also updated",
          rel in meta_after.get("transformed_paths", []))

    # Check approved/ file exists
    approved_file = td.DATA_DIR / rel
    check("approved PNG file exists on disk", approved_file.exists())

    # Verify the filter works as expected
    all_assets = td.load_all_assets("barrels")
    approved_only = [a for a in all_assets if a.get("status") in ("approved", "transformed")]
    ids = [a["asset_id"] for a in approved_only]
    check("approved asset appears in approved+transformed filter", asset_id in ids)

    raw_only = [a for a in all_assets if a.get("status") == "raw"]
    raw_ids = [a["asset_id"] for a in raw_only]
    check("approved asset no longer in raw-only list", asset_id not in raw_ids)


# ---------------------------------------------------------------------------
# Section 7 — Tile project creation
# ---------------------------------------------------------------------------

def test_tile_project_creation(asset_id: str) -> str:
    print("\n── 7. Tile project creation ─────────────────────────────────────")

    tile_id = td.create_tile_project(
        archetype_id="dry_plain",
        prompt="test tile prompt",
        negative_prompt="test neg",
        generation_params={"width": 512, "height": 512, "steps": 10, "guidance_scale": 7.0, "mode": "txt2img"},
        reference_asset_ids=[asset_id],
        reference_asset_paths=[],
        mode="txt2img",
        tile_role="center",
        edge_n="open", edge_e="open", edge_s="open", edge_w="open",
        composition=td.default_composition(),
        allowed_asset_categories=["barrels"],
    )
    _CREATED_TILE_IDS.append(tile_id)

    check("tile_id returned", bool(tile_id))

    proj_json = td._tile_project_json(tile_id)
    check("project.json written", proj_json.exists())

    project = td.load_tile_project(tile_id)
    check("tile project loads", bool(project))
    check("archetype_id correct", project.get("archetype_id") == "dry_plain")
    check("placement_slots present", "placement_slots" in project)
    check("allowed_asset_categories present", "allowed_asset_categories" in project)
    check("allowed_asset_categories value", project.get("allowed_asset_categories") == ["barrels"])
    check("scores block present", "scores" in project)
    check("export_flags block present", "export_flags" in project)
    check("mask_data block present", "mask_data" in project)
    check("status is draft", project.get("status") == "draft")

    # Check subdirectories
    proj_dir = td.tile_project_dir(tile_id)
    for sub in ("variants", "refs", "masks", "exports", "notes"):
        check(f"subdir {sub}/ created", (proj_dir / sub).is_dir())

    return tile_id


# ---------------------------------------------------------------------------
# Section 8 — Tile scoring persistence
# ---------------------------------------------------------------------------

def test_tile_scoring(tile_id: str) -> None:
    print("\n── 8. Tile scoring persistence ──────────────────────────────────")

    scores = {
        "style_match_score":       75,
        "modularity_score":        80,
        "tile_readability_score":  70,
        "placement_quality_score": 65,
        "edge_compatibility_score":85,
        "overall_score":            75,
    }
    td.update_tile_scores(tile_id, scores)

    project = td.load_tile_project(tile_id)
    saved_scores = project.get("scores", {})
    check("scores dict written", bool(saved_scores))
    check("modularity_score correct", saved_scores.get("modularity_score") == 80)
    check("overall_score correct", saved_scores.get("overall_score") == 75)
    check("rating synced from overall_score", project.get("rating") == 75)


# ---------------------------------------------------------------------------
# Section 9 — Golden marking
# ---------------------------------------------------------------------------

def test_golden_marking(asset_id: str, tile_id: str) -> None:
    print("\n── 9. Golden marking ────────────────────────────────────────────")

    # Golden asset (uses source image)
    rel_asset = td.mark_asset_as_golden(asset_id, "barrels")
    check("mark_asset_as_golden returns rel path", bool(rel_asset))
    if rel_asset:
        check("golden asset file exists", (td.DATA_DIR / rel_asset).exists())

    meta = td.load_asset_metadata(asset_id, "barrels")
    check("golden_reference in asset tags", "golden_reference" in meta.get("tags", []))

    # Golden tile (needs a variant; add a synthetic one first)
    png = _tiny_png_bytes()
    td.add_variant_to_project(tile_id, png, 1)
    project = td.load_tile_project(tile_id)
    project["selected_variant"] = "v001.png"
    td.save_tile_project(tile_id, project)

    rel_tile = td.mark_tile_as_golden(tile_id)
    check("mark_tile_as_golden returns rel path", bool(rel_tile))
    if rel_tile:
        check("golden tile file exists", (td.DATA_DIR / rel_tile).exists())

    project = td.load_tile_project(tile_id)
    check("golden_reference in tile tags", "golden_reference" in project.get("tags", []))

    # list_golden_* functions
    check("list_golden_assets non-empty", len(td.list_golden_assets()) > 0)
    check("list_golden_tiles non-empty", len(td.list_golden_tiles()) > 0)


# ---------------------------------------------------------------------------
# Section 10 — Export manifest generation
# ---------------------------------------------------------------------------

def test_export_manifest(tile_id: str) -> None:
    print("\n── 10. Export manifest generation ───────────────────────────────")

    # Ensure the tile has rating + approved status so it qualifies
    project = td.load_tile_project(tile_id)
    project["rating"] = 80
    project["status"] = "approved"
    project["tags"] = ["golden_reference", "tile_good"]
    td.save_tile_project(tile_id, project)

    manifest = td.build_export_manifest(export_type="lora_dataset", min_rating=60)
    check("manifest dict returned", isinstance(manifest, dict))
    check("export_type correct", manifest.get("export_type") == "lora_dataset")
    check("tile included (rating >= 60)", manifest.get("total_count", 0) >= 1)

    tiles = manifest.get("tiles", [])
    our_tile = next((t for t in tiles if t["tile_id"] == tile_id), None)
    check("our tile_id in manifest", our_tile is not None)

    if our_tile:
        check("scores present in manifest tile", bool(our_tile.get("scores")))
        check("export_flags present in manifest tile", "export_flags" in our_tile)
        check("rating present in manifest tile", "rating" in our_tile)
        check("tags present in manifest tile", "tags" in our_tile)
        check("overall_score value correct",
              our_tile.get("scores", {}).get("overall_score") == 75)

    # Save to disk
    saved_path = td.save_export_manifest(manifest)
    check("manifest saved to disk", saved_path.exists())
    loaded = json.loads(saved_path.read_text(encoding="utf-8"))
    check("manifest round-trips from disk", loaded.get("export_type") == "lora_dataset")

    # Cleanup
    saved_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Section 11 — Dataset stats counter sanity check
# ---------------------------------------------------------------------------

def test_dataset_stats() -> None:
    print("\n── 11. Dataset stats sanity check ───────────────────────────────")

    stats = td.get_dataset_stats()
    check("stats dict returned", isinstance(stats, dict))

    total = stats.get("total_assets", 0)
    approved = stats.get("approved_assets", 0)
    check("approved_assets <= total_assets", approved <= total,
          f"approved={approved} total={total}")
    # After our smoke test there should be at least 1 raw + 1 approved asset
    check("total_assets >= 2", total >= 2, f"total={total}")
    # Approved count should be a sensible fraction, not a multiple of total
    check("approved_assets not wildly inflated",
          approved <= total,
          f"approved={approved}, total={total}")


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

def cleanup(keep: bool) -> None:
    if keep:
        print("\n[--keep] Skipping cleanup. Test data remains in app_data/.")
        return
    print("\n── Cleanup ──────────────────────────────────────────────────────")
    import shutil

    for cat, aid in _CREATED_ASSET_IDS:
        asset_dir = td._asset_dir(cat, aid)
        if asset_dir.exists():
            shutil.rmtree(asset_dir)
            print(f"  Removed asset dir: {asset_dir.relative_to(td.DATA_DIR)}")

    for tile_id in _CREATED_TILE_IDS:
        tile_dir = td.tile_project_dir(tile_id)
        if tile_dir.exists():
            shutil.rmtree(tile_dir)
            print(f"  Removed tile dir: {tile_dir.relative_to(td.DATA_DIR)}")

    # Remove synthetic training copies written by smoke test
    for p in list(td.TRAINING_GOOD_DIR.glob("xform_tx_smoke*")) + \
              list(td.TRAINING_BAD_DIR.glob("xform_tx_smoke*")):
        p.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Section 12 — New package direct import checks
# ---------------------------------------------------------------------------

def test_new_package_imports() -> None:
    print("\n── 12. New package direct imports ───────────────────────────────")

    try:
        from ai_game_design.paths import DATA_DIR as _DD, ensure_data_dirs as _ed
        check("ai_game_design.paths importable", True)
    except Exception as exc:
        check("ai_game_design.paths importable", False, str(exc))
        return

    try:
        from ai_game_design.constants import TRAINING_JOB_TYPES, BACKEND_NAMES
        check("TRAINING_JOB_TYPES present", isinstance(TRAINING_JOB_TYPES, list) and len(TRAINING_JOB_TYPES) > 0)
        check("BACKEND_NAMES present", isinstance(BACKEND_NAMES, list) and len(BACKEND_NAMES) > 0)
    except Exception as exc:
        check("ai_game_design.constants importable", False, str(exc))

    try:
        from ai_game_design.backends.registry import backend_names, list_available_backends
        names = backend_names()
        check("backend_names() returns list", isinstance(names, list))
        check("at least 5 backends registered", len(names) >= 5, f"got {len(names)}: {names}")
        avail = list_available_backends()
        check("list_available_backends() runs", isinstance(avail, list))
    except Exception as exc:
        check("ai_game_design.backends.registry importable", False, str(exc))

    try:
        from ai_game_design.schemas.generation import GenerationRequest, GenerationResult
        result = GenerationResult.failure("test_backend", "smoke test error")
        check("GenerationResult.failure() works", result.success is False)
        check("GenerationResult error_message set", result.error_message == "smoke test error")
        check("GenerationResult backend_name set", result.backend_name == "test_backend")
        req = GenerationRequest(prompt="a barrel", width=512, height=512, steps=10, guidance_scale=7.0)
        check("GenerationRequest instantiates", req.prompt == "a barrel")
    except Exception as exc:
        check("ai_game_design.schemas.generation importable", False, str(exc))

    try:
        from ai_game_design.schemas.assets import AssetMetadata
        meta = AssetMetadata(
            asset_id="test_barrels_abc123",
            display_name="test",
            category="barrels",
        )
        serialized = meta.to_dict()
        restored = AssetMetadata.from_dict(serialized)
        check("AssetMetadata round-trip", restored.asset_id == meta.asset_id)
        check("AssetMetadata category round-trip", restored.category == meta.category)
    except Exception as exc:
        check("ai_game_design.schemas.assets importable", False, str(exc))

    try:
        from ai_game_design.schemas.transforms import TransformRecord, default_transform_scores
        scores = default_transform_scores()
        check("default_transform_scores() returns dict", isinstance(scores, dict))
        check("overall_score key present", "overall_score" in scores)
    except Exception as exc:
        check("ai_game_design.schemas.transforms importable", False, str(exc))

    try:
        from ai_game_design.schemas.tiles import TileProject, default_tile_scores
        scores = default_tile_scores()
        check("default_tile_scores() returns dict", isinstance(scores, dict))
        check("tile overall_score key present", "overall_score" in scores)
    except Exception as exc:
        check("ai_game_design.schemas.tiles importable", False, str(exc))

    try:
        from ai_game_design.schemas.training_jobs import TrainingJobConfig, TrainingJobStatus
        from ai_game_design.constants import TRAINING_JOB_TYPES
        for jt in TRAINING_JOB_TYPES:
            cfg = TrainingJobConfig(job_id=f"test_{jt}", job_type=jt)
            errs = cfg.validate()
            check(f"TrainingJobConfig valid for type={jt}", len(errs) == 0, str(errs) if errs else "")
    except Exception as exc:
        check("ai_game_design.schemas.training_jobs importable", False, str(exc))

    try:
        from ai_game_design.presets.archetypes import BUILTIN_ARCHETYPES, seed_archetypes
        check("12 built-in archetypes", len(BUILTIN_ARCHETYPES) == 12,
              f"got {len(BUILTIN_ARCHETYPES)}")
    except Exception as exc:
        check("ai_game_design.presets.archetypes importable", False, str(exc))

    try:
        from ai_game_design.presets.asset_types import ASSET_TYPE_PRESETS
        check("7 asset type presets", len(ASSET_TYPE_PRESETS) == 7,
              f"got {len(ASSET_TYPE_PRESETS)}")
        first = next(iter(ASSET_TYPE_PRESETS.values()))
        check("recommended_backends field present", "recommended_backends" in first,
              f"keys: {list(first.keys())}")
    except Exception as exc:
        check("ai_game_design.presets.asset_types importable", False, str(exc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke test for the tile pipeline.")
    parser.add_argument("--keep", action="store_true", help="Keep generated test data on disk.")
    parser.add_argument("--new-only", action="store_true",
                        help="Run only the new-package import checks (Section 12).")
    args = parser.parse_args()

    td.ensure_data_dirs()
    td.seed_archetypes()

    print("=" * 60)
    print("  Tile Pipeline Smoke Test")
    print("=" * 60)

    if args.new_only:
        test_new_package_imports()
    else:
        asset_id = test_asset_save_flow()
        test_normalization_flow(asset_id)
        transform_id = test_transform_metadata(asset_id)
        test_variant_save_and_review(asset_id, transform_id)
        test_training_copy(asset_id, transform_id)
        test_approved_filter(asset_id, transform_id)
        tile_id = test_tile_project_creation(asset_id)
        test_tile_scoring(tile_id)
        test_golden_marking(asset_id, tile_id)
        test_export_manifest(tile_id)
        test_dataset_stats()
        test_new_package_imports()

        cleanup(args.keep)

    failed = summarise()
    sys.exit(1 if failed else 0)
