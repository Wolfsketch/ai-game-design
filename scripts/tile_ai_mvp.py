"""tile_ai_mvp.py — Post-Apocalyptic Tile Generation System · UI layer

All business logic lives in tile_data.py.  This file is a thin Streamlit UI
that imports everything from tile_data and adds pipeline helpers.

Tabs:
  1. Asset bibliotheek  — upload, view, manage raw assets
  2. Asset Transformer  — stylize assets via img2img for in-game use
  3. Tile Generator     — txt2img / img2img tile generation with composition panel
  4. Tile Gallery       — browse, rate, and label all generated tiles
  5. Training & Dataset — copy to training sets, generate export manifests
  6. Config / Diagnostics — app settings, GPU info, directory status
"""
from __future__ import annotations

import io
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from tile_data import (
    # constants
    ASSET_CATEGORIES, ASSET_STATUSES, ASSET_TRANSFORM_STYLES, ASSET_TRANSFORM_VIEWS,
    TILE_ROLES, EDGE_TYPES, TILE_STATUSES, FEEDBACK_REASONS, DATASET_TAGS,
    DENSITY_LEVELS, QUICK_LABELS, SCALE_HINTS, DEFAULT_CONFIG,
    # transform constants + presets
    TRANSFORM_REASON_TAGS, TRANSFORM_QUICK_LABELS, TRANSFORM_EXPORT_TAGS, ASSET_TYPE_PRESETS,
    # tile constants
    TILE_REASON_TAGS,
    # paths
    DATA_DIR, TRAINING_GOOD_DIR, TRAINING_BAD_DIR, EXPORTS_DIR,
    GOLDEN_TILES_DIR, GOLDEN_ASSETS_DIR,
    # utilities
    ensure_data_dirs, timestamped_stem, safe_filename, load_json_safe, save_json, try_load_image,
    # config
    load_config, save_config,
    # assets
    save_asset, load_asset_metadata, list_asset_ids, load_all_assets,
    get_asset_source_path, add_transformed_to_asset, approve_asset,
    mark_asset_as_golden, normalize_asset_image,
    # transform record management
    default_transform_scores, create_transform_record, save_transform_variant,
    load_transform_record, save_transform_record, list_transform_records,
    update_variant_review, approve_transform_variant, reject_transform_variant,
    archive_transform_variant,
    # archetypes
    seed_archetypes, list_archetypes, get_archetype, build_prompt_from_archetype,
    # tile projects
    create_tile_project, add_variant_to_project, load_tile_project, save_tile_project,
    list_tile_projects, get_variant_path, default_composition,
    default_tile_scores, update_tile_scores, mark_tile_as_golden,
    # training + export
    copy_to_training, build_export_manifest, save_export_manifest, get_dataset_stats,
    list_golden_tiles, list_golden_assets,
)

# ============================================================================
# Diffusers / Torch — optional imports
# ============================================================================

log = logging.getLogger(__name__)

try:
    import torch  # type: ignore[import]
    from diffusers import (  # type: ignore[import]
        StableDiffusionPipeline,
        StableDiffusionImg2ImgPipeline,
    )
    _HAS_DIFFUSERS = True
except ImportError:
    torch = None  # type: ignore[assignment]
    StableDiffusionPipeline = None  # type: ignore[assignment]
    StableDiffusionImg2ImgPipeline = None  # type: ignore[assignment]
    _HAS_DIFFUSERS = False


# ============================================================================
# Session-state key constants
# ============================================================================

_FB_REASONS_KEY         = "tile_feedback_reasons"
_FB_NOTES_KEY           = "tile_feedback_notes"
_FB_TAGS_KEY            = "tile_feedback_tags"
_FB_LAST_TILE_KEY       = "tile_feedback_last_tile_id"
_ACTIVE_TILE_KEY        = "active_tile_id"
_GEN_IMAGES_KEY         = "gen_images_bytes"          # list[bytes]
_XFORM_RESULTS_KEY      = "xform_run_results"         # List[Dict] variants incl. bytes
_XFORM_ASSET_META_KEY   = "xform_current_asset_meta"
_XFORM_TRANSFORM_ID_KEY = "xform_current_transform_id"

# ============================================================================
# Pipeline helpers
# ============================================================================

@st.cache_resource(show_spinner="Model laden…")
def _get_txt2img(model_id: str):  # type: ignore[return]
    if not _HAS_DIFFUSERS:
        return None
    try:
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,  # type: ignore[union-attr]
        )
        pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")  # type: ignore[union-attr]
        return pipe
    except Exception as exc:
        st.error(f"Kan txt2img model niet laden: {exc}")
        return None


@st.cache_resource(show_spinner="img2img model laden…")
def _get_img2img(model_id: str):  # type: ignore[return]
    if not _HAS_DIFFUSERS:
        return None
    try:
        pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,  # type: ignore[union-attr]
        )
        pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")  # type: ignore[union-attr]
        return pipe
    except Exception as exc:
        st.error(f"Kan img2img model niet laden: {exc}")
        return None


def _run_txt2img(
    pipe,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    num_images: int,
) -> List[bytes]:
    """Generate *num_images* via txt2img.  Returns list of PNG bytes."""
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width, height=height,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        num_images_per_prompt=num_images,
    )
    out = []
    for img in result.images:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        out.append(buf.getvalue())
    return out


def _run_img2img(
    pipe,
    prompt: str,
    negative_prompt: str,
    init_bytes: bytes,
    strength: float,
    steps: int,
    guidance_scale: float,
) -> bytes:
    """Run img2img on *init_bytes*.  Returns PNG bytes."""
    from PIL import Image as _PIL  # type: ignore[import]
    init_image = _PIL.open(io.BytesIO(init_bytes)).convert("RGB")
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=init_image,
        strength=strength,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
    )
    buf = io.BytesIO()
    result.images[0].save(buf, format="PNG")
    return buf.getvalue()


def _run_img2img_multi(
    pipe,
    prompt: str,
    negative_prompt: str,
    init_bytes: bytes,
    strength: float,
    steps: int,
    guidance_scale: float,
    num_images: int,
) -> List[bytes]:
    """Run img2img *num_images* times independently.  Returns list of PNG bytes."""
    from PIL import Image as _PIL  # type: ignore[import]
    init_image = _PIL.open(io.BytesIO(init_bytes)).convert("RGB")
    results: List[bytes] = []
    for _ in range(num_images):
        out = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=init_image,
            strength=strength,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
        )
        buf = io.BytesIO()
        out.images[0].save(buf, format="PNG")
        results.append(buf.getvalue())
    return results


# ============================================================================
# Feedback session-state helpers
# ============================================================================

def _init_feedback_state(tile_id: str, project: Dict[str, Any]) -> None:
    if st.session_state.get(_FB_LAST_TILE_KEY) != tile_id:
        st.session_state[_FB_REASONS_KEY]   = project.get("feedback_reasons", [])
        st.session_state[_FB_NOTES_KEY]     = project.get("notes", "")
        st.session_state[_FB_TAGS_KEY]      = project.get("tags", [])
        st.session_state[_FB_LAST_TILE_KEY] = tile_id
    else:
        st.session_state.setdefault(_FB_REASONS_KEY, [])
        st.session_state.setdefault(_FB_NOTES_KEY, "")
        st.session_state.setdefault(_FB_TAGS_KEY, [])


# ============================================================================
# UI — Sidebar
# ============================================================================

def _render_sidebar(config: Dict[str, Any]) -> Dict[str, Any]:
    with st.sidebar:
        st.header("⚙️ Model instellingen")
        model_id: str = st.text_input("Model ID", value=config["model_id"]) or ""
        widths = [512, 768, 1024]
        width: int = st.selectbox("Breedte", widths, index=widths.index(config["width"]))  # type: ignore[assignment]
        height: int = st.selectbox("Hoogte", widths, index=widths.index(config["height"]))  # type: ignore[assignment]
        steps: int = st.slider("Inference steps", 10, 60, int(config["steps"]))
        guidance: float = st.slider("Guidance scale", 1.0, 15.0, float(config["guidance_scale"]))
        num_variants: int = st.slider("Varianten per run", 1, 4, int(config.get("num_variants", 1)))
        img2img_strength: float = st.slider(
            "img2img sterkte", 0.3, 1.0, float(config.get("img2img_strength", 0.75)), step=0.05
        )
        if st.button("Instellingen opslaan"):
            config.update({
                "model_id": model_id,
                "width": int(width), "height": int(height),
                "steps": steps, "guidance_scale": guidance,
                "num_variants": num_variants, "img2img_strength": img2img_strength,
            })
            save_config(config)
            st.success("Opgeslagen.")

        st.divider()
        st.subheader("Status")
        if _HAS_DIFFUSERS:
            st.write(f"torch {torch.__version__}")  # type: ignore[union-attr]
            cuda = torch.cuda.is_available()  # type: ignore[union-attr]
            st.write(f"CUDA: {'✓' if cuda else '✗'}")
            if cuda:
                st.write(torch.cuda.get_device_name(0))  # type: ignore[union-attr]
        else:
            st.warning("diffusers/torch niet geïnstalleerd.")

    return config


# ============================================================================
# Tab 1 — Asset bibliotheek
# ============================================================================

def _render_asset_library_tab() -> None:
    st.header("Asset bibliotheek")
    st.caption("Upload 2D referentie-assets per categorie voor tile-referentie of img2img init.")

    up_col, browse_col = st.columns([1, 1.4])

    with up_col:
        st.subheader("Asset uploaden")
        cat: str = st.selectbox("Categorie", ASSET_CATEGORIES, key="al_cat") or ASSET_CATEGORIES[0]  # type: ignore[assignment]
        uploaded = st.file_uploader(
            "Kies een afbeelding", type=["png", "jpg", "jpeg", "webp"], key="al_uploader"
        )
        display_name_input: str = st.text_input("Naam (optioneel)", key="al_name") or ""
        scale_hint: str = st.selectbox("Schaal hint", SCALE_HINTS, key="al_scale") or SCALE_HINTS[0]  # type: ignore[assignment]
        tags_input: str = st.text_input("Tags (komma-gescheiden)", key="al_tags") or ""
        style_notes: str = st.text_area("Stijlnotities", height=80, key="al_notes") or ""
        run_norm: bool = st.checkbox(
            "Automatisch normaliseren (crop + center + pad)",
            value=True,
            key="al_normalize",
            help="Snijdt achtergrond weg, centreert object op vierkant canvas. Vereist Pillow.",
        )

        # Live preview of normalization before saving
        if uploaded is not None and run_norm:
            with st.spinner("Normalisatie preview…"):
                try:
                    prev_bytes, prev_info = normalize_asset_image(uploaded.getvalue())
                    st.caption(
                        f"Preview normalisatie — origineel {prev_info.get('original_size')}, "
                        f"bijgesneden naar {prev_info.get('crop_box')}"
                    )
                    nc1, nc2 = st.columns(2)
                    nc1.image(uploaded.getvalue(), caption="Origineel", use_container_width=True)
                    nc2.image(prev_bytes, caption="Genormaliseerd", use_container_width=True)
                except Exception:
                    pass

        if st.button("Asset opslaan", disabled=uploaded is None):
            if uploaded is not None:
                tags = [t.strip() for t in tags_input.split(",") if t.strip()]
                name = display_name_input or uploaded.name
                asset_id = save_asset(
                    file_bytes=uploaded.getvalue(),
                    original_name=name,
                    category=cat,
                    tags=tags,
                    style_notes=style_notes,
                    scale_hint=scale_hint,
                    run_normalization=run_norm,
                )
                st.success(f"Asset opgeslagen: `{asset_id}`")

    with browse_col:
        st.subheader("Bestaande assets")
        filter_cat: str = st.selectbox(  # type: ignore[assignment]
            "Filter op categorie", ["alle"] + ASSET_CATEGORIES, key="al_filter_cat"
        ) or "alle"
        filter_status: str = st.selectbox(  # type: ignore[assignment]
            "Filter op status", ["alle"] + ASSET_STATUSES, key="al_filter_status"
        ) or "alle"

        assets = load_all_assets(None if filter_cat == "alle" else filter_cat)
        if filter_status != "alle":
            assets = [a for a in assets if a.get("status") == filter_status]

        if not assets:
            st.info("Geen assets gevonden.")
            return

        for meta in assets[:30]:
            with st.expander(
                f"{meta.get('display_name', meta.get('asset_id', '?'))} "
                f"[{meta.get('category', '')}] — {meta.get('status', 'raw')}"
            ):
                src = get_asset_source_path(meta)
                if src:
                    st.image(str(src), width=160)
                st.write(f"**ID:** `{meta.get('asset_id')}`")
                st.write(f"**Tags:** {', '.join(meta.get('tags', []))}")
                st.write(f"**Schaal:** {meta.get('scale_hint', '')}")
                if meta.get("style_notes"):
                    st.write(f"**Notities:** {meta['style_notes']}")
                if meta.get("transformed_paths"):
                    st.write(f"**Transformed ({len(meta['transformed_paths'])}):**")
                    for tp in meta["transformed_paths"]:
                        tp_abs = DATA_DIR / tp
                        if tp_abs.exists():
                            st.image(str(tp_abs), width=120)
                if meta.get("status") != "approved":
                    if st.button("✅ Goedkeuren", key=f"approve_{meta['asset_id']}"):
                        approve_asset(meta["asset_id"], meta["category"])
                        st.rerun()
                is_golden_asset = "golden_reference" in meta.get("tags", [])
                if is_golden_asset:
                    st.success("🏆 Golden reference")
                elif st.button("🏆 Golden ref", key=f"golden_asset_{meta['asset_id']}"):
                    rel = mark_asset_as_golden(meta["asset_id"], meta["category"])
                    if rel:
                        st.success(f"Golden reference opgeslagen: {rel}")
                        st.rerun()


# ============================================================================
# Tab 2 — Asset Transformer
# ============================================================================

def _render_asset_transformer_tab(config: Dict[str, Any]) -> None:  # noqa: C901
    st.header("Asset Transformer")
    st.caption(
        "Styliseer een bron-asset naar een game-ready semi-isometrisch prop via img2img. "
        "Gebruik presets voor identity-behoud. Beoordeel varianten vóór goedkeuring."
    )

    # ------------------------------------------------------------------
    # Section 1 — Source asset selector
    # ------------------------------------------------------------------
    all_assets = load_all_assets()
    if not all_assets:
        st.warning("Geen assets beschikbaar. Upload eerst assets in de Asset bibliotheek.")
        return

    asset_options: Dict[str, Dict[str, Any]] = {
        f"{m.get('display_name', m['asset_id'])} [{m['category']}]": m
        for m in all_assets
    }
    sel_col, prev_col = st.columns([3, 1])
    with sel_col:
        chosen_label: str = (
            st.selectbox("Kies asset om te transformeren", list(asset_options.keys()), key="xf_asset")
            or list(asset_options.keys())[0]
        )  # type: ignore[assignment]
    chosen_meta = asset_options[chosen_label]
    src_path = get_asset_source_path(chosen_meta)
    with prev_col:
        if src_path and src_path.exists():
            st.image(str(src_path), caption="Bron", width=140)
        else:
            st.info("Geen preview")

    # ------------------------------------------------------------------
    # Section 2 — Preset selector
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Preset")
    preset_options = {"(geen preset)": None}
    preset_options.update({
        v["display_name"]: k for k, v in ASSET_TYPE_PRESETS.items()
    })
    preset_label: str = st.selectbox(
        "Asset-type preset", list(preset_options.keys()), key="xf_preset_label",
        help="Presets stellen strength, prompts en guidance in op basis van asset-type.",
    ) or "(geen preset)"  # type: ignore[assignment]
    preset_id: Optional[str] = preset_options[preset_label]
    preset: Optional[Dict[str, Any]] = ASSET_TYPE_PRESETS.get(preset_id, None) if preset_id else None
    if preset:
        st.caption(
            f"**{preset['display_name']}** — {preset['description']}  \n"
            f"Strength aanbeveling: {preset['default_strength_min']}–{preset['default_strength_max']} "
            f"(identity: *{preset['identity_preservation_priority']}*)  \n"
            f"_{preset['notes']}_"
        )

    # ------------------------------------------------------------------
    # Section 3 — Transformer settings
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Instellingen")
    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        target_style: str = (
            st.selectbox("Stijl", ASSET_TRANSFORM_STYLES, key="xf_style")
            or ASSET_TRANSFORM_STYLES[0]
        )  # type: ignore[assignment]
        target_view: str = (
            st.selectbox("View", ASSET_TRANSFORM_VIEWS, key="xf_view")
            or ASSET_TRANSFORM_VIEWS[0]
        )  # type: ignore[assignment]
    _def_strength = float(preset["default_strength"]) if preset else 0.30
    _min_strength = float(preset["default_strength_min"]) if preset else 0.15
    _max_strength = float(preset["default_strength_max"]) if preset else 0.60
    with sc2:
        xf_strength: float = st.slider(
            f"Strength ({_min_strength}–{_max_strength})",
            0.10, 0.80, _def_strength, step=0.01, key="xf_strength",
            help="Lager = meer identity-behoud. Hoger = model heeft vrij spel.",
        )
    with sc3:
        xf_steps: int = st.slider(
            "Steps", 10, 50,
            int(preset["default_steps"]) if preset else int(config.get("transformer_steps", 25)),
            key="xf_steps",
        )
        xf_guidance: float = st.slider(
            "Guidance", 1.0, 15.0,
            float(preset["default_guidance"]) if preset else float(config.get("transformer_guidance", 7.5)),
            step=0.5, key="xf_guid",
        )
    with sc4:
        _def_variants = int(preset["num_variants"]) if preset else 3
        xf_num_variants: int = st.slider(
            "Varianten", 1, 4, _def_variants, key="xf_num_variants",
            help="Aantal varianten om naast elkaar te vergelijken.",
        )

    # Strength safety check
    if preset and xf_strength > _max_strength:
        st.warning(
            f"⚠️ Strength **{xf_strength:.2f}** overschrijdt het aanbevolen maximum "
            f"**{_max_strength}** voor **{preset['display_name']}**. "
            f"Hogere strength vergroot de kans op shape-hallucination en verlies van object-identity."
        )
    elif preset and preset.get("identity_preservation_priority") == "critical" and xf_strength > 0.35:
        st.warning(
            f"⚠️ **{preset['display_name']}** heeft kritische identity-prioriteit. "
            f"Strength > 0.35 riskeert hallucinatie van shape-details (gemeten: {xf_strength:.2f})."
        )

    # ------------------------------------------------------------------
    # Section 4 — Prompts
    # ------------------------------------------------------------------
    st.divider()
    st.subheader("Prompts")
    _default_pos = preset["positive_template"] if preset else (
        "semi-isometric game prop, post-apocalyptic Fallout style, "
        "tile-ready asset, no background, readable silhouette"
    )
    _default_neg = preset["negative_template"] if preset else (
        "pedestal, cube base, scene, environment, photorealistic, rough sketch, blurry"
    )
    xf_prompt: str = (
        st.text_area("Positief", value=_default_pos, height=90, key="xf_prompt_pos")
        or _default_pos
    )  # type: ignore[assignment]
    xf_neg: str = (
        st.text_area("Negatief", value=_default_neg, height=70, key="xf_prompt_neg")
        or _default_neg
    )  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # Section 5 — Generate
    # ------------------------------------------------------------------
    st.divider()
    can_run = _HAS_DIFFUSERS and src_path is not None and src_path.exists()
    if not _HAS_DIFFUSERS:
        st.warning("diffusers/torch niet geïnstalleerd — transformer niet beschikbaar.")
    elif src_path is None or not src_path.exists():
        st.warning("Bronafbeelding niet gevonden voor dit asset.")

    if st.button(
        f"🔄 Genereer {xf_num_variants} variant(en)",
        disabled=not can_run,
        key="xf_generate_btn",
        type="primary",
    ):
        with st.spinner(f"Genereren ({xf_num_variants} varianten)…"):
            pipe = _get_img2img(config["model_id"])
            if pipe is None:
                st.error("Model kon niet worden geladen.")
            else:
                init_bytes = src_path.read_bytes()  # type: ignore[union-attr]
                transform_id = create_transform_record(
                    asset_id=chosen_meta["asset_id"],
                    category=chosen_meta["category"],
                    prompt=xf_prompt,
                    negative_prompt=xf_neg,
                    target_style=target_style,
                    target_view=target_view,
                    preset_id=preset_id or "",
                    strength=xf_strength,
                    steps=xf_steps,
                    guidance=xf_guidance,
                    num_variants_requested=xf_num_variants,
                )
                all_bytes = _run_img2img_multi(
                    pipe=pipe,
                    prompt=xf_prompt,
                    negative_prompt=xf_neg,
                    init_bytes=init_bytes,
                    strength=xf_strength,
                    steps=xf_steps,
                    guidance_scale=xf_guidance,
                    num_images=xf_num_variants,
                )
                run_results: List[Dict[str, Any]] = []
                for idx, img_bytes in enumerate(all_bytes):
                    variant_meta = save_transform_variant(
                        asset_id=chosen_meta["asset_id"],
                        category=chosen_meta["category"],
                        transform_id=transform_id,
                        variant_index=idx,
                        image_bytes=img_bytes,
                    )
                    run_results.append({**variant_meta, "_bytes": img_bytes})
                st.session_state[_XFORM_RESULTS_KEY]      = run_results
                st.session_state[_XFORM_ASSET_META_KEY]   = chosen_meta
                st.session_state[_XFORM_TRANSFORM_ID_KEY] = transform_id
                st.success(f"Klaar — {xf_num_variants} varianten gegenereerd.")

    # ------------------------------------------------------------------
    # Section 6 — Variant review panel
    # ------------------------------------------------------------------
    run_results = st.session_state.get(_XFORM_RESULTS_KEY, [])
    session_asset = st.session_state.get(_XFORM_ASSET_META_KEY, {})
    session_transform_id: str = st.session_state.get(_XFORM_TRANSFORM_ID_KEY, "")

    # Also allow reviewing the most recent transform for the chosen asset even after a page reload
    if (not run_results and session_transform_id == "") or (
        session_asset.get("asset_id") != chosen_meta["asset_id"]
    ):
        all_records = list_transform_records(chosen_meta["asset_id"], chosen_meta["category"])
        if all_records:
            latest = all_records[0]
            if latest.get("review_status") in ("pending", "reviewed"):
                session_transform_id = latest["transform_id"]
                # Load bytes for pending variants (still have their files on disk)
                run_results = []
                for v in latest.get("variants", []):
                    from pathlib import Path as _P
                    vp = DATA_DIR / v["path"]
                    img_b = vp.read_bytes() if vp.exists() else b""
                    run_results.append({**v, "_bytes": img_b})
                st.session_state[_XFORM_RESULTS_KEY]      = run_results
                st.session_state[_XFORM_ASSET_META_KEY]   = chosen_meta
                st.session_state[_XFORM_TRANSFORM_ID_KEY] = session_transform_id

    if run_results and session_transform_id:
        st.divider()
        st.subheader(f"Review — transform `{session_transform_id}`")
        st.caption("Beoordeel elke variant individueel. Scores worden opgeslagen als trainingsdata.")

        review_cols = st.columns(min(len(run_results), 4))
        for v_idx, (v_data, r_col) in enumerate(zip(run_results, review_cols)):
            with r_col:
                img_b = v_data.get("_bytes", b"")
                if img_b:
                    st.image(img_b, caption=f"V{v_idx}", use_container_width=True)
                else:
                    st.warning("Afbeelding niet beschikbaar")

                cur_scores  = v_data.get("scores",      default_transform_scores())
                cur_label   = v_data.get("quick_label", "neutral")
                cur_tags    = v_data.get("reason_tags", [])
                cur_notes   = v_data.get("notes",       "")
                cur_etags   = v_data.get("export_tags", [])
                cur_status  = v_data.get("review_status", "pending")

                with st.expander("Scores & beoordeling", expanded=(cur_status == "pending")):
                    new_scores = {
                        "identity_preservation_score": st.slider(
                            "Identity", 0, 100,
                            cur_scores.get("identity_preservation_score", 50),
                            key=f"sc_id_{v_idx}",
                            help="Herkenbaar als hetzelfde object?",
                        ),
                        "style_match_score": st.slider(
                            "Stijl", 0, 100,
                            cur_scores.get("style_match_score", 50),
                            key=f"sc_st_{v_idx}",
                            help="Past bij de post-apocalyptische semi-isometrische stijl?",
                        ),
                        "tile_compatibility_score": st.slider(
                            "Tile-compat.", 0, 100,
                            cur_scores.get("tile_compatibility_score", 50),
                            key=f"sc_tc_{v_idx}",
                            help="Past de asset op een game-tile (silhouet, randen, schaal)?",
                        ),
                        "readability_score": st.slider(
                            "Leesbaarheid", 0, 100,
                            cur_scores.get("readability_score", 50),
                            key=f"sc_rd_{v_idx}",
                            help="Is de vorm duidelijk herkenbaar op afstand?",
                        ),
                        "silhouette_score": st.slider(
                            "Silhouet", 0, 100,
                            cur_scores.get("silhouette_score", 50),
                            key=f"sc_sl_{v_idx}",
                            help="Klopt het silhouet?",
                        ),
                        "overall_score": st.slider(
                            "Totaalscore", 0, 100,
                            cur_scores.get("overall_score", 50),
                            key=f"sc_ov_{v_idx}",
                            help="Algehele kwaliteitsindruk.",
                        ),
                    }
                    new_label: str = (
                        st.selectbox(
                            "Label", TRANSFORM_QUICK_LABELS,
                            index=TRANSFORM_QUICK_LABELS.index(cur_label)
                            if cur_label in TRANSFORM_QUICK_LABELS else 2,
                            key=f"ql_{v_idx}",
                        ) or "neutral"
                    )  # type: ignore[assignment]
                    new_tags: List[str] = st.multiselect(
                        "Reden-tags (bij problemen)",
                        TRANSFORM_REASON_TAGS,
                        default=[t for t in cur_tags if t in TRANSFORM_REASON_TAGS],
                        key=f"rt_{v_idx}",
                    )
                    new_export_tags: List[str] = st.multiselect(
                        "Export-tags",
                        TRANSFORM_EXPORT_TAGS,
                        default=[t for t in cur_etags if t in TRANSFORM_EXPORT_TAGS],
                        key=f"et_{v_idx}",
                    )
                    new_notes: str = st.text_input(
                        "Notities", value=cur_notes, key=f"nt_{v_idx}"
                    )

                    if st.button("💾 Sla beoordeling op", key=f"save_rev_{v_idx}"):
                        update_variant_review(
                            asset_id=chosen_meta["asset_id"],
                            category=chosen_meta["category"],
                            transform_id=session_transform_id,
                            variant_index=v_idx,
                            scores=new_scores,
                            quick_label=new_label,
                            reason_tags=new_tags,
                            notes=new_notes,
                            export_tags=new_export_tags,
                        )
                        st.success("Beoordeling opgeslagen.")

                act_c1, act_c2, act_c3 = st.columns(3)
                with act_c1:
                    if cur_status not in ("approved",) and st.button(
                        "✅ Goedkeuren", key=f"approve_{v_idx}", use_container_width=True
                    ):
                        # Save review first so scores are persisted before approval
                        update_variant_review(
                            asset_id=chosen_meta["asset_id"],
                            category=chosen_meta["category"],
                            transform_id=session_transform_id,
                            variant_index=v_idx,
                            scores=new_scores,
                            quick_label=new_label,
                            reason_tags=new_tags,
                            notes=new_notes,
                            export_tags=new_export_tags,
                        )
                        rel = approve_transform_variant(
                            asset_id=chosen_meta["asset_id"],
                            category=chosen_meta["category"],
                            transform_id=session_transform_id,
                            variant_index=v_idx,
                        )
                        if rel:
                            st.success(f"Goedgekeurd → {rel}")
                        else:
                            st.error("Goedkeuring mislukt (afbeelding ontbreekt).")
                        st.rerun()
                with act_c2:
                    if cur_status not in ("rejected",) and st.button(
                        "❌ Afwijzen", key=f"reject_{v_idx}", use_container_width=True
                    ):
                        reject_transform_variant(
                            asset_id=chosen_meta["asset_id"],
                            category=chosen_meta["category"],
                            transform_id=session_transform_id,
                            variant_index=v_idx,
                        )
                        st.warning("Afgewezen.")
                        st.rerun()
                with act_c3:
                    if img_b:
                        st.download_button(
                            "⬇️", data=img_b,
                            file_name=f"variant_{v_idx}.png",
                            mime="image/png",
                            key=f"dl_{v_idx}",
                            use_container_width=True,
                        )

                # Second action row — training signal + golden
                act2_c1, act2_c2, act2_c3, act2_c4 = st.columns(4)
                with act2_c1:
                    if img_b and st.button(
                        "🟥 Sla BAD", key=f"bad_{v_idx}", use_container_width=True,
                        help="Kopie naar training_bad/",
                    ):
                        update_variant_review(
                            asset_id=chosen_meta["asset_id"],
                            category=chosen_meta["category"],
                            transform_id=session_transform_id,
                            variant_index=v_idx,
                            scores=new_scores,
                            quick_label=new_label,
                            reason_tags=new_tags,
                            notes=new_notes,
                            export_tags=list(set(new_export_tags) | {"transformed_bad"}),
                        )
                        from pathlib import Path as _Path2
                        TRAINING_BAD_DIR.mkdir(parents=True, exist_ok=True)
                        bad_dst = TRAINING_BAD_DIR / f"xform_{session_transform_id}_v{v_idx:03d}.png"
                        bad_dst.write_bytes(img_b)
                        st.warning(f"BAD opgeslagen: {bad_dst.name}")
                with act2_c2:
                    if img_b and st.button(
                        "🟩 Sla GOOD", key=f"good_{v_idx}", use_container_width=True,
                        help="Kopie naar training_good/",
                    ):
                        update_variant_review(
                            asset_id=chosen_meta["asset_id"],
                            category=chosen_meta["category"],
                            transform_id=session_transform_id,
                            variant_index=v_idx,
                            scores=new_scores,
                            quick_label=new_label,
                            reason_tags=new_tags,
                            notes=new_notes,
                            export_tags=list(set(new_export_tags) | {"transformed_good"}),
                        )
                        TRAINING_GOOD_DIR.mkdir(parents=True, exist_ok=True)
                        good_dst = TRAINING_GOOD_DIR / f"xform_{session_transform_id}_v{v_idx:03d}.png"
                        good_dst.write_bytes(img_b)
                        st.success(f"GOOD opgeslagen: {good_dst.name}")
                with act2_c3:
                    if cur_status != "archived" and st.button(
                        "🗜 Archiveer", key=f"arch_{v_idx}", use_container_width=True,
                    ):
                        archive_transform_variant(
                            asset_id=chosen_meta["asset_id"],
                            category=chosen_meta["category"],
                            transform_id=session_transform_id,
                            variant_index=v_idx,
                        )
                        st.info("Gearchiveerd.")
                        st.rerun()
                with act2_c4:
                    _is_golden = "golden_reference" in new_export_tags
                    if img_b and not _is_golden and st.button(
                        "🏆 Golden", key=f"golden_v_{v_idx}", use_container_width=True,
                    ):
                        update_variant_review(
                            asset_id=chosen_meta["asset_id"],
                            category=chosen_meta["category"],
                            transform_id=session_transform_id,
                            variant_index=v_idx,
                            scores=new_scores,
                            quick_label=new_label,
                            reason_tags=new_tags,
                            notes=new_notes,
                            export_tags=list(set(new_export_tags) | {"golden_reference"}),
                        )
                        GOLDEN_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
                        _golden_dst = GOLDEN_ASSETS_DIR / f"xform_{session_transform_id}_v{v_idx:03d}.png"
                        _golden_dst.write_bytes(img_b)
                        st.success("🏆 Golden reference opgeslagen!")
                        st.rerun()
                    elif _is_golden:
                        st.success("🏆 Golden")

                if cur_status == "approved":
                    st.success("✅ Goedgekeurd")
                elif cur_status == "rejected":
                    st.error("❌ Afgewezen")

    # ------------------------------------------------------------------
    # Section 7 — Training signal disclaimer
    # ------------------------------------------------------------------
    st.divider()
    st.info(
        "⚠️ Scores en labels zijn trainingsdata voor toekomstige verbetering — "
        "geen directe hertraining. Goedgekeurde varianten worden toegevoegd aan de asset bibliotheek."
    )


# ============================================================================
# Tab 3 — Tile Generator
# ============================================================================

def _render_composition_panel(archetype: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    defaults = default_composition()
    if archetype:
        defaults["open_center"]    = archetype.get("open_center", True)
        defaults["clutter_amount"] = archetype.get("default_clutter_level", 2)

    st.subheader("Compositie-instellingen")
    c1, c2 = st.columns(2)
    with c1:
        center_openness: float = st.slider(
            "Center openheid", 0.0, 1.0, float(defaults.get("center_openness", 0.5)),
            step=0.1, key="comp_center_open",
            help="0.0 = vol structuren · 1.0 = volledig open"
        )
        clutter_amount: int = st.slider(
            "Clutter niveau", 1, 5, int(defaults["clutter_amount"]),
            key="comp_clutter", help="1=spaarzaam · 5=vol props"
        )
        num_structures: int = st.slider("Hoofd-structuren", 0, 4, int(defaults["num_main_structures"]), key="comp_num_struct")
        ruined_intensity: int = st.slider("Ruïne-intensiteit", 0, 5, int(defaults["ruined_intensity"]), key="comp_ruined")
    with c2:
        industrial_intensity: int = st.slider("Industrieel niveau", 0, 5, int(defaults["industrial_intensity"]), key="comp_industrial")
        allow_road: bool = st.checkbox("Weg toestaan", value=bool(defaults["allow_road"]), key="comp_road")
        road_direction = ""
        if allow_road:
            road_direction = st.selectbox(  # type: ignore[assignment]
                "Weg-richting", ["east_west", "north_south", "all"], key="comp_road_dir"
            ) or "east_west"
        allow_poi: bool = st.checkbox("POI toestaan", value=bool(defaults["allow_poi"]), key="comp_poi")
        allow_settlement: bool = st.checkbox("Settlement toestaan", value=bool(defaults["allow_settlement"]), key="comp_settle")
        settlement_density = ""
        if allow_settlement:
            settlement_density = st.selectbox(  # type: ignore[assignment]
                "Settlement dichtheid", DENSITY_LEVELS,
                index=DENSITY_LEVELS.index(defaults["settlement_density"]),
                key="comp_settle_dens"
            ) or "low"
        playable_priority: bool = st.checkbox("Speelgebied prioriteit", value=bool(defaults["playable_area_priority"]), key="comp_play_prio")

    prop_cats: List[str] = st.multiselect("Voorkeur prop-categorieën", ASSET_CATEGORIES, default=defaults["preferred_prop_categories"], key="comp_prop_cats")
    forbidden_cats: List[str] = st.multiselect("Verboden categorieën", ASSET_CATEGORIES, default=defaults["forbidden_categories"], key="comp_fbd_cats")

    return {
        "center_openness": center_openness,
        "clutter_amount": clutter_amount,
        "num_main_structures": num_structures,
        "open_center": center_openness >= 0.5,
        "allow_road": allow_road,
        "road_direction": road_direction,
        "allow_settlement": allow_settlement,
        "settlement_density": settlement_density,
        "allow_poi": allow_poi,
        "poi_zone": None,
        "playable_area_priority": playable_priority,
        "preferred_prop_categories": prop_cats,
        "forbidden_categories": forbidden_cats,
        "industrial_intensity": industrial_intensity,
        "ruined_intensity": ruined_intensity,
    }


def _render_edge_panel() -> Dict[str, str]:
    st.subheader("Edge-types")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        edge_n: str = st.selectbox("Noord", EDGE_TYPES, key="edge_n") or "open"  # type: ignore[assignment]
    with c2:
        edge_e: str = st.selectbox("Oost", EDGE_TYPES, key="edge_e") or "open"  # type: ignore[assignment]
    with c3:
        edge_s: str = st.selectbox("Zuid", EDGE_TYPES, key="edge_s") or "open"  # type: ignore[assignment]
    with c4:
        edge_w: str = st.selectbox("West", EDGE_TYPES, key="edge_w") or "open"  # type: ignore[assignment]
    return {"edge_n": edge_n, "edge_e": edge_e, "edge_s": edge_s, "edge_w": edge_w}


def _render_tile_generator_tab(config: Dict[str, Any]) -> None:
    st.header("Tile Generator")

    archetypes = list_archetypes()
    arch_map: Dict[str, Dict[str, Any]] = {a["archetype_id"]: a for a in archetypes}
    arch_labels = {a["archetype_id"]: a["display_name"] for a in archetypes}

    gen_col, param_col = st.columns([1.6, 1])

    with param_col:
        arch_id: str = st.selectbox(  # type: ignore[assignment]
            "Archetype",
            list(arch_labels.keys()),
            format_func=lambda k: arch_labels.get(k, k),
            key="gen_arch_id",
        ) or list(arch_labels.keys())[0]
        archetype = arch_map.get(arch_id)

        tile_role: str = st.selectbox("Tile-rol", TILE_ROLES, key="gen_tile_role") or "center"  # type: ignore[assignment]
        mode: str = st.radio("Generatiemodus", ["txt2img", "img2img"], key="gen_mode") or "txt2img"  # type: ignore[assignment]

        init_asset_id: Optional[str] = None
        init_category: Optional[str] = None
        if mode == "img2img":
            _filter_approved = st.checkbox(
                "Verberg ruwe assets (toon approved + transformed)",
                value=True, key="gen_filter_approved",
                help="Verbergt ruwe uploads. Toont assets met status 'approved' (variant goedgekeurd) of 'transformed' (getransformeerd, nog niet formeel gereviewd).",
            )
            all_assets = load_all_assets()
            if _filter_approved:
                all_assets = [a for a in all_assets if a.get("status") in ("approved", "transformed")]
            if all_assets:
                asset_labels = {f"{m.get('display_name', m['asset_id'])} [{m['category']}]": m for m in all_assets}
                chosen_ref_label: str = st.selectbox(  # type: ignore[assignment]
                    "Init-afbeelding (asset)", list(asset_labels.keys()), key="gen_init_asset"
                ) or list(asset_labels.keys())[0]
                ref_meta = asset_labels[chosen_ref_label]
                init_asset_id = ref_meta["asset_id"]
                init_category = ref_meta["category"]
                init_src = get_asset_source_path(ref_meta)
                if init_src:
                    st.image(str(init_src), caption="Init", width=150)
            else:
                st.info("Upload eerst assets als img2img-init.")
                mode = "txt2img"

    with gen_col:
        if archetype:
            role_suggestions = archetype.get("tile_role_suggestions", [])
            if role_suggestions:
                st.caption(f"Rol-suggesties: {', '.join(role_suggestions)}")
        extra_prompt: str = st.text_input(
            "Extra prompt", key="gen_extra",
            placeholder="rusted barrel cluster, cracked road, watchtower…"
        ) or ""
        default_pos = config.get("default_positive_prompt", DEFAULT_CONFIG["default_positive_prompt"])
        default_neg = config.get("default_negative_prompt", DEFAULT_CONFIG["default_negative_prompt"])
        pos_prompt: str = st.text_area("Positief prompt", value=default_pos, height=100, key="gen_pos") or default_pos
        neg_prompt: str = st.text_area("Negatief prompt", value=default_neg, height=70, key="gen_neg") or default_neg

    with st.expander("Compositie-instellingen", expanded=False):
        composition = _render_composition_panel(archetype)

    with st.expander("Edge-types", expanded=False):
        edges = _render_edge_panel()

    st.divider()

    if not _HAS_DIFFUSERS:
        st.warning("diffusers/torch niet geïnstalleerd — generatie niet beschikbaar.")

    if st.button("🎨 Genereer tile(s)", disabled=not _HAS_DIFFUSERS, type="primary"):
        _do_generate(
            config=config,
            archetype=archetype,
            arch_id=arch_id,
            tile_role=tile_role,
            mode=mode,
            extra_prompt=extra_prompt,
            pos_prompt=pos_prompt,
            neg_prompt=neg_prompt,
            composition=composition,
            edges=edges,
            init_asset_id=init_asset_id,
            init_category=init_category,
        )

    gen_images: List[bytes] = st.session_state.get(_GEN_IMAGES_KEY, [])
    if gen_images:
        st.subheader("Gegenereerde varianten")
        cols = st.columns(min(len(gen_images), 4))
        for i, img_bytes in enumerate(gen_images):
            with cols[i % 4]:
                st.image(img_bytes, caption=f"Variant {i+1}", use_container_width=True)
                active_tile = st.session_state.get(_ACTIVE_TILE_KEY)
                if active_tile and st.button(f"Selecteer v{i+1:03d}", key=f"sel_gen_{i}"):
                    proj = load_tile_project(active_tile)
                    proj["selected_variant"] = f"v{i+1:03d}.png"
                    save_tile_project(active_tile, proj)
                    st.success("Variant geselecteerd.")
                    st.rerun()


def _do_generate(
    config: Dict[str, Any],
    archetype: Optional[Dict[str, Any]],
    arch_id: str,
    tile_role: str,
    mode: str,
    extra_prompt: str,
    pos_prompt: str,
    neg_prompt: str,
    composition: Dict[str, Any],
    edges: Dict[str, str],
    init_asset_id: Optional[str],
    init_category: Optional[str],
) -> None:
    final_pos = (
        build_prompt_from_archetype(archetype, extra_prompt, composition)
        if archetype
        else (f"{pos_prompt}, {extra_prompt}" if extra_prompt else pos_prompt)
    )
    final_neg = (archetype.get("negative_prompt", neg_prompt) if archetype else neg_prompt)

    ref_ids: List[str] = [init_asset_id] if init_asset_id else []
    ref_paths: List[str] = []
    init_bytes: Optional[bytes] = None

    if mode == "img2img" and init_asset_id and init_category:
        ref_meta = load_asset_metadata(init_asset_id, init_category)
        init_src = get_asset_source_path(ref_meta)
        if init_src and init_src.exists():
            init_bytes = init_src.read_bytes()
            ref_paths = [str(init_src.relative_to(DATA_DIR))]

    tile_id = create_tile_project(
        archetype_id=arch_id,
        prompt=final_pos,
        negative_prompt=final_neg,
        generation_params={
            "width": config["width"], "height": config["height"],
            "steps": config["steps"], "guidance_scale": config["guidance_scale"],
            "mode": mode,
        },
        reference_asset_ids=ref_ids,
        reference_asset_paths=ref_paths,
        mode=mode,
        tile_role=tile_role,
        edge_n=edges["edge_n"],
        edge_e=edges["edge_e"],
        edge_s=edges["edge_s"],
        edge_w=edges["edge_w"],
        composition=composition,
    )
    st.session_state[_ACTIVE_TILE_KEY] = tile_id

    with st.spinner("Genereren…"):
        num_variants = int(config.get("num_variants", 1))
        if mode == "txt2img":
            pipe = _get_txt2img(config["model_id"])
            if pipe is None:
                st.error("txt2img model kon niet worden geladen.")
                return
            results = _run_txt2img(
                pipe=pipe,
                prompt=final_pos, negative_prompt=final_neg,
                width=int(config["width"]), height=int(config["height"]),
                steps=int(config["steps"]), guidance_scale=float(config["guidance_scale"]),
                num_images=num_variants,
            )
        else:
            if not init_bytes:
                st.error("Geen init-afbeelding beschikbaar voor img2img.")
                return
            pipe = _get_img2img(config["model_id"])
            if pipe is None:
                st.error("img2img model kon niet worden geladen.")
                return
            results = [_run_img2img(
                pipe=pipe,
                prompt=final_pos, negative_prompt=final_neg,
                init_bytes=init_bytes,
                strength=float(config.get("img2img_strength", 0.75)),
                steps=int(config["steps"]), guidance_scale=float(config["guidance_scale"]),
            )]

    gen_out: List[bytes] = []
    for idx, img_bytes in enumerate(results, start=1):
        add_variant_to_project(tile_id, img_bytes, idx)
        gen_out.append(img_bytes)

    st.session_state[_GEN_IMAGES_KEY] = gen_out
    st.success(f"Tile `{tile_id}` aangemaakt met {len(gen_out)} variant(en).")


# ============================================================================
# Tab 4 — Tile Gallery
# ============================================================================

def _render_tile_gallery_tab() -> None:
    st.header("Tile Gallery")

    archetypes = list_archetypes()
    arch_ids = ["alle"] + [a["archetype_id"] for a in archetypes]
    arch_labels = {a["archetype_id"]: a["display_name"] for a in archetypes}

    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        f_status: str = st.selectbox("Status", ["alle"] + TILE_STATUSES, key="gal_status") or "alle"  # type: ignore[assignment]
    with fc2:
        f_arch: str = st.selectbox(  # type: ignore[assignment]
            "Archetype", arch_ids, format_func=lambda k: arch_labels.get(k, k), key="gal_arch"
        ) or "alle"
    with fc3:
        f_role: str = st.selectbox("Tile-rol", ["alle"] + TILE_ROLES, key="gal_role") or "alle"  # type: ignore[assignment]
    with fc4:
        f_tag: str = st.selectbox("Tag", ["alle"] + DATASET_TAGS, key="gal_tag") or "alle"  # type: ignore[assignment]

    projects = list_tile_projects(
        status_filter=None if f_status == "alle" else f_status,
        archetype_filter=None if f_arch == "alle" else f_arch,
        role_filter=None if f_role == "alle" else f_role,
        tag_filter=None if f_tag == "alle" else f_tag,
    )

    if not projects:
        st.info("Geen tiles gevonden met deze filters.")
        return

    st.caption(f"{len(projects)} tile(s) gevonden")
    for proj in projects:
        tile_id = proj["tile_id"]
        arch_label = arch_labels.get(proj.get("archetype_id", ""), proj.get("archetype_id", "?"))
        role = proj.get("tile_role", "?")
        status = proj.get("status", "draft")
        rating = proj.get("rating")
        rating_str = f"{rating}%" if rating is not None else "—"
        with st.expander(
            f"[{status}] {arch_label} · {role} · rating {rating_str} · `{tile_id}`",
            expanded=False,
        ):
            _render_tile_detail(proj)


def _render_tile_detail(proj: Dict[str, Any]) -> None:  # noqa: C901
    tile_id = proj["tile_id"]
    _init_feedback_state(tile_id, proj)

    variants = proj.get("variants", [])
    if variants:
        img_cols = st.columns(min(len(variants), 4))
        for i, var in enumerate(variants):
            vpath = get_variant_path(tile_id, var)
            with img_cols[i % 4]:
                if vpath.exists():
                    st.image(str(vpath), caption=var, use_container_width=True)
                    if st.button("Selecteer", key=f"sel_{tile_id}_{var}"):
                        proj["selected_variant"] = var
                        save_tile_project(tile_id, proj)
                        st.rerun()

    st.caption(
        f"**Edges:** N={proj.get('edge_n','?')} · E={proj.get('edge_e','?')} · "
        f"S={proj.get('edge_s','?')} · W={proj.get('edge_w','?')}"
    )

    # ── Structured tile scores ─────────────────────────────────────────
    with st.expander("📊 Scores", expanded=True):
        cur_scores = proj.get("scores") or default_tile_scores()
        sc_a, sc_b, sc_c = st.columns(3)
        with sc_a:
            ts_style: int = st.slider(
                "Stijl-match", 0, 100, cur_scores.get("style_match_score", 50),
                step=5, key=f"ts_sm_{tile_id}",
                help="Past de tile bij de Fallout post-apocalyptische stijl?",
            )
            ts_mod: int = st.slider(
                "Modulariteit", 0, 100, cur_scores.get("modularity_score", 50),
                step=5, key=f"ts_mod_{tile_id}",
                help="Kan deze tile naadloos naast andere tiles worden geplaatst?",
            )
        with sc_b:
            ts_read: int = st.slider(
                "Leesbaarheid", 0, 100, cur_scores.get("tile_readability_score", 50),
                step=5, key=f"ts_rd_{tile_id}",
                help="Is de layout duidelijk herkenbaar op afstand?",
            )
            ts_place: int = st.slider(
                "Plaatsing", 0, 100, cur_scores.get("placement_quality_score", 50),
                step=5, key=f"ts_pl_{tile_id}",
                help="Zijn de props goed geplaatst en gecentreerd?",
            )
        with sc_c:
            ts_edge: int = st.slider(
                "Edge compat.", 0, 100, cur_scores.get("edge_compatibility_score", 50),
                step=5, key=f"ts_ec_{tile_id}",
                help="Sluiten de randen correct aan op naburige tiles?",
            )
            auto_ov = int((ts_style + ts_mod + ts_read + ts_place + ts_edge) / 5)
            ts_overall: int = st.slider(
                f"Totaal (auto={auto_ov})", 0, 100,
                cur_scores.get("overall_score", auto_ov),
                step=5, key=f"ts_ov_{tile_id}",
            )
        new_tile_scores: Dict[str, int] = {
            "style_match_score":       ts_style,
            "modularity_score":        ts_mod,
            "tile_readability_score":  ts_read,
            "placement_quality_score": ts_place,
            "edge_compatibility_score":ts_edge,
            "overall_score":           ts_overall,
        }

    # ── Label, tags, reasons, notes ────────────────────────────────────
    cl1, cl2 = st.columns(2)
    with cl1:
        quick_label: str = (
            st.selectbox(
                "Label", QUICK_LABELS,
                index=QUICK_LABELS.index(proj.get("quick_label") or "neutral"),
                key=f"qlabel_{tile_id}",
            ) or "neutral"
        )  # type: ignore[assignment]
        status_new: str = (
            st.selectbox(
                "Status", TILE_STATUSES,
                index=TILE_STATUSES.index(proj.get("status", "draft")),
                key=f"status_{tile_id}",
            ) or "draft"
        )  # type: ignore[assignment]
    with cl2:
        tags: List[str] = st.multiselect(
            "Tags", DATASET_TAGS,
            default=[t for t in proj.get("tags", []) if t in DATASET_TAGS],
            key=f"tags_{tile_id}",
        )
        reasons: List[str] = st.multiselect(
            "Reden-tags (bij problemen)", TILE_REASON_TAGS,
            default=[t for t in proj.get("feedback_reasons", []) if t in TILE_REASON_TAGS],
            key=f"reasons_{tile_id}",
        )
    notes: str = st.text_area(
        "Notities", value=proj.get("notes", ""), height=60, key=f"notes_{tile_id}"
    ) or ""

    with st.expander("Export-instellingen", expanded=False):
        ef = proj.get("export_flags", {})
        inc_cls:  bool = st.checkbox("Classifier",  value=bool(ef.get("include_in_classifier")), key=f"ef_cls_{tile_id}")
        inc_lora: bool = st.checkbox("LoRA dataset", value=bool(ef.get("include_in_lora")),      key=f"ef_lora_{tile_id}")
        inc_rank: bool = st.checkbox("Ranking",      value=bool(ef.get("include_in_ranking")),   key=f"ef_rank_{tile_id}")
        caption_val: str = st.text_input("Caption voor LoRA", value=ef.get("caption", ""), key=f"ef_cap_{tile_id}") or ""

    # ── Action buttons ─────────────────────────────────────────────────
    btn1, btn2, btn3 = st.columns(3)
    with btn1:
        if st.button("💾 Opslaan", key=f"save_{tile_id}", use_container_width=True):
            proj.update({
                "rating": ts_overall,
                "scores": new_tile_scores,
                "quick_label": quick_label,
                "status": status_new,
                "tags": tags,
                "feedback_reasons": reasons,
                "notes": notes,
                "export_flags": {
                    "include_in_classifier": inc_cls, "include_in_lora": inc_lora,
                    "include_in_ranking": inc_rank, "caption": caption_val,
                },
            })
            save_tile_project(tile_id, proj)
            st.success("Opgeslagen.")
    with btn2:
        if st.button("📤 Naar training", key=f"train_{tile_id}", use_container_width=True):
            var = proj.get("selected_variant") or (variants or [None])[0]
            if not var:
                st.warning("Geen variant geselecteerd.")
            else:
                vpath = get_variant_path(tile_id, var)
                if vpath.exists():
                    ok, msg = copy_to_training(vpath.read_bytes(), var, ts_overall)
                    (st.success if ok else st.warning)(msg)
    with btn3:
        is_golden = "golden_reference" in proj.get("tags", [])
        if is_golden:
            st.success("🏆 Golden ref")
        elif st.button("🏆 Golden ref", key=f"golden_{tile_id}", use_container_width=True):
            rel = mark_tile_as_golden(tile_id)
            if rel:
                st.success(f"Opgeslagen: {rel}")
                st.rerun()
            else:
                st.error("Geen geselecteerde variant.")

    st.caption(
        "⚠️ Scores zijn trainingsdata — geen directe hertraining. "
        "Golden references definiëren de visuele doel-stijl voor dit project."
    )


# ============================================================================
# Tab 5 — Training & Dataset
# ============================================================================

def _render_training_tab() -> None:
    st.header("Training & Dataset")
    st.info(
        "ℹ️ **Ratings en scores zijn trainingsdata** — geen directe hertraining. "
        "Doel: een project-specifieke dataset opbouwen voor toekomstige LoRA fine-tuning, "
        "ranking modellen en classifier training. Goedgekeurde outputs tellen als supervisie-signaal."
    )

    stats = get_dataset_stats()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tiles totaal", stats["total_projects"])
    m2.metric("Gerateerd", stats["rated"])
    m3.metric("Goedgekeurd", stats["approved"])
    m4.metric("LoRA kandidaten", stats["lora_candidates"])

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Training good", stats["training_good"])
    m6.metric("Training bad", stats["training_bad"])
    m7.metric("Golden tiles", stats.get("golden_tiles", 0))
    m8.metric("Golden assets", stats.get("golden_assets", 0))

    # ── Golden set ───────────────────────────────────────────────────────
    st.divider()
    st.subheader("🏆 Golden set")
    st.caption(
        "Referentiebeelden die de gewenste visuele output-stijl definiëren. "
        "Markeer tiles als golden_reference in de Gallery, assets in de Bibliotheek. "
        "Gebruik deze beelden als visuele anker voor prompts en LoRA target-stijl."
    )
    golden_tiles  = list_golden_tiles()
    golden_assets = list_golden_assets()
    gc1, gc2 = st.columns(2)
    with gc1:
        st.write(f"**Golden tiles ({len(golden_tiles)})**")
        if golden_tiles:
            gt_cols = st.columns(min(len(golden_tiles[:6]), 3))
            for i, gp in enumerate(golden_tiles[:6]):
                with gt_cols[i % 3]:
                    st.image(str(gp), caption=gp.stem[:22], use_container_width=True)
        else:
            st.caption("Geen golden tiles. Goedgekeurde tiles markeren als 🏆 golden_reference in de Gallery.")
    with gc2:
        st.write(f"**Golden assets ({len(golden_assets)})**")
        if golden_assets:
            ga_cols = st.columns(min(len(golden_assets[:6]), 3))
            for i, gp in enumerate(golden_assets[:6]):
                with ga_cols[i % 3]:
                    st.image(str(gp), caption=gp.stem[:22], use_container_width=True)
        else:
            st.caption("Geen golden assets. Assets markeren als 🏆 golden_reference in de Bibliotheek.")

    st.divider()
    st.subheader("Export manifest genereren")
    ex1, ex2 = st.columns(2)
    with ex1:
        export_type: str = st.selectbox(  # type: ignore[assignment]
            "Export type", ["lora_dataset", "classifier", "ranking_pairs"], key="exp_type"
        ) or "lora_dataset"
        min_rating_exp: int = st.slider("Minimum rating %", 0, 100, 60, key="exp_min_rating")
    with ex2:
        req_tags: List[str] = st.multiselect("Verplichte tags (optioneel)", DATASET_TAGS, key="exp_req_tags")

    if st.button("📦 Genereer manifest"):
        manifest = build_export_manifest(
            export_type=export_type, min_rating=min_rating_exp,
            require_tags=req_tags or None,
        )
        path = save_export_manifest(manifest)
        st.success(f"Manifest opgeslagen: `{path.name}` ({manifest['total_count']} tiles)")
        st.json(manifest, expanded=False)

    st.divider()
    st.subheader("Bestaande manifests")
    manifests = sorted(EXPORTS_DIR.glob("manifest_*.json"), reverse=True)
    if not manifests:
        st.info("Nog geen manifests gegenereerd.")
    else:
        for mp in manifests[:10]:
            data = load_json_safe(mp, {})
            st.write(
                f"📄 **{mp.name}** — {data.get('export_type','?')} — "
                f"{data.get('total_count',0)} tiles — "
                f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(data.get('generated_at', 0)))}"
            )


# ============================================================================
# Tab 6 — Config / Diagnostics
# ============================================================================

def _render_config_tab(config: Dict[str, Any]) -> Dict[str, Any]:
    st.header("Config & Diagnostics")

    st.subheader("App-paden")
    for label, path in [
        ("DATA_DIR",          DATA_DIR),
        ("ASSETS_DIR",        DATA_DIR / "assets"),
        ("TILE_PROJECTS_DIR", DATA_DIR / "tile_projects"),
        ("ARCHETYPES_DIR",    DATA_DIR / "archetypes"),
        ("EXPORTS_DIR",       EXPORTS_DIR),
        ("TRAINING_GOOD",     TRAINING_GOOD_DIR),
        ("TRAINING_BAD",      TRAINING_BAD_DIR),
    ]:
        exists = "✅" if path.exists() else "❌"
        st.write(f"{exists} `{label}`: `{path}`")

    st.divider()
    st.subheader("Archetypes op schijf")
    archetype_list = list_archetypes()
    if archetype_list:
        for a in archetype_list:
            st.write(f"- **{a['display_name']}** (`{a['archetype_id']}`)")
    else:
        if st.button("Archetypes initialiseren"):
            seed_archetypes()
            st.success("Archetypes aangemaakt.")
            st.rerun()

    st.divider()
    st.subheader("Generatie-instellingen")
    c1, c2 = st.columns(2)
    with c1:
        pos: str = st.text_area("Standaard positief prompt", value=config.get("default_positive_prompt", ""), height=120, key="cfg_pos") or ""
    with c2:
        neg: str = st.text_area("Standaard negatief prompt", value=config.get("default_negative_prompt", ""), height=120, key="cfg_neg") or ""

    xf_steps_cfg: int    = st.slider("Transformer steps",    10,  50, int(config.get("transformer_steps",    25)),   key="cfg_xf_steps")
    xf_guid_cfg: float   = st.slider("Transformer guidance",  1.0, 15.0, float(config.get("transformer_guidance", 7.5)), key="cfg_xf_guid")
    xf_str_cfg: float    = st.slider("Transformer sterkte",   0.4, 1.0, float(config.get("transformer_strength", 0.80)), step=0.05, key="cfg_xf_str")

    if st.button("Opslaan"):
        config.update({
            "default_positive_prompt": pos, "default_negative_prompt": neg,
            "transformer_steps": xf_steps_cfg, "transformer_guidance": xf_guid_cfg,
            "transformer_strength": xf_str_cfg,
        })
        save_config(config)
        st.success("Config opgeslagen.")

    st.divider()
    st.subheader("GPU / model info")
    if _HAS_DIFFUSERS and torch is not None:
        st.write(f"torch versie: `{torch.__version__}`")
        cuda = torch.cuda.is_available()
        st.write(f"CUDA beschikbaar: {cuda}")
        if cuda:
            st.write(f"GPU: {torch.cuda.get_device_name(0)}")
            st.write(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        st.warning("diffusers of torch niet geïnstalleerd — geen model beschikbaar.")

    return config


# ============================================================================
# Entry point
# ============================================================================

def main() -> None:
    st.set_page_config(
        page_title="Post-Apokalyptische Tile Generator",
        page_icon="🧱",
        layout="wide",
    )
    st.title("🧱 Post-Apokalyptische Game Tile Generator")

    ensure_data_dirs()
    seed_archetypes()
    config = load_config()
    config = _render_sidebar(config)

    tabs = st.tabs([
        "📦 Asset bibliotheek",
        "🔄 Asset Transformer",
        "🎨 Tile Generator",
        "🖼️ Tile Gallery",
        "📊 Training & Dataset",
        "⚙️ Config / Diagnostics",
    ])

    with tabs[0]:
        _render_asset_library_tab()
    with tabs[1]:
        _render_asset_transformer_tab(config)
    with tabs[2]:
        _render_tile_generator_tab(config)
    with tabs[3]:
        _render_tile_gallery_tab()
    with tabs[4]:
        _render_training_tab()
    with tabs[5]:
        config = _render_config_tab(config)


if __name__ == "__main__":
    main()

