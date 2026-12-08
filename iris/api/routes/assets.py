"""
Rig, animation, and exported asset retrieval endpoints with strict path containment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional
from fastapi import APIRouter, Body, HTTPException
from fastapi.responses import FileResponse

from iris.core.config import get_settings
from iris.rigging.finalizer import RigAdjustmentSpec, RigFinalizer
from iris.rigging.studio_rig import StudioHumanoidRig

router = APIRouter(tags=["Assets & Downloads"])

ALLOWED_EXPORT_FORMATS = {"gltf", "glb", "blend", "fbx", "bvh", "obj", "mtl", "png", "json"}


def _resolve_contained_dir(outputs_root: Path, sub_id: str) -> Path:
    """Resolves `outputs_root / sub_id` while strictly blocking path traversal (`..`)."""
    root_resolved = outputs_root.resolve()
    if not sub_id or ".." in Path(sub_id).parts:
        raise HTTPException(status_code=400, detail="Invalid asset path identifier.")
    candidate = (root_resolved / sub_id).resolve()
    if candidate == root_resolved or not candidate.is_relative_to(root_resolved):
        raise HTTPException(status_code=400, detail="Invalid asset path identifier.")
    return candidate


def _normalize_export_format(fmt: str) -> str:
    fmt_clean = fmt.strip().lower().lstrip(".")
    if fmt_clean == "blender":
        fmt_clean = "blend"
    if fmt_clean not in ALLOWED_EXPORT_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported export format '{fmt}'. Allowed: {', '.join(sorted(ALLOWED_EXPORT_FORMATS))}",
        )
    return fmt_clean


@router.get("/rigs/{rig_id:path}")
def get_rig(rig_id: str):
    settings = get_settings()
    rig_dir = _resolve_contained_dir(settings.outputs_dir, rig_id)
    if not rig_dir.exists() or not rig_dir.is_dir():
        raise HTTPException(status_code=404, detail="Rig asset directory not found.")

    rig_file = rig_dir / f"reconstruction_{rig_dir.name}_rig_data.json"
    if not rig_file.exists():
        candidates = sorted(rig_dir.glob("*rig_data.json"))
        if candidates:
            rig_file = candidates[0]
        else:
            raise HTTPException(status_code=404, detail="Rig asset not found.")

    with open(rig_file, "r", encoding="utf-8") as f:
        return json.load(f)


@router.post("/rigs/finalize")
def finalize_rig_endpoint(
    payload: Dict[str, Any] = Body(...),
):
    """
    Inspects and applies customer rig-finalization adjustments (`RigAdjustmentSpec`)
    to either an existing output rig (`rig_id`), a `studio_hero` preset, or inline `rig_data`.
    Returns both the finalized `_rig_data` structure and before/after inspection diagnostics.
    """
    settings = get_settings()
    rig_id: Optional[str] = payload.get("rig_id")
    adjustments = payload.get("adjustments", {})

    try:
        spec = RigAdjustmentSpec(**adjustments)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid adjustment specification: {exc}")

    if rig_id and rig_id != "studio_hero":
        rig_dir = _resolve_contained_dir(settings.outputs_dir, rig_id)
        candidates = sorted(rig_dir.glob("*rig_data.json")) if rig_dir.exists() else []
        if not candidates:
            raise HTTPException(status_code=404, detail=f"No rig_data.json found for '{rig_id}'.")
        skel = RigFinalizer.load_rig(candidates[0])
    else:
        skel = StudioHumanoidRig.build_skeleton()

    final_skel, diff = RigFinalizer.finalize(skel, spec)
    if rig_id and rig_id != "studio_hero":
        out_path = _resolve_contained_dir(settings.outputs_dir, rig_id) / "finalized_rig_data.json"
        RigFinalizer.save_rig(final_skel, out_path)
        diff["saved_path"] = str(out_path)

    diff["finalized_rig_data"] = final_skel.to_dict()
    return diff


@router.get("/animations/{animation_id:path}")
def get_animation(animation_id: str):
    settings = get_settings()
    anim_dir = _resolve_contained_dir(settings.outputs_dir, animation_id)
    if not anim_dir.exists() or not anim_dir.is_dir():
        raise HTTPException(status_code=404, detail="Animation asset directory not found.")

    anim_file = anim_dir / f"reconstruction_{anim_dir.name}_anim_data.json"
    if not anim_file.exists():
        candidates = sorted(anim_dir.glob("*anim_data.json"))
        if candidates:
            anim_file = candidates[0]
        else:
            raise HTTPException(status_code=404, detail="Animation asset not found.")

    with open(anim_file, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/exports/{job_id:path}/download/{fmt}")
def download_asset(job_id: str, fmt: str):
    settings = get_settings()
    out_dir = _resolve_contained_dir(settings.outputs_dir, job_id)
    fmt_clean = _normalize_export_format(fmt)

    if not out_dir.exists() or not out_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Job output folder '{job_id}' not found.")

    target_files = sorted(out_dir.rglob(f"*.{fmt_clean}"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not target_files:
        raise HTTPException(status_code=404, detail=f"No asset found with format '{fmt_clean}' for job {job_id}")

    file_to_send = target_files[0]
    return FileResponse(
        path=str(file_to_send),
        filename=file_to_send.name,
        media_type="application/octet-stream",
    )


@router.get("/assets/download/{fmt}")
def download_latest_asset(fmt: str, job: str | None = None):
    settings = get_settings()
    fmt_clean = _normalize_export_format(fmt)
    outputs_root = settings.outputs_dir.resolve()

    if job:
        target_root = _resolve_contained_dir(outputs_root, job)
        if not target_root.exists():
            raise HTTPException(status_code=404, detail=f"Requested job '{job}' not found.")
        candidates = [p for p in target_root.rglob(f"*.{fmt_clean}") if p.is_file()]
    else:
        if not outputs_root.exists():
            raise HTTPException(status_code=404, detail="Outputs directory does not exist.")
        candidates = [p for p in outputs_root.rglob(f"*.{fmt_clean}") if p.is_file()]

    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        file_to_send = candidates[0]
        return FileResponse(
            path=str(file_to_send),
            filename=file_to_send.name,
            media_type="application/octet-stream",
        )

    raise HTTPException(status_code=404, detail=f"No asset found with format '{fmt_clean}'")
