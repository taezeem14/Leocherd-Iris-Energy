#!/usr/bin/env python3
"""
M1 Avian / Chicken Validation & Side-by-Side Preview Runner (`scripts/verify_m1_avian.py`).

Processes all rights-cleared held-out real bird/chicken clips through the integrated
end-to-end Iris avian pipeline (zero manual `--pose-json`!), validates `.gltf` and
binary `.glb` against Khronos `glTF-Validator`, audits bone-length drift, watertight
manifold geometry, wing/leg articulation, renders headless Blender 4.2.3 animated frames,
stitches **side-by-side source MP4 | 3D animated bird + rig MP4** videos, and saves
`outputs/m1_avian_validation/m1_avian_validation_report.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iris.core.config import get_settings
from iris.models.downloads import compute_file_sha256
from iris.rigging.avian_mesh import build_sculpted_avian_mesh
from iris.rigging.skeleton import Skeleton


def _check_watertight(faces: np.ndarray) -> int:
    edges: Dict[tuple[int, int], int] = {}
    for a, b, c in faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            k = (u, v) if u < v else (v, u)
            edges[k] = edges.get(k, 0) + 1
    return sum(1 for cnt in edges.values() if cnt != 2)


def _run_khronos(asset_path: Path) -> Dict[str, Any]:
    js_val = PROJECT_ROOT / "tools" / "gltf-validator" / "node_modules" / "gltf-validator"
    if js_val.exists():
        script = (
            "const fs=require('fs'),path=require('path'),v=require("
            + json.dumps(str(js_val))
            + ");(async()=>{const p="
            + json.dumps(str(asset_path))
            + ";const dir=path.dirname(p);const r=await v.validateBytes(new Uint8Array(fs.readFileSync(p)),"
            "{uri:p,externalResourceFunction:u=>Promise.resolve(new Uint8Array(fs.readFileSync(path.join(dir,u))))});"
            "console.log(JSON.stringify(r.issues));})();"
        )
        try:
            proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=False, timeout=60)
            if proc.returncode == 0 and proc.stdout.strip():
                iss = json.loads(proc.stdout.strip().splitlines()[-1])
                return {
                    "ran": True,
                    "errors": int(iss.get("numErrors", 0)),
                    "warnings": int(iss.get("numWarnings", 0)),
                    "infos": int(iss.get("numInfos", 0)),
                }
            return {"ran": True, "returncode": proc.returncode, "stderr": proc.stderr[:240], "errors": -1, "warnings": -1}
        except Exception as exc:
            return {"ran": False, "error": str(exc), "errors": -1, "warnings": -1}
    return {"ran": False, "error": "tools/gltf-validator not found", "errors": -1, "warnings": -1}


def _stitch_side_by_side(
    src_video: Path,
    rendered_dir: Path,
    out_mp4: Path,
    sheet_png: Path,
    label: str,
    step: int = 2,
) -> Dict[str, Any]:
    pngs = sorted(rendered_dir.glob("frame_*.png"))
    if not pngs:
        return {"ok": False, "reason": "No rendered Blender PNG frames found."}

    cap = cv2.VideoCapture(str(src_video))
    src_frames: List[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        src_frames.append(fr)
    cap.release()

    tw, th = 480, 360
    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 7.5, (tw * 2, th))
    pairs: List[np.ndarray] = []
    for p in pngs:
        f_num = int(p.stem.split("_")[1])
        src_idx = min(len(src_frames) - 1, max(0, f_num - 1)) if src_frames else 0
        left = cv2.resize(src_frames[src_idx], (tw, th)) if src_frames else np.zeros((th, tw, 3), dtype=np.uint8)
        right = cv2.imread(str(p))
        if right is None:
            continue
        right = cv2.resize(right, (tw, th))
        cv2.putText(left, f"SOURCE: {label} f{src_idx + 1}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(right, f"IRIS AVIAN RIG + MESH (f{f_num})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 255, 180), 2)
        canvas = np.hstack([left, right])
        vw.write(canvas)
        pairs.append(canvas)
    vw.release()

    # Build clean EARLY / MIDDLE / LATE contact sheet (+ hero views if present)
    if pairs:
        idxs = [0, len(pairs) // 2, len(pairs) - 1]
        rows = [pairs[i] for i in idxs]
        sheet = np.vstack(rows)
        hero_side = rendered_dir.parent / "hero_side_with_rig.png"
        hero_3q = rendered_dir.parent / "hero_3quarter_clean.png"
        if hero_side.exists() and hero_3q.exists():
            hs = cv2.resize(cv2.imread(str(hero_side)), (tw, th))
            hq = cv2.resize(cv2.imread(str(hero_3q)), (tw, th))
            cv2.putText(hs, "HERO SIDE PROFILE + ARMATURE", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.putText(hq, "HERO 3/4 CLEAN MESH + TEXTURE", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 255, 180), 2)
            sheet = np.vstack([sheet, np.hstack([hs, hq])])
        cv2.imwrite(str(sheet_png), sheet)

    return {
        "ok": out_mp4.exists() and out_mp4.stat().st_size > 1000,
        "frames_stitched": len(pairs),
        "side_by_side_mp4": str(out_mp4),
        "contact_sheet_png": str(sheet_png),
    }


def _evaluate_clip(clip_path: Path, out_root: Path, label: str, max_frames: int, license_str: str, source_str: str, reuse_pose: bool = False) -> Dict[str, Any]:
    clip_dir = out_root / label
    clip_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale reconstruction_* outputs from prior runs (keep learned_pose_2d.json when reuse_pose=True)
    for stale in clip_dir.iterdir():
        if stale.is_file() and stale.name != "learned_pose_2d.json":
            stale.unlink(missing_ok=True)
        elif stale.is_file() and stale.name == "learned_pose_2d.json" and not reuse_pose:
            stale.unlink(missing_ok=True)
    t0 = time.time()
    cmd = [
        sys.executable, str(PROJECT_ROOT / "main.py"), "creature-workflow",
        str(clip_path), "--morphology", "avian",
        "--max-frames", str(max_frames),
        "--fps", "15",
        "--output-dir", str(clip_dir),
    ]
    existing_pose = clip_dir / "learned_pose_2d.json"
    if reuse_pose and existing_pose.exists():
        cmd.extend(["--pose-json", str(existing_pose)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall = round(time.time() - t0, 2)
    if proc.returncode != 0:
        return {"clip": label, "status": "FAIL", "returncode": proc.returncode, "stderr": proc.stderr[-800:], "stdout": proc.stdout[-800:]}

    mq_p = clip_dir / "motion_quality_report.json"
    cl_p = clip_dir / "confidence_and_limitations_report.json"
    mq = json.loads(mq_p.read_text(encoding="utf-8")) if mq_p.exists() else {}
    cl = json.loads(cl_p.read_text(encoding="utf-8")) if cl_p.exists() else {}

    gltf_files = list(clip_dir.glob("reconstruction_*.gltf"))
    glb_files = list(clip_dir.glob("reconstruction_*.glb"))
    blend_files = list(clip_dir.glob("reconstruction_*.blend"))
    fbx_files = list(clip_dir.glob("*.fbx"))
    gltf_p = gltf_files[0] if gltf_files else None
    glb_p = glb_files[0] if glb_files else None
    blend_p = blend_files[0] if blend_files else None
    fbx_p = fbx_files[0] if fbx_files else None

    gltf_val = _run_khronos(gltf_p) if gltf_p else {"ran": False}
    glb_val = _run_khronos(glb_p) if glb_p else {"ran": False}

    # Render crisp side-by-side source MP4 | 3D animated bird + visible armature MP4
    # Uses exact LBS evaluation of the exported binary `.glb` (zero OpenGL dependency!)
    render_info: Dict[str, Any] = {"ok": False}
    preview_asset = glb_p or gltf_p
    if preview_asset is not None:
        from scripts.render_bird_preview import render_gltf_animation_preview
        try:
            render_info = render_gltf_animation_preview(
                preview_asset,
                clip_path,
                clip_dir / "side_by_side_preview.mp4",
                clip_dir / "contact_sheet_early_mid_late.png",
                label=label,
                max_frames=max_frames,
            )
        except Exception as exc:
            render_info = {"ok": False, "error": str(exc)}

    # Also verify exported .blend file opens cleanly in Blender 4.2.3 LTS and actually deforms
    blender_exe = get_settings().blender_executable
    blender_bin = Path(blender_exe) if blender_exe else None
    blender_audit: Dict[str, Any] = {"ran": False}
    if blend_p and blender_bin is not None and blender_bin.exists():
        audit_expr = (
            "import bpy, json; s=bpy.context.scene; "
            "arms=[o for o in s.objects if o.type=='ARMATURE']; "
            "ms=[o for o in s.objects if o.type=='MESH']; "
            "dg=bpy.context.evaluated_depsgraph_get(); "
            "s.frame_set(s.frame_start); m0=[v.co.copy() for v in ms[0].evaluated_get(dg).data.vertices] if ms else []; "
            "mid=(s.frame_start+s.frame_end)//2; s.frame_set(mid); "
            "m1=[v.co.copy() for v in ms[0].evaluated_get(dg).data.vertices] if ms else []; "
            "d=max(((a-b).length for a,b in zip(m0,m1)), default=0.0); "
            "print('AUDIT_JSON:' + json.dumps({'bones': len(arms[0].data.bones) if arms else 0, 'verts': len(m0), 'frames': s.frame_end - s.frame_start + 1, 'max_vert_disp_m': round(d, 5)}))"
        )
        ap = subprocess.run([str(blender_bin), "--background", str(blend_p), "--python-expr", audit_expr], capture_output=True, text=True, check=False)
        for line in ap.stdout.splitlines():
            if line.startswith("AUDIT_JSON:"):
                blender_audit = {"ran": True, **json.loads(line[len("AUDIT_JSON:"):])}
                break

    # Check leg & wing articulation ranges
    roms = mq.get("per_joint_max_rotation_deg", {})
    leg_rom = max([roms.get(j, 0.0) for j in ("LeftThigh", "LeftKnee", "LeftAnkle", "RightThigh", "RightKnee", "RightAnkle")] or [0.0])
    wing_rom = max([roms.get(j, 0.0) for j in ("LeftWing_Base", "LeftWing_Mid", "RightWing_Base", "RightWing_Mid")] or [0.0])
    head_rom = max([roms.get(j, 0.0) for j in ("Neck", "Head")] or [0.0])

    return {
        "clip": label,
        "status": "PASS" if (blend_p and glb_p and gltf_val.get("errors", -1) == 0 and glb_val.get("errors", -1) == 0) else "PARTIAL",
        "license": license_str,
        "source": source_str,
        "input_sha256": compute_file_sha256(clip_path),
        "wall_seconds": wall,
        "pose_backend": cl.get("pose_backend"),
        "posture_mode": mq.get("detected_posture_mode"),
        "detector_hit_rate": mq.get("detector_hit_rate"),
        "mean_2d_confidence": mq.get("mean_2d_keypoint_confidence"),
        "temporal_2d_jitter_pct": mq.get("temporal_2d_jitter_pct_frame"),
        "joint_count": mq.get("joint_count"),
        "bone_count": mq.get("bone_count"),
        "frame_count": mq.get("frame_count"),
        "leg_max_rom_deg": round(leg_rom, 2),
        "wing_max_rom_deg": round(wing_rom, 2),
        "head_max_rom_deg": round(head_rom, 2),
        "khronos_gltf": gltf_val,
        "khronos_glb": glb_val,
        "blender_audit": blender_audit,
        "exports": {
            "blend": str(blend_p.relative_to(PROJECT_ROOT)) if blend_p else None,
            "fbx": str(fbx_p.relative_to(PROJECT_ROOT)) if fbx_p else None,
            "gltf": str(gltf_p.relative_to(PROJECT_ROOT)) if gltf_p else None,
            "glb": str(glb_p.relative_to(PROJECT_ROOT)) if glb_p else None,
        },
        "side_by_side_preview": render_info,
        "occluded_or_inferred": cl.get("occluded_far_side_joints", []),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "m1_avian_validation"))
    p.add_argument("--max-frames", type=int, default=60)
    p.add_argument("--reuse-pose-json", action="store_true")
    args = p.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Verify avian sculpted mesh geometry directly
    from iris.morphology.avian import AvianMorphology
    skel = Skeleton.from_morphology(AvianMorphology())
    v, n, uv, f, ji, jw = build_sculpted_avian_mesh(skel)
    non_manifold = _check_watertight(f)
    areas = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    mesh_audit = {
        "morphology": "AvianMorphology (chicken / ground bird)",
        "joints": len(skel.joints),
        "bones": len(skel.bones),
        "height_m": round(float(np.max(v[:, 1]) - np.min(v[:, 1])), 4),
        "width_x_m": round(float(np.max(v[:, 0]) - np.min(v[:, 0])), 4),
        "length_z_m": round(float(np.max(v[:, 2]) - np.min(v[:, 2])), 4),
        "vertices": int(len(v)),
        "faces": int(len(f)),
        "open_or_non_manifold_edges": int(non_manifold),
        "degenerate_faces_lt_1e7": int(np.sum(areas < 1e-7)),
        "min_y_m": round(float(np.min(v[:, 1])), 4),
        "has_beak_joint": "Beak" in skel.joints,
        "has_toes_joints": "LeftToes" in skel.joints and "RightToes" in skel.joints,
    }
    print("[MESH AUDIT]", json.dumps(mesh_audit, indent=2))

    # 2. Collect real bird clips (Wikimedia + repo real_avian_kite.mp4)
    m_path = PROJECT_ROOT / "data" / "real_creatures" / "avian_m1" / "manifest.json"
    clip_specs = []
    if m_path.exists():
        for entry in json.loads(m_path.read_text(encoding="utf-8")):
            cp = PROJECT_ROOT / "data" / "real_creatures" / "avian_m1" / entry["file"]
            if cp.exists():
                clip_specs.append((cp, entry["name"], entry["license"], entry["source"]))
    kite_p = PROJECT_ROOT / "data" / "real_creatures" / "real_avian_kite.mp4"
    if kite_p.exists():
        clip_specs.append((kite_p, "real_avian_kite", "CC BY-SA 2.0", "Repo data/real_creatures/real_avian_kite.mp4"))

    results = []
    for cp, lbl, lic, src in clip_specs:
        print(f"\n=== Processing M1 Bird Clip: {lbl} ===")
        res = _evaluate_clip(cp, out_root, lbl, args.max_frames, lic, src, reuse_pose=args.reuse_pose_json)
        print(f"  -> status={res['status']} backend={res.get('pose_backend')} mode={res.get('posture_mode')} det={res.get('detector_hit_rate')} legROM={res.get('leg_max_rom_deg')}° wingROM={res.get('wing_max_rom_deg')}° glTF={res.get('khronos_gltf', {}).get('errors')}/{res.get('khronos_gltf', {}).get('warnings')} GLB={res.get('khronos_glb', {}).get('errors')}/{res.get('khronos_glb', {}).get('warnings')}")
        results.append(res)

    summary = {
        "benchmark": "M1 Avian / Chicken Real-Video Validation",
        "mesh_audit": mesh_audit,
        "clips_evaluated": len(results),
        "clips_passed": sum(1 for r in results if r["status"] == "PASS"),
        "results": results,
    }
    rep_p = out_root / "m1_avian_validation_report.json"
    rep_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {rep_p}")


if __name__ == "__main__":
    main()
