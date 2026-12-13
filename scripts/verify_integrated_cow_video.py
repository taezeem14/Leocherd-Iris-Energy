"""
Integrated One-Command Cow MP4 -> Learned ONNX Rig & Blender/FBX/glTF Verifier
(`scripts/verify_integrated_cow_video.py`).

Takes ANY cow MP4 video directly — NO manual `--pose-json` required — and:
  1. Records the exact input video SHA-256 file hash, resolution, FPS, and frame count.
  2. Verifies & runs Iris Energy's integrated local ONNX quadruped pipeline
     (`yolox-coco-detector-onnx` + `ap10k-cow-resnet50-onnx` INT8) end-to-end.
  3. Renders BOTH:
       - `learned_2d_keypoints_contact.png`: Early/Middle/Late source frames with detected 2D keypoints
       - `preview_contact_sheet.png`: Source Frame + Early/Middle/Late Blender 4.2.3 LTS skinned cow mesh & visible armature
  4. Audits Khronos glTF-Validator (`0/0`), `UnityRigProfile`, FBX binary AST, Blender deformation,
     keypoint confidence, tracking gaps, inferred far-side joints, and motion fidelity.
  5. Writes canonical `integrated_cow.blend`, `integrated_cow.fbx`, `integrated_cow.gltf`,
     `integrated_cow.bvh`, `learned_pose_2d.json`, and `integrated_cow_report.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iris.core.config import get_settings
from iris.core.pipeline import ExecutionContext, Pipeline
from iris.export import AssetExportStage
from iris.export.unity import UnityRigProfile
from iris.models.adapters.onnx_creature_pose import AP10K_KEYPOINT_NAMES, AP10K_SKELETON_EDGES
from iris.models.downloads import ModelDownloader, compute_file_sha256
from iris.motion.reconstruction import MotionProcessingStage
from iris.pose.estimator import PoseEstimationStage
from iris.retargeting.animation import AnimationGenerationStage
from iris.rigging.topology import SkeletonReconstructionStage
from iris.video.ingestion import VideoIngestionStage
from scripts.benchmark_motion_fidelity import evaluate_gltf_fk
from scripts.verify_all_creatures import (
    BLENDER_CREATURE_AUDIT_AND_RENDER,
    _audit_creature_fbx,
    _compose_4panel_sheet,
)


def _render_2d_keypoint_contact(frames_rgb, pose_json_path: Path, out_png: Path, title: str) -> None:
    pose_doc = json.loads(pose_json_path.read_text(encoding="utf-8"))
    f_list = pose_doc.get("frames", [])
    n = min(len(frames_rgb), len(f_list))
    if n == 0:
        return
    idxs = [0, n // 2, n - 1]
    labels = [f"Early (f0)", f"Middle (f{n // 2})", f"Late (f{n - 1})"]
    panel_w, panel_h = 460, 345
    canvas = Image.new("RGB", (panel_w * 3 + 40, panel_h + 72), (17, 22, 29))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 14), title, fill=(242, 246, 252))

    for p_i, (fi, lbl) in enumerate(zip(idxs, labels)):
        img_bgr = cv2.cvtColor(frames_rgb[fi], cv2.COLOR_RGB2BGR)
        kmap = f_list[fi]["keypoints_2d"]
        bbox = f_list[fi].get("bbox_xyxy")
        if bbox:
            cv2.rectangle(
                img_bgr,
                (int(round(bbox[0])), int(round(bbox[1]))),
                (int(round(bbox[2])), int(round(bbox[3]))),
                (255, 190, 50),
                2,
            )
        pts = []
        for kn in AP10K_KEYPOINT_NAMES:
            e = kmap.get(kn, {"x_px": 0.0, "y_px": 0.0, "confidence": 0.0})
            pts.append((float(e["x_px"]), float(e["y_px"]), float(e["confidence"])))
        for a, b in AP10K_SKELETON_EDGES:
            if pts[a][2] >= 0.2 and pts[b][2] >= 0.2:
                cv2.line(
                    img_bgr,
                    (int(round(pts[a][0])), int(round(pts[a][1]))),
                    (int(round(pts[b][0])), int(round(pts[b][1]))),
                    (182, 229, 57),
                    2,
                    cv2.LINE_AA,
                )
        vis_cnt = 0
        for x, y, c in pts:
            if c >= 0.2:
                vis_cnt += 1
                cv2.circle(img_bgr, (int(round(x)), int(round(y))), 4, (136, 255, 0), -1, cv2.LINE_AA)
            else:
                cv2.drawMarker(img_bgr, (int(round(x)), int(round(y))), (85, 85, 255), cv2.MARKER_TILTED_CROSS, 7, 1)
        mean_c = sum(p[2] for p in pts) / max(len(pts), 1)
        pil_im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).resize((panel_w, panel_h))
        ox = 10 + p_i * (panel_w + 10)
        canvas.paste(pil_im, (ox, 54))
        draw.text((ox + 4, 36), f"{lbl} | vis={vis_cnt}/17 mean_conf={mean_c:.2f}", fill=(160, 225, 255))

    canvas.save(out_png)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify integrated one-command ONNX quadruped pipeline on any cow MP4.")
    parser.add_argument("video_path", help="Path to cow MP4 video")
    parser.add_argument("--output-dir", "-o", default="outputs/integrated_cow_demo", help="Output directory")
    parser.add_argument("--fps", type=int, default=15, help="Processing FPS (default: 15)")
    parser.add_argument("--max-frames", type=int, default=65, help="Frame cap (default: 65)")
    parser.add_argument("--pose-backend", choices=["local_onnx", "auto", "kaggle_gpu"], default="local_onnx")
    args = parser.parse_args()

    vid_path = Path(args.video_path).resolve()
    if not vid_path.exists():
        print(f"[ERROR] Video not found: {vid_path}")
        return 1

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("reconstruction_*"):
        stale.unlink(missing_ok=True)

    video_sha256 = compute_file_sha256(vid_path)
    video_size_bytes = vid_path.stat().st_size

    blender_bin = Path(get_settings().blender_executable)
    if not blender_bin.exists():
        print(f"[ERROR] Blender executable not found at {blender_bin}")
        return 1

    # Verify model checksums before running
    dl = ModelDownloader()
    model_checks = {
        "yolox-coco-detector-onnx": dl.verify_model("yolox-coco-detector-onnx"),
        "ap10k-cow-resnet50-onnx": dl.verify_model("ap10k-cow-resnet50-onnx"),
    }

    print("=" * 68)
    print(f" INTEGRATED COW MP4->RIG VERIFICATION ({args.pose_backend})")
    print(f" Video   : {vid_path.name} ({video_size_bytes:,} bytes)")
    print(f" SHA-256 : {video_sha256}")
    print("=" * 68)

    ctx = ExecutionContext(
        input_path=str(vid_path),
        output_dir=str(out_dir),
        morphology_name="quadruped",
        target_fps=args.fps,
        config_overrides={"max_frames": args.max_frames, "pose_backend": args.pose_backend},
    )
    pipe = Pipeline("IntegratedCowVerification")
    pipe.add_stage(VideoIngestionStage())
    pipe.add_stage(PoseEstimationStage())
    pipe.add_stage(MotionProcessingStage())
    pipe.add_stage(SkeletonReconstructionStage())
    pipe.add_stage(AnimationGenerationStage())
    pipe.add_stage(AssetExportStage(formats=["gltf", "bvh", "blender"]))
    res = pipe.execute(ctx)

    gltf_path = Path(res.exported_assets["gltf"])
    blend_path = Path(res.exported_assets["blender"])
    bvh_path = Path(res.exported_assets["bvh"])
    fbx_path = out_dir / "integrated_cow.fbx"
    rig_json = out_dir / f"{gltf_path.stem}_rig_data.json"
    anim_json = out_dir / f"{gltf_path.stem}_anim_data.json"

    # Export canonical FBX with embedded texture for Blender, Unity, and Unreal Editor
    subprocess.run(
        [
            str(blender_bin), "--background", "--python", str(PROJECT_ROOT / "blender" / "automate_rig.py"), "--",
            "--mesh", str(gltf_path.resolve()),
            "--rig", str(rig_json.resolve()),
            "--anim", str(anim_json.resolve()),
            "--output", str((out_dir / "integrated_cow.blend").resolve()),
            "--export-fbx", str(fbx_path.resolve()),
        ],
        capture_output=True, text=True, check=False,
    )
    shutil.copy2(gltf_path, out_dir / "integrated_cow.gltf")
    shutil.copy2(bvh_path, out_dir / "integrated_cow.bvh")
    tex_src = out_dir / f"{gltf_path.stem}_diffuse.png"
    if tex_src.exists():
        shutil.copy2(tex_src, out_dir / "integrated_cow_diffuse.png")

    # 2D learned keypoint contact sheet
    pose_json = out_dir / "learned_pose_2d.json"
    kpt_sheet = out_dir / "learned_2d_keypoints_contact.png"
    if pose_json.exists():
        _render_2d_keypoint_contact(
            [f.rgb_image for f in res.frame_sequence],
            pose_json,
            kpt_sheet,
            f"Integrated ONNX AP-10K Cow 2D Detections - {vid_path.name}",
        )

    # Khronos glTF-Validator + Unity profile + FBX audit
    val_rep = out_dir / "gltf_validation_report.json"
    subprocess.run(
        ["node", str(PROJECT_ROOT / "tools" / "gltf-validator" / "validate.mjs"), str(gltf_path), "--report", str(val_rep)],
        capture_output=True, text=True, check=False,
    )
    k_issues = json.loads(val_rep.read_text(encoding="utf-8")).get("issues", {"numErrors": -1, "numWarnings": -1})
    unity_prof = UnityRigProfile.validate(gltf_path)
    fbx_audit = _audit_creature_fbx(fbx_path)

    # FK motion fidelity checks
    fk = evaluate_gltf_fk(gltf_path)
    root_name = res.skeleton.root_name
    root_span = float(np.max(np.ptp(fk["fk_positions"][root_name], axis=0)))
    rot_deg: Dict[str, float] = {}
    for jn, q_arr in fk["fk_rotations_xyzw"].items():
        dots = np.clip(np.abs(np.sum(q_arr * q_arr[:1], axis=1)), -1.0, 1.0)
        rot_deg[jn] = round(float(np.max(np.degrees(2.0 * np.arccos(dots)))), 2)
    rotating_joints = [j for j, a in rot_deg.items() if a > 1.0]

    # Blender headless deformation audit + Early/Middle/Late renders
    src_png = (out_dir / "_src_frame0.png").resolve()
    Image.fromarray(res.frame_sequence[0].rgb_image).save(str(src_png))
    tmp_py = (out_dir / "_audit.py").resolve()
    tmp_js = (out_dir / "_audit.json").resolve()
    tmp_rnd = (out_dir / "_rnd").resolve()
    tmp_py.write_text(BLENDER_CREATURE_AUDIT_AND_RENDER, encoding="utf-8")
    b_proc = subprocess.run(
        [
            str(blender_bin), "--background", "--python", str(tmp_py), "--",
            str((out_dir / "integrated_cow.blend").resolve()),
            str(fbx_path.resolve()),
            str(tmp_js.resolve()),
            str(tmp_rnd),
            "1.75,1.35,0.35",
        ],
        capture_output=True, text=True, check=False,
    )
    if not tmp_js.exists():
        raise RuntimeError(f"Blender audit failed (rc={b_proc.returncode}): {b_proc.stderr[-500:]}")
    blender_aud = json.loads(tmp_js.read_text(encoding="utf-8"))
    fnums = {k: int(v["frame"]) for k, v in blender_aud["deformation"].items()}
    sheet_path = out_dir / "preview_contact_sheet.png"
    _compose_4panel_sheet(
        f"Integrated ONNX Cow ({vid_path.name}, 24J/23B, {res.animation.frame_count}f @ {args.fps}fps)",
        src_png,
        blender_aud["rendered_previews"],
        fnums,
        sheet_path,
    )
    del blender_aud["rendered_previews"]
    for p in (tmp_py, tmp_js, src_png):
        p.unlink(missing_ok=True)
    if tmp_rnd.exists():
        shutil.rmtree(tmp_rnd, ignore_errors=True)

    mid_disp = blender_aud["deformation"]["middle"]["max_vertex_displacement_from_f1_m"]
    late_disp = blender_aud["deformation"]["late"]["max_vertex_displacement_from_f1_m"]
    degen_sum = sum(v["degenerate_faces"] for v in blender_aud["deformation"].values())

    passed = (
        k_issues.get("numErrors", -1) == 0
        and k_issues.get("numWarnings", -1) == 0
        and unity_prof.is_valid
        and fbx_audit.get("embedded_png_present", False)
        and fbx_audit.get("has_animation_stack", False)
        and fbx_audit.get("has_skin_cluster_deformer", False)
        and blender_aud["blend_bone_count"] == 24
        and blender_aud["fbx_bone_count"] == 24
        and len(rotating_joints) >= 4
        and degen_sum == 0
        and max(mid_disp, late_disp) > 0.01
    )

    diag = (res.config_overrides or {}).get("creature_tracking_diagnostics", {})
    report = {
        "schema": "iris_integrated_cow_verification_v1",
        "status": "PASSED" if passed else "FAILED",
        "input_video": {
            "filename": vid_path.name,
            "sha256": video_sha256,
            "size_bytes": video_size_bytes,
            "extracted_frames": len(res.frame_sequence),
            "fps": args.fps,
            "width": res.frame_sequence[0].orig_width,
            "height": res.frame_sequence[0].orig_height,
        },
        "models_verified": model_checks,
        "pose_tracking": diag,
        "motion_checks": {
            "frames": len(fk["timestamps"]),
            "root_joint": root_name,
            "root_max_axis_travel_m": round(root_span, 4),
            "rotating_joints_gt_1deg": len(rotating_joints),
            "top_joint_rotations_deg": dict(sorted(rot_deg.items(), key=lambda x: x[1], reverse=True)[:10]),
        },
        "deformation_and_engine_checks": {
            "khronos_gltf": k_issues,
            "unity_rig_profile_valid": unity_prof.is_valid,
            "fbx_binary_audit": fbx_audit,
            "blender_deformation": blender_aud,
        },
        "previews": {
            "learned_2d_keypoints_contact": str(kpt_sheet.relative_to(PROJECT_ROOT)) if kpt_sheet.is_relative_to(PROJECT_ROOT) else str(kpt_sheet),
            "blender_mesh_armature_contact": str(sheet_path.relative_to(PROJECT_ROOT)) if sheet_path.is_relative_to(PROJECT_ROOT) else str(sheet_path),
        },
        "exports": {
            "blend": str((out_dir / "integrated_cow.blend").relative_to(PROJECT_ROOT)),
            "fbx": str(fbx_path.relative_to(PROJECT_ROOT)),
            "gltf": str((out_dir / "integrated_cow.gltf").relative_to(PROJECT_ROOT)),
            "bvh": str((out_dir / "integrated_cow.bvh").relative_to(PROJECT_ROOT)),
        },
    }
    rep_path = out_dir / "integrated_cow_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[{report['status']}] rot_joints={len(rotating_joints)} | mid_disp={mid_disp}m | late_disp={late_disp}m")
    print(f"Saved report -> {rep_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
