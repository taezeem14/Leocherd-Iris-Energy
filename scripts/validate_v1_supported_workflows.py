"""
Priority 2 & 3 — Supported v1 Customer Workflow Validation (Human x3 + Cow x3).

Runs the EXACT standard customer MP4-to-rig workflow WITHOUT any manually prepared
`--pose-json` across 6 real, rights-cleared clips spanning ordinary variations in
camera angle, background, movement speed, and partial occlusion:
  Human (local ONNX BlazePose):
    1. clip1_clear_walk.mp4         (clear outdoor walk)
    2. clip2_dynamic_turns.mp4      (dynamic turns & speed variation)
    3. clip3_fast_occlusion.mp4     (fast motion & limb occlusion stress)
  Quadruped / Cow (integrated local ONNX YOLOX + AP-10K ResNet-50 INT8):
    4. real_cow_front.mp4           (oblique-front pasture walk)
    5. real_cow_side.mp4            (lateral grazing walk, open grass)
    6. real_cow_occluded.mp4        (outdoor fence-post partial occlusion)

Measures and reports transparently:
  - Per-clip 3D FK stance foot / hoof sliding (cm/frame) and root travel (m)
  - Tracking failures, low-confidence frames, and observed-vs-inferred joint maps
  - Independent cross-detector 2D comparison for cow clips (Local ONNX vs. Kaggle DLC SuperAnimal)
  - Khronos glTF-Validator 0/0, Blender 4.2.3 LTS deformation, FBX binary audit, and visual sheets
  - Iris internal composite score (explicitly labeled as internal heuristic, NOT GT accuracy)
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iris.core.config import get_settings
from iris.core.pipeline import ExecutionContext, Pipeline
from iris.evaluation.ground_truth import compute_fk_foot_sliding_cm, evaluate_keypoints_against_gt
from iris.evaluation.motion_quality import (
    compute_2d_to_3d_motion_correlation,
    compute_heldout_motion_quality_score,
)
from iris.export import AssetExportStage
from iris.export.unity import UnityRigProfile
from iris.models.downloads import compute_file_sha256
from iris.motion.reconstruction import MotionProcessingStage
from iris.pose.estimator import PoseEstimationStage
from iris.retargeting.animation import AnimationGenerationStage
from iris.rigging.studio_swap import write_studio_rig_manifest
from iris.rigging.topology import SkeletonReconstructionStage
from iris.video.ingestion import VideoIngestionStage
from scripts.benchmark_motion_fidelity import evaluate_gltf_fk
from scripts.validate_product_workflow import (
    _compute_fk_bone_drift_pct,
    _extract_obs_2d_from_pose_frames,
    _extract_obs_2d_from_pose_json,
    _render_blender_audit,
)
from scripts.verify_all_creatures import _audit_creature_fbx, _compose_4panel_sheet

# Direct anatomical overlap between AP-10K 17-kpt and DLC SuperAnimal Quadruped 39-kpt
AP10K_TO_DLC_MAP: List[Tuple[str, str]] = [
    ("left_eye", "left_eye"),
    ("right_eye", "right_eye"),
    ("nose", "nose"),
    ("neck", "neck_base"),
    ("root_of_tail", "tail_base"),
    ("left_shoulder", "front_left_thai"),
    ("left_front_paw", "front_left_paw"),
    ("right_shoulder", "front_right_thai"),
    ("right_front_paw", "front_right_paw"),
    ("left_hip", "back_left_thai"),
    ("left_knee", "back_left_knee"),
    ("left_back_paw", "back_left_paw"),
    ("right_hip", "back_right_thai"),
    ("right_knee", "back_right_knee"),
    ("right_back_paw", "back_right_paw"),
]


def _compare_local_cow_onnx_vs_dlc(local_pose_json: Path, dlc_pose_json: Path) -> Optional[Dict[str, Any]]:
    if not local_pose_json.exists() or not dlc_pose_json.exists():
        return None
    loc = json.loads(local_pose_json.read_text(encoding="utf-8"))
    dlc = json.loads(dlc_pose_json.read_text(encoding="utf-8"))
    loc_frames = loc.get("frames", [])
    dlc_frames = dlc.get("frames", [])
    n = min(len(loc_frames), len(dlc_frames))
    if n == 0:
        return None

    ref_frames, pred_frames, scales, fids = [], [], [], []
    jnames = [a for a, _ in AP10K_TO_DLC_MAP]
    for t in range(n):
        lk = loc_frames[t].get("keypoints_2d", {})
        dk = dlc_frames[t].get("keypoints_2d", {})
        ref_m, pred_m = {}, {}
        pts_for_scale = []
        for ap_k, dlc_k in AP10K_TO_DLC_MAP:
            de = dk.get(dlc_k)
            if de and float(de.get("confidence", 0.0)) >= 0.45:
                rx, ry = float(de["x_px"]), float(de["y_px"])
                ref_m[ap_k] = (rx, ry, 2)
                pts_for_scale.append((rx, ry))
            le = lk.get(ap_k)
            if le:
                pred_m[ap_k] = (float(le["x_px"]), float(le["y_px"]), float(le.get("confidence", 0.0)))
        bbox = loc_frames[t].get("bbox_xyxy")
        if bbox and len(bbox) == 4:
            sc = max(float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1]), 32.0)
        elif len(pts_for_scale) >= 2:
            arr = np.array(pts_for_scale, dtype=np.float64)
            sc = max(float(np.ptp(arr[:, 0])), float(np.ptp(arr[:, 1])), 32.0)
        else:
            sc = 200.0
        ref_frames.append(ref_m)
        pred_frames.append(pred_m)
        scales.append(sc)
        fids.append(t)

    res = evaluate_keypoints_against_gt(ref_frames, pred_frames, scales, jnames, pred_conf_threshold=0.20, frame_ids=fids)
    # Keep report compact: omit full per_frame array beyond summary + worst 10
    res.pop("per_frame", None)
    return {
        "comparison_type": "independent_cross_detector_agreement_not_human_gt",
        "reference_detector": "DeepLabCut superanimal_quadruped (conf >= 0.45)",
        "evaluated_detector": "Local ONNX ap10k-cow-resnet50-onnx v1.0.0-int8",
        "compared_frames": n,
        "metrics": res,
    }


def run_v1_case(spec: Dict[str, Any], out_root: Path, blender_bin: Path) -> Dict[str, Any]:
    cid = spec["case_id"]
    morph = spec["morphology"]
    vid_path = PROJECT_ROOT / spec["video"]
    out_dir = out_root / cid
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("reconstruction_*"):
        stale.unlink(missing_ok=True)

    t0 = time.perf_counter()
    vid_sha = compute_file_sha256(vid_path)

    # STRICT PRIORITY 3 REQUIREMENT: Zero manual `--pose-json` supplied!
    ctx = ExecutionContext(
        input_path=str(vid_path.resolve()),
        output_dir=str(out_dir.resolve()),
        morphology_name=morph,
        target_fps=15,
        skinning_method="heat_diffusion",
        config_overrides={
            "max_frames": spec["max_frames"],
            "pose_backend": spec["pose_backend"],
        },
    )
    pipe = Pipeline(f"V1Supported_{cid}")
    pipe.add_stage(VideoIngestionStage())
    pipe.add_stage(PoseEstimationStage())
    pipe.add_stage(MotionProcessingStage())
    pipe.add_stage(SkeletonReconstructionStage())
    pipe.add_stage(AnimationGenerationStage())
    pipe.add_stage(AssetExportStage(formats=["gltf", "bvh", "blender"]))
    res = pipe.execute(ctx)
    elapsed_sec = round(time.perf_counter() - t0, 2)

    write_studio_rig_manifest(
        res.skeleton,
        out_dir / "studio_rig_manifest.json",
        morphology=res.morphology_name,
        fps=res.animation.fps,
        frame_count=res.animation.frame_count,
    )

    gltf_path = Path(res.exported_assets["gltf"])
    blend_path = Path(res.exported_assets["blender"])
    bvh_path = Path(res.exported_assets["bvh"])
    fbx_path = out_dir / f"{cid}.fbx"
    rig_json = out_dir / f"{gltf_path.stem}_rig_data.json"
    anim_json = out_dir / f"{gltf_path.stem}_anim_data.json"

    subprocess.run(
        [
            str(blender_bin), "--background", "--python", str(PROJECT_ROOT / "blender" / "automate_rig.py"), "--",
            "--mesh", str(gltf_path.resolve()),
            "--rig", str(rig_json.resolve()),
            "--anim", str(anim_json.resolve()),
            "--output", str(blend_path.resolve()),
            "--export-fbx", str(fbx_path.resolve()),
        ],
        capture_output=True, text=True, check=False,
    )

    val_rep = out_dir / "gltf_validation_report.json"
    subprocess.run(
        ["node", str(PROJECT_ROOT / "tools" / "gltf-validator" / "validate.mjs"), str(gltf_path), "--report", str(val_rep)],
        capture_output=True, text=True, check=False,
    )
    k_issues = json.loads(val_rep.read_text(encoding="utf-8")).get("issues", {"numErrors": -1, "numWarnings": -1})
    unity_prof = UnityRigProfile.validate(gltf_path)
    fbx_audit = _audit_creature_fbx(fbx_path)

    # Exact FK evaluation, bone drift, foot/hoof sliding, and 2D-to-3D correlation
    fk = evaluate_gltf_fk(gltf_path)
    root_name = res.skeleton.root_name
    root_span = float(np.max(np.ptp(fk["fk_positions"][root_name], axis=0)))
    rot_deg = {}
    for jn, q_arr in fk["fk_rotations_xyzw"].items():
        dots = np.clip(np.abs(np.sum(q_arr * q_arr[:1], axis=1)), -1.0, 1.0)
        rot_deg[jn] = round(float(np.max(np.degrees(2.0 * np.arccos(dots)))), 2)
    rotating_joints = [j for j, a in rot_deg.items() if a > 1.0]
    bone_drift_pct = _compute_fk_bone_drift_pct(fk["fk_positions"], res.skeleton)

    foot_joints = (
        ["LeftFoot", "RightFoot"]
        if morph == "human"
        else ["FrontLeft_Paw", "FrontRight_Paw", "BackLeft_Paw", "BackRight_Paw"]
    )
    foot_slide = compute_fk_foot_sliding_cm(
        fk["fk_positions"], foot_joints=foot_joints, ground_contact_margin_m=0.05, root_joint=root_name
    )

    diag = (res.config_overrides or {}).get("creature_tracking_diagnostics", {})
    local_pose_json = out_dir / "learned_pose_2d.json"

    if morph == "human":
        obs_2d = _extract_obs_2d_from_pose_frames(res.pose_sequence)
        confs = [pf.mean_confidence() for pf in res.pose_sequence]
        low_conf_frames = int(sum(1 for c in confs if c < 0.45))
        det_rate = float(np.mean([c >= 0.45 for c in confs]))
        obs_conf = float(np.mean(confs))
        xy = obs_2d[:, :, :2]
        jit = float(np.mean(np.linalg.norm(xy[2:] - 2 * xy[1:-1] + xy[:-2], axis=2)) / math.hypot(640, 480) * 100.0) if len(xy) >= 3 else 5.0
        obs_vs_inf = {
            "camera_type": "monocular_single_camera",
            "directly_observed_2d": "BlazePose 33 full-body 2D screen landmarks (visibility-weighted)",
            "inferred_from_single_camera": "Metric 3D depth (Z), self-occluded far-side limbs during turns/crossings, and ground contact plane",
            "low_confidence_frames_lt_0_45": low_conf_frames,
            "total_frames": len(confs),
            "mean_pose_confidence": round(obs_conf, 4),
        }
        cross_det = None
    else:
        obs_2d = _extract_obs_2d_from_pose_json(local_pose_json) if local_pose_json.exists() else _extract_obs_2d_from_pose_frames(res.pose_sequence)
        det_rate = float(diag.get("detector_hit_rate", 0.0))
        obs_conf = float(diag.get("fraction_2d_keypoints_ge_0_2", 0.0))
        jit = float(diag.get("temporal_2d_jitter_pct_frame", 5.0))
        obs_vs_inf = {
            "camera_type": "monocular_single_camera",
            "detected_viewpoint": diag.get("detected_viewpoint"),
            "detector_hit_rate": diag.get("detector_hit_rate"),
            "tracking_gap_frames": diag.get("tracking_gap_frames"),
            "mean_2d_keypoint_confidence": diag.get("mean_2d_keypoint_confidence"),
            "fraction_2d_keypoints_ge_0_2": diag.get("fraction_2d_keypoints_ge_0_2"),
            "directly_observed_2d": "YOLOX animal bbox + 17 AP-10K cow 2D keypoints (conf >= 0.20)",
            "inferred_from_single_camera": "3D depth (Z), spine/neck internal intermediate joints, and occluded far-side legs/tail",
            "occluded_far_side_joints": diag.get("occluded_far_side_joints", []),
            "per_joint_visibility": diag.get("per_joint_visibility", {}),
        }
        cross_det = (
            _compare_local_cow_onnx_vs_dlc(local_pose_json, PROJECT_ROOT / spec["dlc_ref_json"])
            if spec.get("dlc_ref_json")
            else None
        )

    motion_sim_r = compute_2d_to_3d_motion_correlation(obs_2d, fk["fk_positions"], root_name)

    # Blender headless deformation & 4-panel visual sheet
    src_png = (out_dir / "_src_frame0.png").resolve()
    Image.fromarray(res.frame_sequence[0].rgb_image).save(str(src_png))
    blender_aud = _render_blender_audit(blend_path, fbx_path, spec["cam_offset"], out_dir, blender_bin)
    fnums = {k: int(v["frame"]) for k, v in blender_aud["deformation"].items()}
    sheet_path = out_dir / "preview_contact_sheet.png"
    _compose_4panel_sheet(
        f"{cid} ({spec['variation']} | {res.skeleton.name}, {len(res.skeleton.joints)}J, {res.animation.frame_count}f @ 15fps)",
        src_png,
        blender_aud["rendered_previews"],
        fnums,
        sheet_path,
    )
    src_png.unlink(missing_ok=True)
    shutil.rmtree(out_dir / "_rnd", ignore_errors=True)
    del blender_aud["rendered_previews"]

    mid_disp = blender_aud["deformation"]["middle"]["max_vertex_displacement_from_f1_m"]
    late_disp = blender_aud["deformation"]["late"]["max_vertex_displacement_from_f1_m"]
    degen_sum = sum(v["degenerate_faces"] for v in blender_aud["deformation"].values())
    mesh_deforms_cleanly = bool(
        degen_sum == 0
        and max(mid_disp, late_disp) > 0.01
        and k_issues.get("numErrors", -1) == 0
        and k_issues.get("numWarnings", -1) == 0
        and unity_prof.is_valid
    )

    internal_score = compute_heldout_motion_quality_score(
        detection_rate=det_rate,
        observation_confidence=obs_conf,
        motion_similarity_r=motion_sim_r,
        temporal_jitter_pct=jit,
        bone_length_drift_pct=bone_drift_pct,
        occlusion_labeled_ok=True,
        mesh_deforms_cleanly=mesh_deforms_cleanly,
        relies_on_procedural_prior=False,
        anatomy_supervised=True,
        topology_complete_ok=True,
    )

    rep = {
        "case_id": cid,
        "body_plan": morph,
        "variation_tested": spec["variation"],
        "used_manual_pose_json": False,
        "runtime_sec": elapsed_sec,
        "source_clip": {
            "path": spec["video"],
            "license": spec["license"],
            "sha256": vid_sha,
            "frames_processed": res.animation.frame_count,
            "fps": 15,
        },
        "reproducible_command": spec["command"],
        "iris_internal_composite_score": internal_score,
        "skeleton_summary": {
            "skeleton_name": res.skeleton.name,
            "root_joint": root_name,
            "joint_count": len(res.skeleton.joints),
            "bone_count": len(res.skeleton.bones),
            "studio_manifest": str((out_dir / "studio_rig_manifest.json").relative_to(PROJECT_ROOT)),
        },
        "motion_and_foot_slide": {
            "root_max_axis_travel_m": round(root_span, 4),
            "rotating_joints_gt_1deg": len(rotating_joints),
            "fk_bone_length_drift_pct": bone_drift_pct,
            "2d_to_3d_motion_correlation_r": motion_sim_r,
            "foot_or_hoof_sliding": foot_slide,
            "top_joint_rotations_deg": dict(sorted(rot_deg.items(), key=lambda x: x[1], reverse=True)[:6]),
        },
        "observed_vs_inferred": obs_vs_inf,
        "independent_cross_detector_comparison": cross_det,
        "export_and_blender_checks": {
            "khronos_gltf": k_issues,
            "unity_rig_profile_format_check": unity_prof.is_valid,
            "fbx_binary_audit": fbx_audit,
            "blender_4_2_3_live_deformation": blender_aud,
        },
        "preview_contact_sheet": str(sheet_path.relative_to(PROJECT_ROOT)),
        "exported_files": {
            "blend": str(blend_path.relative_to(PROJECT_ROOT)),
            "fbx": str(fbx_path.relative_to(PROJECT_ROOT)),
            "gltf": str(gltf_path.relative_to(PROJECT_ROOT)),
            "bvh": str(bvh_path.relative_to(PROJECT_ROOT)),
        },
    }
    (out_dir / f"{cid}_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> int:
    out_root = PROJECT_ROOT / "outputs" / "v1_supported_validation"
    out_root.mkdir(parents=True, exist_ok=True)
    blender_bin = Path(get_settings().blender_executable)
    if not blender_bin.exists():
        print("[ERROR] Blender 4.2+ executable required.")
        return 1

    specs = [
        {
            "case_id": "human_01_clear_walk",
            "morphology": "human",
            "variation": "Clear walk / outdoor steady camera",
            "video": "data/benchmarks/clip1_clear_walk.mp4",
            "license": "CC BY 2.0 (Wikimedia Commons)",
            "pose_backend": "auto",
            "max_frames": 60,
            "cam_offset": "1.6,1.8,0.4",
            "command": "python main.py creature-workflow data/benchmarks/clip1_clear_walk.mp4 --morphology human --max-frames 60 -o outputs/v1_supported_validation/human_01_clear_walk",
        },
        {
            "case_id": "human_02_dynamic_turns",
            "morphology": "human",
            "variation": "Dynamic turns / camera angle & speed change",
            "video": "data/benchmarks/clip2_dynamic_turns.mp4",
            "license": "CC BY 4.0 (Wikimedia Commons)",
            "pose_backend": "auto",
            "max_frames": 60,
            "cam_offset": "1.6,1.8,0.4",
            "command": "python main.py creature-workflow data/benchmarks/clip2_dynamic_turns.mp4 --morphology human --max-frames 60 -o outputs/v1_supported_validation/human_02_dynamic_turns",
        },
        {
            "case_id": "human_03_fast_occlusion",
            "morphology": "human",
            "variation": "Fast motion & partial limb occlusion stress",
            "video": "data/benchmarks/clip3_fast_occlusion.mp4",
            "license": "CC BY 4.0 (Wikimedia Commons)",
            "pose_backend": "auto",
            "max_frames": 60,
            "cam_offset": "1.6,1.8,0.4",
            "command": "python main.py creature-workflow data/benchmarks/clip3_fast_occlusion.mp4 --morphology human --max-frames 60 -o outputs/v1_supported_validation/human_03_fast_occlusion",
        },
        {
            "case_id": "cow_01_front_oblique",
            "morphology": "quadruped",
            "variation": "Oblique-front camera / pasture background",
            "video": "data/real_creatures/real_cow_front.mp4",
            "license": "CC BY 2.0 (Wikimedia Commons)",
            "pose_backend": "local_onnx",
            "max_frames": 45,
            "cam_offset": "1.75,1.35,0.35",
            "dlc_ref_json": "outputs/kaggle_learned_pose/artifacts/learned_poses/dlc_superanimal_real_cow_front.json",
            "command": "python main.py creature-workflow data/real_creatures/real_cow_front.mp4 --morphology quadruped --pose-backend local_onnx --max-frames 45 -o outputs/v1_supported_validation/cow_01_front_oblique",
        },
        {
            "case_id": "cow_02_side_grazing",
            "morphology": "quadruped",
            "variation": "Lateral side profile / slow grazing motion",
            "video": "data/real_creatures/real_cow_side.mp4",
            "license": "CC BY 2.0 (Wikimedia Commons)",
            "pose_backend": "local_onnx",
            "max_frames": 45,
            "cam_offset": "1.75,1.35,0.35",
            "dlc_ref_json": "outputs/kaggle_learned_pose/artifacts/learned_poses/dlc_superanimal_real_cow_side.json",
            "command": "python main.py creature-workflow data/real_creatures/real_cow_side.mp4 --morphology quadruped --pose-backend local_onnx --max-frames 45 -o outputs/v1_supported_validation/cow_02_side_grazing",
        },
        {
            "case_id": "cow_03_fence_occluded",
            "morphology": "quadruped",
            "variation": "Partial fence-post occlusion / busy outdoor background",
            "video": "data/real_creatures/real_cow_occluded.mp4",
            "license": "CC BY-SA 3.0 (Wikimedia Commons)",
            "pose_backend": "local_onnx",
            "max_frames": 45,
            "cam_offset": "1.75,1.35,0.35",
            "dlc_ref_json": "outputs/kaggle_learned_pose/artifacts/learned_poses/dlc_superanimal_real_cow_occluded.json",
            "command": "python main.py creature-workflow data/real_creatures/real_cow_occluded.mp4 --morphology quadruped --pose-backend local_onnx --max-frames 45 -o outputs/v1_supported_validation/cow_03_fence_occluded",
        },
    ]

    results: List[Dict[str, Any]] = []
    for sp in specs:
        print(f"\n>>> [v1 Customer Path, NO pose-json] Running {sp['case_id']} ({sp['variation']}) ...")
        rep = run_v1_case(sp, out_root, blender_bin)
        results.append(rep)
        sc = rep["iris_internal_composite_score"]
        fs = rep["motion_and_foot_slide"]["foot_or_hoof_sliding"]
        print(
            f"    [{sc['verdict']}] internal={sc['internal_composite_score']} | "
            f"slide={fs['mean_stance_slide_cm_per_frame']} cm/f | "
            f"2D-3D r={rep['motion_and_foot_slide']['2d_to_3d_motion_correlation_r']} | "
            f"time={rep['runtime_sec']}s"
        )

    # Compose 3x2 visual collage
    cols, rows = 2, 3
    tw, th = 760, 225
    canvas = Image.new("RGB", (cols * tw + 30, rows * th + 64), (14, 18, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 14), "Iris Energy v1 Supported Workflows (Human x3 + Cow x3, Raw MP4 -> Export, Zero Manual Pose JSON)", fill=(242, 246, 252))
    for i, r in enumerate(results):
        row, col = divmod(i, cols)
        ox, oy = 15 + col * tw, 48 + row * th
        sp = PROJECT_ROOT / r["preview_contact_sheet"]
        if sp.exists():
            im = Image.open(sp).convert("RGB")
            im.thumbnail((tw - 16, th - 26))
            canvas.paste(im, (ox, oy + 20))
        sc = r["iris_internal_composite_score"]
        fs = r["motion_and_foot_slide"]["foot_or_hoof_sliding"]
        draw.text(
            (ox + 4, oy),
            f"{r['case_id']} | internal={sc['internal_composite_score']} [{sc['verdict']}] | slide={fs['mean_stance_slide_cm_per_frame']} cm/f",
            fill=(130, 225, 255),
        )
    collage_p = out_root / "v1_supported_collage.png"
    canvas.save(collage_p)

    summary = {
        "schema": "iris_v1_supported_workflows_report_v1",
        "zero_manual_pose_json_enforced": True,
        "score_disclaimer": (
            "iris_internal_composite_score is an internal pipeline health composite (0-100), "
            "NOT independent ground-truth accuracy. See outputs/v1_ground_truth/v1_independent_gt_report.json "
            "for independent human-annotated AP-10K and LSP ground-truth benchmarks."
        ),
        "collage": str(collage_p.relative_to(PROJECT_ROOT)),
        "cases": results,
    }
    agg_p = out_root / "v1_supported_report.json"
    agg_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved v1 supported workflow report -> {agg_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
