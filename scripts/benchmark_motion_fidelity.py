"""
Milestone 1 — Reproducible MP4-to-Rig Motion Fidelity Benchmark.

Runs the full Leocherd Iris Energy video-to-3D-rig pipeline end-to-end on three
rights-cleared human MP4 clips (clear walk, dynamic turns, fast motion/occlusion),
evaluates real quantitative motion fidelity metrics directly from the exported
glTF FK rig against detected BlazePose 2D video keypoints, runs Khronos
glTF-Validator + headless Blender .blend/.fbx verification on every clip, and
emits machine-readable JSON + Markdown reports.

Usage:
    python scripts/benchmark_motion_fidelity.py
    python scripts/benchmark_motion_fidelity.py --fps 15 --output-dir outputs/benchmark_m1
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iris.core.config import get_settings
from iris.core.pipeline import ExecutionContext, Pipeline
from iris.export import AssetExportStage
from iris.motion.reconstruction import MotionProcessingStage
from iris.pose.estimator import PoseEstimationStage
from iris.retargeting.animation import AnimationGenerationStage
from iris.retargeting.retargeter import RetargetingStage
from iris.rigging.topology import SkeletonReconstructionStage
from iris.video.ingestion import VideoIngestionStage
from scripts.validate_gltf_strict import validate_gltf_strict


# ---------------------------------------------------------------------------
# glTF 2.0 Binary Reader + Exact Forward Kinematics Evaluator
# ---------------------------------------------------------------------------

def _quat_xyzw_to_mat3(q: np.ndarray) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-8:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def evaluate_gltf_fk(gltf_path: Path) -> Dict[str, Any]:
    """
    Loads an exported glTF 2.0 file directly from disk and evaluates exact
    Forward Kinematics (FK) across every animation keyframe to reconstruct
    world-space 3D joint trajectories directly from the exported asset.
    """
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    uri = doc["buffers"][0]["uri"]
    raw_buf = base64.b64decode(uri.split(",", 1)[1])

    def read_accessor(acc_idx: int) -> np.ndarray:
        acc = doc["accessors"][acc_idx]
        bv = doc["bufferViews"][acc["bufferView"]]
        offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        comp_map = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
        width_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
        dt = comp_map[acc["componentType"]]
        w = width_map[acc["type"]]
        arr = np.frombuffer(raw_buf, dtype=dt, count=acc["count"] * w, offset=offset)
        return arr.reshape((acc["count"], w)) if w > 1 else arr.copy()

    nodes = doc["nodes"]
    skin = doc["skins"][0]
    joint_node_indices: List[int] = list(skin["joints"])
    joint_names = [nodes[i]["name"] for i in joint_node_indices]

    parent_of: Dict[int, Optional[int]] = {i: None for i in joint_node_indices}
    for i in joint_node_indices:
        for ch in nodes[i].get("children", []):
            if ch in parent_of:
                parent_of[ch] = i

    # Topological order (parent before child)
    topo: List[int] = []
    visited = set()

    def dfs(ni: int):
        if ni in visited:
            return
        p = parent_of.get(ni)
        if p is not None and p not in visited:
            dfs(p)
        visited.add(ni)
        topo.append(ni)

    for ni in joint_node_indices:
        dfs(ni)

    anim = doc["animations"][0]
    samplers = anim["samplers"]
    timestamps = read_accessor(samplers[0]["input"]).astype(np.float64)
    T = len(timestamps)

    trans_tracks: Dict[int, np.ndarray] = {}
    rot_tracks: Dict[int, np.ndarray] = {}
    for ch in anim["channels"]:
        target_node = ch["target"]["node"]
        path = ch["target"]["path"]
        out_arr = read_accessor(samplers[ch["sampler"]]["output"]).astype(np.float64)
        if path == "translation":
            trans_tracks[target_node] = out_arr
        elif path == "rotation":
            rot_tracks[target_node] = out_arr

    # Evaluate FK for every frame t in 0..T-1
    fk_positions: Dict[str, np.ndarray] = {nodes[i]["name"]: np.zeros((T, 3), dtype=np.float64) for i in joint_node_indices}
    fk_rotations_xyzw: Dict[str, np.ndarray] = {}
    for i in joint_node_indices:
        if i in rot_tracks:
            fk_rotations_xyzw[nodes[i]["name"]] = rot_tracks[i]

    for t in range(T):
        world_mats: Dict[int, np.ndarray] = {}
        for ni in topo:
            n_def = nodes[ni]
            t_vec = trans_tracks[ni][t] if ni in trans_tracks else np.array(n_def.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
            q_xyzw = rot_tracks[ni][t] if ni in rot_tracks else np.array(n_def.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
            local_m = np.eye(4, dtype=np.float64)
            local_m[:3, :3] = _quat_xyzw_to_mat3(q_xyzw)
            local_m[:3, 3] = t_vec
            p = parent_of[ni]
            world_m = world_mats[p] @ local_m if p is not None else local_m
            world_mats[ni] = world_m
            fk_positions[n_def["name"]][t] = world_m[:3, 3]

    # Build bone edges from parent-child links
    bone_edges = [(nodes[parent_of[ni]]["name"], nodes[ni]["name"]) for ni in joint_node_indices if parent_of[ni] is not None]

    return {
        "timestamps": timestamps,
        "joint_names": joint_names,
        "bone_edges": bone_edges,
        "fk_positions": fk_positions,
        "fk_rotations_xyzw": fk_rotations_xyzw,
    }


# ---------------------------------------------------------------------------
# Quantitative Motion Fidelity Metrics
# ---------------------------------------------------------------------------

def compute_motion_fidelity_metrics(
    pose_sequence: List[Any],
    fk_data: Dict[str, Any],
    frame_width: int,
    frame_height: int,
    fps: float,
) -> Dict[str, Any]:
    """
    Computes quantitative motion fidelity metrics comparing the exported glTF FK
    rig against detected BlazePose 2D video keypoints and raw 3D detections:
      1. 2D Reprojection Error (both clip-fixed weak-perspective camera and pelvis-aligned pose)
      2. MP4-to-Rig Motion Correlation (Pearson r between detected 2D & exported FK limb motion)
      3. Bone-Length Drift (% CV & max drift, raw BlazePose 3D vs. exported glTF FK)
      4. Temporal Jitter (mean 3D jerk m/s^3 & rotational velocity deg/frame)
      5. Foot-Sliding (stance-phase horizontal ankle velocity cm/frame & m/s)
      6. Per-frame degradation diagnostics (worst confidence, worst reprojection, peak jitter)
    """
    fk_pos = fk_data["fk_positions"]
    bone_edges = fk_data["bone_edges"]
    timestamps = fk_data["timestamps"]
    T = min(len(pose_sequence), len(timestamps))
    dt = float(np.median(np.diff(timestamps[:T]))) if T > 1 else (1.0 / max(fps, 1.0))

    eval_joints = [j for j in fk_data["joint_names"] if j in pose_sequence[0].joints]

    # Collect detected 2D pixel keypoints, raw 3D coords, and confidences
    det_2d = np.full((T, len(eval_joints), 2), np.nan, dtype=np.float64)
    det_3d = np.full((T, len(eval_joints), 3), np.nan, dtype=np.float64)
    det_conf = np.zeros((T, len(eval_joints)), dtype=np.float64)
    fk_3d = np.zeros((T, len(eval_joints), 3), dtype=np.float64)

    for t in range(T):
        pf = pose_sequence[t]
        for ji, jn in enumerate(eval_joints):
            fk_3d[t, ji] = fk_pos[jn][t]
            j_obj = pf.joints.get(jn)
            if j_obj is not None:
                det_3d[t, ji] = [j_obj.x, j_obj.y, j_obj.z]
                det_conf[t, ji] = float(j_obj.confidence)
                if j_obj.screen_x is not None and j_obj.screen_y is not None:
                    det_2d[t, ji] = [j_obj.screen_x * frame_width, j_obj.screen_y * frame_height]

    # Visible keypoint mask (conf >= 0.35 and valid 2D coords)
    valid_2d = (~np.isnan(det_2d[:, :, 0])) & (det_conf >= 0.35)
    frame_mean_conf = np.mean(det_conf, axis=1)
    low_conf_frames = [int(t) for t in range(T) if frame_mean_conf[t] < 0.45]

    # --- 1A. Global-Camera Weak-Perspective 2D Reprojection Error ---
    # Fit ONE camera mapping [X_fk, Y_fk, 1] -> [u_px, v_px] over all visible samples.
    # Note: BlazePose world_x is inverted relative to image X, world_y is +Y up (image Y is down).
    pts_3d_flat = fk_3d[valid_2d]
    pts_2d_flat = det_2d[valid_2d]
    if len(pts_3d_flat) >= 6:
        A_u = np.column_stack([pts_3d_flat[:, 0], np.ones(len(pts_3d_flat))])
        A_v = np.column_stack([pts_3d_flat[:, 1], np.ones(len(pts_3d_flat))])
        cu, *_ = np.linalg.lstsq(A_u, pts_2d_flat[:, 0], rcond=None)
        cv, *_ = np.linalg.lstsq(A_v, pts_2d_flat[:, 1], rcond=None)
        proj_global = np.zeros((T, len(eval_joints), 2), dtype=np.float64)
        proj_global[:, :, 0] = fk_3d[:, :, 0] * cu[0] + cu[1]
        proj_global[:, :, 1] = fk_3d[:, :, 1] * cv[0] + cv[1]
        err_global_px = np.linalg.norm(proj_global - det_2d, axis=2)
        global_valid_errs = err_global_px[valid_2d]
        global_rmse_px = float(np.sqrt(np.mean(global_valid_errs ** 2)))
        global_mae_px = float(np.mean(global_valid_errs))
        global_p95_px = float(np.percentile(global_valid_errs, 95))
    else:
        err_global_px = np.full((T, len(eval_joints)), np.nan)
        global_rmse_px = global_mae_px = global_p95_px = float("nan")

    # --- 1B. Pelvis-Centered Articulated Pose 2D Reprojection Error ---
    # Isolates pure skeletal articulation error (eliminates monocular root translation drift)
    hips_idx = eval_joints.index("Hips") if "Hips" in eval_joints else 0
    pose_errs_px: List[float] = []
    per_frame_pose_rmse: List[float] = []
    # Also collect limb motion trajectories for MP4 -> Rig correlation proof
    det_rel_series: List[np.ndarray] = []
    fk_rel_series: List[np.ndarray] = []
    for t in range(T):
        mask = valid_2d[t]
        if int(np.sum(mask)) < 4:
            per_frame_pose_rmse.append(float("nan"))
            continue
        p2 = det_2d[t, mask]
        p3 = fk_3d[t, mask, :2]
        # Center on Hips if visible, else centroid of visible joints
        if valid_2d[t, hips_idx]:
            c2 = det_2d[t, hips_idx]
            c3 = fk_3d[t, hips_idx, :2]
        else:
            c2 = np.mean(p2, axis=0)
            c3 = np.mean(p3, axis=0)
        d2 = p2 - c2
        d3 = p3 - c3
        # Match anatomical X/Y sign convention (u ~ -s * X, v ~ -s * Y) with uniform isotropic scale s > 0
        d3_img = np.column_stack([-d3[:, 0], -d3[:, 1]])
        denom = float(np.sum(d3_img ** 2))
        scale = float(np.sum(d2 * d3_img) / denom) if denom > 1e-8 else 1.0
        scale = max(scale, 1.0)
        pred_2d = c2 + scale * d3_img
        e = np.linalg.norm(pred_2d - p2, axis=1)
        pose_errs_px.extend(e.tolist())
        per_frame_pose_rmse.append(float(np.sqrt(np.mean(e ** 2))))

        # Track normalized relative limb vectors on full valid frames for Pearson r
        if int(np.sum(mask)) == len(eval_joints):
            det_rel_series.append(d2.flatten())
            fk_rel_series.append((scale * d3_img).flatten())

    pose_errs_arr = np.array(pose_errs_px, dtype=np.float64)
    pose_rmse_px = float(np.sqrt(np.mean(pose_errs_arr ** 2))) if len(pose_errs_arr) else float("nan")
    pose_mae_px = float(np.mean(pose_errs_arr)) if len(pose_errs_arr) else float("nan")
    pose_p95_px = float(np.percentile(pose_errs_arr, 95)) if len(pose_errs_arr) else float("nan")

    # Motion-transfer correlation (Pearson r across all visible limb displacement samples)
    all_det_rel, all_fk_rel = [], []
    for t in range(T):
        mask = valid_2d[t]
        if int(np.sum(mask)) < 4 or not valid_2d[t, hips_idx]:
            continue
        d2 = det_2d[t, mask] - det_2d[t, hips_idx]
        d3_img = np.column_stack([-(fk_3d[t, mask, 0] - fk_3d[t, hips_idx, 0]), -(fk_3d[t, mask, 1] - fk_3d[t, hips_idx, 1])])
        all_det_rel.append(d2.flatten())
        all_fk_rel.append(d3_img.flatten())
    if all_det_rel:
        v_det = np.concatenate(all_det_rel)
        v_fk = np.concatenate(all_fk_rel)
        motion_corr = float(np.corrcoef(v_det, v_fk)[0, 1]) if np.std(v_det) > 1e-6 and np.std(v_fk) > 1e-6 else 0.0
    else:
        motion_corr = 0.0

    # --- 2. Bone-Length Drift (Raw BlazePose 3D vs Exported glTF FK) ---
    j_idx_map = {jn: i for i, jn in enumerate(eval_joints)}
    fk_drifts_pct: Dict[str, float] = {}
    raw_drifts_pct: Dict[str, float] = {}
    for p_name, c_name in bone_edges:
        if p_name not in j_idx_map or c_name not in j_idx_map:
            continue
        pi, ci = j_idx_map[p_name], j_idx_map[c_name]
        fk_lens = np.linalg.norm(fk_3d[:, ci] - fk_3d[:, pi], axis=1)
        mean_fk = float(np.mean(fk_lens))
        fk_max_drift = float(np.max(np.abs(fk_lens - mean_fk)) / max(mean_fk, 1e-6) * 100.0)
        fk_drifts_pct[f"{p_name}->{c_name}"] = round(fk_max_drift, 4)

        raw_lens = np.linalg.norm(det_3d[:, ci] - det_3d[:, pi], axis=1)
        raw_valid = raw_lens[~np.isnan(raw_lens)]
        if len(raw_valid) > 2:
            mean_raw = float(np.mean(raw_valid))
            raw_max_drift = float(np.max(np.abs(raw_valid - mean_raw)) / max(mean_raw, 1e-6) * 100.0)
            raw_drifts_pct[f"{p_name}->{c_name}"] = round(raw_max_drift, 2)

    # --- 3. Temporal Jitter (3D Jerk & Angular Velocity) ---
    # 3rd finite difference divided by dt^3 (m/s^3)
    if T >= 4:
        fk_jerk = np.linalg.norm(np.diff(fk_3d, n=3, axis=0) / (dt ** 3), axis=2)  # (T-3, J)
        fk_jerk_per_frame = np.mean(fk_jerk, axis=1)
        fk_mean_jerk = float(np.mean(fk_jerk_per_frame))
        fk_p95_jerk = float(np.percentile(fk_jerk_per_frame, 95))
        peak_jitter_frame = int(np.argmax(fk_jerk_per_frame) + 2)

        raw_jerk = np.linalg.norm(np.diff(np.nan_to_num(det_3d), n=3, axis=0) / (dt ** 3), axis=2)
        raw_mean_jerk = float(np.mean(raw_jerk))
    else:
        fk_mean_jerk = fk_p95_jerk = raw_mean_jerk = 0.0
        peak_jitter_frame = 0

    # Mean frame-to-frame joint angular delta (deg/frame) across animated quaternion tracks
    ang_deltas_deg: List[float] = []
    for jn, q_arr in fk_data["fk_rotations_xyzw"].items():
        if len(q_arr) < 2:
            continue
        dots = np.abs(np.sum(q_arr[:-1] * q_arr[1:], axis=1))
        dots = np.clip(dots, 0.0, 1.0)
        angles = np.degrees(2.0 * np.arccos(dots))
        ang_deltas_deg.extend(angles.tolist())
    mean_ang_vel_deg_per_frame = float(np.mean(ang_deltas_deg)) if ang_deltas_deg else 0.0
    p95_ang_vel_deg_per_frame = float(np.percentile(ang_deltas_deg, 95)) if ang_deltas_deg else 0.0

    # --- 4. Foot-Sliding Measurement (Stance Phase Horizontal Slip) ---
    foot_metrics: Dict[str, Any] = {}
    all_stance_cm_per_frame: List[float] = []
    for foot_name in ("LeftFoot", "RightFoot"):
        if foot_name not in j_idx_map:
            continue
        fi = j_idx_map[foot_name]
        fpos = fk_3d[:, fi]  # (T, 3), +Y is up
        y_vals = fpos[:, 1]
        y_low_thresh = float(np.percentile(y_vals, 25))
        vy = np.abs(np.diff(y_vals) / dt)
        # Horizontal XZ displacement per frame
        xz_disp_m = np.linalg.norm(np.diff(fpos[:, [0, 2]], axis=0), axis=1)
        stance_mask = (y_vals[:-1] <= y_low_thresh + 0.04) & (vy < 0.35)
        stance_disp_cm = xz_disp_m[stance_mask] * 100.0
        stance_speed_mps = xz_disp_m[stance_mask] / dt
        if len(stance_disp_cm) > 0:
            all_stance_cm_per_frame.extend(stance_disp_cm.tolist())
            foot_metrics[foot_name] = {
                "stance_frames": int(np.sum(stance_mask)),
                "mean_slide_cm_per_frame": round(float(np.mean(stance_disp_cm)), 3),
                "max_slide_cm_per_frame": round(float(np.max(stance_disp_cm)), 3),
                "mean_slide_m_per_sec": round(float(np.mean(stance_speed_mps)), 3),
            }
        else:
            foot_metrics[foot_name] = {
                "stance_frames": 0,
                "mean_slide_cm_per_frame": 0.0,
                "max_slide_cm_per_frame": 0.0,
                "mean_slide_m_per_sec": 0.0,
            }

    # --- 4B. Root Travel Measurement (Non-Trivial Root Displacement) ---
    hips_pos = fk_3d[:, hips_idx]
    root_span_xyz = np.ptp(hips_pos, axis=0) if T > 0 else np.zeros(3)
    root_horiz_travel_m = float(np.sum(np.linalg.norm(np.diff(hips_pos[:, [0, 2]], axis=0), axis=1))) if T > 1 else 0.0
    root_total_path_m = float(np.sum(np.linalg.norm(np.diff(hips_pos, axis=0), axis=1))) if T > 1 else 0.0
    root_net_disp_m = float(np.linalg.norm(hips_pos[-1] - hips_pos[0])) if T > 1 else 0.0
    root_vertical_excursion_m = float(root_span_xyz[1])

    # --- 5. Worst-Frame Degradation Diagnostics ---
    worst_conf_frame = int(np.argmin(frame_mean_conf)) if T > 0 else 0
    finite_pose_rmse = [(i, v) for i, v in enumerate(per_frame_pose_rmse) if not math.isnan(v)]
    worst_reproj_frame, worst_reproj_val = max(finite_pose_rmse, key=lambda p: p[1]) if finite_pose_rmse else (0, 0.0)

    return {
        "frames_evaluated": T,
        "dt_sec": round(dt, 5),
        "detection_confidence": {
            "mean": round(float(np.mean(frame_mean_conf)), 4),
            "min": round(float(np.min(frame_mean_conf)), 4),
            "max": round(float(np.max(frame_mean_conf)), 4),
            "frames_below_0_45": len(low_conf_frames),
            "pct_frames_tracked_ge_0_45": round(100.0 * (T - len(low_conf_frames)) / max(T, 1), 2),
        },
        "reprojection_2d": {
            "frame_size_px": [frame_width, frame_height],
            "pose_aligned_rmse_px": round(pose_rmse_px, 2),
            "pose_aligned_mae_px": round(pose_mae_px, 2),
            "pose_aligned_p95_px": round(pose_p95_px, 2),
            "pose_aligned_rmse_pct_height": round(100.0 * pose_rmse_px / max(frame_height, 1), 2),
            "global_camera_rmse_px": round(global_rmse_px, 2),
            "global_camera_mae_px": round(global_mae_px, 2),
            "global_camera_p95_px": round(global_p95_px, 2),
            "global_camera_rmse_pct_height": round(100.0 * global_rmse_px / max(frame_height, 1), 2),
            "mp4_to_rig_motion_pearson_r": round(motion_corr, 4),
        },
        "bone_length_drift": {
            "exported_fk_max_drift_pct": round(max(fk_drifts_pct.values()) if fk_drifts_pct else 0.0, 4),
            "exported_fk_mean_drift_pct": round(float(np.mean(list(fk_drifts_pct.values()))) if fk_drifts_pct else 0.0, 4),
            "raw_blazepose_max_drift_pct": round(max(raw_drifts_pct.values()) if raw_drifts_pct else 0.0, 2),
            "raw_blazepose_mean_drift_pct": round(float(np.mean(list(raw_drifts_pct.values()))) if raw_drifts_pct else 0.0, 2),
            "per_bone_fk_drift_pct": fk_drifts_pct,
        },
        "temporal_jitter": {
            "exported_fk_mean_jerk_m_s3": round(fk_mean_jerk, 2),
            "exported_fk_p95_jerk_m_s3": round(fk_p95_jerk, 2),
            "raw_blazepose_mean_jerk_m_s3": round(raw_mean_jerk, 2),
            "jerk_reduction_pct": round(100.0 * (1.0 - fk_mean_jerk / max(raw_mean_jerk, 1e-6)), 1) if raw_mean_jerk > 0 else 0.0,
            "mean_joint_angular_vel_deg_per_frame": round(mean_ang_vel_deg_per_frame, 3),
            "p95_joint_angular_vel_deg_per_frame": round(p95_ang_vel_deg_per_frame, 3),
        },
        "foot_sliding": {
            "combined_mean_cm_per_frame": round(float(np.mean(all_stance_cm_per_frame)), 3) if all_stance_cm_per_frame else 0.0,
            "combined_max_cm_per_frame": round(float(np.max(all_stance_cm_per_frame)), 3) if all_stance_cm_per_frame else 0.0,
            "per_foot": foot_metrics,
        },
        "root_travel": {
            "span_xyz_m": [round(float(v), 4) for v in root_span_xyz],
            "horizontal_path_length_m": round(root_horiz_travel_m, 4),
            "total_3d_path_length_m": round(root_total_path_m, 4),
            "net_start_end_displacement_m": round(root_net_disp_m, 4),
            "vertical_excursion_m": round(root_vertical_excursion_m, 4),
        },
        "degradation_diagnostics": {
            "lowest_confidence_frame": worst_conf_frame,
            "lowest_confidence_timestamp_sec": round(float(timestamps[worst_conf_frame]), 3) if T > 0 else 0.0,
            "lowest_confidence_value": round(float(frame_mean_conf[worst_conf_frame]), 4) if T > 0 else 0.0,
            "worst_reprojection_frame": int(worst_reproj_frame),
            "worst_reprojection_timestamp_sec": round(float(timestamps[worst_reproj_frame]), 3) if T > 0 else 0.0,
            "worst_reprojection_rmse_px": round(float(worst_reproj_val), 2),
            "peak_jitter_frame": peak_jitter_frame,
            "peak_jitter_timestamp_sec": round(float(timestamps[min(peak_jitter_frame, T - 1)]), 3) if T > 0 else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# Per-Clip Export Verification (Khronos glTF-Validator + Headless Blender)
# ---------------------------------------------------------------------------

BLENDER_CLIP_AUDIT = r"""
import json, math, sys
from pathlib import Path
import bpy

blend_path = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
fbx_path = Path(sys.argv[sys.argv.index("--") + 2]).resolve()
out_json = Path(sys.argv[sys.argv.index("--") + 3]).resolve()

def pose_sig(arm, f):
    bpy.context.scene.frame_set(f)
    bpy.context.view_layer.update()
    return {pb.name: [pb.matrix[r][c] for r in range(4) for c in range(4)] for pb in arm.pose.bones}

def delta(a, b):
    return math.sqrt(sum((x - y) ** 2 for k in a for x, y in zip(a[k], b[k])))

# 1. Audit .blend
bpy.ops.wm.open_mainfile(filepath=str(blend_path))
sc = bpy.context.scene
saved_fps = int(sc.render.fps)
arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
act = arm.animation_data.action if (arm and arm.animation_data) else None
f0, f1 = sc.frame_start, sc.frame_end
mid = max(f0 + 1, (f0 + f1) // 2)
blend_res = {
    "objects": [o.name for o in bpy.data.objects],
    "cube_count": sum(1 for o in bpy.data.objects if "cube" in o.name.lower()),
    "bone_count": len(arm.data.bones) if arm else 0,
    "frame_range": [f0, f1],
    "fps": saved_fps,
    "action_range": [round(float(act.frame_range[0]), 2), round(float(act.frame_range[1]), 2)] if act else None,
    "motion_delta_start_mid": round(delta(pose_sig(arm, f0), pose_sig(arm, mid)), 4) if arm else 0.0,
    "motion_delta_mid_end": round(delta(pose_sig(arm, mid), pose_sig(arm, f1)), 4) if arm else 0.0,
}

# 2. Audit .fbx in clean empty scene
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = saved_fps
bpy.ops.import_scene.fbx(filepath=str(fbx_path), anim_offset=0.0)
arm2 = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
act2 = arm2.animation_data.action if (arm2 and arm2.animation_data) else None
af0 = int(round(act2.frame_range[0])) if act2 else 1
af1 = int(round(act2.frame_range[1])) if act2 else 1
amid = max(af0 + 1, (af0 + af1) // 2)
fbx_res = {
    "objects": [o.name for o in bpy.data.objects],
    "cube_count": sum(1 for o in bpy.data.objects if "cube" in o.name.lower()),
    "bone_count": len(arm2.data.bones) if arm2 else 0,
    "action_range_offset0": [round(float(act2.frame_range[0]), 2), round(float(act2.frame_range[1]), 2)] if act2 else None,
    "motion_delta_start_mid": round(delta(pose_sig(arm2, af0), pose_sig(arm2, amid)), 4) if arm2 else 0.0,
    "motion_delta_mid_end": round(delta(pose_sig(arm2, amid), pose_sig(arm2, af1)), 4) if arm2 else 0.0,
}

out_json.write_text(json.dumps({"blend": blend_res, "fbx": fbx_res}, indent=2), encoding="utf-8")
"""


def run_clip_benchmark(
    clip_spec: Dict[str, Any],
    out_root: Path,
    target_fps: int,
    blender_bin: Optional[Path],
) -> Dict[str, Any]:
    clip_id = clip_spec["clip_id"]
    video_path = PROJECT_ROOT / clip_spec["file"]
    clip_dir = out_root / clip_id
    clip_dir.mkdir(parents=True, exist_ok=True)

    reconstruct_cmd = (
        f"python main.py reconstruct {clip_spec['file']} --morphology human "
        f"--fps {target_fps} --output-dir {out_root.relative_to(PROJECT_ROOT).as_posix()}/{clip_id} "
        f"--formats gltf,bvh,blender"
    )

    t0 = time.time()
    context = ExecutionContext(
        input_path=str(video_path),
        output_dir=str(clip_dir),
        morphology_name="human",
        target_fps=target_fps,
        skinning_method="heat_diffusion",
    )
    # Run VideoIngestion + PoseEstimation first to capture raw unsmoothed BlazePose 2D/3D detections
    pre_pipeline = Pipeline(f"BenchmarkPre_{clip_id}")
    pre_pipeline.add_stage(VideoIngestionStage())
    pre_pipeline.add_stage(PoseEstimationStage(prefer_onnx=True))
    context = pre_pipeline.execute(context)
    raw_poses = list(context.pose_sequence)

    # Run MotionProcessing -> Skeleton -> Animation -> Retargeting -> Export (gltf, bvh)
    post_pipeline = Pipeline(f"BenchmarkPost_{clip_id}")
    post_pipeline.add_stage(MotionProcessingStage())
    post_pipeline.add_stage(SkeletonReconstructionStage())
    post_pipeline.add_stage(AnimationGenerationStage())
    post_pipeline.add_stage(RetargetingStage())
    post_pipeline.add_stage(AssetExportStage(formats=["gltf", "bvh"]))
    result = post_pipeline.execute(context)
    elapsed_sec = round(time.time() - t0, 2)

    # Rename/standardize outputs inside clip_dir for clean reproducible paths
    gltf_src = Path(result.exported_assets["gltf"])
    bvh_src = Path(result.exported_assets["bvh"])
    rig_json_src = Path(str(gltf_src).replace(".gltf", "_rig_data.json"))
    anim_json_src = Path(str(gltf_src).replace(".gltf", "_anim_data.json"))

    gltf_out = clip_dir / f"{clip_id}.gltf"
    bvh_out = clip_dir / f"{clip_id}.bvh"
    rig_json_out = clip_dir / f"{clip_id}_rig_data.json"
    anim_json_out = clip_dir / f"{clip_id}_anim_data.json"
    blend_out = clip_dir / f"{clip_id}.blend"
    fbx_out = clip_dir / f"{clip_id}.fbx"

    gltf_src.replace(gltf_out)
    bvh_src.replace(bvh_out)
    if rig_json_src.exists():
        rig_json_src.replace(rig_json_out)
    else:
        rig_json_out.write_text(json.dumps(result.skeleton.to_dict(), indent=2), encoding="utf-8")
    if anim_json_src.exists():
        anim_json_src.replace(anim_json_out)
    else:
        anim = result.animation
        anim_json_out.write_text(
            json.dumps({
                "name": anim.name,
                "fps": float(anim.fps),
                "timestamps": [float(x) for x in anim.timestamps],
                "root_joint_name": str(anim.root_joint_name),
                "root_translations": [[float(v) for v in r] for r in anim.root_translations],
                "rotations": {k: [[float(v) for v in r] for r in arr] for k, arr in anim.rotations.items()},
            }, indent=2),
            encoding="utf-8",
        )

    # Clean up duplicate canonical files created by AssetExportStage
    for extra in clip_dir.glob("reconstruction_*"):
        extra.unlink(missing_ok=True)

    # Save raw detected 2D/3D video keypoints for full independent reproducibility
    kp_dump = []
    for pf in raw_poses:
        kp_dump.append({
            "frame_index": pf.frame_index,
            "timestamp_sec": round(float(pf.timestamp_sec), 5),
            "mean_confidence": round(float(pf.mean_confidence()), 4),
            "joints": {
                jn: {
                    "x": round(j.x, 4),
                    "y": round(j.y, 4),
                    "z": round(j.z, 4),
                    "screen_x": j.screen_x,
                    "screen_y": j.screen_y,
                    "confidence": j.confidence,
                }
                for jn, j in pf.joints.items()
                if jn in result.skeleton.joints
            },
        })
    (clip_dir / f"{clip_id}_detected_keypoints.json").write_text(json.dumps(kp_dump, indent=2), encoding="utf-8")

    # Compile .blend and .fbx via headless Blender automate_rig.py
    blender_cmd_str = ""
    if blender_bin and blender_bin.exists():
        auto_script = PROJECT_ROOT / "blender" / "automate_rig.py"
        b_cmd = [
            str(blender_bin), "--background", "--python", str(auto_script), "--",
            "--mesh", str(gltf_out),
            "--rig", str(rig_json_out),
            "--anim", str(anim_json_out),
            "--output", str(blend_out),
            "--export-fbx", str(fbx_out),
        ]
        blender_cmd_str = (
            f"blender --background --python blender/automate_rig.py -- "
            f"--mesh {gltf_out.relative_to(PROJECT_ROOT).as_posix()} "
            f"--rig {rig_json_out.relative_to(PROJECT_ROOT).as_posix()} "
            f"--anim {anim_json_out.relative_to(PROJECT_ROOT).as_posix()} "
            f"--output {blend_out.relative_to(PROJECT_ROOT).as_posix()} "
            f"--export-fbx {fbx_out.relative_to(PROJECT_ROOT).as_posix()}"
        )
        proc = subprocess.run(b_cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Blender baking failed for {clip_id}: {proc.stderr[-500:]}")

    # Evaluate FK directly from exported glTF on disk & compute fidelity metrics against RAW detected keypoints
    fk_data = evaluate_gltf_fk(gltf_out)
    fw, fh = clip_spec["resolution"]
    metrics = compute_motion_fidelity_metrics(
        pose_sequence=raw_poses,
        fk_data=fk_data,
        frame_width=fw,
        frame_height=fh,
        fps=float(result.animation.fps),
    )

    # Validate glTF via official Khronos glTF-Validator + strict math validator
    failures: List[str] = []
    khronos_report_path = clip_dir / "gltf_validation_report.json"
    validator_mjs = PROJECT_ROOT / "tools" / "gltf-validator" / "validate.mjs"
    k_doc: Dict[str, Any] = {}
    k_issues: Dict[str, int] = {"numErrors": -1, "numWarnings": -1, "numInfos": -1, "numHints": -1}
    if not validator_mjs.exists():
        failures.append(f"Khronos validator script missing: {validator_mjs}")
    else:
        k_proc = subprocess.run(
            ["node", str(validator_mjs), str(gltf_out), "--report", str(khronos_report_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if k_proc.returncode != 0:
            failures.append(
                f"Khronos glTF-Validator exited with non-zero code {k_proc.returncode}: "
                f"{(k_proc.stderr or k_proc.stdout or '').strip()[:300]}"
            )
        if not khronos_report_path.exists():
            failures.append("Khronos glTF-Validator did not generate gltf_validation_report.json")
        else:
            k_doc = json.loads(khronos_report_path.read_text(encoding="utf-8"))
            k_issues = k_doc.get("issues", k_issues)
            if k_issues.get("numErrors", 1) != 0 or k_issues.get("numWarnings", 1) != 0:
                failures.append(
                    f"Khronos validator: {k_issues.get('numErrors')} errors, {k_issues.get('numWarnings')} warnings"
                )

    strict_res = validate_gltf_strict(gltf_out, check_ibms=True)
    if not strict_res.is_valid or len(strict_res.warnings) != 0:
        failures.append(f"Strict glTF math: errors={strict_res.errors}, warnings={strict_res.warnings}")

    # Require Blender to be available and both .blend & .fbx audits to run and pass
    blender_audit: Dict[str, Any] = {}
    if not blender_bin or not blender_bin.exists():
        failures.append("Blender executable is unavailable; .blend and .fbx compilation/audit is required.")
    elif not blend_out.exists() or not fbx_out.exists():
        failures.append("Expected .blend or .fbx export is missing after Blender bake.")
    else:
        tmp_script = clip_dir / "_audit.py"
        tmp_out = clip_dir / "_audit.json"
        tmp_script.write_text(BLENDER_CLIP_AUDIT, encoding="utf-8")
        proc = subprocess.run(
            [str(blender_bin), "--background", "--python", str(tmp_script), "--", str(blend_out), str(fbx_out), str(tmp_out)],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0 or not tmp_out.exists():
            failures.append(
                f"Blender .blend/.fbx audit failed (rc={proc.returncode}): {(proc.stderr or proc.stdout or '').strip()[-300:]}"
            )
        else:
            blender_audit = json.loads(tmp_out.read_text(encoding="utf-8"))
        tmp_script.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)

    if not blender_audit or "blend" not in blender_audit or "fbx" not in blender_audit:
        if not any("Blender" in f for f in failures):
            failures.append("Blender .blend/.fbx audit did not produce valid results.")
    else:
        if blender_audit["blend"]["cube_count"] != 0 or blender_audit["fbx"]["cube_count"] != 0:
            failures.append("Stray Cube detected in .blend or .fbx")
        if blender_audit["blend"]["motion_delta_start_mid"] <= 1e-3 or blender_audit["blend"]["motion_delta_mid_end"] <= 1e-3:
            failures.append("Frozen motion detected in .blend")
        if blender_audit["fbx"]["motion_delta_start_mid"] <= 1e-3 or blender_audit["fbx"]["motion_delta_mid_end"] <= 1e-3:
            failures.append("Frozen motion detected in .fbx")

    # Explicit quantitative motion-quality acceptance thresholds
    thresholds = {
        "min_blazepose_agreement_pearson_r": 0.75,
        "max_pose_aligned_rmse_pct_height": 8.5,
        "max_fk_bone_length_drift_pct": 0.05,
        "max_stance_foot_slide_mean_cm_per_frame": 3.0 if clip_id != "clip3_fast_occlusion" else 6.0,
        "min_root_3d_path_length_m": 0.08 if clip_id == "clip1_clear_walk" else 0.35,
        "min_mean_detection_confidence": 0.72,
        "max_low_confidence_frame_pct": 15.0,
    }
    low_conf_pct = 100.0 - float(metrics["detection_confidence"]["pct_frames_tracked_ge_0_45"])
    if metrics["detection_confidence"]["mean"] < thresholds["min_mean_detection_confidence"]:
        failures.append(
            f"Mean detection confidence {metrics['detection_confidence']['mean']:.3f} < "
            f"{thresholds['min_mean_detection_confidence']} (heavy occlusion/tracking loss)"
        )
    if low_conf_pct > thresholds["max_low_confidence_frame_pct"]:
        failures.append(
            f"Low-confidence (<0.45) frame share {low_conf_pct:.1f}% > "
            f"{thresholds['max_low_confidence_frame_pct']}%"
        )
    if metrics["reprojection_2d"]["mp4_to_rig_motion_pearson_r"] < thresholds["min_blazepose_agreement_pearson_r"]:
        failures.append(
            f"Low MP4-to-rig motion correlation r={metrics['reprojection_2d']['mp4_to_rig_motion_pearson_r']} "
            f"(< {thresholds['min_blazepose_agreement_pearson_r']})"
        )
    if metrics["reprojection_2d"]["pose_aligned_rmse_pct_height"] > thresholds["max_pose_aligned_rmse_pct_height"]:
        failures.append(
            f"2D pose RMSE {metrics['reprojection_2d']['pose_aligned_rmse_pct_height']}%H exceeds "
            f"{thresholds['max_pose_aligned_rmse_pct_height']}%H"
        )
    if metrics["bone_length_drift"]["exported_fk_max_drift_pct"] > thresholds["max_fk_bone_length_drift_pct"]:
        failures.append(
            f"FK bone length drift {metrics['bone_length_drift']['exported_fk_max_drift_pct']}% exceeds "
            f"{thresholds['max_fk_bone_length_drift_pct']}%"
        )
    if metrics["foot_sliding"]["combined_mean_cm_per_frame"] > thresholds["max_stance_foot_slide_mean_cm_per_frame"]:
        failures.append(
            f"Mean stance foot slide {metrics['foot_sliding']['combined_mean_cm_per_frame']} cm/f exceeds "
            f"{thresholds['max_stance_foot_slide_mean_cm_per_frame']} cm/f"
        )
    if metrics["root_travel"]["total_3d_path_length_m"] < thresholds["min_root_3d_path_length_m"]:
        failures.append(
            f"Root travel {metrics['root_travel']['total_3d_path_length_m']}m below minimum "
            f"{thresholds['min_root_3d_path_length_m']}m"
        )

    metrics["acceptance_thresholds"] = thresholds
    # Explicitly label metric scope per M1 review feedback
    metrics["metric_scope"] = (
        "Agreement between exported FK rig and BlazePose detections from the same pipeline "
        "(not independent motion-capture ground-truth accuracy)."
    )

    clip_report = {
        "clip_id": clip_id,
        "category": clip_spec["category"],
        "verification_status": "PASSED" if not failures else "FAILED",
        "failures": failures,
        "commands": {
            "reconstruct": reconstruct_cmd,
            "blender_bake": blender_cmd_str,
        },
        "runtime_sec": elapsed_sec,
        "input_provenance": clip_spec,
        "exported_files": [p.name for p in sorted(clip_dir.iterdir()) if p.is_file() and not p.name.startswith("_")],
        "khronos_gltf_validator": {
            "validator_version": k_doc.get("validatorVersion"),
            "errors": k_issues["numErrors"],
            "warnings": k_issues["numWarnings"],
            "infos": k_issues["numInfos"],
            "hints": k_issues["numHints"],
        },
        "strict_gltf_math": {
            "valid": strict_res.is_valid,
            "errors": strict_res.errors,
            "warnings": strict_res.warnings,
            "stats": strict_res.stats,
        },
        "blender_and_fbx_audit": blender_audit,
        "motion_fidelity": metrics,
        "_fk_root_and_limbs_signature": np.mean(np.stack([fk_data["fk_positions"][j] for j in ("LeftHand", "RightHand", "LeftFoot", "RightFoot") if j in fk_data["fk_positions"]], axis=0), axis=0).tolist(),
    }

    # Save per-clip report without private internal signature
    public_clip_report = {k: v for k, v in clip_report.items() if not k.startswith("_")}
    (clip_dir / "verification_report.json").write_text(json.dumps(public_clip_report, indent=2), encoding="utf-8")
    return clip_report


def collect_environment_info(blender_bin: Optional[Path]) -> Dict[str, Any]:
    import onnxruntime as ort
    import scipy

    model_path = PROJECT_ROOT / "data" / "models" / "pose_estimation_mediapipe_2023mar.onnx"
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest() if model_path.exists() else None
    blender_ver = None
    if blender_bin and blender_bin.exists():
        p = subprocess.run([str(blender_bin), "--version"], capture_output=True, text=True, check=False)
        blender_ver = p.stdout.splitlines()[0].strip() if p.stdout else None
    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "onnxruntime": ort.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "blender": blender_ver,
        "pose_model": {
            "file": "data/models/pose_estimation_mediapipe_2023mar.onnx",
            "license": "Apache 2.0 (Google MediaPipe / OpenCV Zoo)",
            "sha256": model_sha,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Milestone 1 MP4-to-rig motion fidelity benchmark.")
    parser.add_argument("--manifest", default="data/benchmarks/manifest.json", help="Input clips manifest JSON")
    parser.add_argument("--output-dir", default="outputs/benchmark_m1", help="Benchmark output directory")
    parser.add_argument("--fps", type=int, default=15, help="Processing FPS (default: 15)")
    args = parser.parse_args()

    manifest_path = PROJECT_ROOT / args.manifest
    out_root = PROJECT_ROOT / args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)
    clips = json.loads(manifest_path.read_text(encoding="utf-8"))

    settings = get_settings()
    blender_bin = Path(settings.blender_executable) if settings.blender_executable else None
    env_info = collect_environment_info(blender_bin)

    results = []
    for clip in clips:
        print(f"\n>>> Benchmarking {clip['clip_id']} ({clip['category']}) ...")
        res = run_clip_benchmark(clip, out_root, args.fps, blender_bin)
        results.append(res)
        mf = res["motion_fidelity"]
        print(
            f"    Status={res['verification_status']} | "
            f"Conf={mf['detection_confidence']['mean']:.3f} | "
            f"2D Pose RMSE={mf['reprojection_2d']['pose_aligned_rmse_px']:.1f}px "
            f"({mf['reprojection_2d']['pose_aligned_rmse_pct_height']:.1f}%H) | "
            f"r={mf['reprojection_2d']['mp4_to_rig_motion_pearson_r']:.3f} | "
            f"FK Drift={mf['bone_length_drift']['exported_fk_max_drift_pct']:.3f}% "
            f"(raw {mf['bone_length_drift']['raw_blazepose_max_drift_pct']:.1f}%) | "
            f"Jerk={mf['temporal_jitter']['exported_fk_mean_jerk_m_s3']:.1f} m/s^3 | "
            f"FootSlide={mf['foot_sliding']['combined_mean_cm_per_frame']:.2f} cm/f"
        )

    # Cross-clip motion divergence check (proves each MP4 produces distinct motion, not canned/shared tracks)
    cross_clip_diff: Dict[str, float] = {}
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            a = np.array(results[i]["_fk_root_and_limbs_signature"])
            b = np.array(results[j]["_fk_root_and_limbs_signature"])
            L = min(len(a), len(b))
            rmsd = float(np.sqrt(np.mean(np.sum((a[:L] - b[:L]) ** 2, axis=1))))
            cross_clip_diff[f"{results[i]['clip_id']}_vs_{results[j]['clip_id']}_rmsd_m"] = round(rmsd, 4)

    clean_clips = [r for r in results if r["category"] != "fast_occlusion"]
    occlusion_clips = [r for r in results if r["category"] == "fast_occlusion"]
    clean_passed = bool(clean_clips) and all(r["verification_status"] == "PASSED" for r in clean_clips)
    occlusion_passed = all(r["verification_status"] == "PASSED" for r in occlusion_clips)
    if clean_passed and occlusion_passed:
        overall_status = "PASSED"
    elif clean_passed:
        overall_status = "PARTIAL_OCCLUSION_FAILURE"
    else:
        overall_status = "FAILED"

    summary = {
        "benchmark": "Milestone 1 — MP4-to-Rig Motion Fidelity Benchmark",
        "metric_scope": (
            "Agreement between exported FK rig and BlazePose detections from the same pipeline "
            "(not independent motion-capture ground-truth accuracy)."
        ),
        "command": f"python scripts/benchmark_motion_fidelity.py --fps {args.fps} --output-dir {args.output_dir}",
        "environment": env_info,
        "overall_status": overall_status,
        "clean_and_dynamic_clips_status": "PASSED" if clean_passed else "FAILED",
        "occlusion_stress_status": "PASSED" if occlusion_passed else "FAILED",
        "cross_clip_motion_divergence": cross_clip_diff,
        "clips": [{k: v for k, v in r.items() if not k.startswith("_")} for r in results],
    }
    (out_root / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f" MILESTONE 1 BENCHMARK OVERALL STATUS: {summary['overall_status']}")
    print(f"   Clean/Dynamic Clips Status : {summary['clean_and_dynamic_clips_status']}")
    print(f"   Occlusion Stress Status    : {summary['occlusion_stress_status']}")
    print(f" Cross-clip FK divergence (m): {cross_clip_diff}")
    print(f" Summary saved to: {out_root / 'benchmark_summary.json'}")
    print("=" * 72)
    return 0 if clean_passed else 1


if __name__ == "__main__":
    sys.exit(main())
