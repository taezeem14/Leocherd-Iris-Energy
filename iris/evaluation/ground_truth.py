"""
Independent Ground-Truth Motion & Keypoint Evaluation (`iris.evaluation.ground_truth`).

Computes transparent, un-weighted physical & keypoint error metrics strictly against
independent ground-truth annotations (human-labeled datasets or calibrated mocap) and
exported 3D glTF FK trajectories:
  - Per-joint 2D pixel error, bbox-normalized error (NME), PCK@0.05, PCK@0.10
  - Per-frame mean/p95 error, worst frames, tracking-failure counts, and occlusion counts
  - 3D FK stance foot / hoof sliding (cm/frame) and root travel (m) directly from glTF FK
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def evaluate_keypoints_against_gt(
    gt_frames: Sequence[Dict[str, Tuple[float, float, int]]],
    pred_frames: Sequence[Dict[str, Tuple[float, float, float]]],
    norm_scales: Sequence[float],
    joint_names: Sequence[str],
    pred_conf_threshold: float = 0.2,
    frame_ids: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """
    Compares predicted 2D keypoints `(x, y, conf)` against independent ground-truth 2D
    keypoints `(x, y, visibility_flag)` where `visibility_flag > 0` means annotated
    (`1` = occluded-but-labeled, `2` = visible).

    Returns exact per-joint metrics, per-frame error traces, tracking failures, and
    occlusion breakdowns.
    """
    n_frames = min(len(gt_frames), len(pred_frames), len(norm_scales))
    per_joint_px: Dict[str, List[float]] = {j: [] for j in joint_names}
    per_joint_norm: Dict[str, List[float]] = {j: [] for j in joint_names}
    per_joint_vis_count: Dict[str, int] = {j: 0 for j in joint_names}
    per_joint_occ_gt_count: Dict[str, int] = {j: 0 for j in joint_names}
    per_joint_missed_count: Dict[str, int] = {j: 0 for j in joint_names}

    per_frame_summary: List[Dict[str, Any]] = []
    tracking_failure_frames: List[Any] = []
    occluded_gt_errors_norm: List[float] = []
    visible_gt_errors_norm: List[float] = []

    for i in range(n_frames):
        fid = frame_ids[i] if frame_ids is not None and i < len(frame_ids) else i
        gt_m = gt_frames[i]
        pr_m = pred_frames[i]
        scale = max(float(norm_scales[i]), 1.0)

        f_px: List[float] = []
        f_norm: List[float] = []
        f_occ_gt = 0
        f_missed = 0
        f_eval = 0

        for j in joint_names:
            g = gt_m.get(j)
            if g is None or int(g[2]) <= 0:
                continue
            gx, gy, gvis = float(g[0]), float(g[1]), int(g[2])
            per_joint_vis_count[j] += 1
            if gvis == 1:
                per_joint_occ_gt_count[j] += 1
                f_occ_gt += 1

            p = pr_m.get(j)
            if p is None or float(p[2]) < pred_conf_threshold or not (math.isfinite(p[0]) and math.isfinite(p[1])):
                per_joint_missed_count[j] += 1
                f_missed += 1
                continue

            err_px = math.hypot(float(p[0]) - gx, float(p[1]) - gy)
            err_norm = err_px / scale
            per_joint_px[j].append(err_px)
            per_joint_norm[j].append(err_norm)
            f_px.append(err_px)
            f_norm.append(err_norm)
            f_eval += 1
            if gvis == 1:
                occluded_gt_errors_norm.append(err_norm)
            else:
                visible_gt_errors_norm.append(err_norm)

        total_gt_j = f_eval + f_missed
        is_tracking_failure = bool(total_gt_j > 0 and (f_eval == 0 or (f_eval / total_gt_j) < 0.5))
        if is_tracking_failure:
            tracking_failure_frames.append(fid)

        per_frame_summary.append({
            "frame_id": fid,
            "norm_scale_px": round(scale, 2),
            "gt_labeled_joints": total_gt_j,
            "evaluated_joints": f_eval,
            "missed_or_low_conf_joints": f_missed,
            "gt_occluded_joints": f_occ_gt,
            "tracking_failure": is_tracking_failure,
            "mean_err_px": round(float(np.mean(f_px)), 2) if f_px else None,
            "mean_nme": round(float(np.mean(f_norm)), 4) if f_norm else None,
            "pck_at_0_10": round(float(np.mean([e <= 0.10 for e in f_norm])), 4) if f_norm else 0.0,
        })

    all_px = [e for lst in per_joint_px.values() for e in lst]
    all_norm = [e for lst in per_joint_norm.values() for e in lst]
    total_labeled = sum(per_joint_vis_count.values())
    total_missed = sum(per_joint_missed_count.values())

    per_joint_report: Dict[str, Any] = {}
    for j in joint_names:
        epx = per_joint_px[j]
        enm = per_joint_norm[j]
        per_joint_report[j] = {
            "gt_labeled_count": per_joint_vis_count[j],
            "gt_occluded_count": per_joint_occ_gt_count[j],
            "evaluated_count": len(enm),
            "missed_or_low_conf_count": per_joint_missed_count[j],
            "mean_err_px": round(float(np.mean(epx)), 2) if epx else None,
            "median_err_px": round(float(np.median(epx)), 2) if epx else None,
            "mean_nme": round(float(np.mean(enm)), 4) if enm else None,
            "pck_at_0_05": round(float(np.mean([e <= 0.05 for e in enm])), 4) if enm else None,
            "pck_at_0_10": round(float(np.mean([e <= 0.10 for e in enm])), 4) if enm else None,
        }

    # Sort worst frames by mean_nme descending (with tracking failures first)
    worst_frames = sorted(
        per_frame_summary,
        key=lambda r: (1 if r["tracking_failure"] else 0, r["mean_nme"] if r["mean_nme"] is not None else 999.0),
        reverse=True,
    )[:10]

    valid_frame_nmes = [r["mean_nme"] for r in per_frame_summary if r["mean_nme"] is not None]
    return {
        "n_frames_or_samples": n_frames,
        "total_gt_labeled_keypoints": total_labeled,
        "total_evaluated_keypoints": len(all_norm),
        "total_missed_or_low_conf_keypoints": total_missed,
        "keypoint_recall": round(len(all_norm) / max(1, total_labeled), 4),
        "tracking_failure_frame_count": len(tracking_failure_frames),
        "tracking_failure_rate": round(len(tracking_failure_frames) / max(1, n_frames), 4),
        "overall": {
            "mean_err_px": round(float(np.mean(all_px)), 2) if all_px else None,
            "median_err_px": round(float(np.median(all_px)), 2) if all_px else None,
            "p95_err_px": round(float(np.percentile(all_px, 95)), 2) if all_px else None,
            "mean_nme": round(float(np.mean(all_norm)), 4) if all_norm else None,
            "median_nme": round(float(np.median(all_norm)), 4) if all_norm else None,
            "p95_nme": round(float(np.percentile(all_norm, 95)), 4) if all_norm else None,
            "pck_at_0_05": round(float(np.mean([e <= 0.05 for e in all_norm])), 4) if all_norm else 0.0,
            "pck_at_0_10": round(float(np.mean([e <= 0.10 for e in all_norm])), 4) if all_norm else 0.0,
            "pck_at_0_10_strict_incl_missed": round(
                sum(1 for e in all_norm if e <= 0.10) / max(1, total_labeled), 4
            ),
        },
        "occlusion_split": {
            "visible_gt_count": len(visible_gt_errors_norm),
            "visible_gt_pck_0_10": round(float(np.mean([e <= 0.10 for e in visible_gt_errors_norm])), 4)
            if visible_gt_errors_norm
            else None,
            "occluded_gt_count": len(occluded_gt_errors_norm),
            "occluded_gt_pck_0_10": round(float(np.mean([e <= 0.10 for e in occluded_gt_errors_norm])), 4)
            if occluded_gt_errors_norm
            else None,
        },
        "frame_error_distribution": {
            "mean_frame_nme": round(float(np.mean(valid_frame_nmes)), 4) if valid_frame_nmes else None,
            "p95_frame_nme": round(float(np.percentile(valid_frame_nmes, 95)), 4) if valid_frame_nmes else None,
            "worst_10_frames": worst_frames,
        },
        "per_joint": per_joint_report,
        "per_frame": per_frame_summary,
    }


def compute_fk_foot_sliding_cm(
    fk_positions: Dict[str, np.ndarray],
    foot_joints: Sequence[str],
    ground_contact_margin_m: float = 0.05,
    root_joint: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Computes 3D FK stance foot / hoof sliding in centimeters per frame directly from
    exported glTF world-space FK positions (Y-up coordinate system).

    A frame `t` is treated as ground-contact stance for a foot joint when its vertical
    coordinate `y[t]` is within `ground_contact_margin_m` of that foot's minimum vertical
    elevation across the clip. Horizontal XZ displacement between consecutive stance
    frames is reported as foot/hoof sliding (`cm/frame`).
    """
    per_foot: Dict[str, Any] = {}
    all_slides_cm: List[float] = []

    for jn in foot_joints:
        if jn not in fk_positions:
            continue
        pos = np.asarray(fk_positions[jn], dtype=np.float64)
        if len(pos) < 2:
            continue
        y_min = float(np.min(pos[:, 1]))
        in_stance = pos[:, 1] <= (y_min + ground_contact_margin_m)
        both_stance = in_stance[:-1] & in_stance[1:]
        xz_step_cm = np.linalg.norm(pos[1:, [0, 2]] - pos[:-1, [0, 2]], axis=1) * 100.0
        stance_slides = xz_step_cm[both_stance]
        all_slides_cm.extend(stance_slides.tolist())
        per_foot[jn] = {
            "stance_frame_pairs": int(np.sum(both_stance)),
            "total_frame_pairs": int(len(xz_step_cm)),
            "mean_slide_cm_per_frame": round(float(np.mean(stance_slides)), 3) if len(stance_slides) else 0.0,
            "max_slide_cm_per_frame": round(float(np.max(stance_slides)), 3) if len(stance_slides) else 0.0,
            "p95_slide_cm_per_frame": round(float(np.percentile(stance_slides, 95)), 3) if len(stance_slides) else 0.0,
            "vertical_lift_range_cm": round(float(np.ptp(pos[:, 1]) * 100.0), 2),
        }

    root_travel_m = 0.0
    root_xz_path_m = 0.0
    if root_joint and root_joint in fk_positions and len(fk_positions[root_joint]) >= 2:
        rp = np.asarray(fk_positions[root_joint], dtype=np.float64)
        root_travel_m = float(np.linalg.norm(rp[-1] - rp[0]))
        root_xz_path_m = float(np.sum(np.linalg.norm(np.diff(rp[:, [0, 2]], axis=0), axis=1)))

    return {
        "ground_contact_margin_m": float(ground_contact_margin_m),
        "mean_stance_slide_cm_per_frame": round(float(np.mean(all_slides_cm)), 3) if all_slides_cm else 0.0,
        "max_stance_slide_cm_per_frame": round(float(np.max(all_slides_cm)), 3) if all_slides_cm else 0.0,
        "p95_stance_slide_cm_per_frame": round(float(np.percentile(all_slides_cm, 95)), 3) if all_slides_cm else 0.0,
        "total_stance_pairs": len(all_slides_cm),
        "root_net_displacement_m": round(root_travel_m, 4),
        "root_cumulative_xz_path_m": round(root_xz_path_m, 4),
        "per_foot": per_foot,
    }
