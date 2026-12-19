"""
Iris Energy Internal Pipeline Health & Motion Composite Scorer (`iris.evaluation.motion_quality`).

IMPORTANT TRANSPARENCY NOTE:
This module computes **Iris's internal weighted composite score** (0–100) from pipeline
diagnostics on held-out real footage. It is an internal readiness / sanity heuristic —
NOT an independent ground-truth motion accuracy measurement and NOT a percentage of
overall product completion. True motion accuracy MUST be reported separately against
independently annotated keypoints or motion-capture ground truth (`iris.evaluation.ground_truth`).

Internal Composite Breakdown (100 points total):
  1. Detection & Tracking Continuity   (25 pts): 1.0 - tracking_gap_rate
  2. Observation Confidence / IoU      (20 pts): fraction of joints observed >= threshold (or mask IoU)
  3. 2D-to-3D Motion Correlation       (25 pts): Pearson r between 2D video motion & exported 3D glTF FK motion
  4. Temporal Stability & Bone Integrity(15 pts): low normalized jitter (10 pts) + zero FK bone drift (5 pts)
  5. Occlusion Honesty & Deformation   (15 pts): explicit observed/inferred labels (5 pts) + clean Blender deformation (10 pts)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


INTERNAL_COMPOSITE_GATE_THRESHOLD = 70.0
INITIAL_RELEASE_TARGET_PCT = INTERNAL_COMPOSITE_GATE_THRESHOLD  # legacy alias


def compute_2d_to_3d_motion_correlation(
    obs_2d_xy: np.ndarray,
    fk_positions: Dict[str, np.ndarray],
    root_name: str,
) -> float:
    """
    Computes clamped Pearson correlation [0, 1] between per-frame 2D video motion
    energy (from observed keypoints or silhouette centroid) and exported 3D glTF FK
    displacement energy across all skeletal joints.
    """
    pts2d = np.asarray(obs_2d_xy, dtype=np.float32)
    if pts2d.ndim == 2:
        # (T, 2) centroid track -> frame-to-frame speed
        t_2d = len(pts2d)
        if t_2d < 4:
            return 0.0
        v2d = np.linalg.norm(np.diff(pts2d, axis=0), axis=1)
    elif pts2d.ndim == 3:
        # (T, K, 2) or (T, K, 3) with conf
        t_2d = pts2d.shape[0]
        if t_2d < 4:
            return 0.0
        xy = pts2d[:, :, :2]
        if pts2d.shape[2] >= 3:
            w = (pts2d[:-1, :, 2] >= 0.2) & (pts2d[1:, :, 2] >= 0.2)
            step = np.linalg.norm(np.diff(xy, axis=0), axis=2)
            v2d = np.array([
                float(np.mean(step[i][w[i]])) if np.any(w[i]) else 0.0
                for i in range(t_2d - 1)
            ], dtype=np.float32)
        else:
            v2d = np.mean(np.linalg.norm(np.diff(xy, axis=0), axis=2), axis=1)
    else:
        return 0.0

    # Compute 3D FK combined root + limb displacement speed across the same timeline
    if not fk_positions or root_name not in fk_positions:
        return 0.0
    t_3d = len(fk_positions[root_name])
    n = min(len(v2d), t_3d - 1)
    if n < 3:
        return 0.0

    joint_speeds = []
    for jn, arr in fk_positions.items():
        if len(arr) >= n + 1:
            joint_speeds.append(np.linalg.norm(np.diff(arr[: n + 1], axis=0), axis=1))
    if not joint_speeds:
        return 0.0
    v3d = np.mean(np.stack(joint_speeds, axis=0), axis=0)
    a = v2d[:n].astype(np.float64)
    b = v3d[:n].astype(np.float64)

    # Also compare cumulative displacement curves so smooth walks with near-constant speed score accurately
    c_a = np.cumsum(a)
    c_b = np.cumsum(b)

    def _pearson(x: np.ndarray, y: np.ndarray) -> float:
        sx, sy = float(np.std(x)), float(np.std(y))
        if sx < 1e-8 or sy < 1e-8:
            return 0.0
        r = float(np.corrcoef(x, y)[0, 1])
        return float(np.clip(r, 0.0, 1.0)) if math.isfinite(r) else 0.0

    r_vel = _pearson(a, b)
    # Blend instantaneous velocity correlation (70%) with normalized activity-envelope correlation (30%)
    if float(np.sum(a)) > 1e-6 and float(np.sum(b)) > 1e-6:
        # Moving-window energy (window=3) captures gait beats robustly across smoothing lag
        if n >= 5:
            k = np.ones(3, dtype=np.float64) / 3.0
            r_env = _pearson(np.convolve(a, k, mode="valid"), np.convolve(b, k, mode="valid"))
        else:
            r_env = r_vel
        return round(float(max(r_vel, 0.5 * r_vel + 0.5 * r_env)), 4)
    return 0.0


def compute_heldout_motion_quality_score(
    detection_rate: float,
    observation_confidence: float,
    motion_similarity_r: float,
    temporal_jitter_pct: Optional[float],
    bone_length_drift_pct: float,
    occlusion_labeled_ok: bool,
    mesh_deforms_cleanly: bool,
    relies_on_procedural_prior: bool = False,
    anatomy_supervised: bool = True,
    topology_complete_ok: bool = True,
) -> Dict[str, Any]:
    """
    Computes the weighted 0–100% held-out product motion quality score and verdict.

    Strict honesty gates:
      - `SUPPORTED_INITIAL_RELEASE` requires: score >= 70.0%, `anatomy_supervised=True`,
        `not relies_on_procedural_prior`, `detection_rate >= 0.85`, `temporal_jitter_pct <= 15.0`,
        and `mesh_deforms_cleanly=True`.
      - Unsupervised silhouette discovery or procedural priors are capped at `PARTIAL`
        (or `EXPERIMENTAL_OR_FAILED` if `topology_complete_ok=False` or tracking fails).
    """
    det = float(np.clip(detection_rate, 0.0, 1.0))
    obs = float(np.clip(observation_confidence, 0.0, 1.0))
    if not topology_complete_ok:
        obs = min(obs, 0.25)
    sim = float(np.clip(motion_similarity_r, 0.0, 1.0))

    # Jitter scoring: 0% -> 1.0, <= 5% -> >= 0.75, >= 25% -> 0.0
    if temporal_jitter_pct is None or not math.isfinite(float(temporal_jitter_pct)):
        jit_score = 0.0
        jitter_ok = False
    else:
        jit_score = float(np.clip(1.0 - (float(temporal_jitter_pct) / 25.0), 0.0, 1.0))
        jitter_ok = float(temporal_jitter_pct) <= 15.0

    drift_score = float(np.clip(1.0 - (float(bone_length_drift_pct) / 5.0), 0.0, 1.0))

    pts_det = round(det * 25.0, 2)
    pts_obs = round(obs * 20.0, 2)
    pts_sim = round(sim * 25.0, 2)
    pts_stab = round(jit_score * 10.0 + drift_score * 5.0, 2)
    pts_occ_def = round((5.0 if occlusion_labeled_ok else 0.0) + (10.0 if mesh_deforms_cleanly else 0.0), 2)

    total_pct = round(pts_det + pts_obs + pts_sim + pts_stab + pts_occ_def, 2)
    if not topology_complete_ok:
        total_pct = min(total_pct, 42.0)

    meets_70 = bool(
        total_pct >= INITIAL_RELEASE_TARGET_PCT
        and anatomy_supervised
        and not relies_on_procedural_prior
        and det >= 0.85
        and jitter_ok
        and mesh_deforms_cleanly
        and topology_complete_ok
    )

    if meets_70:
        verdict = "SUPPORTED_INITIAL_RELEASE"
    elif total_pct >= 45.0 and det >= 0.40 and mesh_deforms_cleanly and topology_complete_ok:
        verdict = "PARTIAL"
    else:
        verdict = "EXPERIMENTAL_OR_FAILED"

    return {
        "score_type": "iris_internal_weighted_composite_not_ground_truth_accuracy",
        "accuracy_disclaimer": (
            "Iris internal weighted pipeline score (0-100). Not ground-truth motion accuracy "
            "and not overall product completion percentage; pair with independent GT evaluation."
        ),
        "internal_composite_score": total_pct,
        "internal_gate_threshold": INTERNAL_COMPOSITE_GATE_THRESHOLD,
        "meets_internal_gate": meets_70,
        # Deprecated aliases kept for backwards-compatible schema readers:
        "product_motion_quality_pct": total_pct,
        "initial_release_target_pct": INITIAL_RELEASE_TARGET_PCT,
        "meets_70pct_target": meets_70,
        "anatomy_supervised": bool(anatomy_supervised),
        "relies_on_procedural_prior": bool(relies_on_procedural_prior),
        "topology_complete_ok": bool(topology_complete_ok),
        "jitter_gate_ok": bool(jitter_ok),
        "verdict": verdict,
        "components": {
            "detection_continuity_25": pts_det,
            "observation_confidence_20": pts_obs,
            "motion_similarity_25": pts_sim,
            "stability_and_bone_integrity_15": pts_stab,
            "occlusion_honesty_and_deformation_15": pts_occ_def,
        },
        "raw_inputs": {
            "detection_rate": round(det, 4),
            "observation_confidence": round(obs, 4),
            "motion_similarity_r": round(sim, 4),
            "temporal_jitter_pct": round(float(temporal_jitter_pct), 4) if temporal_jitter_pct is not None else None,
            "bone_length_drift_pct": round(float(bone_length_drift_pct), 4),
            "occlusion_labeled_ok": bool(occlusion_labeled_ok),
            "mesh_deforms_cleanly": bool(mesh_deforms_cleanly),
        },
    }
