"""
Causal Video-Driven Motion Tests for M1 Avian Pipeline (`tests/unit/test_m1_avian_causal_motion.py`).

Proves that 3D avian motion comes STRICTLY from observed 2D video keypoints (zero
generated sine waves or walk-energy floor):
  1. Repeated still frame -> strictly still rig (0.0 deg rotation delta, 0.0 m displacement).
  2. Reversed input sequence -> exact time-reversed 3D joint motion (Pearson r >= 0.99).
  3. Peck timing -> lowering crown/bill in frames 12..22 visibly bends 3D Head/Neck/Beak
     downward at the exact same frames 12..22.
  4. Occluded/missing joint -> holds last observed value and tags inferred.
  5. Missed detection crop tracker -> template-matches shifted subject instead of central crop.
"""

from __future__ import annotations

import numpy as np

from iris.models.adapters.onnx_creature_pose import CUB_AVIAN_KEYPOINT_NAMES, ONNXAvianPoseEstimator
from iris.pose.learned_pose import LearnedCreaturePoseLifter
from iris.retargeting.animation import AnimationGenerationStage
from iris.core.pipeline import ExecutionContext


def _make_base_kpts(dx: float = 0.0, dy: float = 0.0, peck_drop: float = 0.0, l_foot_dx: float = 0.0, l_foot_dy: float = 0.0, bill_conf: float = 0.85):
    pts = {
        "back": (0.48 + dx, 0.45 + dy, 0.90),
        "belly": (0.48 + dx, 0.56 + dy, 0.90),
        "breast": (0.55 + dx, 0.50 + dy, 0.90),
        "nape": (0.54 + dx, 0.36 + dy + 0.45 * peck_drop, 0.90),
        "throat": (0.57 + dx, 0.39 + dy + 0.55 * peck_drop, 0.90),
        "crown": (0.58 + dx, 0.30 + dy + peck_drop, 0.90),
        "forehead": (0.60 + dx, 0.31 + dy + peck_drop, 0.90),
        "bill": (0.63 + dx, 0.33 + dy + peck_drop * 1.15, bill_conf),
        "left_eye": (0.59 + dx, 0.32 + dy + peck_drop, 0.90),
        "right_eye": (0.57 + dx, 0.32 + dy + peck_drop, 0.90),
        "left_wing_shoulder": (0.50 + dx, 0.47 + dy, 0.85),
        "right_wing_shoulder": (0.46 + dx, 0.47 + dy, 0.85),
        "tail_tip": (0.32 + dx, 0.39 + dy, 0.88),
        "left_leg": (0.51 + dx + l_foot_dx, 0.72 + dy + l_foot_dy, 0.88),
        "right_leg": (0.46 + dx, 0.72 + dy, 0.88),
    }
    return {k: {"x_norm": float(v[0]), "y_norm": float(v[1]), "confidence": float(v[2])} for k, v in pts.items()}


def _build_doc(frame_kpts: list[dict], posture: str = "walking") -> dict:
    return {
        "schema": "iris_learned_pose_2d_v1",
        "morphology": "avian",
        "posture_mode": posture,
        "keypoint_names": CUB_AVIAN_KEYPOINT_NAMES,
        "frames": [
            {"frame_index": i, "timestamp_sec": i / 15.0, "keypoints_2d": kp}
            for i, kp in enumerate(frame_kpts)
        ],
    }


def _animate(doc: dict):
    seq, skel, diag = LearnedCreaturePoseLifter().lift_from_dict(doc)
    ctx = ExecutionContext(input_path="t", output_dir="outputs", morphology_name="avian", target_fps=15)
    ctx.skeleton = skel
    ctx.pose_sequence = seq
    ctx = AnimationGenerationStage().run(ctx)
    return seq, ctx.animation, diag


def test_repeated_still_frame_yields_still_rig():
    frames = [_make_base_kpts() for _ in range(30)]
    seq, anim, diag = _animate(_build_doc(frames))
    assert diag["motion_mode"] == "measured_video_only_no_sine_generation"
    disp = float(np.linalg.norm(anim.root_translations[-1] - anim.root_translations[0]))
    assert disp < 1e-5
    for jn, qs in anim.rotations.items():
        dots = np.clip(np.abs(np.sum(qs * qs[0:1], axis=1)), 0.0, 1.0)
        max_deg = float(np.max(np.degrees(2.0 * np.arccos(dots))))
        assert max_deg < 0.05, f"Still frame moved joint {jn} by {max_deg:.3f} deg!"


def test_reversed_clip_yields_exact_reversed_motion():
    fwd_kpts = []
    for t in range(32):
        # Asymmetric ramp + localized peck at t=6..10 so reversal is unmistakably distinct
        dx = 0.004 * t
        peck = 0.22 * np.exp(-((t - 8.0) / 2.2) ** 2)
        step_x = 0.05 * np.exp(-((t - 22.0) / 2.5) ** 2)
        step_y = -0.04 * np.exp(-((t - 22.0) / 2.5) ** 2)
        fwd_kpts.append(_make_base_kpts(dx=dx, peck_drop=peck, l_foot_dx=step_x, l_foot_dy=step_y))

    rev_kpts = list(reversed(fwd_kpts))
    seq_f, anim_f, _ = _animate(_build_doc(fwd_kpts))
    seq_r, anim_r, _ = _animate(_build_doc(rev_kpts))

    head_y_f = np.array([f.joints["Head"].y for f in seq_f])
    head_y_r_rev = np.array([f.joints["Head"].y for f in reversed(seq_r)])
    corr_head = float(np.corrcoef(head_y_f, head_y_r_rev)[0, 1])
    assert corr_head > 0.995, f"Head reversal correlation {corr_head:.4f} < 0.995"

    hips_x_f = anim_f.root_translations[:, 0]
    hips_x_r_rev = anim_r.root_translations[::-1, 0]
    assert np.allclose(hips_x_f, hips_x_r_rev, atol=1e-4)


def test_peck_lowers_3d_head_neck_and_beak_at_exact_moment():
    kpts = []
    for t in range(30):
        drop = 0.30 if 12 <= t <= 20 else 0.0
        kpts.append(_make_base_kpts(peck_drop=drop))
    seq, anim, _ = _animate(_build_doc(kpts))

    head_y = np.array([f.joints["Head"].y for f in seq])
    neck_y = np.array([f.joints["Neck"].y for f in seq])
    beak_y = np.array([f.joints["Beak"].y for f in seq])
    assert int(np.argmin(head_y)) in range(12, 21)
    assert float(head_y[0] - head_y[16]) > 0.14, f"Expected deep peck drop, got {head_y[0] - head_y[16]:.3f}m"
    assert float(neck_y[0] - neck_y[16]) > 0.08
    assert float(beak_y[0] - beak_y[16]) > 0.18
    # Head->Beak bone must actively rotate (not stuck at 0.0 deg from humanoid branch!)
    hq = anim.rotations["Head"]
    hdots = np.clip(np.abs(np.sum(hq * hq[0:1], axis=1)), 0.0, 1.0)
    assert float(np.max(np.degrees(2.0 * np.arccos(hdots)))) > 12.0


def test_low_conf_bill_holds_last_observed_and_tags_inferred():
    kpts = []
    for t in range(12):
        # Bill disappears for frames 4..11 -> must hold frame 3 value and tag inferred
        bc = 0.85 if t < 4 else 0.05
        drop = 0.0 if t < 4 else 0.25
        kpts.append(_make_base_kpts(peck_drop=drop, bill_conf=bc))
    seq, _, diag = _animate(_build_doc(kpts))
    assert diag["inferred_held_frame_counts"]["bill"] == 8
    assert "Beak" in diag["occluded_far_side_joints"]


def test_patch_tracker_follows_shifted_bird_instead_of_center():
    # Build synthetic high-contrast frame pair where object shifts +28px right, +14px down
    prev = np.full((180, 240), 40, dtype=np.uint8)
    cur = np.full((180, 240), 40, dtype=np.uint8)
    rng = np.random.default_rng(7)
    patch = rng.integers(90, 245, size=(50, 44), dtype=np.uint8)
    prev[40:90, 30:74] = patch
    cur[54:104, 58:102] = patch

    est = ONNXAvianPoseEstimator.__new__(ONNXAvianPoseEstimator)
    tracked = est._track_patch_box(prev, cur, [30.0, 40.0, 74.0, 90.0])
    assert abs(tracked[0] - 58.0) <= 1.5
    assert abs(tracked[1] - 54.0) <= 1.5
