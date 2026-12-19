"""
Unit tests for Iris Energy v1 release hardening:
  - Transparent internal composite score labeling (`iris.evaluation.motion_quality`)
  - Independent ground-truth keypoint & 3D FK foot-sliding evaluation (`iris.evaluation.ground_truth`)
  - Real custom studio `.obj` mesh loading & 24-bone quadruped skin binding (`iris.rigging.studio_swap`)
  - Friendly customer CLI error messages (`main.py creature-workflow` & `swap-mesh`)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from iris.evaluation.ground_truth import compute_fk_foot_sliding_cm, evaluate_keypoints_against_gt
from iris.evaluation.motion_quality import (
    INTERNAL_COMPOSITE_GATE_THRESHOLD,
    compute_heldout_motion_quality_score,
)
from iris.morphology.quadruped import QuadrupedMorphology
from iris.rigging.skeleton import Skeleton
from iris.rigging.studio_swap import compute_bone_capsule_skin_weights, load_obj_mesh

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def test_internal_composite_score_explicitly_labeled_not_gt_accuracy():
    res = compute_heldout_motion_quality_score(
        detection_rate=0.95,
        observation_confidence=0.85,
        motion_similarity_r=0.72,
        temporal_jitter_pct=3.5,
        bone_length_drift_pct=0.0,
        occlusion_labeled_ok=True,
        mesh_deforms_cleanly=True,
    )
    assert res["score_type"] == "iris_internal_weighted_composite_not_ground_truth_accuracy"
    assert "not ground-truth" in res["accuracy_disclaimer"].lower()
    assert res["internal_composite_score"] == res["product_motion_quality_pct"]
    assert res["internal_gate_threshold"] == INTERNAL_COMPOSITE_GATE_THRESHOLD
    assert res["meets_internal_gate"] is True


def test_evaluate_keypoints_against_gt_per_joint_occlusion_and_tracking_failure():
    jnames = ["nose", "left_knee", "left_ankle"]
    gt = [
        {"nose": (100.0, 50.0, 2), "left_knee": (100.0, 150.0, 2), "left_ankle": (100.0, 200.0, 1)},
        {"nose": (100.0, 50.0, 2), "left_knee": (100.0, 150.0, 2), "left_ankle": (100.0, 200.0, 2)},
    ]
    pred = [
        # Frame 0: accurate visible nose & knee, slightly off occluded ankle
        {"nose": (102.0, 50.0, 0.9), "left_knee": (103.0, 150.0, 0.8), "left_ankle": (125.0, 200.0, 0.5)},
        # Frame 1: tracking failure (2/3 joints below confidence threshold)
        {"nose": (101.0, 50.0, 0.9), "left_knee": (0.0, 0.0, 0.05), "left_ankle": (0.0, 0.0, 0.02)},
    ]
    rep = evaluate_keypoints_against_gt(gt, pred, norm_scales=[200.0, 200.0], joint_names=jnames, pred_conf_threshold=0.2)
    assert rep["n_frames_or_samples"] == 2
    assert rep["tracking_failure_frame_count"] == 1
    assert rep["total_gt_labeled_keypoints"] == 6
    assert rep["total_evaluated_keypoints"] == 4
    assert rep["total_missed_or_low_conf_keypoints"] == 2
    assert rep["occlusion_split"]["visible_gt_count"] == 3
    assert rep["occlusion_split"]["visible_gt_pck_0_10"] == 1.0
    assert rep["occlusion_split"]["occluded_gt_count"] == 1
    assert rep["occlusion_split"]["occluded_gt_pck_0_10"] == 0.0
    assert rep["per_joint"]["nose"]["mean_err_px"] == 1.5
    assert rep["per_joint"]["left_ankle"]["gt_occluded_count"] == 1


def test_compute_fk_foot_sliding_cm():
    # Foot A planted on Y=0.0 sliding 2cm per frame in X; Foot B airborne at Y=0.20 on frames 2-3
    fk = {
        "Pelvis": np.array([[0.0, 0.7, 0.0], [0.0, 0.7, 0.1], [0.0, 0.7, 0.2], [0.0, 0.7, 0.3]]),
        "FrontLeft_Paw": np.array([[0.00, 0.0, 0.0], [0.02, 0.0, 0.0], [0.04, 0.0, 0.0], [0.06, 0.0, 0.0]]),
        "FrontRight_Paw": np.array([[0.10, 0.0, 0.0], [0.10, 0.0, 0.0], [0.20, 0.20, 0.0], [0.30, 0.20, 0.0]]),
    }
    res = compute_fk_foot_sliding_cm(
        fk, foot_joints=["FrontLeft_Paw", "FrontRight_Paw"], ground_contact_margin_m=0.05, root_joint="Pelvis"
    )
    assert res["per_foot"]["FrontLeft_Paw"]["stance_frame_pairs"] == 3
    assert pytest.approx(res["per_foot"]["FrontLeft_Paw"]["mean_slide_cm_per_frame"], abs=1e-2) == 2.0
    assert res["per_foot"]["FrontRight_Paw"]["stance_frame_pairs"] == 1
    assert pytest.approx(res["per_foot"]["FrontRight_Paw"]["mean_slide_cm_per_frame"], abs=1e-2) == 0.0
    assert pytest.approx(res["root_net_displacement_m"], abs=1e-3) == 0.3


def test_custom_studio_highland_bull_obj_binds_to_cow_rig():
    obj_path = PROJECT_ROOT / "data" / "studio_meshes" / "studio_highland_bull.obj"
    assert obj_path.exists(), "Custom studio Highland Bull OBJ must exist"
    v, n, uv, f = load_obj_mesh(obj_path)
    assert len(v) >= 350 and len(f) >= 600
    skel = Skeleton.from_morphology(QuadrupedMorphology())
    ji, jw = compute_bone_capsule_skin_weights(v, skel)
    assert ji.shape == (len(v), 4)
    assert jw.shape == (len(v), 4)
    w_sums = np.sum(jw, axis=1)
    assert float(np.min(w_sums)) >= 0.9999
    assert float(np.max(w_sums)) <= 1.0001
    # Verify all major regions (spine, head/neck, legs, tail) receive primary vertices
    unique_primary = set(int(i) for i in ji[:, 0])
    assert len(unique_primary) >= 20


def test_cli_friendly_error_messages_for_bad_inputs():
    p1 = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "creature-workflow", "does_not_exist_12345.mp4"],
        capture_output=True, text=True, check=False,
    )
    assert p1.returncode == 1
    assert "[ERROR] Input video file not found" in p1.stdout

    p2 = subprocess.run(
        [
            sys.executable, str(PROJECT_ROOT / "main.py"),
            "creature-workflow", str(PROJECT_ROOT / "data" / "benchmarks" / "clip1_clear_walk.mp4"),
            "--morphology", "unicorn_dragon",
        ],
        capture_output=True, text=True, check=False,
    )
    assert p2.returncode == 1
    assert "[ERROR] Unsupported morphology" in p2.stdout
    assert "v1 Supported" in p2.stdout

    p3 = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "swap-mesh", "missing_rig_dir_xyz", "--mesh", "preset:armored_ox"],
        capture_output=True, text=True, check=False,
    )
    assert p3.returncode == 1
    assert "[ERROR] Source rig directory not found" in p3.stdout
