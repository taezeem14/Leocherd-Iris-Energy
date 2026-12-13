"""Unit tests for iris.pose.learned_pose and PoseEstimationStage learned JSON wiring."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from iris.core.pipeline import ExecutionContext
from iris.video.extraction import ExtractedFrame
from iris.pose.estimator import PoseEstimationStage
from iris.pose.learned_pose import LearnedCreaturePoseLifter
from iris.pose.quadruped import VIS_DIRECT, VIS_OCCLUDED_INFERRED


def _make_pose_json(
    path: Path,
    morphology: str,
    model: str,
    frames_kpts: list[dict],
    bboxes: list[list[float]] | None = None,
) -> Path:
    W, H = 640, 480
    frames = []
    for t, kmap in enumerate(frames_kpts):
        encoded = {}
        for name, (x_px, y_px, conf) in kmap.items():
            encoded[name] = {
                "x_px": float(x_px),
                "y_px": float(y_px),
                "x_norm": float(x_px) / W,
                "y_norm": float(y_px) / H,
                "confidence": float(conf),
            }
        frames.append({
            "frame_index": t,
            "timestamp_sec": round(t / 15.0, 4),
            "bbox_xyxy": bboxes[t] if bboxes else [180.0, 90.0, 460.0, 430.0],
            "keypoints_2d": encoded,
        })
    payload = {
        "schema": "iris_learned_pose_2d_v1",
        "clip": f"test_{morphology}.mp4",
        "model": model,
        "morphology": morphology,
        "width": W,
        "height": H,
        "fps": 15.0,
        "frame_count": len(frames),
        "keypoint_names": list(frames_kpts[0].keys()),
        "skeleton_edges": [],
        "frames": frames,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_quadruped_front_facing_dlc_lifting_and_occlusion_tags(tmp_path: Path) -> None:
    frames_kpts = []
    bboxes = []
    for t in range(16):
        lift = 42.0 * max(0.0, math.sin(t * 0.4))
        frames_kpts.append({
            "nose": (320.0 + 6.0 * math.sin(t * 0.3), 210.0 + 4.0 * math.cos(t * 0.3), 0.92),
            "neck_base": (320.0, 175.0, 0.88),
            "front_left_thai": (370.0, 260.0, 0.85),
            "front_left_paw": (375.0, 420.0 - lift, 0.88),
            "front_right_thai": (270.0, 260.0, 0.85),
            "front_right_paw": (265.0, 420.0, 0.86),
            # Front-facing: far-side hind legs / tail occluded with low confidence
            "tail_base": (320.0, 165.0, 0.05),
            "back_left_paw": (350.0, 380.0, 0.08),
            "back_right_paw": (290.0, 380.0, 0.09),
        })
        bboxes.append([190.0, 95.0, 450.0, 430.0 + t * 1.5])

    p = _make_pose_json(tmp_path / "cow_front.json", "quadruped", "deeplabcut_superanimal_quadruped_hrnet_w32", frames_kpts, bboxes)
    pose_seq, skel, diag = LearnedCreaturePoseLifter().lift_from_json(p)

    assert len(pose_seq) == 16
    assert len(skel.joints) == 24
    assert diag["detected_viewpoint"] == "front_facing"
    assert diag["coordinate_separation"]["depth_ground_truth_verified"] is False
    assert diag["coordinate_separation"]["multi_view_required_for_metric_3d"] is True
    assert diag["per_joint_visibility"]["FrontLeft_Paw"] == VIS_DIRECT
    assert diag["per_joint_visibility"]["BackLeft_Paw"] == VIS_OCCLUDED_INFERRED

    fl_y = [pf.joints["FrontLeft_Paw"].y for pf in pose_seq]
    assert max(fl_y) - min(fl_y) > 0.05


def test_quadruped_ap10k_schema_aliases_work(tmp_path: Path) -> None:
    frames_kpts = []
    for t in range(10):
        frames_kpts.append({
            "Nose": (430.0 + t * 3.0, 190.0, 0.9),
            "Neck": (390.0 + t * 3.0, 180.0, 0.88),
            "Root of tail": (210.0 + t * 3.0, 175.0, 0.82),
            "L_Shoulder": (380.0 + t * 3.0, 230.0, 0.85),
            "L_F_Paw": (385.0 + t * 3.0, 410.0 - 30.0 * max(0.0, math.sin(t * 0.5)), 0.87),
            "R_Shoulder": (360.0 + t * 3.0, 232.0, 0.81),
            "R_F_Paw": (360.0 + t * 3.0, 410.0, 0.78),
            "L_Hip": (240.0 + t * 3.0, 225.0, 0.84),
            "L_B_Paw": (245.0 + t * 3.0, 405.0, 0.82),
            "R_Hip": (235.0 + t * 3.0, 228.0, 0.75),
            "R_B_Paw": (235.0 + t * 3.0, 405.0, 0.72),
        })
    p = _make_pose_json(tmp_path / "cow_side.json", "quadruped", "ap10k_cow_resnet50_finetuned", frames_kpts)
    pose_seq, skel, diag = LearnedCreaturePoseLifter().lift_from_json(p)

    assert len(pose_seq) == 10
    assert diag["detected_viewpoint"] == "lateral_or_oblique"
    assert abs(pose_seq[-1].joints["Neck"].z - pose_seq[0].joints["Neck"].z) > 0.02
    fl_y = [pf.joints["FrontLeft_Paw"].y for pf in pose_seq]
    assert max(fl_y) - min(fl_y) > 0.02


@pytest.mark.parametrize(
    "morph,keys,expected_count",
    [
        (
            "avian",
            ["bill", "crown", "back", "lower_spine", "left_wing_shoulder", "left_wing_tip", "right_wing_shoulder", "right_wing_tip", "tail_tip"],
            22,
        ),
        ("serpentine", [f"spine_{i}" for i in range(12)], 12),
        ("insect", ["head", "thorax", "abdomen_mid", "abdomen_tip", "ant_l", "ant_r"], 24),
        ("aquatic", ["snout", "head", "mid_body", "peduncle", "tail_tip", "pectoral_l", "pectoral_r"], 14),
    ],
)
def test_all_creature_morphologies_lift_and_wire_through_stage(
    tmp_path: Path, morph: str, keys: list[str], expected_count: int
) -> None:
    frames_kpts = []
    for t in range(8):
        kmap = {
            k: (240.0 + idx * 14.0 + 10.0 * math.sin(t * 0.4 + idx), 220.0 + 18.0 * math.cos(t * 0.35 + idx), 0.78)
            for idx, k in enumerate(keys)
        }
        frames_kpts.append(kmap)
    p = _make_pose_json(tmp_path / f"{morph}.json", morph, f"learned_{morph}", frames_kpts)

    dummy_rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    frames = [
        ExtractedFrame(
            index=i,
            timestamp_sec=i / 15.0,
            rgb_image=dummy_rgb,
            orig_width=160,
            orig_height=120,
            scaled_width=160,
            scaled_height=120,
        )
        for i in range(8)
    ]
    ctx = ExecutionContext(
        input_path=f"dummy_{morph}.mp4",
        output_dir=str(tmp_path / "out"),
        morphology_name=morph,
        frame_sequence=frames,
        config_overrides={"learned_pose_json": str(p)},
    )
    out = PoseEstimationStage(prefer_onnx=False).run(ctx)
    assert out.skeleton is not None
    assert len(out.skeleton.joints) == expected_count
    assert len(out.pose_sequence) == 8
    assert out.config_overrides["creature_tracking_diagnostics"]["source"] == "learned_2d_pose_json"


def test_model_registry_hashes_and_downloader_verification(tmp_path: Path) -> None:
    from iris.models.downloads import ModelDownloader
    from iris.models.registry import MODEL_REGISTRY

    for key in ("blazepose-mediapipe-onnx", "yolox-coco-detector-onnx", "ap10k-cow-resnet50-onnx"):
        meta = MODEL_REGISTRY[key]
        assert meta.sha256 is not None and len(meta.sha256) == 64
        assert meta.source_url.startswith("https://")

    dl = ModelDownloader(target_dir=tmp_path)
    # Tampered dummy file must fail checksum verification
    bad_file = dl.get_model_path("ap10k-cow-resnet50-onnx")
    bad_file.write_bytes(b"corrupted_onnx_payload" * 100)
    info = dl.verify_model("ap10k-cow-resnet50-onnx")
    assert info["exists"] is True
    assert info["checksum_ok"] is False
    assert info["actual_sha256"] != info["expected_sha256"]


def test_onnx_heatmap_affine_roundtrip() -> None:
    import cv2
    from iris.models.adapters.onnx_creature_pose import _affine_crop_matrix, _decode_heatmaps

    center = np.array([310.0, 240.0], dtype=np.float32)
    mat = _affine_crop_matrix(center, side=256.0, output_size=256)
    inv_m = cv2.invertAffineTransform(mat)
    hms = np.zeros((17, 64, 64), dtype=np.float32)
    # Peak at grid (32, 32) -> crop pixel (130, 130) -> near center (312, 242)
    hms[0, 32, 32] = 0.92
    decoded = _decode_heatmaps(hms, inv_m, input_size=256)
    assert abs(decoded[0, 0] - 312.0) < 1.5
    assert abs(decoded[0, 1] - 242.0) < 1.5
    assert decoded[0, 2] == pytest.approx(0.92, abs=1e-4)


def test_integrated_local_onnx_quadruped_single_real_frame(tmp_path: Path) -> None:
    import cv2
    from iris.models.adapters.onnx_creature_pose import ONNXQuadrupedPoseEstimator
    from iris.models.downloads import ModelDownloader

    dl = ModelDownloader()
    if not (dl.verify_model("ap10k-cow-resnet50-onnx")["checksum_ok"] and dl.verify_model("yolox-coco-detector-onnx")["checksum_ok"]):
        pytest.skip("Local ONNX quadruped weights not cached")

    vid = Path("data/real_creatures/real_cow_front.mp4")
    if not vid.exists():
        pytest.skip("real_cow_front.mp4 not present")

    cap = cv2.VideoCapture(str(vid))
    ok, bgr = cap.read()
    cap.release()
    assert ok
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    est = ONNXQuadrupedPoseEstimator()
    pose_seq, skel, diag = est.estimate_video([(rgb, 0, 0.0)], clip_name=vid.name, save_pose_json=tmp_path / "p.json")
    assert len(pose_seq) == 1
    assert len(skel.joints) == 24
    assert diag["inference_backend"] == "local_onnx"
    assert diag["detector_hit_rate"] == 1.0
    assert (tmp_path / "p.json").exists()
