"""Unit tests for MotionDrivenCreatureDiscoverer, held-out 70% quality scorer, and universal Studio Mesh Swapper."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from iris.evaluation.motion_quality import (
    compute_2d_to_3d_motion_correlation,
    compute_heldout_motion_quality_score,
)
from iris.export.blender import BlenderExporter
from iris.export.gltf import GltfExporter
from iris.morphology import MorphologyRegistry
from iris.pose.motion_discovery import MotionDrivenCreatureDiscoverer
from iris.retargeting.animation import SkeletalAnimation
from iris.rigging.creature_meshes import AdaptiveDiscoveredMeshBuilder, CreatureMeshDispatcher
from iris.rigging.skeleton import Skeleton
from iris.rigging.studio_swap import (
    compute_bone_capsule_skin_weights,
    swap_studio_mesh,
    write_studio_rig_manifest,
)


def _make_moving_star_frames(n_frames: int = 14) -> list[tuple[np.ndarray, int, float]]:
    h, w = 240, 320
    frames = []
    for t in range(n_frames):
        img = np.full((h, w, 3), (205, 198, 185), dtype=np.uint8)
        cx = int(120 + t * 5)
        cy = int(125 + 6 * math.sin(t * 0.4))
        cv2.circle(img, (cx, cy), 22, (48, 56, 66), -1)
        for bi in range(5):
            ang = bi * (2.0 * math.pi / 5.0) + 0.15 * math.sin(t * 0.5 + bi)
            r_len = 56 + int(8 * math.cos(t * 0.45 + bi))
            tx = int(cx + r_len * math.cos(ang))
            ty = int(cy + r_len * math.sin(ang))
            cv2.line(img, (cx, cy), (tx, ty), (45, 52, 62), 9)
        frames.append((img, t, round(t / 15.0, 4)))
    return frames


def test_motion_driven_creature_discoverer_and_adaptive_mesh() -> None:
    frames = _make_moving_star_frames(14)
    disc = MotionDrivenCreatureDiscoverer(max_branches=8)
    poses, skel, diag = disc.discover_and_track(frames, clip_name="test_star.mp4")

    assert len(poses) == 14
    assert skel.name.startswith("discovered_")
    assert skel.root_name == "Body_Core"
    assert diag["discovered_branch_count"] >= 4
    assert diag["segmentation_metrics"]["detection_rate"] >= 0.85
    assert diag["coordinate_separation"]["depth_ground_truth_verified"] is False
    assert AdaptiveDiscoveredMeshBuilder.matches(skel)
    assert CreatureMeshDispatcher.is_sculpted_creature(skel)

    built = CreatureMeshDispatcher.build_creature_mesh(skel)
    assert built is not None
    v, n, uv, f, ji, jw = built
    assert len(v) > 80 and len(f) > 80
    assert np.allclose(jw.sum(axis=1), 1.0, atol=1e-4)


def test_heldout_motion_quality_scorer_thresholds() -> None:
    # Passing held-out clip (>=70%, no procedural prior)
    hi = compute_heldout_motion_quality_score(
        detection_rate=1.0,
        observation_confidence=0.90,
        motion_similarity_r=0.72,
        temporal_jitter_pct=2.0,
        bone_length_drift_pct=0.0,
        occlusion_labeled_ok=True,
        mesh_deforms_cleanly=True,
        relies_on_procedural_prior=False,
    )
    assert hi["product_motion_quality_pct"] >= 70.0
    assert hi["verdict"] == "SUPPORTED_INITIAL_RELEASE"

    # Procedural prior must cap verdict at PARTIAL even if raw score >= 70
    prior = compute_heldout_motion_quality_score(
        detection_rate=1.0,
        observation_confidence=0.85,
        motion_similarity_r=0.75,
        temporal_jitter_pct=5.0,
        bone_length_drift_pct=0.0,
        occlusion_labeled_ok=True,
        mesh_deforms_cleanly=True,
        relies_on_procedural_prior=True,
    )
    assert prior["verdict"] == "PARTIAL"
    assert prior["meets_70pct_target"] is False

    # Failed tracking must report EXPERIMENTAL_OR_FAILED
    bad = compute_heldout_motion_quality_score(
        detection_rate=0.25,
        observation_confidence=0.15,
        motion_similarity_r=0.10,
        temporal_jitter_pct=35.0,
        bone_length_drift_pct=2.0,
        occlusion_labeled_ok=True,
        mesh_deforms_cleanly=True,
    )
    assert bad["verdict"] == "EXPERIMENTAL_OR_FAILED"


def test_2d_to_3d_motion_correlation_detects_matching_signal() -> None:
    t = np.linspace(0.0, 2.0 * math.pi, 24, dtype=np.float32)
    # Bursting motion envelope
    speed = 2.0 + 3.0 * np.abs(np.sin(t))
    pos_x = np.cumsum(speed)
    obs_2d = np.stack([pos_x, np.zeros_like(pos_x)], axis=1)
    fk = {"Pelvis": np.stack([pos_x * 0.01, np.zeros_like(pos_x), np.zeros_like(pos_x)], axis=1)}
    r = compute_2d_to_3d_motion_correlation(obs_2d, fk, "Pelvis")
    assert r > 0.85


def test_studio_rig_manifest_and_mesh_swap_preserves_exact_fk(tmp_path: Path) -> None:
    skel = Skeleton.from_morphology(MorphologyRegistry.get("quadruped"))
    t_cnt = 10
    ts = np.arange(t_cnt, dtype=np.float32) / 15.0
    root_t = np.tile(skel.joints["Pelvis"].rest_world_pos, (t_cnt, 1)).astype(np.float32)
    root_t[:, 2] += np.linspace(0.0, 0.25, t_cnt, dtype=np.float32)
    rots = {}
    for jn in skel.joints:
        q = np.tile([1.0, 0.0, 0.0, 0.0], (t_cnt, 1)).astype(np.float32)
        if jn == "Neck":
            angs = np.linspace(0.0, 0.35, t_cnt, dtype=np.float32)
            q[:, 0] = np.cos(angs * 0.5)
            q[:, 1] = np.sin(angs * 0.5)
        rots[jn] = q
    anim = SkeletalAnimation("CowAnim", 15.0, ts, "Pelvis", root_t, rots)

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    GltfExporter().export(skel, anim, str(src_dir / "cow.gltf"))
    BlenderExporter().export(skel, anim, str(src_dir / "cow.blend"), execute_blender=False)
    manifest = write_studio_rig_manifest(skel, src_dir / "studio_rig_manifest.json", "quadruped", 15.0, t_cnt)
    assert manifest["bone_count"] == 23
    assert manifest["root_joint"] == "Pelvis"

    # 1) Swap via built-in studio preset
    rep = swap_studio_mesh(src_dir, "preset:armored_ox", tmp_path / "swap_ox", run_blender=False)
    assert rep["status"] == "PASSED"
    assert rep["rig_preservation"]["bone_order_identical"] is True
    assert rep["rig_preservation"]["max_joint_rot_delta_deg"] < 0.05
    assert rep["rig_preservation"]["max_joint_pos_delta_m"] < 1e-5
    if rep["khronos_gltf"].get("ran"):
        assert rep["khronos_gltf"]["numErrors"] == 0
    else:
        assert rep["strict_gltf"]["numErrors"] == 0

    # 2) Swap via external custom OBJ mesh file
    obj_p = tmp_path / "custom_box.obj"
    obj_p.write_text(
        "v -0.5 0 -0.5\nv 0.5 0 -0.5\nv 0.5 1 -0.5\nv -0.5 1 -0.5\n"
        "v -0.5 0 0.5\nv 0.5 0 0.5\nv 0.5 1 0.5\nv -0.5 1 0.5\n"
        "f 1 2 3 4\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n",
        encoding="utf-8",
    )
    rep_obj = swap_studio_mesh(src_dir, str(obj_p), tmp_path / "swap_obj", run_blender=False)
    assert rep_obj["status"] == "PASSED"
    assert rep_obj["rig_preservation"]["max_joint_rot_delta_deg"] < 0.05
    if rep_obj["khronos_gltf"].get("ran"):
        assert rep_obj["khronos_gltf"]["numErrors"] == 0
    else:
        assert rep_obj["strict_gltf"]["numErrors"] == 0
