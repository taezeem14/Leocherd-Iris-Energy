"""
Unit & pipeline integration tests for sculpted Cow / Quadruped mesh and
`QuadrupedVideoPoseEstimator` (zero human BlazePose contamination, non-zero
pelvis & limb motion, watertight cow geometry, and explicit occlusion provenance).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from iris.core.pipeline import ExecutionContext, Pipeline
from iris.export import AssetExportStage
from iris.morphology.quadruped import QuadrupedMorphology
from iris.motion.reconstruction import MotionProcessingStage
from iris.pose.estimator import PoseEstimationStage
from iris.pose.quadruped import VIS_DIRECT, VIS_OCCLUDED_INFERRED, QuadrupedVideoPoseEstimator
from iris.retargeting.animation import AnimationGenerationStage
from iris.rigging.quadruped_mesh import QuadrupedCowMeshBuilder
from iris.rigging.skeleton import Skeleton
from iris.rigging.topology import SkeletonReconstructionStage
from iris.video.ingestion import VideoIngestionStage
from scripts.benchmark_motion_fidelity import evaluate_gltf_fk
from scripts.validate_gltf_strict import validate_gltf_strict
from scripts.verify_quadruped_cow import generate_synthetic_front_cow_video
from tests.fixtures.synthetic_meshes import is_mesh_watertight


def test_cow_mesh_watertight_and_anatomical_proportions():
    skel = Skeleton.from_morphology(QuadrupedMorphology())
    verts, norms, uvs, faces, ji, jw = QuadrupedCowMeshBuilder.build_cow_mesh(skel)

    assert QuadrupedCowMeshBuilder.is_quadruped_skeleton(skel)
    assert len(verts) > 400
    assert len(faces) > 600
    assert uvs.shape == (len(verts), 2)
    assert norms.shape == (len(verts), 3)
    assert np.all(np.isfinite(verts))
    assert np.allclose(np.sum(jw, axis=1), 1.0, atol=1e-5)
    assert is_mesh_watertight(faces), "Cow sculpted quadruped mesh must have 0 open boundary edges."

    # Verify muzzle protrudes ahead of Head joint (+Z), hooves sit cleanly near y=0, and ears extend laterally
    assert float(np.max(verts[:, 2])) > float(skel.joints["Head"].rest_world_pos[2]) + 0.12
    assert float(np.min(verts[:, 1])) < 0.025
    assert float(np.max(np.abs(verts[:, 0]))) > 0.20


def test_quadruped_video_pipeline_produces_real_motion_not_zero_degrees(tmp_path: Path):
    cow_mp4 = tmp_path / "cow_front_walk_test.mp4"
    generate_synthetic_front_cow_video(cow_mp4, frames=24, fps=15.0)

    out_dir = tmp_path / "quad_out"
    ctx = ExecutionContext(
        input_path=str(cow_mp4),
        output_dir=str(out_dir),
        morphology_name="quadruped",
        target_fps=15,
    )
    pipe = Pipeline("QuadrupedUnitTest")
    pipe.add_stage(VideoIngestionStage())
    pipe.add_stage(PoseEstimationStage())
    pipe.add_stage(MotionProcessingStage())
    pipe.add_stage(SkeletonReconstructionStage())
    pipe.add_stage(AnimationGenerationStage())
    pipe.add_stage(AssetExportStage(formats=["gltf", "bvh"]))
    res = pipe.execute(ctx)

    gltf_path = Path(res.exported_assets["gltf"])
    assert gltf_path.exists()
    assert (out_dir / "quadruped_tracking_report.json").exists()

    # Strict glTF verification
    strict = validate_gltf_strict(gltf_path, check_ibms=True)
    assert strict.is_valid, strict.errors

    # Verify 24 joints, 24 frames, and real non-zero pelvis travel + joint rotations (fixing Mateen's 0-deg bug!)
    fk = evaluate_gltf_fk(gltf_path)
    assert len(fk["joint_names"]) == 24
    assert len(fk["timestamps"]) == 24
    # Must NOT have human BlazePose joint names
    assert "left_shoulder" not in fk["joint_names"]
    assert "Hips" not in fk["joint_names"]
    assert "Pelvis" in fk["joint_names"]

    pelvis_span = float(np.max(np.ptp(fk["fk_positions"]["Pelvis"], axis=0)))
    assert pelvis_span > 0.03, f"Pelvis did not move in glTF export (span={pelvis_span})"

    active_joints = []
    for jn, q_arr in fk["fk_rotations_xyzw"].items():
        dots = np.clip(np.abs(np.sum(q_arr * q_arr[:1], axis=1)), -1.0, 1.0)
        max_ang = float(np.max(np.degrees(2.0 * np.arccos(dots))))
        if max_ang > 1.0:
            active_joints.append(jn)
    assert len(active_joints) >= 8, f"Expected >= 8 rotating quadruped joints, got {active_joints}"

    # Verify visibility provenance tags distinguish observed forelegs/head from occluded hind/tail joints
    diag = (res.config_overrides or {}).get("quadruped_tracking_diagnostics", {})
    pvis = diag.get("per_joint_visibility", {})
    assert pvis["Head"]["classification"] == VIS_DIRECT
    assert pvis["FrontLeft_Paw"]["classification"] == VIS_DIRECT
    assert pvis["FrontRight_Knee"]["classification"] == VIS_DIRECT
    assert pvis["Tail_Tip"]["classification"] == VIS_OCCLUDED_INFERRED
    assert any(
        pvis[j]["classification"] != VIS_DIRECT
        for j in ("BackLeft_Hip", "BackRight_Hip", "Tail_Base")
    )
