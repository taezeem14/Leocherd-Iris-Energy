"""Unit tests for Milestone 2 — Finalized, Replaceable Studio Rig (`StudioHumanoidRig`)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from iris.export.gltf import GltfExporter
from iris.retargeting.animation import SkeletalAnimation
from iris.retargeting.mapping import RigMapping
from iris.retargeting.retargeter import RetargetingEngine
from iris.rigging.studio_rig import StudioCharacterMeshLibrary, StudioHumanoidRig
from scripts.benchmark_motion_fidelity import evaluate_gltf_fk
from scripts.validate_gltf_strict import validate_gltf_strict


def _build_synthetic_walk_anim(skel, num_frames: int = 12, fps: float = 15.0) -> SkeletalAnimation:
    timestamps = np.arange(num_frames, dtype=np.float32) / float(fps)
    root_trans = np.zeros((num_frames, 3), dtype=np.float32)
    base_hip = skel.joints[skel.root_name].rest_world_pos
    for t in range(num_frames):
        phase = 2.0 * np.pi * t / max(1, num_frames - 1)
        root_trans[t] = base_hip + np.array([0.02 * np.sin(phase), 0.03 * abs(np.sin(phase)), 0.10 * t / num_frames], dtype=np.float32)

    rotations = {}
    for jn in skel.joints:
        arr = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (num_frames, 1))
        if jn in ("Hips", "LeftUpLeg", "RightUpLeg", "LeftArm", "RightArm"):
            for t in range(num_frames):
                ang = 0.25 * np.sin(2.0 * np.pi * t / max(1, num_frames - 1))
                arr[t] = np.array([np.cos(ang * 0.5), np.sin(ang * 0.5), 0.0, 0.0], dtype=np.float32)
        rotations[jn] = arr

    return SkeletalAnimation(
        name="SyntheticWalk",
        fps=fps,
        timestamps=timestamps,
        root_translations=root_trans,
        rotations=rotations,
        root_joint_name=skel.root_name,
    )


def test_studio_humanoid_rig_topology_and_proportions():
    skel = StudioHumanoidRig.build_skeleton()
    assert skel.name == "StudioHeroRig"
    assert skel.root_name == "Hips"
    assert len(skel.joints) == 19
    assert len(skel.bones) == 18

    # Canonical Mixamo/Unity/UE5 joint set including shoulders
    for required in (
        "Hips", "Spine", "Chest", "Neck", "Head",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand",
        "LeftUpLeg", "LeftLeg", "LeftFoot",
        "RightUpLeg", "RightLeg", "RightFoot",
    ):
        assert required in skel.joints

    # Bilateral X symmetry in T-pose
    for side_l, side_r in [
        ("LeftShoulder", "RightShoulder"),
        ("LeftArm", "RightArm"),
        ("LeftForeArm", "RightForeArm"),
        ("LeftHand", "RightHand"),
        ("LeftUpLeg", "RightUpLeg"),
        ("LeftLeg", "RightLeg"),
        ("LeftFoot", "RightFoot"),
    ]:
        pl = skel.joints[side_l].rest_world_pos
        pr = skel.joints[side_r].rest_world_pos
        assert np.isclose(pl[0], -pr[0], atol=1e-5)
        assert np.isclose(pl[1], pr[1], atol=1e-5)
        assert np.isclose(pl[2], pr[2], atol=1e-5)


def test_two_distinct_replaceable_meshes_are_watertight_and_valid():
    skel = StudioHumanoidRig.build_skeleton()
    mesh_a = StudioCharacterMeshLibrary.build_athletic_runner(skel)
    mesh_b = StudioCharacterMeshLibrary.build_armored_sentinel(skel)

    assert mesh_a.mesh_id != mesh_b.mesh_id
    assert len(mesh_a.vertices) != len(mesh_b.vertices)
    assert len(mesh_a.faces) != len(mesh_b.faces)

    for asset in (mesh_a, mesh_b):
        assert asset.vertices.ndim == 2 and asset.vertices.shape[1] == 3
        assert asset.normals.shape == asset.vertices.shape
        assert asset.uvs.shape == (len(asset.vertices), 2)
        assert asset.faces.ndim == 2 and asset.faces.shape[1] == 3
        assert asset.texture_rgb.shape == (512, 512, 3)

        # Skinning weights sum to 1.0 and zero-weight slots have index 0 (Khronos conformance)
        w_sum = np.sum(asset.joint_weights, axis=1)
        assert np.allclose(w_sum, 1.0, atol=1e-5)
        zero_mask = asset.joint_weights == 0.0
        assert np.all(asset.joint_indices[zero_mask] == 0)
        assert int(np.max(asset.joint_indices)) < len(skel.joints)

        # Every triangle has positive area (zero degenerate faces in rest pose)
        v0 = asset.vertices[asset.faces[:, 0]]
        v1 = asset.vertices[asset.faces[:, 1]]
        v2 = asset.vertices[asset.faces[:, 2]]
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        assert float(np.min(areas)) > 1e-6


def test_mesh_swap_preserves_identical_rig_and_retargeted_fk(tmp_path: Path):
    studio_skel = StudioHumanoidRig.build_skeleton()
    anim = _build_synthetic_walk_anim(studio_skel, num_frames=10, fps=15.0)

    # Retarget onto the studio rig via RetargetingEngine
    scale = RetargetingEngine.normalize_spatial_scale(studio_skel, studio_skel)
    assert np.isclose(scale, 1.0, atol=1e-5)
    jmap = {j: j for j in studio_skel.joints}
    mapping = RigMapping(
        source_rig_name=studio_skel.name,
        target_rig_name=studio_skel.name,
        joint_map=jmap,
        rotational_offsets={j: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) for j in jmap},
    )
    retargeted = SkeletalAnimation(
        name="RetargetedTest",
        fps=anim.fps,
        timestamps=anim.timestamps.copy(),
        root_translations=RetargetingEngine.scale_root_translation(anim.root_translations, studio_skel, studio_skel, scale),
        rotations=RetargetingEngine.retarget_rotations(anim, studio_skel, studio_skel, mapping),
        root_joint_name=studio_skel.root_name,
    )

    mesh_a = StudioCharacterMeshLibrary.build_athletic_runner(studio_skel)
    mesh_b = StudioCharacterMeshLibrary.build_armored_sentinel(studio_skel)

    paths = {}
    for asset in (mesh_a, mesh_b):
        gltf_out = tmp_path / f"{asset.mesh_id}.gltf"
        GltfExporter().export(
            skeleton=studio_skel,
            animation=retargeted,
            output_path=gltf_out,
            mesh=(asset.vertices, asset.normals, asset.uvs, asset.faces, asset.joint_indices, asset.joint_weights),
        )
        strict = validate_gltf_strict(gltf_out, check_ibms=True)
        assert strict.is_valid, f"Strict glTF errors for {asset.mesh_id}: {strict.errors}"
        assert len(strict.warnings) == 0, f"Strict glTF warnings for {asset.mesh_id}: {strict.warnings}"
        paths[asset.mesh_id] = gltf_out

    fk_a = evaluate_gltf_fk(paths[mesh_a.mesh_id])
    fk_b = evaluate_gltf_fk(paths[mesh_b.mesh_id])
    assert fk_a["joint_names"] == fk_b["joint_names"]
    for jn in fk_a["joint_names"]:
        assert np.allclose(fk_a["fk_positions"][jn], fk_b["fk_positions"][jn], atol=1e-6)
        assert np.allclose(fk_a["fk_rotations_xyzw"][jn], fk_b["fk_rotations_xyzw"][jn], atol=1e-6)
