"""
Unit tests for 3D quaternion mathematics and skeleton kinematics.
"""

import math
import numpy as np
import pytest
from iris.morphology.human import HumanMorphology
from iris.rigging.orientation import QuaternionMath
from iris.rigging.skeleton import Skeleton


def test_quaternion_identity():
    q_id = QuaternionMath.identity()
    assert np.allclose(q_id, [1.0, 0.0, 0.0, 0.0])


def test_quaternion_rotation_between_vectors():
    # 90 degrees around Z axis: vector (1, 0, 0) -> (0, 1, 0)
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([0.0, 1.0, 0.0])
    q = QuaternionMath.rotation_between_vectors(v1, v2)

    # Rotating v1 by q should yield v2
    v1_rot = QuaternionMath.rotate_vector(q, v1)
    assert np.allclose(v1_rot, v2, atol=1e-5)


def test_skeleton_from_morphology():
    morph = HumanMorphology()
    skel = Skeleton.from_morphology(morph)
    assert skel.root_name == "Hips"
    assert len(skel.joints) == 19
    assert len(skel.bones) == 18


def test_skeleton_bone_length_enforcement():
    morph = HumanMorphology()
    skel = Skeleton.from_morphology(morph)

    # Intentionally stretch children positions
    for node in skel.joints.values():
        node.world_pos = node.world_pos * 1.5

    # Enforce lengths
    skel._enforce_lengths_recursive(skel.root_name)

    # Distance between Hips and Spine must match rest length exactly
    hips_pos = skel.joints["Hips"].world_pos
    spine_pos = skel.joints["Spine"].world_pos
    bone_len = float(np.linalg.norm(spine_pos - hips_pos))
    rest_len = skel.bones["Bone_Hips_Spine"].rest_length

    assert math.isclose(bone_len, rest_len, rel_tol=1e-4)


def test_skeleton_no_180_flip_on_knee_flexion_and_serpentine_inflection():
    from iris.morphology.serpentine import SerpentineMorphology
    from iris.pose.base import Joint3D, PoseFrame
    from iris.pose.human import HumanPoseSynthesizer

    # 1. Humanoid anterior knee bend must not flip thigh 180 deg backward relative to Hips
    morph = HumanMorphology()
    skel = Skeleton.from_morphology(morph)
    poses = []
    for t, k_fwd in enumerate([0.0, 0.14, 0.28, 0.08]):
        pts = {k: v.copy() for k, v in morph.rest_pose.items()}
        pts["LeftLeg"] = np.array([-0.10, 0.50, k_fwd], dtype=np.float32)
        pts["LeftFoot"] = np.array([-0.10, 0.14, k_fwd - 0.22], dtype=np.float32)
        joints = {
            k: Joint3D(name=k, x=float(p[0]), y=float(p[1]), z=float(p[2]), confidence=0.95)
            for k, p in pts.items()
        }
        poses.append(PoseFrame(frame_index=t, timestamp_sec=t / 15.0, joints=joints))

    prev_q = None
    for pf in poses:
        skel.update_from_pose(pf)
        q = skel.joints["LeftUpLeg"].local_rotation.copy()
        if prev_q is not None:
            dot = min(1.0, abs(float(np.dot(prev_q, q))))
            step_deg = math.degrees(2.0 * math.acos(dot))
            assert step_deg < 45.0, f"Knee bend caused thigh snap {step_deg:.1f} deg"
        prev_q = q

    # 2. Serpentine S-wave crossing inflection point must not twist vertebra 180 deg
    smorph = SerpentineMorphology(segment_count=8, total_length=1.4)
    sskel = Skeleton.from_morphology(smorph)
    prev_sq = None
    for t, amp in enumerate([0.12, 0.02, -0.12]):
        joints = {}
        for i in range(8):
            z = float(i) * 0.2
            x = amp * math.sin(i * 0.8)
            joints[f"Vertebra_{i}"] = Joint3D(name=f"Vertebra_{i}", x=x, y=0.05, z=z, confidence=0.9)
        sskel.update_from_pose(PoseFrame(frame_index=t, timestamp_sec=t / 15.0, morphology="serpentine", joints=joints))
        q = sskel.joints["Vertebra_2"].world_rotation.copy()
        if prev_sq is not None:
            dot = min(1.0, abs(float(np.dot(prev_sq, q))))
            step_deg = math.degrees(2.0 * math.acos(dot))
            assert step_deg < 60.0, f"Serpentine inflection twisted vertebra by {step_deg:.1f} deg"
        prev_sq = q

    # 3. Cropped-head BlazePose inversion guard restores upright head & relaxed hanging arms
    cropped_raw = {
        "left_hip": Joint3D(name="left_hip", x=-0.10, y=1.00, z=0.0, confidence=0.95),
        "right_hip": Joint3D(name="right_hip", x=0.10, y=1.00, z=0.0, confidence=0.95),
        "left_shoulder": Joint3D(name="left_shoulder", x=-0.12, y=1.34, z=0.0, confidence=0.95),
        "right_shoulder": Joint3D(name="right_shoulder", x=0.12, y=1.34, z=0.0, confidence=0.95),
        "nose": Joint3D(name="nose", x=0.0, y=1.35, z=0.02, confidence=0.90),
        "left_elbow": Joint3D(name="left_elbow", x=-0.10, y=1.52, z=0.05, confidence=0.80),
        "right_elbow": Joint3D(name="right_elbow", x=0.10, y=1.56, z=0.05, confidence=0.80),
        "left_wrist": Joint3D(name="left_wrist", x=-0.08, y=1.72, z=0.08, confidence=0.80, screen_x=0.5, screen_y=0.04),
        "right_wrist": Joint3D(name="right_wrist", x=0.08, y=1.82, z=0.08, confidence=0.80, screen_x=0.52, screen_y=0.03),
    }
    rig = HumanPoseSynthesizer.synthesize_rig_joints(cropped_raw)
    assert rig["Head"].y > rig["Chest"].y + 0.18
    assert rig["LeftHand"].y < rig["Chest"].y - 0.25
    assert rig["RightHand"].y < rig["Chest"].y - 0.25
