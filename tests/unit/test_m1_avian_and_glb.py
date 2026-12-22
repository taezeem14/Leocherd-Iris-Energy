"""
Unit tests for Milestone M1: Avian/Chicken Morphology, Sculpted Plumage Mesh,
UV Atlas Texture, Folded-Walk vs. Airborne-Flap Lifting, and Binary GLB Export.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from iris.export.gltf import GlbExporter
from iris.morphology import AvianMorphology, BipedMorphology, MorphologyRegistry
from iris.pose.learned_pose import LearnedCreaturePoseLifter
from iris.retargeting.animation import SkeletalAnimation
from iris.rigging.avian_mesh import (
    build_sculpted_avian_mesh,
    generate_avian_chicken_texture,
)
from iris.rigging.skeleton import Skeleton


def _count_non_manifold_edges(faces: np.ndarray) -> int:
    edges = {}
    for a, b, c in faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            k = (u, v) if u < v else (v, u)
            edges[k] = edges.get(k, 0) + 1
    return sum(1 for cnt in edges.values() if cnt != 2)


def test_avian_morphology_chicken_proportions_and_compat():
    morph = MorphologyRegistry.get("avian")
    assert isinstance(morph, AvianMorphology)
    assert isinstance(morph, BipedMorphology)  # backward compatibility
    skel = Skeleton.from_morphology(morph)
    assert {"Hips", "Spine", "Chest", "Neck", "Head", "Beak", "LeftToes", "RightToes", "Tail_3"}.issubset(skel.joints)

    ys = [float(j.rest_world_pos[1]) for j in skel.joints.values()]
    assert 0.42 <= (max(ys) - min(ys)) <= 0.62, f"Expected chicken proportions, got height={max(ys)-min(ys):.3f}m"
    # Folded flank wings sit close to torso (not T-pose airplane wings)
    assert abs(float(skel.joints["LeftWing_Tip"].rest_world_pos[0])) < 0.16
    assert abs(float(skel.joints["RightWing_Tip"].rest_world_pos[0])) < 0.16
    # Upturned chicken tail rises higher than hips
    assert float(skel.joints["Tail_3"].rest_world_pos[1]) > float(skel.joints["Hips"].rest_world_pos[1]) + 0.08


def test_sculpted_avian_mesh_watertight_and_uv_regions():
    skel = Skeleton.from_morphology(AvianMorphology())
    v, n, uv, f, ji, jw = build_sculpted_avian_mesh(skel)
    assert len(v) > 300 and len(f) > 500
    assert _count_non_manifold_edges(f) == 0
    areas = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    assert int(np.sum(areas < 1e-7)) == 0
    assert np.allclose(np.sum(jw, axis=1), 1.0, atol=1e-4)
    # Chicken comb rises above Head bone, toes grounded near y=0
    assert float(v[:, 1].max()) > float(skel.joints["Head"].rest_world_pos[1]) + 0.04
    assert float(v[:, 1].min()) >= -0.005

    # Ensure multiple atlas quadrants are actively populated (body, wing, tail, comb, beak/leg, eye)
    tex = generate_avian_chicken_texture(256)
    assert tex.shape == (256, 256, 3) and tex.dtype == np.uint8
    comb_rgb = tex[140:180, 140:180].mean(axis=(0, 1))
    beak_rgb = tex[140:180, 200:240].mean(axis=(0, 1))
    assert comb_rgb[0] > 160 and comb_rgb[0] > comb_rgb[1] * 2.5  # Crimson red comb
    assert beak_rgb[0] > 180 and beak_rgb[1] > 130 and beak_rgb[2] < 100  # Golden-ochre beak/legs
    # Verify UVs actually land inside comb (red) & beak/leg (yellow) & wing & tail patches
    assert np.any((uv[:, 0] > 0.52) & (uv[:, 0] < 0.72) & (uv[:, 1] > 0.52) & (uv[:, 1] < 0.72))
    assert np.any((uv[:, 0] > 0.78) & (uv[:, 1] > 0.52) & (uv[:, 1] < 0.72))
    assert np.any((uv[:, 0] > 0.52) & (uv[:, 1] < 0.48))
    assert np.any((uv[:, 0] < 0.48) & (uv[:, 1] > 0.52))


def test_legacy_biped_flying_bird_mesh_still_watertight():
    skel = Skeleton.from_morphology(BipedMorphology(with_tail=True))
    v, n, uv, f, ji, jw = build_sculpted_avian_mesh(skel)
    assert _count_non_manifold_edges(f) == 0
    assert np.allclose(np.sum(jw, axis=1), 1.0, atol=1e-4)


def test_avian_lifter_ground_walking_vs_airborne_flapping():
    # Construct synthetic 15-kpt CUB-200 sequence
    knames = [
        "back", "bill", "belly", "breast", "crown", "forehead",
        "left_eye", "left_leg", "left_wing_shoulder", "nape",
        "right_eye", "right_leg", "right_wing_shoulder", "tail_tip", "throat",
    ]
    frames = []
    for t in range(30):
        shift = 0.004 * t
        bob = 0.015 * np.sin(0.6 * t)
        kdict = {}
        base_map = {
            "back": (0.48 + shift, 0.45 + bob),
            "bill": (0.62 + shift, 0.34 + bob),
            "belly": (0.48 + shift, 0.56 + bob),
            "breast": (0.55 + shift, 0.50 + bob),
            "crown": (0.58 + shift, 0.30 + bob),
            "forehead": (0.60 + shift, 0.31 + bob),
            "left_eye": (0.59 + shift, 0.32 + bob),
            "right_eye": (0.57 + shift, 0.32 + bob),
            "left_wing_shoulder": (0.50 + shift, 0.47 + bob),
            "right_wing_shoulder": (0.46 + shift, 0.47 + bob),
            "nape": (0.54 + shift, 0.36 + bob),
            "throat": (0.57 + shift, 0.39 + bob),
            "tail_tip": (0.32 + shift, 0.39 + bob),
            "left_leg": (0.51 + shift + 0.05 * np.cos(0.5 * t), 0.72 + 0.05 * np.sin(0.5 * t)),
            "right_leg": (0.46 + shift - 0.05 * np.cos(0.5 * t), 0.72 - 0.05 * np.sin(0.5 * t)),
        }
        for kn in knames:
            x, y = base_map[kn]
            kdict[kn] = {"x_norm": float(x), "y_norm": float(y), "confidence": 0.85}
        frames.append({"frame_index": t, "timestamp_sec": t / 15.0, "keypoints_2d": kdict})

    doc_walk = {
        "schema": "iris_learned_pose_2d_v1",
        "morphology": "avian",
        "posture_mode": "walking",
        "keypoint_names": knames,
        "frames": frames,
    }
    seq_w, skel_w, diag_w = LearnedCreaturePoseLifter().lift_from_dict(doc_walk)
    assert diag_w["detected_posture_mode"] == "ground_walking_folded_wings"
    # Legs must actively move (NOT frozen at rest like commit 2da190d!)
    lf_ys = [fr.joints["LeftFoot"].y for fr in seq_w]
    lf_zs = [fr.joints["LeftFoot"].z for fr in seq_w]
    assert max(lf_ys) - min(lf_ys) > 0.015
    assert max(lf_zs) - min(lf_zs) > 0.020
    assert min(lf_ys) >= 0.0  # No floor penetration
    # Wings remain tucked flush against flanks during walking
    assert max(abs(fr.joints["LeftWing_Tip"].x - fr.joints["Hips"].x) for fr in seq_w) < 0.16

    # Airborne flight posture spreads wings wide
    doc_fly = dict(doc_walk, posture_mode="flight")
    seq_f, _, diag_f = LearnedCreaturePoseLifter().lift_from_dict(doc_fly)
    assert diag_f["detected_posture_mode"] == "airborne_flapping"
    assert max(abs(fr.joints["LeftWing_Tip"].x - fr.joints["Hips"].x) for fr in seq_f) > 0.25


def test_glb_exporter_embeds_png_and_valid_header(tmp_path: Path):
    from PIL import Image

    skel = Skeleton.from_morphology(AvianMorphology())
    anim = SkeletalAnimation(
        name="GlbTest",
        fps=15.0,
        timestamps=np.array([0.0, 0.1], dtype=np.float32),
        root_joint_name=skel.root_name,
        root_translations=np.tile(skel.joints[skel.root_name].rest_world_pos, (2, 1)).astype(np.float32),
        rotations={jn: np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (2, 1)) for jn in skel.joints},
    )
    tex_p = tmp_path / "atlas.png"
    Image.fromarray(generate_avian_chicken_texture(64)).save(tex_p)

    glb_p = GlbExporter().export(skel, anim, tmp_path / "bird.glb", texture_path=str(tex_p))
    raw = glb_p.read_bytes()
    magic, ver, total_len = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67 and ver == 2 and total_len == len(raw)
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    assert json_type == 0x4E4F534A
    doc = json.loads(raw[20:20 + json_len].decode("utf-8").strip())
    assert doc["images"][0]["mimeType"] == "image/png"
    assert "bufferView" in doc["images"][0]
    assert "uri" not in doc["buffers"][0]
