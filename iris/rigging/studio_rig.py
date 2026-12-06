"""
Milestone 2 — Finalized, Replaceable Studio-Style Low-Poly Humanoid Rig.

Provides:
  1. `StudioHumanoidRig`: A clean, canonical 19-joint / 18-bone studio humanoid
     skeleton in standardized T-pose (1.86 m tall, +Y up, +Z forward, Mixamo /
     Blender / Unity / UE5-compatible naming) independent of any single video.
  2. Two genuinely distinct, watertight, UV-mapped, textured low-poly studio
     character meshes bound to the EXACT same 19-bone rest skeleton so meshes
     can be swapped onto identical retargeted motion without re-rigging:
       - `studio_athletic_runner`  (sleek athletic low-poly hero)
       - `studio_armored_sentinel` (heavy armored low-poly stylized sentinel)
  3. Procedural power-of-two (512x512) studio PBR diffuse textures (100% original,
     Apache 2.0, zero third-party asset restrictions).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from iris.export.gltf import GltfExporter
from iris.rigging.joints import JointNode
from iris.rigging.skeleton import BoneEdge, Skeleton


@dataclass
class StudioMeshAsset:
    """Complete watertight skinned mesh package ready for glTF/Blend/FBX export."""

    mesh_id: str
    display_name: str
    description: str
    vertices: np.ndarray        # (V, 3) float32
    normals: np.ndarray         # (V, 3) float32
    uvs: np.ndarray             # (V, 2) float32
    faces: np.ndarray           # (F, 3) uint32
    joint_indices: np.ndarray   # (V, 4) uint16
    joint_weights: np.ndarray   # (V, 4) float32
    texture_rgb: np.ndarray     # (512, 512, 3) uint8
    base_color_factor: Tuple[float, float, float, float]
    metallic_factor: float
    roughness_factor: float


class StudioHumanoidRig:
    """Canonical 19-joint / 18-bone studio humanoid T-pose skeleton."""

    NAME = "StudioHeroRig"
    HEIGHT_M = 1.86

    # Canonical studio T-pose joints (+Y up, +X right, +Z forward, sole at y=0.0)
    REST_JOINTS: Dict[str, Tuple[float, float, float]] = {
        "Hips":          (0.00, 1.04, 0.00),
        "Spine":         (0.00, 1.22, 0.00),
        "Chest":         (0.00, 1.44, 0.00),
        "Neck":          (0.00, 1.60, 0.00),
        "Head":          (0.00, 1.74, 0.00),
        "LeftShoulder":  (-0.10, 1.49, 0.00),
        "LeftArm":       (-0.22, 1.48, 0.00),
        "LeftForeArm":   (-0.52, 1.48, 0.00),
        "LeftHand":      (-0.79, 1.48, 0.00),
        "RightShoulder": (0.10, 1.49, 0.00),
        "RightArm":      (0.22, 1.48, 0.00),
        "RightForeArm":  (0.52, 1.48, 0.00),
        "RightHand":     (0.79, 1.48, 0.00),
        "LeftUpLeg":     (-0.11, 0.99, 0.00),
        "LeftLeg":       (-0.11, 0.53, 0.00),
        "LeftFoot":      (-0.11, 0.09, 0.00),
        "RightUpLeg":    (0.11, 0.99, 0.00),
        "RightLeg":      (0.11, 0.53, 0.00),
        "RightFoot":     (0.11, 0.09, 0.00),
    }

    BONE_LINKS: List[Tuple[str, str, str]] = [
        ("Hips", "Spine", "Bone_Hips_Spine"),
        ("Spine", "Chest", "Bone_Spine_Chest"),
        ("Chest", "Neck", "Bone_Chest_Neck"),
        ("Neck", "Head", "Bone_Neck_Head"),
        ("Chest", "LeftShoulder", "Bone_Chest_LeftShoulder"),
        ("LeftShoulder", "LeftArm", "Bone_LeftShoulder_LeftArm"),
        ("LeftArm", "LeftForeArm", "Bone_LeftArm_LeftForeArm"),
        ("LeftForeArm", "LeftHand", "Bone_LeftForeArm_LeftHand"),
        ("Chest", "RightShoulder", "Bone_Chest_RightShoulder"),
        ("RightShoulder", "RightArm", "Bone_RightShoulder_RightArm"),
        ("RightArm", "RightForeArm", "Bone_RightArm_RightForeArm"),
        ("RightForeArm", "RightHand", "Bone_RightForeArm_RightHand"),
        ("Hips", "LeftUpLeg", "Bone_Hips_LeftUpLeg"),
        ("LeftUpLeg", "LeftLeg", "Bone_LeftUpLeg_LeftLeg"),
        ("LeftLeg", "LeftFoot", "Bone_LeftLeg_LeftFoot"),
        ("Hips", "RightUpLeg", "Bone_Hips_RightUpLeg"),
        ("RightUpLeg", "RightLeg", "Bone_RightUpLeg_RightLeg"),
        ("RightLeg", "RightFoot", "Bone_RightLeg_RightFoot"),
    ]

    @classmethod
    def build_skeleton(cls) -> Skeleton:
        """Constructs the canonical studio skeleton with validated hierarchy."""
        skel = Skeleton(name=cls.NAME, root_name="Hips")

        parent_map: Dict[str, str] = {}
        children_map: Dict[str, List[str]] = {k: [] for k in cls.REST_JOINTS}
        for p, c, _ in cls.BONE_LINKS:
            parent_map[c] = p
            children_map[p].append(c)

        for j_name, coords in cls.REST_JOINTS.items():
            pos = np.array(coords, dtype=np.float32)
            parent = parent_map.get(j_name)
            p_pos = np.array(cls.REST_JOINTS[parent], dtype=np.float32) if parent else pos
            skel.joints[j_name] = JointNode(
                name=j_name,
                parent_name=parent,
                children_names=children_map[j_name],
                rest_world_pos=pos.copy(),
                world_pos=pos.copy(),
                local_pos=(pos - p_pos).copy(),
            )

        for p_name, c_name, b_name in cls.BONE_LINKS:
            length = float(np.linalg.norm(skel.joints[c_name].rest_world_pos - skel.joints[p_name].rest_world_pos))
            skel.bones[b_name] = BoneEdge(
                name=b_name,
                parent_joint=p_name,
                child_joint=c_name,
                rest_length=max(length, 0.05),
            )

        skel.validate()
        return skel


# ---------------------------------------------------------------------------
# Watertight Low-Poly Geometry & Skinning Primitives
# ---------------------------------------------------------------------------

def _ortho_basis(axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = axis / (np.linalg.norm(axis) + 1e-8)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(d[2]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    u = np.cross(ref, d)
    u = u / (np.linalg.norm(u) + 1e-8)
    v = np.cross(d, u)
    v = v / (np.linalg.norm(v) + 1e-8)
    return u.astype(np.float32), v.astype(np.float32), d.astype(np.float32)


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    norms = np.zeros_like(verts, dtype=np.float32)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(norms, faces[:, k], fn)
    lens = np.linalg.norm(norms, axis=1, keepdims=True)
    lens[lens < 1e-8] = 1.0
    return (norms / lens).astype(np.float32)


def _ensure_outward_winding(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Flips winding if signed volume of a closed component is negative."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    signed_vol6 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))))
    if signed_vol6 < 0.0:
        return faces[:, [0, 2, 1]].copy()
    return faces


def _build_closed_tube(
    centers: List[np.ndarray],
    radii_u: List[float],
    radii_v: List[float],
    ring_weights: List[List[Tuple[int, float]]],
    slices: int = 12,
    u_band: Tuple[float, float] = (0.0, 1.0),
    v_band: Tuple[float, float] = (0.0, 1.0),
    axis_hint: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs a 100% watertight, outward-wound closed lofted low-poly tube
    with polar end-caps, clean cylindrical UVs, and per-ring multi-joint weights.
    """
    R = len(centers)
    main_axis = axis_hint if axis_hint is not None else (centers[-1] - centers[0])
    u_vec, v_vec, _ = _ortho_basis(main_axis)

    verts: List[np.ndarray] = []
    uvs: List[List[float]] = []
    j_idx: List[List[int]] = []
    j_w: List[List[float]] = []

    def encode_weights(pairs: List[Tuple[int, float]]) -> Tuple[List[int], List[float]]:
        ji = [0, 0, 0, 0]
        jw = [0.0, 0.0, 0.0, 0.0]
        for k, (j, w) in enumerate(pairs[:4]):
            ji[k] = int(j)
            jw[k] = float(w)
        return ji, jw

    # Bottom cap center (index 0)
    verts.append(centers[0].astype(np.float32))
    uvs.append([(u_band[0] + u_band[1]) * 0.5, v_band[0]])
    ji0, jw0 = encode_weights(ring_weights[0])
    j_idx.append(ji0)
    j_w.append(jw0)

    # Rings
    for r in range(R):
        t = r / float(max(1, R - 1))
        vv = v_band[0] + t * (v_band[1] - v_band[0])
        ji_r, jw_r = encode_weights(ring_weights[r])
        for s in range(slices):
            theta = 2.0 * math.pi * s / float(slices)
            uu = u_band[0] + (s / float(slices)) * (u_band[1] - u_band[0])
            pt = centers[r] + radii_u[r] * math.cos(theta) * u_vec + radii_v[r] * math.sin(theta) * v_vec
            verts.append(pt.astype(np.float32))
            uvs.append([uu, vv])
            j_idx.append(ji_r)
            j_w.append(jw_r)

    # Top cap center
    top_center_idx = len(verts)
    verts.append(centers[-1].astype(np.float32))
    uvs.append([(u_band[0] + u_band[1]) * 0.5, v_band[1]])
    ji_end, jw_end = encode_weights(ring_weights[-1])
    j_idx.append(ji_end)
    j_w.append(jw_end)

    faces: List[List[int]] = []
    # Bottom cap fan
    for s in range(slices):
        s_next = (s + 1) % slices
        faces.append([0, 1 + s_next, 1 + s])

    # Side quads
    for r in range(R - 1):
        b0 = 1 + r * slices
        b1 = 1 + (r + 1) * slices
        for s in range(slices):
            s_next = (s + 1) % slices
            faces.append([b0 + s, b0 + s_next, b1 + s_next])
            faces.append([b0 + s, b1 + s_next, b1 + s])

    # Top cap fan
    b_last = 1 + (R - 1) * slices
    for s in range(slices):
        s_next = (s + 1) % slices
        faces.append([b_last + s, b_last + s_next, top_center_idx])

    v_arr = np.array(verts, dtype=np.float32)
    f_arr = _ensure_outward_winding(v_arr, np.array(faces, dtype=np.uint32))
    return (
        v_arr,
        np.array(uvs, dtype=np.float32),
        f_arr,
        np.array(j_idx, dtype=np.uint16),
        np.array(j_w, dtype=np.float32),
    )


def _build_closed_box(
    center: np.ndarray,
    half_extents: Tuple[float, float, float],
    weights: List[Tuple[int, float]],
    u_band: Tuple[float, float] = (0.0, 1.0),
    v_band: Tuple[float, float] = (0.0, 1.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds a watertight closed 8-vertex / 12-triangle faceted low-poly box."""
    hx, hy, hz = half_extents
    local_corners = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
    ], dtype=np.float32)
    v_arr = local_corners + center.astype(np.float32)
    f_arr = np.array([
        [0, 2, 1], [0, 3, 2],  # -Z
        [4, 5, 6], [4, 6, 7],  # +Z
        [0, 1, 5], [0, 5, 4],  # -Y
        [3, 7, 6], [3, 6, 2],  # +Y
        [0, 4, 7], [0, 7, 3],  # -X
        [1, 2, 6], [1, 6, 5],  # +X
    ], dtype=np.uint32)
    f_arr = _ensure_outward_winding(v_arr, f_arr)
    u0, u1 = u_band
    v0, v1 = v_band
    uv_arr = np.array([
        [u0, v0], [u1, v0], [u1, v1], [u0, v1],
        [u0, v0], [u1, v0], [u1, v1], [u0, v1],
    ], dtype=np.float32)
    ji = np.zeros((8, 4), dtype=np.uint16)
    jw = np.zeros((8, 4), dtype=np.float32)
    for k, (j, w) in enumerate(weights[:4]):
        ji[:, k] = int(j)
        jw[:, k] = float(w)
    return v_arr, uv_arr, f_arr, ji, jw


def _make_studio_texture(
    primary_rgb: Tuple[int, int, int],
    secondary_rgb: Tuple[int, int, int],
    accent_rgb: Tuple[int, int, int],
    panel_style: str = "athletic",
) -> np.ndarray:
    """Generates a crisp power-of-two (512x512) procedural studio albedo PNG."""
    size = 512
    img = Image.new("RGB", (size, size), primary_rgb)
    draw = ImageDraw.Draw(img)

    # Top/bottom color blocking zones (torso, limbs, armor trim, visor)
    draw.rectangle([0, 0, size, 170], fill=secondary_rgb)
    draw.rectangle([0, 170, size, 350], fill=primary_rgb)
    draw.rectangle([0, 350, size, size], fill=secondary_rgb)

    # Crisp accent stripes & seams so UV stretching / deformation is immediately inspectable
    if panel_style == "athletic":
        for y in (168, 256, 348):
            draw.rectangle([0, y - 5, size, y + 5], fill=accent_rgb)
        for x in range(0, size, 64):
            draw.line([(x, 0), (x, size)], fill=(25, 42, 56), width=2)
        for y in range(0, size, 64):
            draw.line([(0, y), (size, y)], fill=(25, 42, 56), width=2)
    else:
        # Armored panel plates + rivets + gold trim
        for y in (80, 170, 260, 350, 440):
            draw.rectangle([0, y - 6, size, y + 6], fill=accent_rgb)
        for x in range(0, size, 64):
            draw.line([(x, 0), (x, size)], fill=(18, 20, 24), width=3)
            for y in range(32, size, 64):
                draw.ellipse([x + 12, y - 4, x + 20, y + 4], fill=accent_rgb)

    return np.array(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Replaceable Low-Poly Studio Character Mesh Generators
# ---------------------------------------------------------------------------

class StudioCharacterMeshLibrary:
    """Builds two distinct replaceable low-poly character meshes for StudioHumanoidRig."""

    @staticmethod
    def _assemble(
        parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        all_v, all_uv, all_f, all_ji, all_jw = [], [], [], [], []
        offset = 0
        for v, uv, f, ji, jw in parts:
            all_v.append(v)
            all_uv.append(uv)
            all_f.append(f + offset)
            all_ji.append(ji)
            all_jw.append(jw)
            offset += len(v)
        verts = np.vstack(all_v).astype(np.float32)
        uvs = np.vstack(all_uv).astype(np.float32)
        faces = np.vstack(all_f).astype(np.uint32)
        ji, jw = GltfExporter.sanitize_skin_influences(np.vstack(all_ji), np.vstack(all_jw))
        norms = _compute_vertex_normals(verts, faces)
        return verts, norms, uvs, faces, ji, jw

    @classmethod
    def build_athletic_runner(cls, skeleton: Skeleton) -> StudioMeshAsset:
        """
        Mesh A — 'Athletic Runner': Sleek, clean 12-sided low-poly studio hero
        with athletic torso taper, smooth limb lofts, visor head, and boots.
        """
        j_map = {n: i for i, n in enumerate(skeleton.joints.keys())}
        pos = {n: skeleton.joints[n].rest_world_pos for n in skeleton.joints}
        parts = []

        # 1. Continuous sculpted athletic torso (Hips -> Spine -> Chest -> Neck base)
        torso_centers = [
            pos["Hips"] + np.array([0.0, -0.10, 0.0], dtype=np.float32),
            pos["Hips"] + np.array([0.0, -0.02, 0.0], dtype=np.float32),
            pos["Hips"] + np.array([0.0, 0.05, 0.0], dtype=np.float32),
            pos["Spine"],
            (pos["Spine"] + pos["Chest"]) * 0.5,
            pos["Chest"],
            pos["Chest"] + np.array([0.0, 0.09, 0.0], dtype=np.float32),
            pos["Neck"],
        ]
        torso_ru = [0.140, 0.168, 0.156, 0.132, 0.152, 0.174, 0.152, 0.070]
        torso_rv = [0.096, 0.112, 0.102, 0.092, 0.106, 0.116, 0.098, 0.065]
        torso_w = [
            [(j_map["Hips"], 1.0)],
            [(j_map["Hips"], 0.92), (j_map["Spine"], 0.08)],
            [(j_map["Hips"], 0.60), (j_map["Spine"], 0.40)],
            [(j_map["Spine"], 0.75), (j_map["Chest"], 0.25)],
            [(j_map["Spine"], 0.30), (j_map["Chest"], 0.70)],
            [(j_map["Chest"], 0.90), (j_map["Neck"], 0.10)],
            [(j_map["Chest"], 0.75), (j_map["Neck"], 0.25)],
            [(j_map["Neck"], 0.80), (j_map["Chest"], 0.20)],
        ]
        parts.append(_build_closed_tube(torso_centers, torso_ru, torso_rv, torso_w, slices=12, v_band=(0.35, 0.70)))

        # 2. Neck & sculpted athletic head + sleek visor
        head_base = pos["Neck"] + np.array([0.0, -0.01, 0.0], dtype=np.float32)
        head_mid = pos["Head"]
        head_top = pos["Head"] + np.array([0.0, 0.12, 0.0], dtype=np.float32)
        parts.append(_build_closed_tube(
            [head_base, pos["Neck"] + np.array([0.0, 0.06, 0.0], dtype=np.float32), head_mid - np.array([0.0, 0.03, 0.0], dtype=np.float32), head_mid + np.array([0.0, 0.03, 0.0], dtype=np.float32), head_top],
            [0.062, 0.056, 0.092, 0.096, 0.045],
            [0.062, 0.058, 0.105, 0.108, 0.050],
            [
                [(j_map["Neck"], 0.85), (j_map["Head"], 0.15)],
                [(j_map["Neck"], 0.40), (j_map["Head"], 0.60)],
                [(j_map["Head"], 1.0)],
                [(j_map["Head"], 1.0)],
                [(j_map["Head"], 1.0)],
            ],
            slices=12,
            v_band=(0.05, 0.30),
        ))
        parts.append(_build_closed_box(
            pos["Head"] + np.array([0.0, 0.015, 0.092], dtype=np.float32),
            (0.068, 0.024, 0.022),
            [(j_map["Head"], 1.0)],
            u_band=(0.2, 0.8), v_band=(0.48, 0.52),
        ))

        # 3. Left & Right Arms (Shoulder bridge -> Upper Arm -> Forearm -> Hand)
        for side, sx in [("Left", -1.0), ("Right", 1.0)]:
            j_sh, j_arm, j_fa, j_ha = j_map[f"{side}Shoulder"], j_map[f"{side}Arm"], j_map[f"{side}ForeArm"], j_map[f"{side}Hand"]
            p_sh, p_arm, p_fa, p_ha = pos[f"{side}Shoulder"], pos[f"{side}Arm"], pos[f"{side}ForeArm"], pos[f"{side}Hand"]
            p_tip = p_ha + np.array([sx * 0.11, 0.0, 0.0], dtype=np.float32)
            arm_pts = [
                p_sh,
                p_arm,
                p_arm * 0.5 + p_fa * 0.5,
                p_fa,
                p_fa * 0.5 + p_ha * 0.5,
                p_ha,
                p_tip,
            ]
            arm_ru = [0.068, 0.064, 0.050, 0.044, 0.040, 0.030, 0.022]
            arm_rv = [0.064, 0.060, 0.048, 0.042, 0.036, 0.024, 0.016]
            arm_w = [
                [(j_sh, 0.75), (j_map["Chest"], 0.25)],
                [(j_arm, 0.75), (j_sh, 0.25)],
                [(j_arm, 0.85), (j_fa, 0.15)],
                [(j_arm, 0.35), (j_fa, 0.65)],
                [(j_fa, 0.85), (j_ha, 0.15)],
                [(j_ha, 0.80), (j_fa, 0.20)],
                [(j_ha, 1.0)],
            ]
            parts.append(_build_closed_tube(arm_pts, arm_ru, arm_rv, arm_w, slices=10, v_band=(0.35, 0.65)))

        # 4. Left & Right Legs (Rounded Hip Dome -> Thigh -> Knee -> Calf -> Ankle + Sleek Foot)
        for side in ("Left", "Right"):
            j_up, j_leg, j_ft = j_map[f"{side}UpLeg"], j_map[f"{side}Leg"], j_map[f"{side}Foot"]
            p_up, p_leg, p_ft = pos[f"{side}UpLeg"], pos[f"{side}Leg"], pos[f"{side}Foot"]
            leg_pts = [
                p_up + np.array([0.0, 0.04, 0.0], dtype=np.float32),
                p_up - np.array([0.0, 0.04, 0.0], dtype=np.float32),
                p_up * 0.5 + p_leg * 0.5,
                p_leg,
                p_leg * 0.65 + p_ft * 0.35,
                p_ft,
            ]
            leg_ru = [0.042, 0.078, 0.068, 0.054, 0.056, 0.038]
            leg_rv = [0.044, 0.080, 0.070, 0.056, 0.060, 0.042]
            leg_w = [
                [(j_map["Hips"], 0.65), (j_up, 0.35)],
                [(j_up, 0.75), (j_map["Hips"], 0.25)],
                [(j_up, 0.85), (j_leg, 0.15)],
                [(j_up, 0.35), (j_leg, 0.65)],
                [(j_leg, 0.85), (j_ft, 0.15)],
                [(j_ft, 0.75), (j_leg, 0.25)],
            ]
            parts.append(_build_closed_tube(leg_pts, leg_ru, leg_rv, leg_w, slices=10, v_band=(0.70, 0.95)))
            # Athletic shoe touching y=0.0
            parts.append(_build_closed_box(
                np.array([p_ft[0], 0.045, p_ft[2] + 0.055], dtype=np.float32),
                (0.048, 0.045, 0.105),
                [(j_ft, 1.0)],
                v_band=(0.80, 0.98),
            ))

        verts, norms, uvs, faces, ji, jw = cls._assemble(parts)
        tex = _make_studio_texture(
            primary_rgb=(32, 62, 92),
            secondary_rgb=(22, 34, 48),
            accent_rgb=(0, 215, 200),
            panel_style="athletic",
        )
        return StudioMeshAsset(
            mesh_id="studio_athletic_runner",
            display_name="Studio Athletic Runner (Low-Poly Hero)",
            description="Sleek 12-sided athletic low-poly humanoid character bound to canonical 19-bone StudioHeroRig.",
            vertices=verts,
            normals=norms,
            uvs=uvs,
            faces=faces,
            joint_indices=ji,
            joint_weights=jw,
            texture_rgb=tex,
            base_color_factor=(1.0, 1.0, 1.0, 1.0),
            metallic_factor=0.10,
            roughness_factor=0.45,
        )

    @classmethod
    def build_armored_sentinel(cls, skeleton: Skeleton) -> StudioMeshAsset:
        """
        Mesh B — 'Armored Sentinel': Visually distinct heavy stylized low-poly
        armored character (hexagonal cuirass, wide pauldrons, crested helmet,
        gauntlets, and heavy greaves) bound to the IDENTICAL 19-bone StudioHeroRig.
        """
        j_map = {n: i for i, n in enumerate(skeleton.joints.keys())}
        pos = {n: skeleton.joints[n].rest_world_pos for n in skeleton.joints}
        parts = []

        # 1. Heavy 8-sided armored torso cuirass + waist faulds
        torso_centers = [
            pos["Hips"] + np.array([0.0, -0.10, 0.0], dtype=np.float32),
            pos["Hips"],
            pos["Spine"],
            (pos["Spine"] + pos["Chest"]) * 0.5,
            pos["Chest"],
            pos["Chest"] + np.array([0.0, 0.10, 0.0], dtype=np.float32),
            pos["Neck"],
        ]
        torso_ru = [0.165, 0.175, 0.155, 0.195, 0.220, 0.185, 0.090]
        torso_rv = [0.120, 0.130, 0.115, 0.145, 0.160, 0.130, 0.085]
        torso_w = [
            [(j_map["Hips"], 1.0)],
            [(j_map["Hips"], 0.85), (j_map["Spine"], 0.15)],
            [(j_map["Spine"], 0.75), (j_map["Chest"], 0.25)],
            [(j_map["Spine"], 0.25), (j_map["Chest"], 0.75)],
            [(j_map["Chest"], 0.92), (j_map["Neck"], 0.08)],
            [(j_map["Chest"], 0.75), (j_map["Neck"], 0.25)],
            [(j_map["Neck"], 0.85), (j_map["Chest"], 0.15)],
        ]
        parts.append(_build_closed_tube(torso_centers, torso_ru, torso_rv, torso_w, slices=8, v_band=(0.35, 0.70)))

        # Armored chestplate & belt buckle blocks (distinct silhouette!)
        parts.append(_build_closed_box(
            pos["Chest"] + np.array([0.0, 0.01, 0.135], dtype=np.float32),
            (0.145, 0.095, 0.045),
            [(j_map["Chest"], 1.0)],
            v_band=(0.38, 0.62),
        ))
        parts.append(_build_closed_box(
            pos["Hips"] + np.array([0.0, 0.0, 0.118], dtype=np.float32),
            (0.125, 0.045, 0.032),
            [(j_map["Hips"], 1.0)],
            v_band=(0.15, 0.25),
        ))

        # 2. Faceted Armored Helmet + Dorsal Crest
        parts.append(_build_closed_tube(
            [
                pos["Neck"] - np.array([0.0, 0.01, 0.0], dtype=np.float32),
                pos["Head"] - np.array([0.0, 0.05, 0.0], dtype=np.float32),
                pos["Head"] + np.array([0.0, 0.04, 0.0], dtype=np.float32),
                pos["Head"] + np.array([0.0, 0.13, 0.0], dtype=np.float32),
            ],
            [0.082, 0.112, 0.116, 0.060],
            [0.082, 0.125, 0.128, 0.072],
            [
                [(j_map["Neck"], 0.75), (j_map["Head"], 0.25)],
                [(j_map["Head"], 1.0)],
                [(j_map["Head"], 1.0)],
                [(j_map["Head"], 1.0)],
            ],
            slices=8,
            v_band=(0.02, 0.28),
        ))
        # Helmet dorsal crest fin
        parts.append(_build_closed_box(
            pos["Head"] + np.array([0.0, 0.125, -0.01], dtype=np.float32),
            (0.022, 0.065, 0.110),
            [(j_map["Head"], 1.0)],
            v_band=(0.48, 0.54),
        ))

        # 3. Heavy Pauldrons + Armored Arms + Block Gauntlets
        for side, sx in [("Left", -1.0), ("Right", 1.0)]:
            j_sh, j_arm, j_fa, j_ha = j_map[f"{side}Shoulder"], j_map[f"{side}Arm"], j_map[f"{side}ForeArm"], j_map[f"{side}Hand"]
            p_sh, p_arm, p_fa, p_ha = pos[f"{side}Shoulder"], pos[f"{side}Arm"], pos[f"{side}ForeArm"], pos[f"{side}Hand"]

            # Broad armored shoulder pauldron
            parts.append(_build_closed_box(
                p_arm + np.array([sx * 0.03, 0.055, 0.0], dtype=np.float32),
                (0.095, 0.078, 0.098),
                [(j_sh, 0.55), (j_arm, 0.45)],
                v_band=(0.05, 0.25),
            ))
            # Armored limb shaft
            arm_pts = [p_sh, p_arm, p_arm * 0.5 + p_fa * 0.5, p_fa, p_fa * 0.5 + p_ha * 0.5, p_ha]
            arm_ru = [0.072, 0.074, 0.062, 0.056, 0.066, 0.048]
            arm_rv = [0.072, 0.074, 0.062, 0.056, 0.066, 0.048]
            arm_w = [
                [(j_sh, 0.75), (j_map["Chest"], 0.25)],
                [(j_arm, 0.80), (j_sh, 0.20)],
                [(j_arm, 0.85), (j_fa, 0.15)],
                [(j_arm, 0.30), (j_fa, 0.70)],
                [(j_fa, 0.85), (j_ha, 0.15)],
                [(j_ha, 0.85), (j_fa, 0.15)],
            ]
            parts.append(_build_closed_tube(arm_pts, arm_ru, arm_rv, arm_w, slices=8, v_band=(0.35, 0.65)))
            # Heavy gauntlet fist
            parts.append(_build_closed_box(
                p_ha + np.array([sx * 0.06, 0.0, 0.0], dtype=np.float32),
                (0.068, 0.048, 0.052),
                [(j_ha, 1.0)],
                v_band=(0.15, 0.30),
            ))

        # 4. Armored Thigh Cuisses + Knee Guards + Heavy Greaves & Sabatons
        for side in ("Left", "Right"):
            j_up, j_leg, j_ft = j_map[f"{side}UpLeg"], j_map[f"{side}Leg"], j_map[f"{side}Foot"]
            p_up, p_leg, p_ft = pos[f"{side}UpLeg"], pos[f"{side}Leg"], pos[f"{side}Foot"]
            leg_pts = [
                p_up + np.array([0.0, 0.04, 0.0], dtype=np.float32),
                p_up - np.array([0.0, 0.05, 0.0], dtype=np.float32),
                p_up * 0.5 + p_leg * 0.5,
                p_leg,
                p_leg * 0.5 + p_ft * 0.5,
                p_ft,
            ]
            leg_ru = [0.048, 0.092, 0.086, 0.070, 0.082, 0.062]
            leg_rv = [0.050, 0.094, 0.088, 0.074, 0.086, 0.066]
            leg_w = [
                [(j_map["Hips"], 0.65), (j_up, 0.35)],
                [(j_up, 0.75), (j_map["Hips"], 0.25)],
                [(j_up, 0.85), (j_leg, 0.15)],
                [(j_up, 0.35), (j_leg, 0.65)],
                [(j_leg, 0.85), (j_ft, 0.15)],
                [(j_ft, 0.75), (j_leg, 0.25)],
            ]
            parts.append(_build_closed_tube(leg_pts, leg_ru, leg_rv, leg_w, slices=8, v_band=(0.70, 0.95)))
            # Knee guard plate
            parts.append(_build_closed_box(
                p_leg + np.array([0.0, 0.01, 0.078], dtype=np.float32),
                (0.062, 0.062, 0.032),
                [(j_leg, 0.75), (j_up, 0.25)],
                v_band=(0.48, 0.56),
            ))
            # Heavy sabaton boot touching y=0.0
            parts.append(_build_closed_box(
                np.array([p_ft[0], 0.055, p_ft[2] + 0.060], dtype=np.float32),
                (0.064, 0.055, 0.120),
                [(j_ft, 1.0)],
                v_band=(0.75, 0.98),
            ))

        verts, norms, uvs, faces, ji, jw = cls._assemble(parts)
        tex = _make_studio_texture(
            primary_rgb=(48, 52, 60),
            secondary_rgb=(30, 33, 39),
            accent_rgb=(225, 165, 40),
            panel_style="armored",
        )
        return StudioMeshAsset(
            mesh_id="studio_armored_sentinel",
            display_name="Studio Armored Sentinel (Low-Poly Heavy)",
            description="Heavy stylized armored low-poly humanoid character bound to the IDENTICAL 19-bone StudioHeroRig.",
            vertices=verts,
            normals=norms,
            uvs=uvs,
            faces=faces,
            joint_indices=ji,
            joint_weights=jw,
            texture_rgb=tex,
            base_color_factor=(1.0, 1.0, 1.0, 1.0),
            metallic_factor=0.55,
            roughness_factor=0.35,
        )
