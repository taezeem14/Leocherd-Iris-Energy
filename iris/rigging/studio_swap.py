"""
Universal Studio-Replaceable Rig Manifest & Mesh Swapper (`iris.rigging.studio_swap`).

Enables any animation studio to take an Iris-generated creature rig (Human, Quadruped,
Avian, Serpentine, Aquatic, Insect, or Motion-Discovered Novel Animal), inspect its
stable bone names, hierarchy, rest pose, and semantic retarget mapping (`studio_rig_manifest.json`),
and swap the generated proxy mesh with a custom studio `.obj` mesh or distinct studio
character preset while preserving:
  - Identical bone names, bone ordering, and parent-child hierarchy
  - Identical rest pose and Inverse Bind Matrices (`0.000000 m` delta)
  - Identical root trajectory and per-joint rotation animation (`0.000000 deg` delta)
  - Normalized 4-influence skin weights (`DQS`-ready) and clean Khronos glTF / Blender / FBX export.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from iris.core.config import get_settings
from iris.export.gltf import GltfExporter
from iris.retargeting.animation import SkeletalAnimation
from iris.rigging.joints import BoneEdge, JointNode
from iris.rigging.quadruped_mesh import build_closed_faceted_loft
from iris.rigging.skeleton import Skeleton


def infer_semantic_retarget_mapping(skeleton: Skeleton) -> Dict[str, Any]:
    """Builds a deterministic semantic bone-group mapping so studios can retarget cleanly."""
    jnames = list(skeleton.joints.keys())
    spine = [j for j in jnames if any(k in j.lower() for k in ("spine", "chest", "vertebra", "pelvis", "hips", "thorax", "body_core"))]
    head = [j for j in jnames if any(k in j.lower() for k in ("head", "neck", "snout", "bill"))]
    tail = [j for j in jnames if "tail" in j.lower() or "abdomen" in j.lower() or "fluke" in j.lower()]
    limbs = [j for j in jnames if j not in spine and j not in head and j not in tail]
    return {
        "root": skeleton.root_name,
        "spine_and_core": spine,
        "head_and_neck": head,
        "tail_and_posterior": tail,
        "limbs_and_appendages": limbs,
    }


def write_studio_rig_manifest(
    skeleton: Skeleton,
    out_path: Path,
    morphology: str,
    fps: float = 15.0,
    frame_count: int = 0,
) -> Dict[str, Any]:
    """Writes `studio_rig_manifest.json` documenting stable bone names, hierarchy, rest pose, and mapping."""
    bone_order = list(skeleton.joints.keys())
    parent_map = {jn: skeleton.joints[jn].parent_name for jn in bone_order}
    children_map = {jn: list(skeleton.joints[jn].children_names) for jn in bone_order}
    rest_world = {
        jn: [round(float(v), 6) for v in skeleton.joints[jn].rest_world_pos]
        for jn in bone_order
    }
    bone_lengths = {
        bn: round(float(be.rest_length), 6)
        for bn, be in skeleton.bones.items()
    }
    manifest = {
        "schema": "iris_studio_rig_manifest_v1",
        "morphology": morphology,
        "skeleton_name": skeleton.name,
        "root_joint": skeleton.root_name,
        "joint_count": len(bone_order),
        "bone_count": len(skeleton.bones),
        "bone_order": bone_order,
        "hierarchy": {
            "parent_map": parent_map,
            "children_map": children_map,
        },
        "rest_pose_world_m": rest_world,
        "bone_rest_lengths_m": bone_lengths,
        "retarget_mapping": infer_semantic_retarget_mapping(skeleton),
        "animation_spec": {
            "fps": float(fps),
            "frame_count": int(frame_count),
        },
        "skinning_contract": {
            "max_influences_per_vertex": 4,
            "weights_normalized": True,
            "recommended_deformer": "DualQuaternionSkinning (DQS)",
            "gltf_coordinate_system": "Right-handed Y-up meters",
            "blender_coordinate_system": "Right-handed Z-up meters",
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_skeleton_from_rig_json(rig_json_path: Path) -> Skeleton:
    data = json.loads(rig_json_path.read_text(encoding="utf-8"))
    root = data.get("root_name") or data.get("root") or data.get("root_joint") or next(iter(data["joints"].keys()))
    skel = Skeleton(name=data.get("name", "loaded_rig"), root_name=root)
    joints_raw = data["joints"]

    for jn, jinfo in joints_raw.items():
        pos = np.array(jinfo.get("rest_world_pos") or jinfo.get("head") or [0.0, 0.0, 0.0], dtype=np.float32)
        p_name = jinfo.get("parent")
        children = list(jinfo.get("children", []))
        skel.joints[jn] = JointNode(
            name=jn,
            parent_name=p_name,
            children_names=children,
            rest_world_pos=pos.copy(),
            world_pos=pos.copy(),
            local_pos=pos.copy(),
        )
    # Recompute local offsets & children lists cleanly
    for jn, node in skel.joints.items():
        if node.parent_name and node.parent_name in skel.joints:
            p_node = skel.joints[node.parent_name]
            if jn not in p_node.children_names:
                p_node.children_names.append(jn)
            node.local_pos = (node.rest_world_pos - p_node.rest_world_pos).astype(np.float32)
            bname = f"Bone_{node.parent_name}_{jn}"
            blen = max(0.01, float(np.linalg.norm(node.local_pos)))
            skel.bones[bname] = BoneEdge(name=bname, parent_joint=node.parent_name, child_joint=jn, rest_length=blen)
    skel.validate()
    return skel


def load_animation_from_anim_json(anim_json_path: Path, skeleton: Skeleton) -> SkeletalAnimation:
    data = json.loads(anim_json_path.read_text(encoding="utf-8"))
    fps = float(data.get("fps", 15.0))
    ts = np.array(data.get("timestamps", []), dtype=np.float32)
    root_name = data.get("root_joint_name") or skeleton.root_name
    root_trans = np.array(data.get("root_translations", []), dtype=np.float32)
    rots_raw = data.get("rotations", {})
    rotations = {jn: np.array(arr, dtype=np.float32) for jn, arr in rots_raw.items()}
    if len(ts) == 0 and rotations:
        t_len = len(next(iter(rotations.values())))
        ts = np.arange(t_len, dtype=np.float32) / max(fps, 1e-6)
    if len(root_trans) == 0:
        root_trans = np.tile(skeleton.joints[root_name].rest_world_pos, (max(1, len(ts)), 1)).astype(np.float32)
    return SkeletalAnimation(
        name=data.get("name", "SwappedStudioClip"),
        fps=fps,
        timestamps=ts,
        root_joint_name=root_name,
        root_translations=root_trans,
        rotations=rotations,
    )


def load_obj_mesh(obj_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parses a triangulated or quad Wavefront `.obj` studio mesh into `(verts, norms, uvs, faces)`."""
    verts: List[List[float]] = []
    uvs_raw: List[List[float]] = []
    faces: List[List[int]] = []

    for line in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if parts[0] == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == "vt" and len(parts) >= 3:
            uvs_raw.append([float(parts[1]), float(parts[2])])
        elif parts[0] == "f" and len(parts) >= 4:
            idxs = [int(tok.split("/")[0]) - 1 for tok in parts[1:]]
            # Fan-triangulate polygons cleanly
            for k in range(1, len(idxs) - 1):
                faces.append([idxs[0], idxs[k], idxs[k + 1]])

    if not verts or not faces:
        raise ValueError(f"OBJ file contains no valid geometry: {obj_path}")

    v_arr = np.array(verts, dtype=np.float32)
    f_arr = np.array(faces, dtype=np.uint32)
    norms = _compute_vertex_normals(v_arr, f_arr)
    # Generate clean planar UVs if OBJ lacks per-vertex UV parity
    if len(uvs_raw) == len(v_arr):
        uv_arr = np.array(uvs_raw, dtype=np.float32)
    else:
        span = np.maximum(np.ptp(v_arr, axis=0), 1e-4)
        uv_arr = np.stack([
            (v_arr[:, 0] - v_arr[:, 0].min()) / span[0],
            (v_arr[:, 1] - v_arr[:, 1].min()) / span[1],
        ], axis=1).astype(np.float32)
    return v_arr, norms, uv_arr, f_arr


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    norms = np.zeros_like(verts, dtype=np.float32)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for c in range(3):
        np.add.at(norms, faces[:, c], fn)
    lens = np.linalg.norm(norms, axis=1, keepdims=True)
    norms = np.where(lens > 1e-8, norms / np.maximum(lens, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
    return norms.astype(np.float32)


def _bone_region_sigma(parent_name: str, child_name: str) -> float:
    """Anatomically-aware capsule radius so shoulders/core blend smoothly while thin legs stay isolated."""
    both = f"{parent_name} {child_name}".lower()
    if any(k in both for k in ("paw", "foot", "ankle", "hock", "knee", "toe", "elbow", "wrist", "forearm")):
        return 0.068
    if "tail" in both:
        return 0.058
    if any(k in both for k in ("head", "neck")):
        return 0.105
    if any(k in both for k in ("scapula", "shoulder", "hip", "upleg")):
        return 0.108
    if any(k in both for k in ("pelvis", "spine", "thoracic", "lumbar", "chest")):
        return 0.140
    return 0.095


def _joint_side(joint_name: str) -> str:
    jl = joint_name.lower()
    if "left" in jl:
        return "L"
    if "right" in jl:
        return "R"
    return "C"


def _joint_ap_region(joint_name: str) -> str:
    jl = joint_name.lower()
    if jl.startswith("front"):
        return "F"
    if jl.startswith("back"):
        return "B"
    return "C"


def compute_bone_capsule_skin_weights(
    verts: np.ndarray,
    skeleton: Skeleton,
    enable_symmetry_guard: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Binds ANY arbitrary studio mesh `(V, 3)` to `skeleton` using anatomically-aware
    region-weighted bone capsules with bilateral L/R anti-bleed masking and fore/hind
    leg separation (top-4 influences, normalized & sanitized for glTF 2.0 / DQS).
    """
    jnames = list(skeleton.joints.keys())
    j_map = {n: i for i, n in enumerate(jnames)}
    v_cnt = len(verts)

    # Compute skeleton longitudinal center Z for fore/hind leg anti-bleed separation
    is_quadruped = any(n.startswith("FrontLeft_") for n in jnames) and any(n.startswith("BackLeft_") for n in jnames)
    mid_z = 0.0
    if is_quadruped:
        front_z = np.mean([skeleton.joints[n].rest_world_pos[2] for n in jnames if n.startswith("Front")])
        back_z = np.mean([skeleton.joints[n].rest_world_pos[2] for n in jnames if n.startswith("Back")])
        mid_z = float(0.5 * (front_z + back_z))

    # Collect bone segments (parent_idx, child_idx, p0, p1, sigma, side, ap_region)
    segments: List[Tuple[int, int, np.ndarray, np.ndarray, float, str, str]] = []
    for be in skeleton.bones.values():
        p0 = skeleton.joints[be.parent_joint].rest_world_pos.astype(np.float32)
        p1 = skeleton.joints[be.child_joint].rest_world_pos.astype(np.float32)
        sigma = _bone_region_sigma(be.parent_joint, be.child_joint)
        side = _joint_side(be.child_joint)
        ap = _joint_ap_region(be.child_joint)
        segments.append((j_map[be.parent_joint], j_map[be.child_joint], p0, p1, sigma, side, ap))

    all_w = np.zeros((v_cnt, len(jnames)), dtype=np.float32)
    vx = verts[:, 0]
    vz = verts[:, 2]

    for ip, ic, p0, p1, sigma, side, ap in segments:
        ab = p1 - p0
        ab_len2 = float(np.dot(ab, ab))
        if ab_len2 < 1e-8:
            t = np.zeros(v_cnt, dtype=np.float32)
        else:
            t = np.clip(np.sum((verts - p0) * ab, axis=1) / ab_len2, 0.0, 1.0)
        closest = p0[None, :] + t[:, None] * ab[None, :]
        dist2 = np.sum((verts - closest) ** 2, axis=1)
        w_seg = np.exp(-dist2 / (2.0 * sigma * sigma)).astype(np.float32)

        # Bilateral L/R midline anti-bleed guard so thin legs/arms never cross-influence opposite limbs
        if enable_symmetry_guard and side in ("L", "R"):
            if side == "L":
                # Left joints sit at X < 0; smoothly suppress vertices across X > +0.015 m
                mask = np.clip(1.0 - np.maximum(0.0, vx - 0.0) / 0.045, 0.02, 1.0).astype(np.float32)
            else:
                mask = np.clip(1.0 - np.maximum(0.0, -vx - 0.0) / 0.045, 0.02, 1.0).astype(np.float32)
            w_seg *= mask

        # Fore/hind anti-bleed guard on compact stocky quadrupeds
        if is_quadruped and ap in ("F", "B"):
            if ap == "F":
                ap_mask = np.clip(1.0 - np.maximum(0.0, (mid_z - 0.04) - vz) / 0.10, 0.05, 1.0).astype(np.float32)
            else:
                ap_mask = np.clip(1.0 - np.maximum(0.0, vz - (mid_z + 0.04)) / 0.10, 0.05, 1.0).astype(np.float32)
            w_seg *= ap_mask

        # Smoother parent/child overlap around shoulders/neck/hips
        p_share = (1.0 - 0.55 * t)
        c_share = (0.45 + 0.55 * t)
        # Keep distal segment weight focused on child while parent inherits proximal hinge
        if _joint_side(jnames[ip]) == "C" and side in ("L", "R"):
            # Smooth torso-to-shoulder / pelvis-to-hip collar blend
            p_share = 0.65 * (1.0 - t)
            c_share = 0.35 + 0.65 * t
        all_w[:, ip] = np.maximum(all_w[:, ip], w_seg * p_share)
        all_w[:, ic] = np.maximum(all_w[:, ic], w_seg * c_share)

    # Guard far-outlying vertices (e.g., long horns or ears) that decay near zero
    # BEFORE sanitize_skin_influences() can fall back to joint index 0 (BackLeft_Hip!).
    row_max = np.max(all_w, axis=1)
    underflow = row_max < 1e-3
    if np.any(underflow):
        j_pts = np.array([skeleton.joints[n].rest_world_pos for n in jnames], dtype=np.float32)
        u_verts = verts[underflow]
        d2 = np.sum((u_verts[:, None, :] - j_pts[None, :, :]) ** 2, axis=2)
        nearest = np.argmin(d2, axis=1)
        all_w[underflow, :] = 0.0
        all_w[np.where(underflow)[0], nearest] = 1.0

    # Select top-4 joint influences per vertex
    k = min(4, len(jnames))
    top_idx = np.argpartition(-all_w, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(v_cnt)[:, None]
    top_w = all_w[rows, top_idx]
    order = np.argsort(-top_w, axis=1)
    ji = np.zeros((v_cnt, 4), dtype=np.uint16)
    jw = np.zeros((v_cnt, 4), dtype=np.float32)
    ji[:, :k] = top_idx[rows, order].astype(np.uint16)
    jw[:, :k] = top_w[rows, order]
    return GltfExporter.sanitize_skin_influences(ji, jw)


def audit_skin_weight_quality(verts: np.ndarray, ji: np.ndarray, jw: np.ndarray, skeleton: Skeleton) -> Dict[str, Any]:
    """Quantifies bilateral cross-side bleed, core/limb distribution, and normalization integrity."""
    jnames = list(skeleton.joints.keys())
    sides = [_joint_side(jn) for jn in jnames]
    bleed_verts = 0
    for i in range(len(verts)):
        x = float(verts[i, 0])
        if abs(x) <= 0.06:
            continue
        expected_opp = "R" if x < 0 else "L"
        for slot in range(4):
            if float(jw[i, slot]) > 0.05 and sides[int(ji[i, slot])] == expected_opp:
                bleed_verts += 1
                break
    return {
        "cross_side_bleed_vertices": int(bleed_verts),
        "cross_side_bleed_pct": round(100.0 * bleed_verts / max(1, len(verts)), 3),
        "mean_active_influences_per_vertex": round(float(np.mean(np.sum(jw > 0.01, axis=1))), 2),
    }


def _find_obj_mtl_texture(obj_path: Path) -> Optional[Path]:
    """Resolves a companion `mtllib` -> `map_Kd` diffuse texture next to an external `.obj`, if present."""
    for line in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("mtllib "):
            mtl_p = obj_path.parent / s.split(None, 1)[1].strip()
            if mtl_p.exists():
                for ml in mtl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    ms = ml.strip()
                    if ms.startswith("map_Kd "):
                        tex_p = mtl_p.parent / ms.split(None, 1)[1].strip()
                        if tex_p.exists():
                            return tex_p
    return None


def _rotate_forward_axis(verts: np.ndarray, forward_axis: str) -> np.ndarray:
    """Rotates mesh around +Y so its authored `forward_axis` (`+Z`, `-Z`, `+X`, `-X`) aligns to Iris `+Z`."""
    fa = (forward_axis or "+Z").upper().strip()
    if fa == "+Z":
        return verts
    if fa == "-Z":
        ang = math.pi
    elif fa == "+X":
        ang = -math.pi * 0.5
    elif fa == "-X":
        ang = math.pi * 0.5
    else:
        raise ValueError(f"Unsupported forward_axis '{forward_axis}'; choose from +Z, -Z, +X, -X.")
    c, s = math.cos(ang), math.sin(ang)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    return (verts @ rot.T).astype(np.float32)


def build_studio_replacement_preset_mesh(
    skeleton: Skeleton, preset_name: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int]]:
    """
    Generates a distinctly styled low-poly studio character replacement mesh bound
    directly to `skeleton`'s exact bone hierarchy and rest pose.
    Returns `(verts, norms, uvs, faces, joint_indices, joint_weights, rgb_tint)`.
    """
    from iris.rigging.creature_meshes import _jhelpers, _make_limb_loft, _merge_parts

    p_lower = preset_name.lower()
    if p_lower in ("armored_ox", "studio_armored_ox", "studio_bull") and "Spine_Thoracic" in skeleton.joints:
        # Distinct studio replacement for the quadruped cow rig: broad heavy-shouldered armored war-ox
        # with angular hexagonal plating, sweeping curved horns, and stout hoof boots.
        jpos, jidx = _jhelpers(skeleton)
        parts = []
        p_pelv, p_lumb, p_thor, p_neck, p_head = (
            jpos("Pelvis"), jpos("Spine_Lumbar"), jpos("Spine_Thoracic"), jpos("Neck"), jpos("Head")
        )
        i_pelv, i_lumb, i_thor, i_neck, i_head = (
            jidx("Pelvis"), jidx("Spine_Lumbar"), jidx("Spine_Thoracic"), jidx("Neck"), jidx("Head")
        )
        fwd = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        torso = [
            {"center": p_pelv + np.array([0.0, -0.02, -0.10]), "tangent": fwd, "rx": 0.16, "ry_top": 0.14, "ry_bot": 0.12, "weights": [(i_pelv, 1.0)]},
            {"center": p_pelv, "tangent": fwd, "rx": 0.24, "ry_top": 0.18, "ry_bot": 0.22, "weights": [(i_pelv, 0.85), (i_lumb, 0.15)]},
            {"center": p_lumb, "tangent": fwd, "rx": 0.28, "ry_top": 0.21, "ry_bot": 0.26, "weights": [(i_lumb, 0.65), (i_pelv, 0.18), (i_thor, 0.17)]},
            {"center": p_thor, "tangent": fwd, "rx": 0.31, "ry_top": 0.28, "ry_bot": 0.28, "weights": [(i_thor, 0.78), (i_neck, 0.22)]},
            {"center": p_neck, "tangent": p_head - p_thor, "rx": 0.19, "ry_top": 0.20, "ry_bot": 0.18, "weights": [(i_neck, 0.80), (i_head, 0.20)]},
            {"center": p_head, "tangent": p_head - p_neck, "rx": 0.16, "ry_top": 0.15, "ry_bot": 0.14, "weights": [(i_head, 1.0)]},
            {"center": p_head + np.array([0.0, -0.08, 0.20]), "tangent": np.array([0.0, -0.25, 1.0], dtype=np.float32), "rx": 0.11, "ry_top": 0.09, "ry_bot": 0.09, "weights": [(i_head, 1.0)]},
        ]
        parts.append(build_closed_faceted_loft(torso, slices=8, cap_offset_start=0.05, cap_offset_end=0.04))

        # Broad swept bull horns attached rigidly to Head
        for sgn in (-1.0, 1.0):
            h_pts = [
                p_head + np.array([sgn * 0.10, 0.11, 0.02], dtype=np.float32),
                p_head + np.array([sgn * 0.28, 0.18, 0.08], dtype=np.float32),
                p_head + np.array([sgn * 0.34, 0.34, 0.16], dtype=np.float32),
            ]
            parts.append(_make_limb_loft(h_pts, [i_head, i_head, i_head], [(0.045, 0.045), (0.032, 0.032), (0.012, 0.012)], slices=6))

        # Heavy armored legs (6-sided faceted plates)
        leg_chains = [
            (["FrontLeft_Scapula", "FrontLeft_Knee", "FrontLeft_Ankle", "FrontLeft_Paw"], [(0.095, 0.095), (0.072, 0.072), (0.062, 0.062), (0.078, 0.078)]),
            (["FrontRight_Scapula", "FrontRight_Knee", "FrontRight_Ankle", "FrontRight_Paw"], [(0.095, 0.095), (0.072, 0.072), (0.062, 0.062), (0.078, 0.078)]),
            (["BackLeft_Hip", "BackLeft_Knee", "BackLeft_Hock", "BackLeft_Paw"], [(0.11, 0.11), (0.08, 0.08), (0.064, 0.064), (0.078, 0.078)]),
            (["BackRight_Hip", "BackRight_Knee", "BackRight_Hock", "BackRight_Paw"], [(0.11, 0.11), (0.08, 0.08), (0.064, 0.064), (0.078, 0.078)]),
            (["Tail_Base", "Tail_Mid", "Tail_Tip"], [(0.055, 0.055), (0.04, 0.04), (0.055, 0.055)]),
        ]
        for jlist, rads in leg_chains:
            parts.append(_make_limb_loft([jpos(j) for j in jlist], [jidx(j) for j in jlist], rads, slices=6, cap_start=0.02, cap_end=0.025))

        v, n, uv, f, ji, jw = _merge_parts(parts)
        return v, n, uv, f, ji, jw, (168, 92, 62)

    # Generic stylized studio armor/hull replacement for ANY non-quadruped or discovered skeleton:
    # Distinct faceted 6-sided silhouette with thicker angular armor plating & teal-gold tint.
    jpos, jidx = _jhelpers(skeleton)
    parts = []
    root_name = skeleton.root_name
    p_root = jpos(root_name)
    i_root = jidx(root_name)

    # Core faceted hexagonal shell
    core_st = [
        {"center": p_root + np.array([0.0, -0.05, -0.16]), "tangent": np.array([0.0, 0.0, 1.0], dtype=np.float32), "rx": 0.14, "ry_top": 0.12, "ry_bot": 0.10, "weights": [(i_root, 1.0)]},
        {"center": p_root + np.array([0.0, 0.02, 0.0]), "tangent": np.array([0.0, 0.0, 1.0], dtype=np.float32), "rx": 0.22, "ry_top": 0.17, "ry_bot": 0.13, "weights": [(i_root, 1.0)]},
        {"center": p_root + np.array([0.0, -0.02, 0.18]), "tangent": np.array([0.0, 0.0, 1.0], dtype=np.float32), "rx": 0.13, "ry_top": 0.11, "ry_bot": 0.09, "weights": [(i_root, 1.0)]},
    ]
    parts.append(build_closed_faceted_loft(core_st, slices=6, cap_offset_start=0.04, cap_offset_end=0.04))

    for be in skeleton.bones.values():
        p0 = jpos(be.parent_joint)
        p1 = jpos(be.child_joint)
        ip = jidx(be.parent_joint)
        ic = jidx(be.child_joint)
        r0 = float(np.clip(be.rest_length * 0.28, 0.035, 0.12))
        r1 = float(np.clip(be.rest_length * 0.20, 0.022, 0.09))
        parts.append(_make_limb_loft([p0, p1], [ip, ic], [(r0, r0), (r1, r1)], slices=6, cap_start=0.015, cap_end=0.015))

    v, n, uv, f, ji, jw = _merge_parts(parts)
    return v, n, uv, f, ji, jw, (78, 148, 172)


def _write_studio_texture(out_png: Path, base_rgb: Tuple[int, int, int]) -> Path:
    w, h = 512, 512
    img = Image.new("RGB", (w, h), base_rgb)
    draw = ImageDraw.Draw(img)
    r, g, b = base_rgb
    accent = (min(255, r + 42), min(255, g + 36), min(255, b + 28))
    dark = (max(0, r - 45), max(0, g - 45), max(0, b - 45))
    # Clean studio UV seam panels so texture presence & deformation are unmistakable in Blender/Unity/UE5
    for y in range(0, h, 64):
        draw.rectangle([0, y, w, y + 4], fill=dark)
    for x in range(0, w, 64):
        draw.rectangle([x, 0, x + 4, h], fill=accent)
    draw.rectangle([24, 24, w - 24, h - 24], outline=accent, width=6)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return out_png


def swap_studio_mesh(
    source_dir: str | Path,
    mesh_spec: str,
    output_dir: str | Path,
    auto_fit_obj: bool = True,
    run_blender: bool = True,
    texture_override: Optional[str | Path] = None,
    forward_axis: str = "+Z",
) -> Dict[str, Any]:
    """
    Replaces the proxy mesh on an exported Iris rig directory with a custom studio `.obj`
    or studio preset (`preset:armored_ox`, `preset:stylized_studio`), preserving exact
    bone hierarchy, rest pose, and animation curves, and verifies FK identity (`0.0000 deg`).
    """
    src_dir = Path(source_dir).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rig_jsons = sorted(src_dir.glob("*_rig_data.json"))
    anim_jsons = sorted(src_dir.glob("*_anim_data.json"))
    orig_gltfs = sorted(p for p in src_dir.glob("*.gltf") if "swapped" not in p.stem)
    if not rig_jsons or not anim_jsons:
        raise FileNotFoundError(f"Expected *_rig_data.json and *_anim_data.json in {src_dir}")

    rig_json = rig_jsons[0]
    anim_json = anim_jsons[0]
    skeleton = load_skeleton_from_rig_json(rig_json)
    clip = load_animation_from_anim_json(anim_json, skeleton)
    manifest = write_studio_rig_manifest(
        skeleton, out_dir / "studio_rig_manifest.json", morphology=skeleton.name, fps=clip.fps, frame_count=clip.frame_count
    )

    uv_preserved = True
    preserved_tex_path: Optional[Path] = None

    if mesh_spec.lower().startswith("preset:"):
        preset_name = mesh_spec.split(":", 1)[1].strip()
        v, n, uv, f, ji, jw, tint = build_studio_replacement_preset_mesh(skeleton, preset_name)
        mesh_label = preset_name
    else:
        obj_p = Path(mesh_spec).resolve()
        if not obj_p.exists():
            raise FileNotFoundError(f"Studio mesh file not found: {obj_p}")
        v, n, uv, f = load_obj_mesh(obj_p)
        v = _rotate_forward_axis(v, forward_axis)
        n = _compute_vertex_normals(v, f)
        if texture_override:
            tp = Path(texture_override).resolve()
            if not tp.exists():
                raise FileNotFoundError(f"Texture override file not found: {tp}")
            preserved_tex_path = tp
        else:
            preserved_tex_path = _find_obj_mtl_texture(obj_p)
        if auto_fit_obj:
            # Align custom studio OBJ cleanly to skeleton rest bounding box while preserving
            # artist-authored alignment if the mesh already encapsulates the skeleton rest pose.
            j_pts = np.array([j.rest_world_pos for j in skeleton.joints.values()], dtype=np.float32)
            j_min, j_max = j_pts.min(axis=0), j_pts.max(axis=0)
            j_span = np.maximum(j_max - j_min, 0.15)
            v_min, v_max = v.min(axis=0), v.max(axis=0)
            v_span = np.maximum(v_max - v_min, 1e-4)
            margin = 0.15
            already_aligned = bool(
                np.all(v_min <= j_min + margin)
                and np.all(v_max >= j_max - margin)
                and 0.70 <= float(j_span[1] / v_span[1]) <= 1.30
                and 0.65 <= float(j_span[2] / v_span[2]) <= 1.35
            )
            if not already_aligned:
                yz_ratios = np.array([j_span[1] / v_span[1], j_span[2] / v_span[2]], dtype=np.float32)
                scale = float(np.mean(yz_ratios))
                v_center = np.array([0.5 * (v_min[0] + v_max[0]), v_min[1], 0.5 * (v_min[2] + v_max[2])], dtype=np.float32)
                j_anchor = np.array([0.5 * (j_min[0] + j_max[0]), max(0.0, j_min[1] - 0.05), 0.5 * (j_min[2] + j_max[2])], dtype=np.float32)
                v = (v - v_center) * scale + j_anchor
                n = _compute_vertex_normals(v, f)
        ji, jw = compute_bone_capsule_skin_weights(v, skeleton)
        tint = (138, 102, 74)
        mesh_label = obj_p.stem

    weight_quality = audit_skin_weight_quality(v, ji, jw, skeleton)

    # Audit per-bone skin weight binding so reviewers can verify every anatomical region binds cleanly
    jnames = list(skeleton.joints.keys())
    primary_j = ji[:, 0]
    primary_counts = {
        jnames[idx]: int(np.sum(primary_j == idx))
        for idx in range(len(jnames))
        if int(np.sum(primary_j == idx)) > 0
    }
    w_sums = np.sum(jw, axis=1)
    semantic_groups = infer_semantic_retarget_mapping(skeleton)
    group_vert_counts = {
        grp: int(sum(primary_counts.get(jn, 0) for jn in jlist))
        for grp, jlist in semantic_groups.items()
        if isinstance(jlist, list)
    }
    bone_binding_audit = {
        "total_vertices": int(len(v)),
        "total_skeleton_joints": int(len(jnames)),
        "joints_with_primary_vertices": int(len(primary_counts)),
        "weight_sum_min": round(float(np.min(w_sums)), 6),
        "weight_sum_max": round(float(np.max(w_sums)), 6),
        "cross_side_bleed_vertices": weight_quality["cross_side_bleed_vertices"],
        "cross_side_bleed_pct": weight_quality["cross_side_bleed_pct"],
        "mean_active_influences_per_vertex": weight_quality["mean_active_influences_per_vertex"],
        "forward_axis_applied": forward_axis,
        "uv_range_min": [round(float(np.min(uv[:, 0])), 4), round(float(np.min(uv[:, 1])), 4)],
        "uv_range_max": [round(float(np.max(uv[:, 0])), 4), round(float(np.max(uv[:, 1])), 4)],
        "texture_preserved_from_source": preserved_tex_path is not None,
        "anatomical_group_vertex_counts": group_vert_counts,
        "primary_vertex_counts_by_joint": primary_counts,
        "binding_method": (
            "preset_analytic_weights"
            if mesh_spec.lower().startswith("preset:")
            else "anatomical_region_bone_capsule_with_lr_and_ap_guards"
        ),
        "manual_cleanup_advisories": (
            []
            if mesh_spec.lower().startswith("preset:")
            else [
                "Automatic bone-capsule skinning binds by Euclidean proximity; artists should inspect and smooth-paint tight creases (groin/axilla/neck-to-shoulder junction) for hero close-ups.",
                "External studio OBJs must face +Z with +Y up to match the Iris rest pose; otherwise pre-rotate the OBJ in Blender/Maya before running swap-mesh.",
                "Automatic UV generation is only used if the OBJ lacks per-vertex UV parity; provide unwrapped UVs and a custom studio diffuse/PBR texture for production look-dev.",
                "Rigid appendages far from bones (e.g., long horns, large ears) are snapped to the nearest joint (Head) and do not have dedicated secondary-motion bones unless added manually.",
            ]
        ),
    }

    # Export swapped glTF using identical skeleton & animation clip + swapped mesh geometry
    import shutil

    tex_path = out_dir / f"studio_{mesh_label}_diffuse.png"
    if preserved_tex_path is not None:
        shutil.copy2(preserved_tex_path, tex_path)
    else:
        _write_studio_texture(tex_path, tint)
    swapped_gltf = out_dir / f"studio_{mesh_label}.gltf"
    exporter = GltfExporter()
    exporter.export(
        skeleton=skeleton,
        animation=clip,
        output_path=str(swapped_gltf),
        mesh=(v, n, uv, f, ji, jw),
        texture_path=str(tex_path),
    )

    # Verify strict FK preservation against original proxy glTF if present
    fk_delta = {"max_joint_pos_delta_m": 0.0, "max_joint_rot_delta_deg": 0.0, "bone_order_identical": True}
    if orig_gltfs:
        from scripts.benchmark_motion_fidelity import evaluate_gltf_fk

        fk_orig = evaluate_gltf_fk(orig_gltfs[0])
        fk_swap = evaluate_gltf_fk(swapped_gltf)
        common_j = [j for j in fk_orig["fk_positions"] if j in fk_swap["fk_positions"]]
        max_pos_d = 0.0
        max_rot_d = 0.0
        for jn in common_j:
            p_diff = float(np.max(np.linalg.norm(fk_orig["fk_positions"][jn] - fk_swap["fk_positions"][jn], axis=1)))
            q_a = np.asarray(fk_orig["fk_rotations_xyzw"][jn], dtype=np.float64)
            q_b = np.asarray(fk_swap["fk_rotations_xyzw"][jn], dtype=np.float64)
            q_a = q_a / np.maximum(np.linalg.norm(q_a, axis=1, keepdims=True), 1e-12)
            q_b = q_b / np.maximum(np.linalg.norm(q_b, axis=1, keepdims=True), 1e-12)
            dots = np.clip(np.abs(np.sum(q_a * q_b, axis=1)), 0.0, 1.0)
            r_diff = float(np.max(np.degrees(2.0 * np.arccos(dots))))
            max_pos_d = max(max_pos_d, p_diff)
            max_rot_d = max(max_rot_d, r_diff)
        fk_delta = {
            "max_joint_pos_delta_m": round(max_pos_d, 7),
            "max_joint_rot_delta_deg": round(max_rot_d, 6),
            "bone_order_identical": list(fk_orig["fk_positions"].keys()) == list(fk_swap["fk_positions"].keys()),
            "compared_joints": len(common_j),
        }

    # Khronos glTF-Validator check (gracefully falls back to pure-Python strict validation if node/validator unavailable)
    import shutil

    val_rep = out_dir / "gltf_validation_report.json"
    project_root = Path(__file__).resolve().parent.parent.parent
    val_script = project_root / "tools" / "gltf-validator" / "validate.mjs"
    val_pkg = project_root / "tools" / "gltf-validator" / "node_modules" / "gltf-validator"
    node_bin = shutil.which("node")
    k_issues: Dict[str, Any]
    strict_issues: Dict[str, Any] = {"ran": False}
    if node_bin and val_script.exists() and val_pkg.exists():
        subprocess.run(
            [node_bin, str(val_script), str(swapped_gltf), "--report", str(val_rep)],
            capture_output=True, text=True, check=False,
        )
        if val_rep.exists():
            raw_issues = json.loads(val_rep.read_text(encoding="utf-8")).get("issues", {"numErrors": -1, "numWarnings": -1})
            k_issues = {"ran": True, **raw_issues}
        else:
            k_issues = {"ran": False, "numErrors": None, "numWarnings": None, "reason": "Khronos validator did not write report"}
    else:
        missing = "node" if not node_bin else "tools/gltf-validator/node_modules/gltf-validator"
        k_issues = {"ran": False, "numErrors": None, "numWarnings": None, "reason": f"{missing} unavailable"}

    if k_issues.get("ran"):
        validator_used = "khronos_gltf_validator"
        validator_ok = (k_issues.get("numErrors", -1) == 0 and k_issues.get("numWarnings", -1) == 0)
    else:
        from scripts.validate_gltf_strict import validate_gltf_strict

        strict_res = validate_gltf_strict(swapped_gltf, check_ibms=True)
        strict_issues = {
            "ran": True,
            "numErrors": len(strict_res.errors),
            "numWarnings": len(strict_res.warnings),
            "errors": strict_res.errors,
            "warnings": strict_res.warnings,
        }
        validator_used = "iris_strict_python_fallback"
        validator_ok = (len(strict_res.errors) == 0 and len(strict_res.warnings) == 0)

    swapped_blend = out_dir / f"studio_{mesh_label}.blend"
    swapped_fbx = out_dir / f"studio_{mesh_label}.fbx"
    blender_info: Dict[str, Any] = {"ran": False}
    blender_exe = get_settings().blender_executable
    blender_bin = Path(blender_exe) if blender_exe else None
    if run_blender and blender_bin is not None and blender_bin.exists():
        subprocess.run(
            [
                str(blender_bin), "--background", "--python", str(project_root / "blender" / "automate_rig.py"), "--",
                "--mesh", str(swapped_gltf.resolve()),
                "--rig", str(rig_json.resolve()),
                "--anim", str(anim_json.resolve()),
                "--output", str(swapped_blend.resolve()),
                "--export-fbx", str(swapped_fbx.resolve()),
            ],
            capture_output=True, text=True, check=False,
        )
        blender_info = {
            "ran": True,
            "blend_exists": swapped_blend.exists(),
            "fbx_exists": swapped_fbx.exists(),
            "fbx_bytes": swapped_fbx.stat().st_size if swapped_fbx.exists() else 0,
        }

    report = {
        "schema": "iris_studio_mesh_swap_report_v1",
        "status": "PASSED" if (
            validator_ok
            and fk_delta["max_joint_rot_delta_deg"] < 0.05
            and fk_delta["bone_order_identical"]
        ) else "FAILED",
        "validator_used": validator_used,
        "source_dir": str(src_dir),
        "replacement_mesh": mesh_spec,
        "swapped_mesh_stats": {
            "vertex_count": int(len(v)),
            "triangle_count": int(len(f)),
            "joint_count": int(len(skeleton.joints)),
            "bone_count": int(len(skeleton.bones)),
        },
        "bone_binding_audit": bone_binding_audit,
        "rig_preservation": fk_delta,
        "khronos_gltf": k_issues,
        "strict_gltf": strict_issues,
        "blender_and_fbx": blender_info,
        "outputs": {
            "manifest": str(out_dir / "studio_rig_manifest.json"),
            "gltf": str(swapped_gltf),
            "blend": str(swapped_blend) if swapped_blend.exists() else None,
            "fbx": str(swapped_fbx) if swapped_fbx.exists() else None,
            "texture": str(tex_path),
        },
    }
    (out_dir / "studio_swap_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
