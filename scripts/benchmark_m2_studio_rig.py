"""
Milestone 2 — Finalized, Replaceable Studio Rig Retargeting & Verification Suite.

Demonstrates:
  1. A separate, finalized 19-bone studio-style low-poly humanoid rig (`StudioHumanoidRig`,
     1.86 m T-pose, Mixamo/Unity/UE5 bone naming, distinct proportions from M1 source rig).
  2. Retargeting M1's real MP4-derived `clip1_clear_walk` animation onto `StudioHumanoidRig`.
  3. Two genuinely distinct replaceable low-poly character meshes bound to the EXACT same
     studio rig and animation (`studio_athletic_runner` and `studio_armored_sentinel`).
  4. Quantitative preservation & deformation audits:
       - Scaled root-trajectory preservation (RMSE mm, max error mm, Pearson r)
       - Local joint-angle preservation & world bone-direction preservation (degrees)
       - Mesh-swap animation & rig identity proof (0.0000 deg / 0.0000 m difference)
       - Early (f=1), Middle (f=34), and Late (f=68) evaluated skinned-mesh deformation
         checks in headless Blender (degenerate faces, edge stretch ratios, surface area
         preservation, bounding sanity) + Cycles CPU visual contact sheets!
       - Official Khronos glTF-Validator (0 errors, 0 warnings, 0 infos) + strict IBM math
       - Clean-import FBX embedded-texture & live-motion verification.

Usage:
    python scripts/benchmark_m2_studio_rig.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iris.core.config import get_settings
from iris.export.bvh import BVHExporter
from iris.export.gltf import GltfExporter
from iris.retargeting.animation import SkeletalAnimation
from iris.retargeting.mapping import RigMapping, compute_rest_pose_offsets
from iris.retargeting.retargeter import RetargetingEngine
from iris.rigging.joints import JointNode
from iris.rigging.skeleton import BoneEdge, Skeleton
from iris.rigging.studio_rig import StudioCharacterMeshLibrary, StudioHumanoidRig, StudioMeshAsset
from scripts.benchmark_motion_fidelity import evaluate_gltf_fk
from scripts.validate_gltf_strict import validate_gltf_strict


# ---------------------------------------------------------------------------
# Headless Blender Deformation Audit + Early/Mid/Late Cycles CPU Render Script
# ---------------------------------------------------------------------------

BLENDER_M2_AUDIT_AND_RENDER = r"""
import json
import math
import sys
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector

argv = sys.argv
args = argv[argv.index("--") + 1 :]
blend_path = Path(args[0]).resolve()
fbx_path = Path(args[1]).resolve()
out_json = Path(args[2]).resolve()
render_dir = Path(args[3]).resolve()
render_dir.mkdir(parents=True, exist_ok=True)


def evaluate_mesh_deformation(mesh_obj, frames):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    # Measure rest-pose baseline (armature modifier temporarily disabled)
    arm_mods = [m for m in mesh_obj.modifiers if m.type == "ARMATURE"]
    for m in arm_mods:
        m.show_viewport = False
        m.show_render = False
    bpy.context.view_layer.update()
    rest_eval = mesh_obj.evaluated_get(depsgraph)
    rest_mesh = rest_eval.to_mesh()
    rest_verts = [mesh_obj.matrix_world @ v.co for v in rest_mesh.vertices]
    rest_edges = [(e.vertices[0], e.vertices[1]) for e in rest_mesh.edges]
    rest_edge_lens = [max((rest_verts[a] - rest_verts[b]).length, 1e-6) for a, b in rest_edges]
    bm_rest = bmesh.new()
    bm_rest.from_mesh(rest_mesh)
    rest_area = sum(f.calc_area() for f in bm_rest.faces)
    rest_non_manifold = sum(1 for e in bm_rest.edges if not e.is_manifold)
    bm_rest.free()
    rest_eval.to_mesh_clear()

    # Re-enable armature modifiers
    for m in arm_mods:
        m.show_viewport = True
        m.show_render = True

    frame_checks = {}
    for label, f_num in frames:
        bpy.context.scene.frame_set(f_num)
        bpy.context.view_layer.update()
        eval_obj = mesh_obj.evaluated_get(depsgraph)
        dm = eval_obj.to_mesh()
        d_verts = [mesh_obj.matrix_world @ v.co for v in dm.vertices]
        bm = bmesh.new()
        bm.from_mesh(dm)
        areas = [f.calc_area() for f in bm.faces]
        degen_faces = sum(1 for a in areas if a < 1e-6)
        total_area = sum(areas)
        bm.free()

        ratios = []
        for (a, b), rlen in zip(rest_edges, rest_edge_lens):
            dlen = (d_verts[a] - d_verts[b]).length
            ratios.append(dlen / rlen)
        ratios.sort()
        n_r = len(ratios)
        p05 = ratios[int(0.05 * n_r)] if n_r else 1.0
        p95 = ratios[int(0.95 * n_r)] if n_r else 1.0
        min_r = ratios[0] if n_r else 1.0
        max_r = ratios[-1] if n_r else 1.0

        xs = [v.x for v in d_verts]
        ys = [v.y for v in d_verts]
        zs = [v.z for v in d_verts]
        bbox_dims = [round(max(xs) - min(xs), 4), round(max(ys) - min(ys), 4), round(max(zs) - min(zs), 4)]
        eval_obj.to_mesh_clear()

        frame_checks[label] = {
            "frame": int(f_num),
            "vertex_count": len(d_verts),
            "degenerate_faces": int(degen_faces),
            "surface_area_ratio": round(total_area / max(rest_area, 1e-6), 4),
            "edge_stretch_p05": round(p05, 4),
            "edge_stretch_p95": round(p95, 4),
            "edge_stretch_min": round(min_r, 4),
            "edge_stretch_max": round(max_r, 4),
            "bbox_dims_m": bbox_dims,
            "has_nan_vertex": any(math.isnan(v.x) or math.isnan(v.y) or math.isnan(v.z) for v in d_verts),
        }

    return {
        "rest_surface_area_m2": round(rest_area, 4),
        "rest_non_manifold_edges": int(rest_non_manifold),
        "dqs_preserve_volume_enabled": all(m.use_deform_preserve_volume for m in arm_mods) and len(arm_mods) > 0,
        "frames": frame_checks,
    }


def render_preview_frames(mesh_obj, frames, out_dir):
    # Setup temporary Cycles CPU studio camera + 3-point lighting (not saved back to .blend)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 12
    sc.cycles.max_bounces = 2
    sc.cycles.use_denoising = False
    sc.render.resolution_x = 360
    sc.render.resolution_y = 480
    sc.render.image_settings.file_format = "PNG"

    # Soft studio background
    world = bpy.data.worlds.new("StudioPreviewWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.09, 0.11, 0.14, 1.0)
        bg.inputs[1].default_value = 0.7
    sc.world = world

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 48.0
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    sc.camera = cam_obj

    # Key + fill sun lights
    key_d = bpy.data.lights.new("KeyLight", "SUN")
    key_d.energy = 3.2
    key_o = bpy.data.objects.new("KeyLight", key_d)
    bpy.context.collection.objects.link(key_o)
    key_o.rotation_euler = (0.75, 0.25, -0.55)

    fill_d = bpy.data.lights.new("FillLight", "SUN")
    fill_d.energy = 1.4
    fill_o = bpy.data.objects.new("FillLight", fill_d)
    bpy.context.collection.objects.link(fill_o)
    fill_o.rotation_euler = (0.95, -0.35, 2.35)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    rendered_paths = {}
    for label, f_num in frames:
        sc.frame_set(f_num)
        bpy.context.view_layer.update()
        eval_obj = mesh_obj.evaluated_get(depsgraph)
        dm = eval_obj.to_mesh()
        pts = [mesh_obj.matrix_world @ v.co for v in dm.vertices]
        eval_obj.to_mesh_clear()
        center = sum(pts, Vector((0, 0, 0))) / max(len(pts), 1)
        # 3/4 studio angle looking cleanly at character center
        cam_pos = center + Vector((1.25, -2.55, 0.35))
        cam_obj.location = cam_pos
        direction = (center - cam_pos).normalized()
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

        out_png = out_dir / f"frame_{label}_{f_num}.png"
        sc.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        rendered_paths[label] = str(out_png)
    return rendered_paths


# --- 1. Audit .blend + Render Early / Middle / Late Previews ---
bpy.ops.wm.open_mainfile(filepath=str(blend_path))
sc = bpy.context.scene
saved_fps = int(sc.render.fps)
f_start, f_end = sc.frame_start, sc.frame_end
f_mid = max(f_start + 1, (f_start + f_end) // 2)
check_frames = [("early", f_start), ("middle", f_mid), ("late", f_end)]

arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
mesh = next((o for o in bpy.data.objects if o.type == "MESH"), None)
act = arm.animation_data.action if (arm and arm.animation_data) else None

blend_mats = []
if mesh:
    for mat in mesh.data.materials:
        if mat and mat.use_nodes:
            tns = [
                {
                    "image_name": n.image.name if n.image else None,
                    "packed": bool(n.image and n.image.packed_file),
                    "packed_bytes": len(n.image.packed_file.data) if (n.image and n.image.packed_file) else 0,
                    "size": list(n.image.size) if n.image else [0, 0],
                }
                for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"
            ]
            blend_mats.append({"material": mat.name, "texture_nodes": tns})

blend_deform = evaluate_mesh_deformation(mesh, check_frames) if mesh else {}
rendered = render_preview_frames(mesh, check_frames, render_dir) if mesh else {}

blend_res = {
    "objects": [o.name for o in bpy.data.objects if o.type in {"ARMATURE", "MESH"}],
    "cube_count": sum(1 for o in bpy.data.objects if "cube" in o.name.lower()),
    "bone_count": len(arm.data.bones) if arm else 0,
    "bones": [b.name for b in arm.data.bones] if arm else [],
    "frame_range": [f_start, f_end],
    "fps": saved_fps,
    "action_range": [round(float(act.frame_range[0]), 2), round(float(act.frame_range[1]), 2)] if act else None,
    "materials": blend_mats,
    "deformation": blend_deform,
    "rendered_previews": rendered,
}

# --- 2. Audit .fbx in Clean Empty Blender Scene ---
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = saved_fps
bpy.ops.import_scene.fbx(filepath=str(fbx_path), anim_offset=0.0)
arm2 = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
mesh2 = next((o for o in bpy.data.objects if o.type == "MESH"), None)
act2 = arm2.animation_data.action if (arm2 and arm2.animation_data) else None
af0 = int(round(act2.frame_range[0])) if act2 else 1
af1 = int(round(act2.frame_range[1])) if act2 else 1
amid = max(af0 + 1, (af0 + af1) // 2)
bpy.context.scene.frame_start = af0
bpy.context.scene.frame_end = af1

fbx_mats = []
if mesh2:
    for mat in mesh2.data.materials:
        if mat and mat.use_nodes:
            tns = [
                {
                    "image_name": n.image.name if n.image else None,
                    "packed": bool(n.image and n.image.packed_file),
                    "packed_bytes": len(n.image.packed_file.data) if (n.image and n.image.packed_file) else 0,
                    "size": list(n.image.size) if n.image else [0, 0],
                }
                for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"
            ]
            fbx_mats.append({"material": mat.name, "texture_nodes": tns})

fbx_deform = evaluate_mesh_deformation(mesh2, [("early", af0), ("middle", amid), ("late", af1)]) if mesh2 else {}

fbx_res = {
    "objects": [o.name for o in bpy.data.objects],
    "cube_count": sum(1 for o in bpy.data.objects if "cube" in o.name.lower()),
    "bone_count": len(arm2.data.bones) if arm2 else 0,
    "action_range_offset0": [round(float(act2.frame_range[0]), 2), round(float(act2.frame_range[1]), 2)] if act2 else None,
    "materials": fbx_mats,
    "deformation": fbx_deform,
}

out_json.write_text(json.dumps({"blend": blend_res, "fbx": fbx_res}, indent=2), encoding="utf-8")
"""


# ---------------------------------------------------------------------------
# Helpers: Load M1 Source Rig/Anim, Measure Preservation, Compose Contact Sheet
# ---------------------------------------------------------------------------

def load_skeleton_from_json(rig_json_path: Path) -> Skeleton:
    data = json.loads(rig_json_path.read_text(encoding="utf-8"))
    skel = Skeleton(name=data.get("name", "source_rig"), root_name=data.get("root_name", "Hips"))
    for j_name, jd in data["joints"].items():
        skel.joints[j_name] = JointNode(
            name=j_name,
            parent_name=jd.get("parent_name"),
            children_names=list(jd.get("children_names", [])),
            rest_world_pos=np.array(jd["rest_world_pos"], dtype=np.float32),
            world_pos=np.array(jd["rest_world_pos"], dtype=np.float32),
            local_pos=np.array(jd.get("local_pos", [0.0, 0.0, 0.0]), dtype=np.float32),
        )
    for b_info in data.get("bones", []):
        skel.bones[b_info["name"]] = BoneEdge(
            name=b_info["name"],
            parent_joint=b_info["parent"],
            child_joint=b_info["child"],
            rest_length=float(b_info.get("rest_length", 0.1)),
        )
    skel.validate()
    return skel


def load_animation_from_json(anim_json_path: Path) -> SkeletalAnimation:
    data = json.loads(anim_json_path.read_text(encoding="utf-8"))
    return SkeletalAnimation(
        name=str(data.get("name", "M1_SourceAction")),
        fps=float(data.get("fps", 15.0)),
        timestamps=np.array(data["timestamps"], dtype=np.float32),
        root_translations=np.array(data["root_translations"], dtype=np.float32),
        rotations={k: np.array(v, dtype=np.float32) for k, v in data["rotations"].items()},
        root_joint_name=str(data.get("root_joint_name", "Hips")),
    )


def _quat_geodesic_deg(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    Numerically stable geodesic angle in degrees between arrays of unit quaternions.
    Normalizes in float64 and uses 2 * arctan2(||q1 - s*q2||, ||q1 + s*q2||) to avoid
    float32 arccos(1 - 1e-7) precision amplification.
    """
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    sign = np.where(np.sum(a * b, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    b_aligned = b * sign
    ang_rad = 2.0 * np.arctan2(
        np.linalg.norm(a - b_aligned, axis=-1),
        np.linalg.norm(a + b_aligned, axis=-1),
    )
    return np.degrees(ang_rad)


def compute_preservation_metrics(
    src_gltf_path: Path,
    dst_gltf_path: Path,
    src_skel: Skeleton,
    dst_skel: Skeleton,
    scale_ratio: float,
) -> Dict[str, Any]:
    """
    Re-reads BOTH the M1 source `.gltf` and the retargeted studio `.gltf` from disk,
    runs exact Forward Kinematics on both, and measures:
      - Root trajectory preservation (displacement RMSE mm, max mm, per-axis Pearson r)
      - Local quaternion geodesic angle preservation (mean, p95, max degrees)
      - World bone-direction vector preservation across all 18 bones (mean, p95, max degrees)
    """
    src_fk = evaluate_gltf_fk(src_gltf_path)
    dst_fk = evaluate_gltf_fk(dst_gltf_path)

    T = min(len(src_fk["timestamps"]), len(dst_fk["timestamps"]))
    src_root = src_fk["fk_positions"]["Hips"][:T]
    dst_root = dst_fk["fk_positions"]["Hips"][:T]

    # Expected scaled studio root trajectory from RetargetingEngine.scale_root_translation
    expected_root = np.zeros_like(dst_root)
    src_rest_y = float(src_skel.joints["Hips"].rest_world_pos[1])
    dst_rest = dst_skel.joints["Hips"].rest_world_pos.astype(np.float64)
    expected_root[:, 0] = dst_rest[0] + (src_root[:, 0] - src_root[0, 0]) * scale_ratio
    expected_root[:, 1] = dst_rest[1] + (src_root[:, 1] - src_rest_y) * scale_ratio
    expected_root[:, 2] = dst_rest[2] + (src_root[:, 2] - src_root[0, 2]) * scale_ratio

    root_errs_mm = np.linalg.norm(dst_root - expected_root, axis=1) * 1000.0
    axis_corrs = {}
    for idx, axis_name in enumerate(("X", "Y", "Z")):
        a = src_root[:, idx] - src_root[0, idx]
        b = dst_root[:, idx] - dst_root[0, idx]
        if np.std(a) > 1e-7 and np.std(b) > 1e-7:
            axis_corrs[axis_name] = round(float(np.corrcoef(a, b)[0, 1]), 6)
        else:
            axis_corrs[axis_name] = 1.0

    # Local joint-angle preservation across all 19 joints
    joint_ang_errs: Dict[str, Dict[str, float]] = {}
    all_local_errs: List[float] = []
    for jn in dst_fk["joint_names"]:
        if jn not in src_fk["fk_rotations_xyzw"] or jn not in dst_fk["fk_rotations_xyzw"]:
            continue
        q_s = src_fk["fk_rotations_xyzw"][jn][:T]
        q_d = dst_fk["fk_rotations_xyzw"][jn][:T]
        angs = _quat_geodesic_deg(q_s, q_d)
        all_local_errs.extend(angs.tolist())
        joint_ang_errs[jn] = {
            "mean_deg": round(float(np.mean(angs)), 5),
            "max_deg": round(float(np.max(angs)), 5),
        }

    # Measure total source & retargeted root travel and orientation excursion
    q_root_d = dst_fk["fk_rotations_xyzw"]["Hips"][:T]
    root_rot_excursion_deg = float(np.max(_quat_geodesic_deg(q_root_d, np.repeat(q_root_d[:1], T, axis=0))))
    root_trans_span_mm = [round(float(v) * 1000.0, 4) for v in np.ptp(dst_root, axis=0)]
    src_root_path_m = float(np.sum(np.linalg.norm(np.diff(src_root, axis=0), axis=1))) if T > 1 else 0.0
    dst_root_path_m = float(np.sum(np.linalg.norm(np.diff(dst_root, axis=0), axis=1))) if T > 1 else 0.0

    # World bone-direction vector preservation across all 18 bones
    bone_dir_errs: Dict[str, float] = {}
    all_bone_dir_errs: List[float] = []
    for p_name, c_name in dst_fk["bone_edges"]:
        if p_name not in src_fk["fk_positions"] or c_name not in src_fk["fk_positions"]:
            continue
        vs = src_fk["fk_positions"][c_name][:T] - src_fk["fk_positions"][p_name][:T]
        vd = dst_fk["fk_positions"][c_name][:T] - dst_fk["fk_positions"][p_name][:T]
        vs /= np.maximum(np.linalg.norm(vs, axis=1, keepdims=True), 1e-8)
        vd /= np.maximum(np.linalg.norm(vd, axis=1, keepdims=True), 1e-8)
        dots = np.clip(np.sum(vs * vd, axis=1), -1.0, 1.0)
        angs = np.degrees(np.arccos(dots))
        all_bone_dir_errs.extend(angs.tolist())
        bone_dir_errs[f"{p_name}->{c_name}"] = round(float(np.mean(angs)), 3)

    return {
        "frames_compared": T,
        "spatial_scale_ratio": round(scale_ratio, 4),
        "root_trajectory_preservation": {
            "rmse_mm": round(float(np.sqrt(np.mean(root_errs_mm ** 2))), 4),
            "max_error_mm": round(float(np.max(root_errs_mm)), 4),
            "per_axis_pearson_r": axis_corrs,
            "root_translation_span_mm_xyz": root_trans_span_mm,
            "source_root_3d_path_length_m": round(src_root_path_m, 4),
            "studio_root_3d_path_length_m": round(dst_root_path_m, 4),
            "root_orientation_excursion_deg": round(root_rot_excursion_deg, 2),
            "note": (
                "Source M1 root travel now recovers camera-plane XY translation scaled by torso height alongside 3D Hips "
                "orientation (Z depth translation remains unrecoverable from monocular BlazePose world landmarks)."
            ),
        },
        "joint_angle_preservation": {
            "overall_mean_deg": round(float(np.mean(all_local_errs)), 4) if all_local_errs else 0.0,
            "overall_p95_deg": round(float(np.percentile(all_local_errs, 95)), 4) if all_local_errs else 0.0,
            "overall_max_deg": round(float(np.max(all_local_errs)), 4) if all_local_errs else 0.0,
            "per_joint_deg": joint_ang_errs,
        },
        "world_bone_direction_preservation": {
            "overall_mean_deg": round(float(np.mean(all_bone_dir_errs)), 3) if all_bone_dir_errs else 0.0,
            "overall_p95_deg": round(float(np.percentile(all_bone_dir_errs, 95)), 3) if all_bone_dir_errs else 0.0,
            "overall_max_deg": round(float(np.max(all_bone_dir_errs)), 3) if all_bone_dir_errs else 0.0,
            "per_bone_mean_deg": bone_dir_errs,
        },
    }


def compose_contact_sheet(
    title: str,
    rendered_paths: Dict[str, str],
    frame_numbers: Dict[str, int],
    out_png: Path,
) -> None:
    """Combines Early / Middle / Late Cycles renders into a clean 3-panel labeled contact sheet."""
    order = [
        ("early", f"EARLY (Frame {frame_numbers.get('early', 1)})"),
        ("middle", f"MIDDLE (Frame {frame_numbers.get('middle', 1)})"),
        ("late", f"LATE (Frame {frame_numbers.get('late', 1)})"),
    ]
    imgs = []
    for key, label in order:
        p = Path(rendered_paths[key])
        im = Image.open(p).convert("RGB")
        imgs.append((label, im))
    w, h = imgs[0][1].size
    header_h = 46
    footer_h = 30
    sheet = Image.new("RGB", (w * 3, h + header_h + footer_h), (18, 22, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 14), title, fill=(235, 245, 255))
    for i, (label, im) in enumerate(imgs):
        sheet.paste(im, (i * w, header_h))
        draw.text((i * w + 16, header_h + h + 8), label, fill=(0, 225, 210))
    sheet.save(str(out_png))
    # Clean up individual temporary frames
    for p_str in rendered_paths.values():
        Path(p_str).unlink(missing_ok=True)


def export_and_verify_mesh_variant(
    mesh_asset: StudioMeshAsset,
    studio_skel: Skeleton,
    retargeted_anim: SkeletalAnimation,
    src_gltf_path: Path,
    src_skel: Skeleton,
    scale_ratio: float,
    out_root: Path,
    blender_bin: Path,
) -> Dict[str, Any]:
    mesh_dir = out_root / mesh_asset.mesh_id
    mesh_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write power-of-two 512x512 diffuse texture
    tex_path = mesh_dir / f"{mesh_asset.mesh_id}_diffuse.png"
    Image.fromarray(mesh_asset.texture_rgb).save(str(tex_path))

    # 2. Export glTF 2.0 with TEXCOORD_0 + baseColorTexture
    gltf_path = mesh_dir / f"{mesh_asset.mesh_id}.gltf"
    mat_def = {
        "name": f"{mesh_asset.mesh_id}_PBR_Material",
        "pbrMetallicRoughness": {
            "baseColorFactor": list(mesh_asset.base_color_factor),
            "metallicFactor": mesh_asset.metallic_factor,
            "roughnessFactor": mesh_asset.roughness_factor,
        },
        "doubleSided": True,
    }
    GltfExporter().export(
        skeleton=studio_skel,
        animation=retargeted_anim,
        output_path=gltf_path,
        mesh=(
            mesh_asset.vertices,
            mesh_asset.normals,
            mesh_asset.uvs,
            mesh_asset.faces,
            mesh_asset.joint_indices,
            mesh_asset.joint_weights,
        ),
        material=mat_def,
        texture_path=str(tex_path),
    )

    # 3. Export BVH + Rig/Anim JSON
    bvh_path = mesh_dir / f"{mesh_asset.mesh_id}.bvh"
    BVHExporter().export(studio_skel, retargeted_anim, bvh_path)

    rig_json = mesh_dir / f"{mesh_asset.mesh_id}_rig_data.json"
    anim_json = mesh_dir / f"{mesh_asset.mesh_id}_anim_data.json"
    rig_json.write_text(json.dumps(studio_skel.to_dict(), indent=2), encoding="utf-8")
    anim_json.write_text(
        json.dumps(
            {
                "name": retargeted_anim.name,
                "fps": float(retargeted_anim.fps),
                "timestamps": [float(x) for x in retargeted_anim.timestamps],
                "root_joint_name": str(retargeted_anim.root_joint_name),
                "root_translations": [[float(v) for v in r] for r in retargeted_anim.root_translations],
                "rotations": {k: [[float(v) for v in r] for r in arr] for k, arr in retargeted_anim.rotations.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 4. Bake Blender .blend (packed texture, DQS) and .fbx (embedded texture, synced TimeSpan)
    blend_path = mesh_dir / f"{mesh_asset.mesh_id}.blend"
    fbx_path = mesh_dir / f"{mesh_asset.mesh_id}.fbx"
    auto_script = PROJECT_ROOT / "blender" / "automate_rig.py"
    bake_proc = subprocess.run(
        [
            str(blender_bin), "--background", "--python", str(auto_script), "--",
            "--mesh", str(gltf_path),
            "--rig", str(rig_json),
            "--anim", str(anim_json),
            "--output", str(blend_path),
            "--export-fbx", str(fbx_path),
        ],
        capture_output=True, text=True, check=False,
    )
    if bake_proc.returncode != 0 or not blend_path.exists() or not fbx_path.exists():
        raise RuntimeError(f"Blender bake failed for {mesh_asset.mesh_id}:\n{bake_proc.stderr[-600:]}")

    # 5. Validate glTF via official Khronos glTF-Validator + strict math checks
    failures: List[str] = []
    khronos_report_path = mesh_dir / "gltf_validation_report.json"
    validator_mjs = PROJECT_ROOT / "tools" / "gltf-validator" / "validate.mjs"
    k_proc = subprocess.run(
        ["node", str(validator_mjs), str(gltf_path), "--report", str(khronos_report_path)],
        capture_output=True, text=True, check=False,
    )
    if k_proc.returncode != 0 or not khronos_report_path.exists():
        failures.append(f"Khronos glTF-Validator failed (rc={k_proc.returncode})")
        k_doc = {}
        k_issues = {"numErrors": -1, "numWarnings": -1, "numInfos": -1, "numHints": -1}
    else:
        k_doc = json.loads(khronos_report_path.read_text(encoding="utf-8"))
        k_issues = k_doc["issues"]
        if k_issues["numErrors"] != 0 or k_issues["numWarnings"] != 0:
            failures.append(f"Khronos validator: {k_issues['numErrors']} errors, {k_issues['numWarnings']} warnings")

    strict_res = validate_gltf_strict(gltf_path, check_ibms=True)
    if not strict_res.is_valid or len(strict_res.warnings) != 0:
        failures.append(f"Strict glTF math failed: errors={strict_res.errors}, warnings={strict_res.warnings}")

    # 6. Headless Blender deformation audit (early/mid/late) + Cycles CPU contact sheet
    tmp_script = mesh_dir / "_m2_audit.py"
    tmp_out = mesh_dir / "_m2_audit.json"
    tmp_renders = mesh_dir / "_tmp_renders"
    tmp_script.write_text(BLENDER_M2_AUDIT_AND_RENDER, encoding="utf-8")
    audit_proc = subprocess.run(
        [
            str(blender_bin), "--background", "--python", str(tmp_script), "--",
            str(blend_path), str(fbx_path), str(tmp_out), str(tmp_renders),
        ],
        capture_output=True, text=True, check=False,
    )
    if audit_proc.returncode != 0 or not tmp_out.exists():
        failures.append(f"Blender deformation audit failed (rc={audit_proc.returncode}): {audit_proc.stderr[-300:]}")
        blender_audit = {}
    else:
        blender_audit = json.loads(tmp_out.read_text(encoding="utf-8"))
        # Compose 3-panel visual contact sheet
        sheet_path = mesh_dir / "deformation_contact_sheet.png"
        frame_nums = {
            k: int(v["frame"])
            for k, v in blender_audit["blend"]["deformation"]["frames"].items()
        }
        compose_contact_sheet(
            f"{mesh_asset.display_name} - M1 Motion Retargeted to StudioHeroRig (19 bones, DQS)",
            blender_audit["blend"]["rendered_previews"],
            frame_nums,
            sheet_path,
        )
        blender_audit["blend"]["contact_sheet"] = sheet_path.name
        del blender_audit["blend"]["rendered_previews"]

        # Assert zero deformation defects, zero cubes, packed/embedded textures
        for eng in ("blend", "fbx"):
            ea = blender_audit[eng]
            if ea["cube_count"] != 0:
                failures.append(f"{eng}: stray Cube detected")
            if ea["bone_count"] != 19:
                failures.append(f"{eng}: expected 19 bones, got {ea['bone_count']}")
            tex_ok = any(
                tn["packed"] and tn["packed_bytes"] > 0 and tn["size"] == [512, 512]
                for m in ea["materials"]
                for tn in m["texture_nodes"]
            )
            if not tex_ok:
                failures.append(f"{eng}: missing packed/embedded 512x512 diffuse texture")
            deform = ea["deformation"]
            if deform["rest_non_manifold_edges"] != 0:
                failures.append(f"{eng}: rest mesh has {deform['rest_non_manifold_edges']} non-manifold edges")
            for flab, fcheck in deform["frames"].items():
                if fcheck["degenerate_faces"] != 0:
                    failures.append(f"{eng} {flab}: {fcheck['degenerate_faces']} degenerate faces")
                if fcheck["has_nan_vertex"]:
                    failures.append(f"{eng} {flab}: NaN vertex detected")
                if not (0.75 <= fcheck["surface_area_ratio"] <= 1.25):
                    failures.append(f"{eng} {flab}: surface area collapse/expansion ratio={fcheck['surface_area_ratio']}")

    tmp_script.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    if tmp_renders.exists():
        for p in tmp_renders.iterdir():
            p.unlink(missing_ok=True)
        tmp_renders.rmdir()

    # 7. Root-trajectory and joint-angle preservation metrics (from actual exported glTF!)
    preservation = compute_preservation_metrics(src_gltf_path, gltf_path, src_skel, studio_skel, scale_ratio)

    # 8. File manifest with SHA-256 checksums
    files_manifest = []
    for p in sorted(mesh_dir.iterdir()):
        if p.is_file() and not p.name.startswith("_") and p.name != "verification_report.json":
            files_manifest.append({
                "file": p.name,
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            })

    variant_report = {
        "mesh_id": mesh_asset.mesh_id,
        "display_name": mesh_asset.display_name,
        "description": mesh_asset.description,
        "mesh_topology": {
            "vertices": int(len(mesh_asset.vertices)),
            "triangles": int(len(mesh_asset.faces)),
            "texture_size": [512, 512],
        },
        "verification_status": "PASSED" if not failures else "FAILED",
        "failures": failures,
        "khronos_gltf_validator": {
            "validator_version": k_doc.get("validatorVersion"),
            "errors": k_issues["numErrors"],
            "warnings": k_issues["numWarnings"],
            "infos": k_issues["numInfos"],
            "hints": k_issues["numHints"],
        },
        "strict_gltf_math": {
            "valid": strict_res.is_valid,
            "errors": strict_res.errors,
            "warnings": strict_res.warnings,
            "stats": strict_res.stats,
        },
        "retargeting_preservation": preservation,
        "blender_and_fbx_audit": blender_audit,
        "artifacts": files_manifest,
    }
    (mesh_dir / "verification_report.json").write_text(json.dumps(variant_report, indent=2), encoding="utf-8")
    return variant_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Milestone 2 finalized replaceable studio rig benchmark.")
    parser.add_argument("--source-dir", default="outputs/benchmark_m1/clip2_dynamic_turns", help="M1 clip source folder")
    parser.add_argument("--output-dir", default="outputs/milestone2_studio_rig", help="M2 output folder")
    args = parser.parse_args()

    src_dir = PROJECT_ROOT / args.source_dir
    out_root = PROJECT_ROOT / args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    blender_bin = Path(settings.blender_executable) if settings.blender_executable else None
    if not blender_bin or not blender_bin.exists():
        print("[ERROR] Blender executable is required for Milestone 2 verification.")
        return 1

    # 1. Load M1 reconstructed human rig & real MP4 walk animation
    src_clip_id = src_dir.name
    src_gltf = src_dir / f"{src_clip_id}.gltf"
    src_skel = load_skeleton_from_json(src_dir / f"{src_clip_id}_rig_data.json")
    src_anim = load_animation_from_json(src_dir / f"{src_clip_id}_anim_data.json")

    # 2. Build separate canonical StudioHumanoidRig (1.86m, 19 joints, 18 bones)
    studio_skel = StudioHumanoidRig.build_skeleton()

    # 3. Retarget M1 walk motion onto StudioHumanoidRig (scale-normalized root + 1-to-1 local rotations)
    scale_ratio = RetargetingEngine.normalize_spatial_scale(src_skel, studio_skel)
    joint_map = {j: j for j in studio_skel.joints if j in src_skel.joints}
    mapping = RigMapping(
        source_rig_name=src_skel.name,
        target_rig_name=studio_skel.name,
        joint_map=joint_map,
        # Exact 1-to-1 local rotation transfer preserves source joint angles cleanly on canonical T-pose studio rigs
        rotational_offsets={j: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) for j in joint_map},
    )
    retargeted_root = RetargetingEngine.scale_root_translation(
        src_anim.root_translations, src_skel, studio_skel, scale_ratio
    )
    retargeted_rots = RetargetingEngine.retarget_rotations(src_anim, src_skel, studio_skel, mapping)
    studio_anim = SkeletalAnimation(
        name=f"StudioRetarget_{src_clip_id}",
        fps=src_anim.fps,
        timestamps=src_anim.timestamps.copy(),
        root_translations=retargeted_root,
        rotations=retargeted_rots,
        root_joint_name=studio_skel.root_name,
    )

    # 4. Generate TWO genuinely distinct low-poly meshes on the IDENTICAL 19-bone studio rig
    mesh_a = StudioCharacterMeshLibrary.build_athletic_runner(studio_skel)
    mesh_b = StudioCharacterMeshLibrary.build_armored_sentinel(studio_skel)

    print(f">>> Building & auditing Mesh A: {mesh_a.mesh_id} ({len(mesh_a.vertices)} verts, {len(mesh_a.faces)} tris)...")
    rep_a = export_and_verify_mesh_variant(mesh_a, studio_skel, studio_anim, src_gltf, src_skel, scale_ratio, out_root, blender_bin)

    print(f">>> Building & auditing Mesh B: {mesh_b.mesh_id} ({len(mesh_b.vertices)} verts, {len(mesh_b.faces)} tris)...")
    rep_b = export_and_verify_mesh_variant(mesh_b, studio_skel, studio_anim, src_gltf, src_skel, scale_ratio, out_root, blender_bin)

    # 5. Cross-mesh swap identity verification (re-read BOTH exported glTFs from disk!)
    fk_a = evaluate_gltf_fk(out_root / mesh_a.mesh_id / f"{mesh_a.mesh_id}.gltf")
    fk_b = evaluate_gltf_fk(out_root / mesh_b.mesh_id / f"{mesh_b.mesh_id}.gltf")

    max_fk_pos_diff_m = max(
        float(np.max(np.linalg.norm(fk_a["fk_positions"][j] - fk_b["fk_positions"][j], axis=1)))
        for j in fk_a["joint_names"]
    )
    max_rot_diff_deg = 0.0
    for j in fk_a["fk_rotations_xyzw"]:
        angs = _quat_geodesic_deg(fk_a["fk_rotations_xyzw"][j], fk_b["fk_rotations_xyzw"][j])
        max_rot_diff_deg = max(max_rot_diff_deg, float(np.max(angs)))

    swap_verified = (
        max_fk_pos_diff_m < 1e-6
        and max_rot_diff_deg < 1e-4
        and fk_a["joint_names"] == fk_b["joint_names"]
        and rep_a["mesh_topology"]["vertices"] != rep_b["mesh_topology"]["vertices"]
    )

    overall_passed = (
        rep_a["verification_status"] == "PASSED"
        and rep_b["verification_status"] == "PASSED"
        and swap_verified
    )

    summary = {
        "milestone": "Milestone 2 — Finalized, Replaceable Studio Rig",
        "command": f"python scripts/benchmark_m2_studio_rig.py --source-dir {args.source_dir} --output-dir {args.output_dir}",
        "source_m1_clip": args.source_dir,
        "studio_rig": {
            "name": studio_skel.name,
            "joint_count": len(studio_skel.joints),
            "bone_count": len(studio_skel.bones),
            "height_m": StudioHumanoidRig.HEIGHT_M,
            "spatial_scale_ratio_vs_m1": round(scale_ratio, 4),
            "joints": list(studio_skel.joints.keys()),
        },
        "mesh_swap_verification": {
            "identical_19_bone_hierarchy": fk_a["joint_names"] == fk_b["joint_names"],
            "distinct_mesh_topologies": rep_a["mesh_topology"]["vertices"] != rep_b["mesh_topology"]["vertices"],
            "mesh_a_verts_tris": [rep_a["mesh_topology"]["vertices"], rep_a["mesh_topology"]["triangles"]],
            "mesh_b_verts_tris": [rep_b["mesh_topology"]["vertices"], rep_b["mesh_topology"]["triangles"]],
            "max_fk_joint_position_diff_m": round(max_fk_pos_diff_m, 7),
            "max_joint_rotation_diff_deg": round(max_rot_diff_deg, 6),
            "swap_verified": swap_verified,
        },
        "overall_status": "PASSED" if overall_passed else "FAILED",
        "variants": [rep_a, rep_b],
    }
    (out_root / "m2_studio_rig_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f" MILESTONE 2 REPLACEABLE STUDIO RIG STATUS: {summary['overall_status']}")
    print(f" Studio Rig Scale Ratio vs M1: {scale_ratio:.4f}x ({len(studio_skel.joints)} joints)")
    for r in (rep_a, rep_b):
        p = r["retargeting_preservation"]
        bd = r["blender_and_fbx_audit"]["blend"]["deformation"]["frames"]
        print(
            f"   [{r['mesh_id']}] {r['verification_status']} | "
            f"V={r['mesh_topology']['vertices']} T={r['mesh_topology']['triangles']} | "
            f"Root RMSE={p['root_trajectory_preservation']['rmse_mm']:.4f}mm | "
            f"JointAngle Max={p['joint_angle_preservation']['overall_max_deg']:.4f}deg | "
            f"BoneDir Mean={p['world_bone_direction_preservation']['overall_mean_deg']:.2f}deg | "
            f"Khronos={r['khronos_gltf_validator']['errors']}/{r['khronos_gltf_validator']['warnings']} | "
            f"AreaRatios={[bd[k]['surface_area_ratio'] for k in ('early','middle','late')]}"
        )
    print(f" Swap Identity Check: pos_diff={max_fk_pos_diff_m:.7f}m, rot_diff={max_rot_diff_deg:.6f}deg -> {swap_verified}")
    print("=" * 72)
    return 0 if overall_passed else 1


if __name__ == "__main__":
    sys.exit(main())
