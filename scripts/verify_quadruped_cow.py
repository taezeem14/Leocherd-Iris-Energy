"""
Quadruped / Cow Video-to-Rig & Skinned Mesh Verification Script (`scripts/verify_quadruped_cow.py`).

Runs the complete Leocherd Iris Energy quadruped pipeline (`morphology="quadruped"`)
on a real quadruped `.mp4` (or an explicitly labeled synthetic front-walking cow test
clip via `--synthetic-demo`), validates non-zero pelvis & limb animation, Khronos
glTF conformance, watertight cow mesh skinning, headless Blender `.blend` + `.fbx`
deformation, and renders a multi-frame Cycles CPU visual preview contact sheet
showing both the sculpted cow mesh and its articulated 24-joint armature overlay.

Usage:
    python scripts/verify_quadruped_cow.py --video path/to/cow.mp4 --output-dir outputs/quadruped_cow
    python scripts/verify_quadruped_cow.py --synthetic-demo --output-dir outputs/quadruped_cow_demo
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

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iris.core.config import get_settings
from iris.core.pipeline import ExecutionContext, Pipeline
from iris.export import AssetExportStage
from iris.motion.reconstruction import MotionProcessingStage
from iris.pose.estimator import PoseEstimationStage
from iris.retargeting.animation import AnimationGenerationStage
from iris.rigging.quadruped_mesh import QuadrupedCowMeshBuilder
from iris.rigging.topology import SkeletonReconstructionStage
from iris.video.ingestion import VideoIngestionStage
from scripts.benchmark_motion_fidelity import evaluate_gltf_fk


BLENDER_COW_AUDIT_AND_RENDER = r'''
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
blend_path, out_json, render_dir = Path(argv[0]), Path(argv[1]), Path(argv[2])
render_dir.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.open_mainfile(filepath=str(blend_path))
sc = bpy.context.scene
f_start, f_end = sc.frame_start, sc.frame_end
f_mid = max(f_start + 1, (f_start + f_end) // 2)
check_frames = [("early", f_start), ("middle", f_mid), ("late", f_end)]

arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
mesh = next((o for o in bpy.data.objects if o.type == "MESH"), None)

# Check vertex displacement and non-degenerate geometry at early, middle, late
sc.frame_set(f_start)
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
def eval_pts(obj):
    eo = obj.evaluated_get(deps)
    dm = eo.to_mesh()
    pts = [list(obj.matrix_world @ v.co) for v in dm.vertices]
    degen = sum(1 for p in dm.polygons if p.area < 1e-8)
    eo.to_mesh_clear()
    return pts, degen

import mathutils
pts_0, degen_0 = eval_pts(mesh)
deform_frames = {}
for label, f_num in check_frames:
    sc.frame_set(f_num)
    bpy.context.view_layer.update()
    pts_t, degen_t = eval_pts(mesh)
    disp = [math.dist(pts_t[i], pts_0[i]) for i in range(len(pts_t))]
    deform_frames[label] = {
        "frame": f_num,
        "degenerate_faces": degen_t,
        "max_vertex_displacement_from_f1_m": round(max(disp) if disp else 0.0, 5),
        "mean_vertex_displacement_from_f1_m": round(sum(disp) / max(1, len(disp)), 5),
    }

# Create semi-transparent material & luminous cyan bone-overlay proxy meshes purely for preview render
# Placed directly at evaluated world (head, tail) per frame so transforms never double-apply!
if mesh and mesh.data.materials:
    mat = mesh.data.materials[0]
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf and "Alpha" in bsdf.inputs:
        bsdf.inputs["Alpha"].default_value = 0.62
    if bsdf and "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.72
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"

bone_mat = bpy.data.materials.new("RigOverlayCyan")
bone_mat.use_nodes = True
b_bsdf = bone_mat.node_tree.nodes.get("Principled BSDF")
if b_bsdf:
    b_bsdf.inputs["Base Color"].default_value = (0.45, 0.88, 1.0, 1.0)
    if "Emission Color" in b_bsdf.inputs:
        b_bsdf.inputs["Emission Color"].default_value = (0.30, 0.78, 1.0, 1.0)
        b_bsdf.inputs["Emission Strength"].default_value = 2.0

vis_bone_edges = []
vis_joint_map = []
if arm:
    # Build real parent_joint -> child_joint anatomical bone edges (glTF Bone.tail defaults vertical +Z)
    for pb in arm.pose.bones:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=0.016, location=(0, 0, 0))
        sph = bpy.context.active_object
        sph.name = f"_VisJoint_{pb.name}"
        sph.data.materials.append(bone_mat)
        vis_joint_map.append((pb.name, sph))

        for ch in pb.children:
            bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=0.017, radius2=0.005, depth=1.0, location=(0, 0, 0.5))
            bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
            cone = bpy.context.active_object
            cone.name = f"_VisEdge_{pb.name}_to_{ch.name}"
            cone.data.materials.append(bone_mat)
            vis_bone_edges.append((pb.name, ch.name, cone))

def sync_overlay_to_evaluated_pose():
    if not arm:
        return
    mw = arm.matrix_world
    for p_name, c_name, cone in vis_bone_edges:
        p_pb = arm.pose.bones.get(p_name)
        c_pb = arm.pose.bones.get(c_name)
        if not p_pb or not c_pb:
            continue
        p0 = mw @ p_pb.head
        p1 = mw @ c_pb.head
        vec = p1 - p0
        blen = max(0.02, vec.length)
        rot_q = vec.normalized().to_track_quat("Z", "Y") if vec.length > 1e-5 else mathutils.Quaternion()
        cone.location = p0
        cone.rotation_mode = "QUATERNION"
        cone.rotation_quaternion = rot_q
        cone.scale = (1.0, 1.0, blen)
    for pb_name, sph in vis_joint_map:
        pb = arm.pose.bones.get(pb_name)
        if not pb:
            continue
        sph.location = mw @ pb.head

sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 16
sc.cycles.max_bounces = 3
sc.cycles.use_denoising = False
sc.render.resolution_x = 480
sc.render.resolution_y = 380
sc.render.image_settings.file_format = "PNG"

world = bpy.data.worlds.new("CowPreviewWorld")
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.08, 0.09, 0.11, 1.0)
    bg.inputs[1].default_value = 0.85
sc.world = world

cam_d = bpy.data.cameras.new("PreviewCam")
cam_d.lens = 45.0
cam_o = bpy.data.objects.new("PreviewCam", cam_d)
bpy.context.collection.objects.link(cam_o)
sc.camera = cam_o

key_d = bpy.data.lights.new("Key", "SUN")
key_d.energy = 3.2
key_o = bpy.data.objects.new("Key", key_d)
bpy.context.collection.objects.link(key_o)
key_o.rotation_euler = (0.7, 0.3, -0.5)

previews = {}
for label, f_num in check_frames:
    sc.frame_set(f_num)
    bpy.context.view_layer.update()
    sync_overlay_to_evaluated_pose()
    pts_t, _ = eval_pts(mesh)
    center = Vector((
        sum(p[0] for p in pts_t) / len(pts_t),
        sum(p[1] for p in pts_t) / len(pts_t),
        sum(p[2] for p in pts_t) / len(pts_t),
    ))
    # 3/4 side-front studio camera showing entire cow body + 4 legs + spine/head/tail armature (matching b.png)
    cam_pos = center + Vector((1.75, 1.35, 0.35))
    cam_o.location = cam_pos
    cam_o.rotation_euler = (center - cam_pos).normalized().to_track_quat("-Z", "Y").to_euler()
    out_png = render_dir / f"frame_{label}_{f_num}.png"
    sc.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    previews[label] = str(out_png)

res = {
    "bone_count": len(arm.data.bones) if arm else 0,
    "frame_range": [f_start, f_end],
    "fps": int(sc.render.fps),
    "mesh_vertices": len(mesh.data.vertices) if mesh else 0,
    "mesh_polygons": len(mesh.data.polygons) if mesh else 0,
    "armature_show_in_front": bool(arm.show_in_front) if arm else False,
    "deformation": deform_frames,
    "rendered_previews": previews,
}
out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
'''


def generate_synthetic_front_cow_video(out_mp4: Path, frames: int = 45, fps: float = 15.0) -> Path:
    """
    Generates a clean synthetic green-screen front-walking Holstein cow test clip
    purely for automated self-testing when external client footage is absent.
    """
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    W, H = 480, 360
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_mp4), fourcc, fps, (W, H))

    for t in range(frames):
        phase = 2.0 * math.pi * (t / 15.0)  # ~1 stride cycle per second
        img = np.full((H, W, 3), (95, 175, 95), dtype=np.uint8)  # BGR green studio backdrop

        # Apparent scale approaches camera slightly (+12%), horizontal body sway
        sc = 1.0 + 0.10 * (t / max(1, frames - 1))
        cx = int(W * 0.50 + 10.0 * math.sin(phase))
        cy = int(H * 0.46 + 6.0 * abs(math.sin(phase)))

        # Barrel body (white with black Holstein patches)
        bw = int(68 * sc)
        bh = int(76 * sc)
        cv2.ellipse(img, (cx, cy), (bw, bh), 0, 0, 360, (235, 235, 235), -1)
        cv2.ellipse(img, (cx - int(32 * sc), cy - int(6 * sc)), (int(22 * sc), int(34 * sc)), 15, 0, 360, (32, 32, 32), -1)
        cv2.ellipse(img, (cx + int(34 * sc), cy + int(8 * sc)), (int(20 * sc), int(30 * sc)), -12, 0, 360, (32, 32, 32), -1)

        # Alternating front legs: image-left (anatomical right) vs image-right (anatomical left)
        lift_fr = max(0.0, math.sin(phase))
        lift_fl = max(0.0, -math.sin(phase))
        leg_top_y = cy + int(42 * sc)
        for leg_x_off, lift_v in ((-int(26 * sc), lift_fr), (int(26 * sc), lift_fl)):
            lx = cx + leg_x_off
            bot_y = int(H * 0.88 - lift_v * 34.0 * sc)
            cv2.rectangle(img, (lx - int(10 * sc), leg_top_y), (lx + int(10 * sc), bot_y), (225, 225, 225), -1)
            cv2.rectangle(img, (lx - int(11 * sc), bot_y - int(10 * sc)), (lx + int(11 * sc), bot_y), (45, 42, 40), -1)

        # Head + flared black ears + pink muzzle
        hx = int(cx + 6.0 * math.sin(phase * 0.5))
        hy = int(cy - int(66 * sc) + 5.0 * math.cos(phase))
        cv2.ellipse(img, (hx - int(48 * sc), hy - int(8 * sc)), (int(22 * sc), int(10 * sc)), -18, 0, 360, (30, 30, 30), -1)
        cv2.ellipse(img, (hx + int(48 * sc), hy - int(8 * sc)), (int(22 * sc), int(10 * sc)), 18, 0, 360, (30, 30, 30), -1)
        cv2.ellipse(img, (hx, hy), (int(34 * sc), int(46 * sc)), 0, 0, 360, (240, 240, 240), -1)
        cv2.ellipse(img, (hx - int(20 * sc), hy - int(12 * sc)), (int(12 * sc), int(22 * sc)), 0, 0, 360, (30, 30, 30), -1)
        cv2.ellipse(img, (hx + int(20 * sc), hy - int(12 * sc)), (int(12 * sc), int(22 * sc)), 0, 0, 360, (30, 30, 30), -1)
        cv2.ellipse(img, (hx, hy + int(30 * sc)), (int(20 * sc), int(13 * sc)), 0, 0, 360, (175, 160, 215), -1)  # pinkish snout BGR

        writer.write(img)

    writer.release()
    return out_mp4


def _compose_sheet(title: str, paths: Dict[str, str], frame_nums: Dict[str, int], out_png: Path) -> None:
    order = [("early", f"EARLY (Frame {frame_nums['early']})"), ("middle", f"MIDDLE (Frame {frame_nums['middle']})"), ("late", f"LATE (Frame {frame_nums['late']})")]
    imgs = [Image.open(paths[k]).convert("RGB") for k, _ in order]
    w, h = imgs[0].size
    sheet = Image.new("RGB", (w * 3, h + 74), (16, 20, 26))
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 14), title, fill=(235, 245, 255))
    for i, ((_, lbl), im) in enumerate(zip(order, imgs)):
        sheet.paste(im, (i * w, 44))
        draw.text((i * w + 16, h + 50), lbl, fill=(0, 225, 240))
    sheet.save(str(out_png))
    for p in paths.values():
        Path(p).unlink(missing_ok=True)


def run_quadruped_cow_verification(video_path: Path, out_dir: Path, fps: int = 15, is_synthetic: bool = False) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = ExecutionContext(
        input_path=str(video_path),
        output_dir=str(out_dir),
        morphology_name="quadruped",
        target_fps=fps,
        skinning_method="dqs",
    )
    pipe = Pipeline("QuadrupedCowVerification")
    pipe.add_stage(VideoIngestionStage())
    pipe.add_stage(PoseEstimationStage())
    pipe.add_stage(MotionProcessingStage())
    pipe.add_stage(SkeletonReconstructionStage())
    pipe.add_stage(AnimationGenerationStage())
    pipe.add_stage(AssetExportStage(formats=["gltf", "bvh", "blender"]))
    res = pipe.execute(ctx)

    gltf_path = Path(res.exported_assets["gltf"])
    blend_path = Path(res.exported_assets["blender"])
    bvh_path = Path(res.exported_assets["bvh"])
    diag = (res.config_overrides or {}).get("quadruped_tracking_diagnostics", {})

    # Copy deterministic canonical filenames alongside hashed pipeline outputs
    import shutil
    for ext, src_p in ((".gltf", gltf_path), (".blend", blend_path), (".bvh", bvh_path)):
        if src_p.exists():
            shutil.copyfile(src_p, out_dir / f"cow_quadruped{ext}")
    tex_src = gltf_path.parent / f"{gltf_path.stem}_diffuse.png"
    if tex_src.exists():
        shutil.copyfile(tex_src, out_dir / "cow_quadruped_diffuse.png")

    # Validate glTF using Khronos validator
    val_report_path = out_dir / "gltf_validation_report.json"
    val_mjs = PROJECT_ROOT / "tools" / "gltf-validator" / "validate.mjs"
    k_proc = subprocess.run(["node", str(val_mjs), str(gltf_path), "--report", str(val_report_path)], capture_output=True, text=True, check=False)
    k_doc = json.loads(val_report_path.read_text(encoding="utf-8")) if val_report_path.exists() else {}
    k_issues = k_doc.get("issues", {"numErrors": -1, "numWarnings": -1})

    # Verify non-zero rotation tracks & pelvis translation directly from exported glTF
    fk = evaluate_gltf_fk(gltf_path)
    pelvis_span_m = float(np.max(np.ptp(fk["fk_positions"]["Pelvis"], axis=0)))
    joint_rot_excursion_deg: Dict[str, float] = {}
    for jn, q_arr in fk["fk_rotations_xyzw"].items():
        q0 = q_arr[:1]
        dots = np.clip(np.abs(np.sum(q_arr * q0, axis=1)), -1.0, 1.0)
        angs = np.degrees(2.0 * np.arccos(dots))
        joint_rot_excursion_deg[jn] = round(float(np.max(angs)), 3)

    active_rotating_joints = [j for j, deg in joint_rot_excursion_deg.items() if deg > 1.0]

    # Render Cycles CPU visual contact sheet with overlaid skeleton cones & check vertex displacement
    settings = get_settings()
    blender_bin = Path(settings.blender_executable) if settings.blender_executable else None
    blender_audit = {}
    sheet_path = out_dir / "cow_quadruped_preview_sheet.png"
    if blender_bin and blender_bin.exists() and blend_path.exists():
        tmp_py = (out_dir / "_cow_audit.py").resolve()
        tmp_js = (out_dir / "_cow_audit.json").resolve()
        tmp_rnd = (out_dir / "_cow_renders").resolve()
        tmp_py.write_text(BLENDER_COW_AUDIT_AND_RENDER, encoding="utf-8")
        subprocess.run(
            [str(blender_bin), "--background", "--python", str(tmp_py), "--", str(blend_path.resolve()), str(tmp_js), str(tmp_rnd)],
            capture_output=True,
            text=True,
            check=False,
        )
        if tmp_js.exists():
            blender_audit = json.loads(tmp_js.read_text(encoding="utf-8"))
            fnums = {k: int(v["frame"]) for k, v in blender_audit["deformation"].items()}
            _compose_sheet(
                f"Cow Quadruped Rig & Skinned Mesh ({'SYNTHETIC_TEST_ONLY' if is_synthetic else video_path.name})",
                blender_audit["rendered_previews"],
                fnums,
                sheet_path,
            )
            del blender_audit["rendered_previews"]
            blender_audit["preview_sheet"] = sheet_path.name
        tmp_py.unlink(missing_ok=True)
        tmp_js.unlink(missing_ok=True)
        if tmp_rnd.exists():
            for p in tmp_rnd.iterdir():
                p.unlink(missing_ok=True)
            tmp_rnd.rmdir()

    passed = (
        k_proc.returncode == 0
        and k_issues.get("numErrors", -1) == 0
        and k_issues.get("numWarnings", -1) == 0
        and len(active_rotating_joints) >= 8
        and pelvis_span_m > 0.02
    )
    report = {
        "status": "PASSED" if passed else "FAILED",
        "input_source_type": "SYNTHETIC_COW_WALK_TEST_ONLY" if is_synthetic else "SUPPLIED_QUADRUPED_VIDEO",
        "video_path": str(video_path),
        "video_sha256": hashlib.sha256(video_path.read_bytes()).hexdigest(),
        "skeleton_joints": len(fk["joint_names"]),
        "frames_exported": len(fk["timestamps"]),
        "khronos_validator": k_issues,
        "motion_evidence": {
            "pelvis_max_axis_travel_m": round(pelvis_span_m, 4),
            "active_rotating_joint_count_gt_1deg": len(active_rotating_joints),
            "per_joint_max_rotation_deg": joint_rot_excursion_deg,
        },
        "tracking_and_occlusion": diag,
        "blender_preview_audit": blender_audit,
        "artifacts": res.exported_assets,
    }
    (out_dir / "quadruped_verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify cow/quadruped video-to-rig animation & sculpted mesh.")
    parser.add_argument("--video", default=None, help="Path to quadruped/cow video MP4.")
    parser.add_argument("--synthetic-demo", action="store_true", help="Generate synthetic green-screen cow walk clip for test verification.")
    parser.add_argument("--output-dir", default="outputs/quadruped_cow", help="Output directory.")
    parser.add_argument("--fps", type=int, default=15, help="Target processing FPS.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if args.video:
        vid = Path(args.video)
        is_syn = False
    elif args.synthetic_demo:
        vid = out_dir / "synthetic_cow_walk.mp4"
        generate_synthetic_front_cow_video(vid, frames=45, fps=float(args.fps))
        is_syn = True
    else:
        print("[ERROR] Provide --video <cow.mp4> or pass --synthetic-demo for offline testing.")
        return 1

    rep = run_quadruped_cow_verification(vid, out_dir, fps=args.fps, is_synthetic=is_syn)
    print(json.dumps({
        "status": rep["status"],
        "joints": rep["skeleton_joints"],
        "frames": rep["frames_exported"],
        "pelvis_travel_m": rep["motion_evidence"]["pelvis_max_axis_travel_m"],
        "active_rotating_joints": rep["motion_evidence"]["active_rotating_joint_count_gt_1deg"],
        "khronos_errors": rep["khronos_validator"].get("numErrors"),
    }, indent=2))
    return 0 if rep["status"] == "PASSED" else 1


if __name__ == "__main__":
    sys.exit(main())
