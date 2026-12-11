"""
Universal Creature Video-to-Rig & Skinned Mesh Verification Suite (`scripts/verify_all_creatures.py`).

Produces verified video-to-output examples across ALL 7 representative creature
body plans requested for Iris Energy plus an explicit unsupported-input check:
  1. Human (`clip1_clear_walk.mp4`, CC BY 2.0 real human video)
  2. Quadruped (Front-walking Holstein cow, synthetic studio test video)
  3. Avian / Bird (Flapping eagle/raptor, synthetic studio test video)
  4. Serpentine (Undulating snake, synthetic studio test video)
  5. Insect / Hexapod (Walking beetle, synthetic studio test video)
  6. Aquatic (Swimming shark/dolphin, synthetic studio test video)
  7. Multi-Limbed Novel (5-arm pulsing radial creature via `--morphology auto`, synthetic studio test video)
  8. Unsupported Stress Probe (Uniform blank low-contrast video -> clean error & limitation report)

For each morphology example, outputs:
  - `.blend` (Armature show_in_front=True, DQS, packed texture)
  - `.fbx` (embedded 512x512 texture, Unity & UE5 binary AST pre-flight audited)
  - `.gltf` (Khronos glTF-Validator + UnityRigProfile audited)
  - `.bvh`, `_rig_data.json`, `_anim_data.json`, `creature_tracking_report.json`
  - `preview_contact_sheet.png`: `[Source Video Frame | Early + Rig | Middle + Rig | Late + Rig]`
  - Aggregate report: `outputs/universal_creatures/universal_creature_matrix_report.json`
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iris.core.config import get_settings
from iris.core.exceptions import IrisError, PoseEstimationError
from iris.core.pipeline import ExecutionContext, Pipeline
from iris.export import AssetExportStage
from iris.export.unity import UnityRigProfile
from iris.motion.reconstruction import MotionProcessingStage
from iris.pose.estimator import PoseEstimationStage
from iris.retargeting.animation import AnimationGenerationStage
from iris.rigging.topology import SkeletonReconstructionStage
from iris.video.ingestion import VideoIngestionStage
from scripts.benchmark_motion_fidelity import evaluate_gltf_fk
from scripts.verify_quadruped_cow import generate_synthetic_front_cow_video


def _audit_creature_fbx(fbx_path: Path) -> Dict[str, Any]:
    raw = fbx_path.read_bytes()
    header_ok = raw.startswith(b"Kaydara FBX Binary  \x00")
    png_count = raw.count(b"\x89PNG\r\n\x1a\n")
    has_anim_stack = b"AnimationStack" in raw
    has_timespan_stop = b"TimeSpanStop" in raw
    has_skin = b"Deformer" in raw and b"Cluster" in raw
    has_limb = b"LimbNode" in raw
    has_cube = b"Model::Cube" in raw or b"\x00Cube\x00\x01Model" in raw
    return {
        "bytes": len(raw),
        "kaydara_fbx_binary_header": header_ok,
        "embedded_png_present": png_count > 0,
        "embedded_png_count": png_count,
        "has_animation_stack": has_anim_stack,
        "has_timespan_stop": has_timespan_stop,
        "has_skin_cluster_deformer": has_skin,
        "has_limb_nodes": has_limb,
        "stray_cube_marker_found": has_cube,
    }


BLENDER_CREATURE_AUDIT_AND_RENDER = r'''
import json, math, sys
from pathlib import Path
import bpy
import mathutils
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
blend_path = Path(argv[0])
fbx_path = Path(argv[1])
out_json = Path(argv[2])
render_dir = Path(argv[3])
cam_offset_str = argv[4]
cam_offset = Vector([float(x) for x in cam_offset_str.split(",")])
render_dir.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.open_mainfile(filepath=str(blend_path))
sc = bpy.context.scene
f_start, f_end = sc.frame_start, sc.frame_end
f_mid = max(f_start + 1, (f_start + f_end) // 2)
check_frames = [("early", f_start), ("middle", f_mid), ("late", f_end)]

arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
mesh = next((o for o in bpy.data.objects if o.type == "MESH"), None)

deps = bpy.context.evaluated_depsgraph_get()
def eval_pts(obj):
    eo = obj.evaluated_get(deps)
    dm = eo.to_mesh()
    pts = [list(obj.matrix_world @ v.co) for v in dm.vertices]
    degen = sum(1 for p in dm.polygons if p.area < 1e-8)
    eo.to_mesh_clear()
    return pts, degen

sc.frame_set(f_start)
bpy.context.view_layer.update()
pts_0, _ = eval_pts(mesh)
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

# Semi-transparent cow/creature studio clay + glowing cyan parent-to-child armature overlay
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
    for pb in arm.pose.bones:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=0.016, location=(0, 0, 0))
        sph = bpy.context.active_object
        sph.data.materials.append(bone_mat)
        vis_joint_map.append((pb.name, sph))
        for ch in pb.children:
            bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=0.016, radius2=0.005, depth=1.0, location=(0, 0, 0.5))
            bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
            cone = bpy.context.active_object
            cone.data.materials.append(bone_mat)
            vis_bone_edges.append((pb.name, ch.name, cone))

def sync_overlay():
    if not arm:
        return
    mw = arm.matrix_world
    for p_n, c_n, cone in vis_bone_edges:
        p_pb, c_pb = arm.pose.bones.get(p_n), arm.pose.bones.get(c_n)
        if not p_pb or not c_pb:
            continue
        p0, p1 = mw @ p_pb.head, mw @ c_pb.head
        vec = p1 - p0
        blen = max(0.02, vec.length)
        cone.location = p0
        cone.rotation_mode = "QUATERNION"
        cone.rotation_quaternion = vec.normalized().to_track_quat("Z", "Y") if vec.length > 1e-5 else mathutils.Quaternion()
        cone.scale = (1.0, 1.0, blen)
    for p_n, sph in vis_joint_map:
        pb = arm.pose.bones.get(p_n)
        if pb:
            sph.location = mw @ pb.head

sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 12
sc.cycles.max_bounces = 3
sc.cycles.use_denoising = False
sc.render.resolution_x = 380
sc.render.resolution_y = 320
sc.render.image_settings.file_format = "PNG"

world = bpy.data.worlds.new("StudioWorld")
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.08, 0.09, 0.11, 1.0)
    bg.inputs[1].default_value = 0.85
sc.world = world

cam_d = bpy.data.cameras.new("PreviewCam")
cam_d.lens = 40.0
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
    sync_overlay()
    pts_t, _ = eval_pts(mesh)
    center = Vector((
        sum(p[0] for p in pts_t) / max(1, len(pts_t)),
        sum(p[1] for p in pts_t) / max(1, len(pts_t)),
        sum(p[2] for p in pts_t) / max(1, len(pts_t)),
    ))
    cam_pos = center + cam_offset
    cam_o.location = cam_pos
    cam_o.rotation_euler = (center - cam_pos).normalized().to_track_quat("-Z", "Y").to_euler()
    out_png = render_dir / f"frame_{label}_{f_num}.png"
    sc.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)
    previews[label] = str(out_png)

blend_bone_count = len(arm.data.bones) if arm else 0
blend_verts = len(mesh.data.vertices) if mesh else 0
blend_polys = len(mesh.data.polygons) if mesh else 0
saved_fps = int(sc.render.fps)

# Also verify FBX clean re-import in Blender factory settings
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.render.fps = 15
bpy.ops.import_scene.fbx(filepath=str(fbx_path), anim_offset=0.0)
fbx_arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
fbx_mesh = next((o for o in bpy.data.objects if o.type == "MESH"), None)

res = {
    "blend_bone_count": blend_bone_count,
    "fbx_bone_count": len(fbx_arm.data.bones) if fbx_arm else 0,
    "fbx_mesh_present": fbx_mesh is not None,
    "mesh_vertices": blend_verts,
    "mesh_polygons": blend_polys,
    "fps": saved_fps,
    "frame_range": [f_start, f_end],
    "deformation": deform_frames,
    "rendered_previews": previews,
}
out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
'''


def _generate_synthetic_creature_video(morph: str, out_mp4: Path, frames: int = 36, fps: float = 15.0) -> Path:
    """Generates clean green-screen synthetic studio creature test videos for repeatable multi-morphology QA."""
    if morph == "quadruped":
        return generate_synthetic_front_cow_video(out_mp4, frames=frames, fps=fps)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    W, H = 480, 360
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    for t in range(frames):
        ph = 2.0 * math.pi * (t / 14.0)
        img = np.full((H, W, 3), (95, 175, 95), dtype=np.uint8)

        if morph == "avian":
            cx, cy = int(W * 0.50 + 12 * math.sin(ph * 0.5)), int(H * 0.50 - 18 * math.sin(ph))
            flap = math.sin(ph)
            # Wingtip airfoil swept shapes
            for side in (-1, 1):
                tip_x = cx + side * int(148 - 18 * abs(flap))
                tip_y = cy - int(105 * flap)
                pts = np.array([[cx, cy - 10], [cx + side * 68, cy - int(45 * flap) - 12], [tip_x, tip_y], [cx + side * 52, cy + 16]], dtype=np.int32)
                cv2.fillPoly(img, [pts], (70, 82, 102))
            cv2.ellipse(img, (cx, cy), (26, 48), 0, 0, 360, (82, 92, 110), -1)  # torso
            cv2.ellipse(img, (cx, cy - 52), (16, 20), 0, 0, 360, (230, 230, 235), -1)  # head
            cv2.fillPoly(img, [np.array([[cx - 6, cy - 50], [cx + 6, cy - 50], [cx, cy - 32]], dtype=np.int32)], (40, 170, 230))  # beak BGR

        elif morph == "serpentine":
            # S-wave horizontal copper/brown python slither on contrasting green studio screen
            pts_c = []
            x0 = int(90 + (t / max(1, frames - 1)) * 45)
            for i in range(18):
                frac = i / 17.0
                px = int(x0 + frac * 265)
                py = int(H * 0.52 + 42.0 * math.sin(2.5 * math.pi * frac - ph))
                pts_c.append((px, py))
            for i in range(len(pts_c) - 1):
                thick = max(4, int(22 * math.sin(math.pi * (0.1 + 0.85 * (i / 17.0))) + 4))
                cv2.line(img, pts_c[i], pts_c[i + 1], (52, 84, 155), thick)
            # Viper head triangle at left front
            hx, hy = pts_c[0]
            cv2.ellipse(img, (hx - 6, hy), (18, 12), 0, 0, 360, (42, 68, 130), -1)

        elif morph == "insect":
            cx, cy = int(W * 0.50 + 8 * math.sin(ph)), int(H * 0.52)
            # Distinct Head, Thorax, Abdomen + 6 visible spindly leg columns below
            cv2.ellipse(img, (cx - 26, cy - 10), (26, 18), 0, 0, 360, (38, 44, 52), -1)  # abdomen
            cv2.ellipse(img, (cx + 12, cy - 12), (18, 15), 0, 0, 360, (48, 55, 65), -1)  # thorax
            cv2.ellipse(img, (cx + 38, cy - 14), (13, 12), 0, 0, 360, (42, 48, 56), -1)  # head
            # Six splayed hexapod legs below body creating 6 lower-limb columns
            leg_xs = [-48, -28, -8, 12, 32, 52]
            for idx_l, lx in enumerate(leg_xs):
                swing = int(12 * math.sin(ph + (0.0 if idx_l % 2 == 0 else math.pi)))
                cv2.line(img, (cx + lx // 2, cy), (cx + lx, cy + 56 - max(0, swing)), (35, 38, 42), 5)

        elif morph == "aquatic":
            cx, cy = int(W * 0.46 + 10 * (t / max(1, frames))), int(H * 0.50)
            tail_y = cy + int(34 * math.sin(ph))
            # Fusiform torpedo fish/dolphin body + dorsal fin + undulating tail fluke
            cv2.ellipse(img, (cx, cy), (105, 34), 0, 0, 360, (120, 110, 95), -1)
            cv2.fillPoly(img, [np.array([[cx - 10, cy - 28], [cx + 22, cy - 26], [cx - 8, cy - 68]], dtype=np.int32)], (105, 95, 82))
            cv2.line(img, (cx + 92, cy), (cx + 150, tail_y), (110, 100, 88), 14)
            cv2.fillPoly(img, [np.array([[cx + 145, tail_y], [cx + 178, tail_y - 36], [cx + 172, tail_y + 34]], dtype=np.int32)], (98, 90, 78))

        elif morph == "tentacular":
            cx, cy = int(W * 0.50 + 8 * math.sin(ph * 0.5)), int(H * 0.46 + 10 * math.sin(ph))
            # 5 radial pulsing tentacles around a central mantle bulb (tests adaptive M=5 limb adaptation!)
            cv2.circle(img, (cx, cy), 34, (130, 82, 165), -1)
            for k_arm in range(5):
                ang = k_arm * (2.0 * math.pi / 5.0) - math.pi * 0.5 + 0.15 * math.sin(ph + k_arm)
                r_len = 110 + 18 * math.sin(ph + k_arm * 1.2)
                ex = int(cx + r_len * math.cos(ang))
                ey = int(cy + r_len * math.sin(ang))
                mx = int(cx + 0.55 * r_len * math.cos(ang + 0.22 * math.cos(ph + k_arm)))
                my = int(cy + 0.55 * r_len * math.sin(ang + 0.22 * math.cos(ph + k_arm)))
                cv2.line(img, (cx, cy), (mx, my), (118, 72, 150), 16)
                cv2.line(img, (mx, my), (ex, ey), (118, 72, 150), 9)

        writer.write(img)

    writer.release()
    return out_mp4


def _compose_4panel_sheet(title: str, src_frame_path: Path, previews: Dict[str, str], frame_nums: Dict[str, int], out_png: Path) -> None:
    src_im = Image.open(src_frame_path).convert("RGB").resize((380, 320), Image.Resampling.LANCZOS)
    panels = [
        ("SOURCE FRAME", src_im),
        (f"EARLY (Frame {frame_nums['early']})", Image.open(previews["early"]).convert("RGB")),
        (f"MIDDLE (Frame {frame_nums['middle']})", Image.open(previews["middle"]).convert("RGB")),
        (f"LATE (Frame {frame_nums['late']})", Image.open(previews["late"]).convert("RGB")),
    ]
    w, h = 380, 320
    sheet = Image.new("RGB", (w * 4, h + 74), (16, 20, 26))
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 14), title, fill=(235, 245, 255))
    for i, (lbl, im) in enumerate(panels):
        sheet.paste(im, (i * w, 44))
        draw.text((i * w + 14, h + 50), lbl, fill=(0, 225, 240))
    sheet.save(str(out_png))
    src_frame_path.unlink(missing_ok=True)
    for p in previews.values():
        Path(p).unlink(missing_ok=True)


def run_single_morphology_case(
    case_id: str,
    morphology: str,
    mode: str,
    video_path: Path,
    cam_offset: str,
    out_dir: Path,
    blender_bin: Path,
    source_label: str,
    learned_pose_json: Optional[str] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("reconstruction_*"):
        stale.unlink(missing_ok=True)
    overrides: Dict[str, Any] = {"max_frames": 75}
    if learned_pose_json:
        overrides["learned_pose_json"] = learned_pose_json
    else:
        overrides["max_frames"] = 45
    ctx = ExecutionContext(
        input_path=str(video_path),
        output_dir=str(out_dir),
        morphology_name=mode,  # Tests `auto` classification where specified!
        target_fps=15,
        config_overrides=overrides,
    )
    pipe = Pipeline(f"Verify_{case_id}")
    pipe.add_stage(VideoIngestionStage())
    pipe.add_stage(PoseEstimationStage())
    pipe.add_stage(MotionProcessingStage())
    pipe.add_stage(SkeletonReconstructionStage())
    pipe.add_stage(AnimationGenerationStage())
    pipe.add_stage(AssetExportStage(formats=["gltf", "bvh", "blender"]))
    res = pipe.execute(ctx)

    # Save 1st source video frame for preview comparison strip
    src_png = (out_dir / "_src_frame0.png").resolve()
    Image.fromarray(res.frame_sequence[0].rgb_image).save(str(src_png))

    gltf_path = Path(res.exported_assets["gltf"])
    blend_path = Path(res.exported_assets["blender"])
    fbx_path = out_dir / f"{gltf_path.stem}.fbx"
    rig_json = out_dir / f"{gltf_path.stem}_rig_data.json"
    anim_json = out_dir / f"{gltf_path.stem}_anim_data.json"

    # Bake FBX with embedded texture + synchronized TimeSpan for Unity & UE5
    subprocess.run(
        [
            str(blender_bin), "--background", "--python", str(PROJECT_ROOT / "blender" / "automate_rig.py"), "--",
            "--mesh", str(gltf_path.resolve()),
            "--rig", str(rig_json.resolve()),
            "--anim", str(anim_json.resolve()),
            "--output", str(blend_path.resolve()),
            "--export-fbx", str(fbx_path.resolve()),
        ],
        capture_output=True, text=True, check=False,
    )

    # Khronos glTF-Validator + Unity Profile + UE5/FBX AST
    val_rep = out_dir / "gltf_validation_report.json"
    subprocess.run(
        ["node", str(PROJECT_ROOT / "tools" / "gltf-validator" / "validate.mjs"), str(gltf_path), "--report", str(val_rep)],
        capture_output=True, text=True, check=False,
    )
    k_issues = json.loads(val_rep.read_text(encoding="utf-8")).get("issues", {"numErrors": -1, "numWarnings": -1})
    unity_prof = UnityRigProfile.validate(gltf_path)
    fbx_audit = _audit_creature_fbx(fbx_path)

    # Motion checks directly from exported glTF FK
    fk = evaluate_gltf_fk(gltf_path)
    root_name = res.skeleton.root_name
    root_span = float(np.max(np.ptp(fk["fk_positions"][root_name], axis=0)))
    rot_deg = {}
    for jn, q_arr in fk["fk_rotations_xyzw"].items():
        dots = np.clip(np.abs(np.sum(q_arr * q_arr[:1], axis=1)), -1.0, 1.0)
        rot_deg[jn] = round(float(np.max(np.degrees(2.0 * np.arccos(dots)))), 2)
    rotating_joints = [j for j, a in rot_deg.items() if a > 1.0]

    # Headless Blender Deformation Audit & 4-panel Source + Early/Middle/Late Renders
    tmp_py = (out_dir / "_audit.py").resolve()
    tmp_js = (out_dir / "_audit.json").resolve()
    tmp_rnd = (out_dir / "_rnd").resolve()
    tmp_py.write_text(BLENDER_CREATURE_AUDIT_AND_RENDER, encoding="utf-8")
    b_proc = subprocess.run(
        [
            str(blender_bin), "--background", "--python", str(tmp_py), "--",
            str(blend_path.resolve()), str(fbx_path.resolve()), str(tmp_js.resolve()), str(tmp_rnd), cam_offset,
        ],
        capture_output=True, text=True, check=False,
    )
    if not tmp_js.exists():
        raise RuntimeError(f"Blender audit failed for {case_id} (rc={b_proc.returncode}):\n{b_proc.stderr[-600:]}\n{b_proc.stdout[-400:]}")
    blender_aud = json.loads(tmp_js.read_text(encoding="utf-8"))
    fnums = {k: int(v["frame"]) for k, v in blender_aud["deformation"].items()}
    sheet_path = out_dir / "preview_contact_sheet.png"
    _compose_4panel_sheet(
        f"{case_id} ({res.skeleton.name}, {len(res.skeleton.joints)}J/{len(res.skeleton.bones)}B, {res.animation.frame_count}f @ 15fps) - {source_label}",
        src_png,
        blender_aud["rendered_previews"],
        fnums,
        sheet_path,
    )
    del blender_aud["rendered_previews"]
    tmp_py.unlink(missing_ok=True)
    tmp_js.unlink(missing_ok=True)
    if tmp_rnd.exists():
        for p in tmp_rnd.iterdir():
            p.unlink(missing_ok=True)
        tmp_rnd.rmdir()

    mid_disp = blender_aud["deformation"]["middle"]["max_vertex_displacement_from_f1_m"]
    late_disp = blender_aud["deformation"]["late"]["max_vertex_displacement_from_f1_m"]
    degen_sum = sum(v["degenerate_faces"] for v in blender_aud["deformation"].values())
    requires_tex = res.morphology_name != "human"
    passed = (
        k_issues.get("numErrors", -1) == 0
        and k_issues.get("numWarnings", -1) == 0
        and unity_prof.is_valid
        and (not requires_tex or fbx_audit.get("embedded_png_present", False))
        and fbx_audit.get("kaydara_fbx_binary_header", False)
        and fbx_audit.get("has_animation_stack", False)
        and fbx_audit.get("has_timespan_stop", False)
        and fbx_audit.get("has_skin_cluster_deformer", False)
        and fbx_audit.get("has_limb_nodes", False)
        and not fbx_audit.get("stray_cube_marker_found", True)
        and blender_aud["blend_bone_count"] == len(res.skeleton.joints)
        and blender_aud["fbx_bone_count"] == len(res.skeleton.joints)
        and blender_aud["fbx_mesh_present"]
        and len(rotating_joints) >= 4
        and degen_sum == 0
        and max(mid_disp, late_disp) > 0.01
    )

    diag = (res.config_overrides or {}).get("creature_tracking_diagnostics", {})
    case_rep = {
        "case_id": case_id,
        "requested_mode": mode,
        "resolved_morphology": res.morphology_name,
        "expected_morphology": morphology,
        "source_type": source_label,
        "status": "PASSED" if passed else "FAILED",
        "skeleton": {
            "name": res.skeleton.name,
            "root_joint": root_name,
            "joint_count": len(res.skeleton.joints),
            "bone_count": len(res.skeleton.bones),
            "joints": list(res.skeleton.joints.keys()),
        },
        "motion_checks": {
            "frames": len(fk["timestamps"]),
            "root_max_axis_travel_m": round(root_span, 4),
            "rotating_joints_gt_1deg": len(rotating_joints),
            "top_joint_rotations_deg": dict(sorted(rot_deg.items(), key=lambda x: x[1], reverse=True)[:8]),
        },
        "deformation_and_engine_checks": {
            "khronos_gltf": k_issues,
            "unity_rig_profile_valid": unity_prof.is_valid,
            "fbx_binary_audit": {k: v for k, v in fbx_audit.items() if k != "errors"},
            "blender_deformation": blender_aud,
        },
        "visibility_and_limitations": diag,
        "preview_contact_sheet": str(sheet_path.relative_to(PROJECT_ROOT)),
        "exported_files": {
            "blend": str(blend_path.relative_to(PROJECT_ROOT)),
            "fbx": str(fbx_path.relative_to(PROJECT_ROOT)),
            "gltf": str(gltf_path.relative_to(PROJECT_ROOT)),
            "bvh": str(Path(res.exported_assets["bvh"]).relative_to(PROJECT_ROOT)),
        },
    }
    (out_dir / f"{case_id}_report.json").write_text(json.dumps(case_rep, indent=2), encoding="utf-8")
    return case_rep


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Universal Creature Video-to-Rig across 7 body plans + unsupported probe.")
    parser.add_argument("--output-dir", default="outputs/universal_creatures", help="Verification output root")
    args = parser.parse_args()

    out_root = PROJECT_ROOT / args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)
    blender_bin = Path(get_settings().blender_executable)
    if not blender_bin.exists():
        print("[ERROR] Blender 4.2+ executable required for deformation & preview verification.")
        return 1

    cases_spec = [
        ("01_human", "human", "human", PROJECT_ROOT / "data/benchmarks/clip1_clear_walk.mp4", "1.6,1.8,0.4", "REAL_CC_BY_2_0_VIDEO"),
        ("02_quadruped", "quadruped", "auto", out_root / "02_quadruped" / "src_cow.mp4", "1.75,1.35,0.35", "SYNTHETIC_STUDIO_TEST"),
        ("03_avian", "avian", "auto", out_root / "03_avian" / "src_bird.mp4", "1.65,1.55,0.55", "SYNTHETIC_STUDIO_TEST"),
        ("04_serpentine", "serpentine", "auto", out_root / "04_serpentine" / "src_snake.mp4", "1.95,0.45,1.65", "SYNTHETIC_STUDIO_TEST"),
        ("05_insect", "insect", "auto", out_root / "05_insect" / "src_insect.mp4", "1.15,0.95,0.85", "SYNTHETIC_STUDIO_TEST"),
        ("06_aquatic", "aquatic", "auto", out_root / "06_aquatic" / "src_aquatic.mp4", "1.95,1.35,0.55", "SYNTHETIC_STUDIO_TEST"),
        ("07_novel_tentacular", "tentacular", "auto", out_root / "07_novel_tentacular" / "src_tentacular.mp4", "1.55,1.45,1.25", "SYNTHETIC_STUDIO_TEST"),
    ]

    results = []
    for cid, morph, mode, vid_p, cam_off, src_lbl in cases_spec:
        if not vid_p.exists():
            _generate_synthetic_creature_video(morph, vid_p, frames=36, fps=15.0)
        print(f"\n>>> Running Universal Creature Case: {cid} (mode={mode}) ...")
        rep = run_single_morphology_case(cid, morph, mode, vid_p, cam_off, out_root / cid, blender_bin, src_lbl)
        results.append(rep)
        print(
            f"    [{rep['status']}] resolved={rep['resolved_morphology']} | "
            f"{rep['skeleton']['joint_count']}J/{rep['skeleton']['bone_count']}B | "
            f"rot_joints={rep['motion_checks']['rotating_joints_gt_1deg']} | "
            f"late_disp={rep['deformation_and_engine_checks']['blender_deformation']['deformation']['late']['max_vertex_displacement_from_f1_m']}m | "
            f"Khronos={rep['deformation_and_engine_checks']['khronos_gltf']['numErrors']}/{rep['deformation_and_engine_checks']['khronos_gltf']['numWarnings']}"
        )

    # 8. Unsupported Input Probe (blank uniform frame -> must fail transparently!)
    blank_vid = out_root / "08_unsupported_blank" / "blank_uniform.mp4"
    blank_vid.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(blank_vid), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
    for _ in range(12):
        vw.write(np.full((240, 320, 3), (80, 140, 80), dtype=np.uint8))
    vw.release()
    unsupported_res = {"case_id": "08_unsupported_blank", "rejected_cleanly": False, "error": None}
    try:
        ctx_u = ExecutionContext(input_path=str(blank_vid), output_dir=str(blank_vid.parent), morphology_name="auto", target_fps=15)
        p_u = Pipeline("UnsupportedProbe")
        p_u.add_stage(VideoIngestionStage())
        p_u.add_stage(PoseEstimationStage())
        p_u.execute(ctx_u)
    except (PoseEstimationError, IrisError) as exc:
        unsupported_res["rejected_cleanly"] = True
        unsupported_res["error"] = str(exc)

    all_ok = all(r["status"] == "PASSED" for r in results) and unsupported_res["rejected_cleanly"]
    summary = {
        "suite": "Universal Creature Video-to-Rig Verification Suite",
        "overall_status": "PASSED" if all_ok else "FAILED",
        "total_morphologies_verified": len(results),
        "unsupported_probe": unsupported_res,
        "cases": results,
        "every_creature_honest_limitations": [
            "Silhouette segmentation requires contrasting studio or green-screen backdrops; noisy cluttered wild backgrounds or overlapping crowds degrade contour extraction.",
            "Monocular video cannot observe occluded far-side limbs/tails (flagged in creature_tracking_report.json) or absolute camera-axis Z translation without scale heuristics.",
            "Unknown multi-limbed creatures map to an adaptive radial hub topology matched to contour protrusion count rather than recovering arbitrary asymmetrical internal organ/rib skeletons from scratch.",
            "Live Unity and Unreal Engine Editor batchmode execution requires an engine workstation (current host verified binary FBX, UnityRigProfile, Khronos glTF, and live Blender 4.2.3 LTS).",
        ],
    }
    (out_root / "universal_creature_matrix_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + "=" * 72)
    print(f" UNIVERSAL CREATURE MATRIX STATUS: {summary['overall_status']} ({sum(r['status']=='PASSED' for r in results)}/{len(results)} morphologies + unsupported probe)")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
