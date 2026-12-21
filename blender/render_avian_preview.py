"""
Blender Headless Preview Renderer for M1 Avian / Creature Side-by-Side QA.

Opens a generated `.blend` file, auto-frames the animated mesh + armature from a
clean 3/4 studio camera, enables textured Workbench shading with studio lighting
and crisp in-front armature overlay, and renders:
  1. Sequential animation frames (`frame_0001.png` ...) for side-by-side MP4 video
  2. High-clarity hero 3/4 close-up (`hero_3quarter.png`) + `side_profile.png`

Usage:
    blender --background path/to/scene.blend --python blender/render_avian_preview.py -- \
        --output-dir outputs/m1_avian_validation/real_rooster_walking/frames \
        --step 2 --max-frames 40 --width 480 --height 360
"""

import argparse
import math
import sys
from pathlib import Path

try:
    import bpy
    import mathutils
except ImportError:
    print("[ERROR] Run inside Blender Python runtime.")
    sys.exit(1)


def parse_args():
    argv = sys.argv
    args_list = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("--step", type=int, default=2)
    p.add_argument("--max-frames", type=int, default=40)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--view", choices=["three_quarter", "side", "front"], default="three_quarter")
    return p.parse_args(args_list)


def scene_bounds(objs, scene):
    scene.frame_set(scene.frame_start)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mn = mathutils.Vector((1e9, 1e9, 1e9))
    mx = mathutils.Vector((-1e9, -1e9, -1e9))
    found = False
    for obj in objs:
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        for corner in eval_obj.bound_box:
            wc = eval_obj.matrix_world @ mathutils.Vector(corner)
            mn.x, mn.y, mn.z = min(mn.x, wc.x), min(mn.y, wc.y), min(mn.z, wc.z)
            mx.x, mx.y, mx.z = max(mx.x, wc.x), max(mx.y, wc.y), max(mx.z, wc.z)
            found = True
    if not found:
        return mathutils.Vector((0.0, 0.0, 0.25)), 0.6
    center = 0.5 * (mn + mx)
    size = max(0.25, (mx - mn).length)
    return center, size


def look_at(cam_obj, target):
    direction = target - cam_obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_quat.to_euler()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene

    # Clean visible armature overlay
    arm_objs = [o for o in scene.objects if o.type == "ARMATURE"]
    mesh_objs = [o for o in scene.objects if o.type == "MESH"]
    for arm in arm_objs:
        arm.show_in_front = True
        arm.data.display_type = "OCTAHEDRAL"

    # Re-ensure any companion diffuse PNG is wired into Principled BSDF for Workbench texture display
    for m in mesh_objs:
        if m.data.materials:
            mat = m.data.materials[0]
            if mat and mat.use_nodes:
                nodes = mat.node_tree.nodes
                for n in nodes:
                    if n.type == "TEX_IMAGE" and n.image is not None:
                        nodes.active = n
                        break

    # Subtle studio ground grid disk underneath y=0 (Blender Z=0) for contact & foot-sliding readability
    center, diag = scene_bounds(mesh_objs, scene)
    bpy.ops.mesh.primitive_plane_add(size=max(1.2, diag * 2.5), location=(center.x, center.y, 0.0))
    floor = bpy.context.active_object
    floor.name = "Preview_Ground_Plane"
    f_mat = bpy.data.materials.new(name="GroundMat")
    f_mat.use_nodes = False
    f_mat.diffuse_color = (0.20, 0.22, 0.25, 1.0)
    floor.data.materials.append(f_mat)

    # Setup camera
    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 45.0
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    dist = max(0.95, diag * 1.65)
    # Character faces -Y in Blender (Iris +Z -> Blender -Y; Left=-X, Right=+X, Up=+Z)
    if args.view == "side":
        cam_obj.location = (center.x + dist * 1.05, center.y, center.z + diag * 0.14)
    elif args.view == "front":
        cam_obj.location = (center.x, center.y - dist * 1.05, center.z + diag * 0.16)
    else:
        cam_obj.location = (center.x + dist * 0.78, center.y - dist * 0.74, center.z + diag * 0.30)
    look_at(cam_obj, center)

    # Headless CPU-safe Cycles shading (works even on legacy Intel hosts with zero OpenGL 3.3+!)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 1
    if scene.world is None:
        scene.world = bpy.data.worlds.new("PreviewWorld")
    scene.world.use_nodes = True
    bg_n = scene.world.node_tree.nodes.get("Background")
    if bg_n is not None:
        bg_n.inputs[0].default_value = (0.14, 0.16, 0.20, 1.0)
        bg_n.inputs[1].default_value = 0.85

    # Clean 2-point studio key + rim lighting
    key_data = bpy.data.lights.new("KeyLight", type="SUN")
    key_data.energy = 3.2
    key_obj = bpy.data.objects.new("KeyLight", key_data)
    key_obj.rotation_euler = (math.radians(52), math.radians(15), math.radians(38))
    scene.collection.objects.link(key_obj)

    fill_data = bpy.data.lights.new("FillLight", type="AREA")
    fill_data.energy = 28.0
    fill_data.size = 2.0
    fill_obj = bpy.data.objects.new("FillLight", fill_data)
    fill_obj.location = (center.x - dist * 1.1, center.y + dist * 0.8, center.z + diag * 0.9)
    look_at(fill_obj, center)
    scene.collection.objects.link(fill_obj)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # Also render bones visually via small viewport-free trick: OpenGL render isn't available headless on
    # machines without GPU/EGL, so build a thin emissive-cyan bone-proxy mesh parented to pose bones!
    bone_mat = bpy.data.materials.new(name="ArmatureOverlayMat")
    bone_mat.use_nodes = False
    bone_mat.diffuse_color = (0.15, 0.88, 1.0, 1.0)
    bone_proxies = []
    for arm in arm_objs:
        for pb in arm.pose.bones:
            b_len = max(0.015, pb.bone.length)
            bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=max(0.004, b_len * 0.11), radius2=0.002, depth=b_len)
            cone = bpy.context.active_object
            cone.name = f"BoneVis_{pb.name}"
            cone.data.materials.append(bone_mat)
            # Align cone +Z to bone +Y, offset half length along bone
            for v in cone.data.vertices:
                old_y, old_z = v.co.y, v.co.z
                v.co.y = old_z + 0.5 * b_len
                v.co.z = -old_y
            cone.parent = arm
            cone.parent_type = "BONE"
            cone.parent_bone = pb.name
            cone.matrix_parent_inverse = mathutils.Matrix.Translation((0.0, -b_len, 0.0))
            if hasattr(cone, "visible_shadow"):
                cone.visible_shadow = False
            bone_proxies.append(cone)

    f_start, f_end = int(scene.frame_start), int(scene.frame_end)
    frame_indices = list(range(f_start, f_end + 1, max(1, args.step)))[:args.max_frames]
    if f_end not in frame_indices and len(frame_indices) < args.max_frames:
        frame_indices.append(f_end)

    for idx_i, fi in enumerate(frame_indices):
        scene.frame_set(fi)
        out_p = out_dir / f"frame_{fi:04d}.png"
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)

    # Render clean side-profile hero shot at mid frame (without bone cones obstructing silhouette, plus with)
    mid_f = frame_indices[len(frame_indices) // 2]
    scene.frame_set(mid_f)
    cam_obj.location = (center.x + dist * 1.05, center.y, center.z + diag * 0.10)
    look_at(cam_obj, center)
    scene.render.filepath = str(out_dir.parent / "hero_side_with_rig.png")
    bpy.ops.render.render(write_still=True)

    for bp in bone_proxies:
        bp.hide_render = True
    cam_obj.location = (center.x + dist * 0.80, center.y - dist * 0.72, center.z + diag * 0.25)
    look_at(cam_obj, center)
    scene.render.filepath = str(out_dir.parent / "hero_3quarter_clean.png")
    bpy.ops.render.render(write_still=True)

    print(f"[OK] Rendered {len(frame_indices)} frames + 2 hero shots to {out_dir}")


if __name__ == "__main__":
    main()
