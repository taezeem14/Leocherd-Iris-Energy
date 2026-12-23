"""
Clean FBX Importer for Blender (4.2+ / 4.5+).

Clears Blender's default startup scene (removing the default 2-meter Cube, Camera, and Light),
sets 30 FPS, imports the target FBX with anim_offset=0.0, and automatically synchronizes
the Blender scene timeline (frame_start..frame_end) to the full imported animation action.

Usage (GUI or headless):
    blender --python blender/import_fbx_clean.py -- outputs/creature_dwarf/creature_rigged.fbx
    blender -b --python blender/import_fbx_clean.py -- outputs/creature_dwarf/creature_rigged.fbx
"""

import sys
from pathlib import Path
import bpy


def main():
    argv = sys.argv
    args = argv[argv.index("--") + 1 :] if "--" in argv else []
    if not args:
        print("Usage: blender --python blender/import_fbx_clean.py -- <path/to/model.fbx>")
        sys.exit(1)

    fbx_path = Path(args[0]).resolve()
    fps_override = None
    if "--fps" in args:
        fps_override = int(round(float(args[args.index("--fps") + 1])))
    if not fbx_path.exists():
        print(f"[ERROR] FBX file not found: {fbx_path}")
        sys.exit(1)

    # Clear Blender's default startup Cube/Camera/Light (do NOT force 30 FPS; preserve FBX native rate unless --fps passed!)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if fps_override is not None:
        bpy.context.scene.render.fps = fps_override
        bpy.context.scene.render.fps_base = 1.0

    # Import FBX with exact 1-based keyframe alignment (use_custom_props + auto FPS from FBX take)
    bpy.ops.import_scene.fbx(filepath=str(fbx_path), anim_offset=0.0)
    if fps_override is not None:
        bpy.context.scene.render.fps = fps_override
        bpy.context.scene.render.fps_base = 1.0
    eff_fps = float(bpy.context.scene.render.fps) / max(1e-6, float(bpy.context.scene.render.fps_base))

    # Sync scene playback range to full imported action range
    f_start, f_end = 1, 1
    for act in bpy.data.actions:
        a0, a1 = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
        if a1 > f_end:
            f_start, f_end = max(1, a0), a1

    bpy.context.scene.frame_start = f_start
    bpy.context.scene.frame_end = f_end
    bpy.context.scene.frame_set(f_start)

    print(f"[OK] Imported '{fbx_path.name}' cleanly into empty scene:")
    print(f"     Objects    : {[o.name for o in bpy.data.objects]}")
    print(f"     Timeline   : {f_start}..{f_end} @ {eff_fps:.2f} FPS ({(f_end - f_start)/max(eff_fps, 1e-6):.2f}s)")


if __name__ == "__main__":
    main()
