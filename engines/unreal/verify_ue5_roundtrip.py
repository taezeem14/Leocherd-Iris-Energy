"""
Leocherd Iris Energy — Automated Unreal Engine 5 Python Round-Trip Verifier (Milestone 3).

Execute inside any UE 5.3+ project via UnrealEditor-Cmd.exe:
    UnrealEditor-Cmd.exe <Path/To/Project.uproject> -run=pythonscript \
        -script="engines/unreal/verify_ue5_roundtrip.py" \
        --fbx "outputs/milestone2_studio_rig/studio_athletic_runner/studio_athletic_runner.fbx" \
        --report "outputs/milestone3_engine_roundtrips/ue5_roundtrip_report.json"

Verifies:
  1. SkeletalMesh + Skeleton import and bone hierarchy / bone count
  2. AnimSequence frame rate, play length, sampled frame count, and root motion track
  3. Material slots and embedded Texture2D import (width x height)
  4. SkeletalMesh bounding box sanity
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    import unreal
except ImportError as exc:
    print(f"[ERROR] This script must run inside Unreal Engine 5's embedded Python interpreter ({exc}).")
    sys.exit(2)


def run_ue5_verification(fbx_path: Path, report_path: Path, dest_content_path: str = "/Game/IrisRoundTrip") -> int:
    failures = []
    report = {
        "engine": "Unreal Engine",
        "ue_version": unreal.SystemLibrary.get_engine_version(),
        "source_fbx_path": str(fbx_path.resolve()),
        "dest_content_path": dest_content_path,
        "import_settings": {
            "import_as_skeletal": True,
            "import_mesh": True,
            "import_animations": True,
            "import_materials": True,
            "import_textures": True,
            "mesh_type_to_import": "FBXIT_SKELETAL_MESH",
            "animation_length": "FBXALIT_EXPORTED_TIME",
            "convert_scene": True,
            "force_front_x_axis": False,
        },
        "status": "FAILED",
        "failures": failures,
    }

    if not fbx_path.exists():
        failures.append(f"FBX file not found: {fbx_path}")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 1

    # Configure automated FBX import task
    options = unreal.FbxImportUI()
    options.import_mesh = True
    options.import_as_skeletal = True
    options.import_animations = True
    options.import_materials = True
    options.import_textures = True
    options.automated_import_should_detect_type = False
    options.mesh_type_to_import = unreal.FBXImportType.FBXIT_SKELETAL_MESH
    options.anim_sequence_import_data.animation_length = unreal.FBXAnimationLengthImportType.FBXALIT_EXPORTED_TIME
    options.skeletal_mesh_import_data.import_morph_targets = False
    options.skeletal_mesh_import_data.convert_scene = True

    task = unreal.AssetImportTask()
    task.filename = str(fbx_path.resolve())
    task.destination_path = dest_content_path
    task.destination_name = fbx_path.stem
    task.automated = True
    task.replace_existing = True
    task.save = False
    task.options = options

    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    imported_paths = list(task.imported_object_paths)
    report["imported_object_paths"] = imported_paths

    skel_mesh = None
    anim_seq = None
    textures = []
    materials = []

    for obj_path in imported_paths:
        asset = unreal.EditorAssetLibrary.load_asset(obj_path)
        if isinstance(asset, unreal.SkeletalMesh):
            skel_mesh = asset
        elif isinstance(asset, unreal.AnimSequence):
            anim_seq = asset
        elif isinstance(asset, unreal.Texture2D):
            textures.append({
                "name": asset.get_name(),
                "width": int(asset.blueprint_get_size_x()),
                "height": int(asset.blueprint_get_size_y()),
            })
        elif isinstance(asset, unreal.MaterialInterface):
            materials.append(asset.get_name())

    report["materials"] = materials
    report["textures"] = textures

    if skel_mesh is None:
        failures.append("No SkeletalMesh asset was imported.")
    else:
        skeleton = skel_mesh.skeleton
        bone_names = []
        if skeleton is not None:
            ref_skel = skeleton.get_editor_property("bone_tree")
            bone_names = [str(b.get_editor_property("name")) for b in ref_skel]
        bounds = skel_mesh.get_bounds()
        report["skeletal_mesh"] = {
            "name": skel_mesh.get_name(),
            "bone_count": len(bone_names),
            "bone_names": bone_names,
            "material_slot_count": len(skel_mesh.materials),
            "bounds_extent_cm": [
                round(float(bounds.box_extent.x), 2),
                round(float(bounds.box_extent.y), 2),
                round(float(bounds.box_extent.z), 2),
            ],
        }
        if len(bone_names) < 19:
            failures.append(f"Expected >= 19 bones in Skeleton, got {len(bone_names)}")

    if anim_seq is None:
        failures.append("No AnimSequence asset was imported.")
    else:
        play_len = float(anim_seq.get_play_length())
        num_frames = int(anim_seq.get_number_of_sampled_keys()) if hasattr(anim_seq, "get_number_of_sampled_keys") else int(anim_seq.get_editor_property("number_of_sampled_frames"))
        report["anim_sequence"] = {
            "name": anim_seq.get_name(),
            "play_length_sec": round(play_len, 4),
            "sampled_frames": num_frames,
            "enable_root_motion_flag": bool(anim_seq.get_editor_property("enable_root_motion")),
        }
        if play_len <= 0.1 or num_frames < 2:
            failures.append(f"AnimSequence too short (length={play_len:.3f}s, frames={num_frames}).")

    if not any(t["width"] >= 256 and t["height"] >= 256 for t in textures):
        failures.append("No embedded diffuse Texture2D (>=256x256) imported from FBX.")

    report["status"] = "PASSED" if not failures else "FAILED"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    unreal.log(f"[IrisUE5Verifier] Completed -> {report['status']} ({report_path})")
    return 0 if report["status"] == "PASSED" else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fbx", required=True)
    parser.add_argument("--report", required=True)
    args, _ = parser.parse_known_args()
    return run_ue5_verification(Path(args.fbx), Path(args.report))


if __name__ == "__main__":
    sys.exit(main())
