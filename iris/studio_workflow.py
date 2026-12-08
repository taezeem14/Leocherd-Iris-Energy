"""
Milestone 5 — Unified Customer Studio Workflow (Single-Command MP4 + Character -> Verified Exports).

Eliminates manual coordination of multiple scripts by unifying:
  1. Input validation & friendly recovery diagnostics (MP4 video + character preset or 2D concept image)
  2. Real MP4 3D pose extraction & kinematic smoothing (or fast cached motion reuse)
  3. Retargeting onto canonical `StudioHeroRig` (`athletic_runner` / `armored_sentinel`)
     or bipedal image-to-rig proportion scaling
  4. Multi-format production export (`.gltf`, `.bvh`, `.blend`, `.fbx`, `artifact_manifest.json`)
  5. Automatic QA verification (Khronos glTF-Validator, strict IBM math, Unity Generic Rig profile)
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from iris.core.config import get_settings
from iris.core.exceptions import IrisError
from iris.core.logging import get_logger
from iris.core.pipeline import ExecutionContext, Pipeline
from iris.export.bvh import BVHExporter
from iris.export.gltf import GltfExporter
from iris.export.unity import UnityRigProfile
from iris.mesh.creature_rig import CreatureImageAnalyzer, CreatureRigBuilder
from iris.motion.reconstruction import MotionProcessingStage
from iris.pose.estimator import PoseEstimationStage
from iris.retargeting.animation import AnimationGenerationStage, SkeletalAnimation
from iris.retargeting.mapping import RigMapping, compute_rest_pose_offsets
from iris.retargeting.retargeter import RetargetingEngine
from iris.rigging.finalizer import RigAdjustmentSpec, RigFinalizer
from iris.rigging.joints import JointNode
from iris.rigging.skeleton import BoneEdge, Skeleton
from iris.rigging.studio_rig import (
    StudioCharacterMeshLibrary,
    StudioHumanoidRig,
    StudioMeshAsset,
    _build_closed_tube,
    _compute_vertex_normals,
    _make_studio_texture,
)
from iris.rigging.topology import SkeletonReconstructionStage
from iris.video.ingestion import VideoIngestionService, VideoIngestionStage

logger = get_logger("iris.studio_workflow")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class StudioWorkflowError(IrisError):
    """Actionable customer-facing workflow error with concrete recovery guidance."""

    def __init__(self, message: str, recovery_hint: str = "") -> None:
        full = f"{message}\nRecovery: {recovery_hint}" if recovery_hint else message
        super().__init__(full)
        self.recovery_hint = recovery_hint


def _build_image_biped_mesh_for_skeleton(
    skel: Skeleton,
    display_name: str,
    mesh_id: str,
    is_stocky: bool = False,
    cropped_bgr: Optional[np.ndarray] = None,
) -> StudioMeshAsset:
    """Builds a watertight UV-mapped bipedal studio mesh directly around `skel`."""
    j_names = list(skel.joints.keys())
    j_map = {n: i for i, n in enumerate(j_names)}
    parts = []
    for bone in skel.bones.values():
        p0 = skel.joints[bone.parent_joint].rest_world_pos.astype(np.float32)
        p1 = skel.joints[bone.child_joint].rest_world_pos.astype(np.float32)
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 1e-4:
            continue
        jp, jc = j_map[bone.parent_joint], j_map[bone.child_joint]
        pl, cl = bone.parent_joint.lower(), bone.child_joint.lower()
        r_base = float(np.clip(length * 0.24, 0.032, 0.11)) * (1.2 if is_stocky else 1.0)
        if any(k in pl or k in cl for k in ("hips", "spine", "chest")):
            r_base = max(r_base * 1.45, 0.105)
        elif "head" in cl:
            r_base = max(r_base * 1.25, 0.088)
        centers = [p0, p0 + 0.2 * vec, p0 + 0.5 * vec, p0 + 0.8 * vec, p1]
        radii = [r_base * 0.6, r_base, r_base * 1.05, r_base * 0.9, r_base * 0.55]
        weights = [
            [(jp, 0.90), (jc, 0.10)],
            [(jp, 0.78), (jc, 0.22)],
            [(jp, 0.50), (jc, 0.50)],
            [(jp, 0.22), (jc, 0.78)],
            [(jc, 0.90), (jp, 0.10)],
        ]
        parts.append(_build_closed_tube(centers, radii, radii, weights, slices=10, v_band=(0.25, 0.75)))

    all_v, all_uv, all_f, all_ji, all_jw = [], [], [], [], []
    off = 0
    for v, uv, f, ji, jw in parts:
        all_v.append(v)
        all_uv.append(uv)
        all_f.append(f + off)
        all_ji.append(ji)
        all_jw.append(jw)
        off += len(v)
    verts = np.vstack(all_v).astype(np.float32)
    uvs = np.vstack(all_uv).astype(np.float32)
    faces = np.vstack(all_f).astype(np.uint32)
    ji, jw = GltfExporter.sanitize_skin_influences(np.vstack(all_ji), np.vstack(all_jw))
    norms = _compute_vertex_normals(verts, faces)

    if cropped_bgr is not None and cropped_bgr.size > 0:
        rgb_src = cropped_bgr[:, :, ::-1]
        tex_rgb = np.array(Image.fromarray(rgb_src).resize((512, 512), Image.Resampling.LANCZOS), dtype=np.uint8)
    else:
        tex_rgb = _make_studio_texture((72, 84, 100), (42, 48, 58), (220, 168, 45), panel_style="armored")

    return StudioMeshAsset(
        mesh_id=mesh_id,
        display_name=display_name,
        description=f"Watertight bipedal mesh bound to finalized skeleton '{skel.name}'.",
        vertices=verts,
        normals=norms,
        uvs=uvs,
        faces=faces,
        joint_indices=ji,
        joint_weights=jw,
        texture_rgb=tex_rgb,
        base_color_factor=(1.0, 1.0, 1.0, 1.0),
        metallic_factor=0.15,
        roughness_factor=0.55,
    )


def _build_image_biped_asset(image_path: Path) -> tuple[Skeleton, StudioMeshAsset]:
    """Builds a 19-bone creature skeleton and watertight UV-mapped mesh from a clean biped image."""
    profile, cropped_bgr = CreatureImageAnalyzer.analyze_image(image_path)
    skel = CreatureRigBuilder.build_skeleton(profile)
    mesh_id = image_path.stem.lower().replace(" ", "_")
    asset = _build_image_biped_mesh_for_skeleton(
        skel,
        display_name=f"Custom Biped ({image_path.name})",
        mesh_id=mesh_id,
        is_stocky=bool(profile.is_stocky),
        cropped_bgr=cropped_bgr,
    )
    return skel, asset


def _resolve_character_and_finalize(
    character: str = "athletic_runner",
    rig_json_path: Optional[str | Path] = None,
    adjustment_spec: Optional[RigAdjustmentSpec] = None,
) -> tuple[Skeleton, StudioMeshAsset, bool, Dict[str, Any]]:
    """
    Resolves character preset / concept image / saved rig JSON, applies customer
    rig-finalization adjustments if provided, and constructs a cleanly bound mesh.
    Supported character sources: studio humanoid presets (`athletic_runner`, `armored_sentinel`),
    clean front-view bipedal concept images, or an edited `_rig_data.json`.
    Arbitrary non-humanoid creatures are explicitly not supported here.
    """
    char_key = character.strip()
    is_stocky = False
    cropped_bgr: Optional[np.ndarray] = None
    source_label = char_key

    if rig_json_path is not None:
        rp = Path(rig_json_path)
        if not rp.exists():
            raise StudioWorkflowError(
                f"Finalized rig JSON not found: {rp}",
                "Run `python main.py finalize-rig ...` or `studio-pipeline --finalize-only` first to create it.",
            )
        base_skel = RigFinalizer.load_rig(rp)
        use_identity_offsets = False
        source_label = f"Finalized Rig ({rp.name})"
    elif char_key.lower() in ("athletic_runner", "runner", "hero", "armored_sentinel", "sentinel", "knight"):
        base_skel = StudioHumanoidRig.build_skeleton()
        use_identity_offsets = adjustment_spec is None
    else:
        img_p = Path(char_key)
        if not img_p.exists():
            raise StudioWorkflowError(
                f"Unknown character preset or missing bipedal image file: '{char_key}'",
                "Use `--character athletic_runner`, `--character armored_sentinel`, or a valid .png/.jpg bipedal concept image.",
            )
        profile, cropped_bgr = CreatureImageAnalyzer.analyze_image(img_p)
        base_skel = CreatureRigBuilder.build_skeleton(profile)
        is_stocky = bool(profile.is_stocky)
        use_identity_offsets = False

    if adjustment_spec is not None:
        target_skel, diff_report = RigFinalizer.finalize(base_skel, adjustment_spec)
        use_identity_offsets = False
    else:
        target_skel = base_skel
        diff_report = {
            "status": "INSPECTED",
            "adjustments_applied": RigAdjustmentSpec().model_dump(),
            "before": RigFinalizer.inspect(base_skel),
            "after": RigFinalizer.inspect(base_skel),
        }

    # Build mesh bound to the exact finalized joint rest positions!
    if char_key.lower() in ("athletic_runner", "runner", "hero"):
        mesh_asset = StudioCharacterMeshLibrary.build_athletic_runner(target_skel)
    elif char_key.lower() in ("armored_sentinel", "sentinel", "knight"):
        mesh_asset = StudioCharacterMeshLibrary.build_armored_sentinel(target_skel)
    else:
        img_p = Path(char_key)
        mesh_id = img_p.stem.lower().replace(" ", "_") if img_p.exists() else "finalized_biped"
        disp = f"Custom Biped ({img_p.name})" if img_p.exists() else source_label
        mesh_asset = _build_image_biped_mesh_for_skeleton(
            target_skel, display_name=disp, mesh_id=mesh_id, is_stocky=is_stocky, cropped_bgr=cropped_bgr
        )

    return target_skel, mesh_asset, use_identity_offsets, diff_report


def run_studio_workflow(
    video_path: Optional[str | Path] = None,
    character: str = "athletic_runner",
    output_dir: str | Path = "outputs/studio_run",
    fps: int = 15,
    max_frames: Optional[int] = None,
    export_blender_fbx: bool = True,
    verify: bool = True,
    rig_json: Optional[str | Path] = None,
    adjustment_spec: Optional[RigAdjustmentSpec] = None,
    finalize_only: bool = False,
) -> Dict[str, Any]:
    """
    Single-command end-to-end or two-stage (inspect/adjust -> bake) studio workflow.
    When `finalize_only=True`, generates, inspects, adjusts, and exports the finalized rest rig
    (`_rig_data.json`, `_rig_inspection.json`, and `rig_preview.gltf`) for customer review before
    running motion transfer.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Resolve & optionally finalize target character rig upfront
    target_skel, mesh_asset, use_identity_offsets, rig_report = _resolve_character_and_finalize(
        character=character,
        rig_json_path=rig_json,
        adjustment_spec=adjustment_spec,
    )
    stem = mesh_asset.mesh_id
    rig_json_out = out_path / f"{stem}_rig_data.json"
    rig_inspection_out = out_path / f"{stem}_rig_inspection.json"
    RigFinalizer.save_rig(target_skel, rig_json_out)
    rig_inspection_out.write_text(json.dumps(rig_report, indent=2), encoding="utf-8")

    if finalize_only:
        # Emit static 1-frame rest-pose glTF preview so user can visually inspect adjustments in viewer/index.html
        tex_path = out_path / f"{stem}_diffuse.png"
        Image.fromarray(mesh_asset.texture_rgb).save(str(tex_path))
        preview_gltf = out_path / f"{stem}_rig_preview.gltf"
        rest_anim = SkeletalAnimation(
            name=f"RestPreview_{stem}",
            fps=15.0,
            timestamps=np.array([0.0], dtype=np.float32),
            root_joint_name=target_skel.root_name,
            root_translations=np.array([target_skel.joints[target_skel.root_name].rest_world_pos], dtype=np.float32),
            rotations={j: np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32) for j in target_skel.joints},
        )
        GltfExporter().export(
            skeleton=target_skel,
            animation=rest_anim,
            output_path=preview_gltf,
            mesh=(
                mesh_asset.vertices,
                mesh_asset.normals,
                mesh_asset.uvs,
                mesh_asset.faces,
                mesh_asset.joint_indices,
                mesh_asset.joint_weights,
            ),
            material={
                "name": f"{stem}_PBR_Material",
                "pbrMetallicRoughness": {
                    "baseColorFactor": list(mesh_asset.base_color_factor),
                    "metallicFactor": mesh_asset.metallic_factor,
                    "roughnessFactor": mesh_asset.roughness_factor,
                },
                "doubleSided": True,
            },
            texture_path=str(tex_path),
        )
        return {
            "status": "FINALIZED_RIG_READY",
            "character": mesh_asset.display_name,
            "frames": 1,
            "fps": 15.0,
            "joints": len(target_skel.joints),
            "rig_inspection": rig_report["after"],
            "exports": {
                "rig_json": str(rig_json_out),
                "rig_inspection": str(rig_inspection_out),
                "rig_preview_gltf": str(preview_gltf),
                "texture": str(tex_path),
            },
            "verification": {"status": "REST_PREVIEW_READY", "unity_generic_rig_valid": UnityRigProfile.validate(preview_gltf).is_valid},
        }

    if video_path is None:
        raise StudioWorkflowError(
            "Input video is required unless `--finalize-only` is set.",
            "Pass `<video.mp4>` or add `--finalize-only` to generate and inspect the rest rig first.",
        )

    vid = Path(video_path)
    if not vid.exists():
        raise StudioWorkflowError(
            f"Input video not found: {vid}",
            "Provide a valid .mp4/.mov/.avi/.webm file path (e.g., data/benchmarks/clip2_dynamic_turns.mp4).",
        )

    # 1. Validate video container cleanly upfront
    try:
        meta = VideoIngestionService().probe(str(vid))
    except Exception as exc:
        raise StudioWorkflowError(
            f"Failed to read input video '{vid.name}': {exc}",
            "Re-encode the video with standard H.264 MP4 (e.g., `ffmpeg -i input.mov -c:v libx264 -pix_fmt yuv420p out.mp4`).",
        ) from exc

    if meta.frame_count < 2:
        raise StudioWorkflowError(
            f"Input video '{vid.name}' has too few frames ({meta.frame_count}).",
            "Provide a video clip with at least 2 readable frames (recommended: 2–15 seconds, full body visible head-to-toe).",
        )

    # 2. Extract 3D motion from MP4 via standard Iris pipeline
    overrides: Dict[str, Any] = {}
    if max_frames:
        overrides["max_frames"] = int(max_frames)

    context = ExecutionContext(
        input_path=str(vid),
        output_dir=str(out_path),
        morphology_name="human",
        target_fps=int(fps),
        config_overrides=overrides,
    )
    pipeline = Pipeline("IrisUnifiedStudioWorkflow")
    pipeline.add_stage(VideoIngestionStage())
    pipeline.add_stage(PoseEstimationStage())
    pipeline.add_stage(MotionProcessingStage())
    pipeline.add_stage(SkeletonReconstructionStage())
    pipeline.add_stage(AnimationGenerationStage())
    result_ctx = pipeline.execute(context)

    if not result_ctx.skeleton or not result_ctx.animation:
        raise StudioWorkflowError(
            "Pose extraction did not yield a valid skeleton or animation track.",
            "Ensure a full-body human subject is clearly visible head-to-toe without severe cropping or occlusion.",
        )

    src_skel = result_ctx.skeleton
    src_anim = result_ctx.animation

    # 4. Retarget MP4-derived motion onto the finalized target rig
    scale_ratio = RetargetingEngine.normalize_spatial_scale(src_skel, target_skel)
    jmap = {j: j for j in target_skel.joints if j in src_skel.joints}
    offsets = (
        {j: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32) for j in jmap}
        if use_identity_offsets
        else compute_rest_pose_offsets(src_skel, target_skel, jmap)
    )
    mapping = RigMapping(
        source_rig_name=src_skel.name,
        target_rig_name=target_skel.name,
        joint_map=jmap,
        rotational_offsets=offsets,
    )
    retargeted_root = RetargetingEngine.scale_root_translation(
        src_anim.root_translations, src_skel, target_skel, scale_ratio
    )
    retargeted_rots = RetargetingEngine.retarget_rotations(src_anim, src_skel, target_skel, mapping)
    final_anim = SkeletalAnimation(
        name=f"Studio_{mesh_asset.mesh_id}_{vid.stem}",
        fps=src_anim.fps,
        timestamps=src_anim.timestamps.copy(),
        root_translations=retargeted_root,
        rotations=retargeted_rots,
        root_joint_name=target_skel.root_name,
    )

    # 5. Export glTF, BVH, JSON, Diffuse PNG, and (optionally) Blender .blend + .fbx
    stem = mesh_asset.mesh_id
    tex_path = out_path / f"{stem}_diffuse.png"
    Image.fromarray(mesh_asset.texture_rgb).save(str(tex_path))

    gltf_path = out_path / f"{stem}.gltf"
    bvh_path = out_path / f"{stem}.bvh"
    rig_json = out_path / f"{stem}_rig_data.json"
    anim_json = out_path / f"{stem}_anim_data.json"

    GltfExporter().export(
        skeleton=target_skel,
        animation=final_anim,
        output_path=gltf_path,
        mesh=(
            mesh_asset.vertices,
            mesh_asset.normals,
            mesh_asset.uvs,
            mesh_asset.faces,
            mesh_asset.joint_indices,
            mesh_asset.joint_weights,
        ),
        material={
            "name": f"{stem}_PBR_Material",
            "pbrMetallicRoughness": {
                "baseColorFactor": list(mesh_asset.base_color_factor),
                "metallicFactor": mesh_asset.metallic_factor,
                "roughnessFactor": mesh_asset.roughness_factor,
            },
            "doubleSided": True,
        },
        texture_path=str(tex_path),
    )
    BVHExporter().export(target_skel, final_anim, bvh_path)
    rig_json.write_text(json.dumps(target_skel.to_dict(), indent=2), encoding="utf-8")
    anim_json.write_text(
        json.dumps(
            {
                "name": final_anim.name,
                "fps": float(final_anim.fps),
                "timestamps": [float(x) for x in final_anim.timestamps],
                "root_joint_name": str(final_anim.root_joint_name),
                "root_translations": [[float(v) for v in r] for r in final_anim.root_translations],
                "rotations": {k: [[float(v) for v in r] for r in arr] for k, arr in final_anim.rotations.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    exported: Dict[str, str] = {
        "gltf": str(gltf_path),
        "bvh": str(bvh_path),
        "texture": str(tex_path),
        "rig_json": str(rig_json),
        "anim_json": str(anim_json),
    }

    settings = get_settings()
    blender_bin = Path(settings.blender_executable) if settings.blender_executable else None
    if export_blender_fbx:
        if not blender_bin or not blender_bin.exists():
            raise StudioWorkflowError(
                "Blender executable not configured or not found; cannot bake .blend and .fbx.",
                "Install Blender 4.2+ LTS and set IRIS_BLENDER_EXECUTABLE, or pass `--skip-blender` to export glTF/BVH only.",
            )
        blend_path = out_path / f"{stem}.blend"
        fbx_path = out_path / f"{stem}.fbx"
        proc = subprocess.run(
            [
                str(blender_bin), "--background", "--python", str(PROJECT_ROOT / "blender" / "automate_rig.py"), "--",
                "--mesh", str(gltf_path),
                "--rig", str(rig_json),
                "--anim", str(anim_json),
                "--output", str(blend_path),
                "--export-fbx", str(fbx_path),
            ],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0 or not blend_path.exists() or not fbx_path.exists():
            raise StudioWorkflowError(
                f"Headless Blender baking failed (exit {proc.returncode}).",
                f"Check Blender compatibility (4.2+ LTS recommended). Stderr tail: {proc.stderr[-300:]}",
            )
        exported["blend"] = str(blend_path)
        exported["fbx"] = str(fbx_path)

    # 6. Optional automated QA verification
    qa_report: Dict[str, Any] = {"enabled": verify, "status": "SKIPPED", "failures": []}
    if verify:
        failures: List[str] = []
        unity_res = UnityRigProfile.validate(gltf_path)
        if not unity_res.is_valid:
            failures.extend(unity_res.errors)

        validator_mjs = PROJECT_ROOT / "tools" / "gltf-validator" / "validate.mjs"
        khronos_json = out_path / "gltf_validation_report.json"
        if validator_mjs.exists():
            k_proc = subprocess.run(
                ["node", str(validator_mjs), str(gltf_path), "--report", str(khronos_json)],
                capture_output=True, text=True, check=False,
            )
            if k_proc.returncode != 0 or not khronos_json.exists():
                failures.append(f"Khronos glTF-Validator failed (rc={k_proc.returncode})")
            else:
                k_doc = json.loads(khronos_json.read_text(encoding="utf-8"))
                issues = k_doc["issues"]
                qa_report["khronos_gltf_validator"] = {
                    "version": k_doc.get("validatorVersion"),
                    "errors": issues["numErrors"],
                    "warnings": issues["numWarnings"],
                }
                if issues["numErrors"] != 0 or issues["numWarnings"] != 0:
                    failures.append(f"Khronos reported {issues['numErrors']} errors, {issues['numWarnings']} warnings")

        qa_report["unity_generic_rig_valid"] = unity_res.is_valid
        qa_report["failures"] = failures
        qa_report["status"] = "PASSED" if not failures else "FAILED"
        if failures:
            raise StudioWorkflowError(
                f"Export verification failed with {len(failures)} issue(s): {failures}",
                "Inspect gltf_validation_report.json and re-run with clean full-body MP4 input.",
            )

    # 7. Write SHA-256 artifact_manifest.json
    manifest = {
        "workflow": "studio-pipeline",
        "source_video": str(vid),
        "character": mesh_asset.display_name,
        "mesh_id": mesh_asset.mesh_id,
        "frames": final_anim.frame_count,
        "fps": float(final_anim.fps),
        "joints": len(target_skel.joints),
        "spatial_scale_ratio": round(scale_ratio, 4),
        "verification": qa_report,
        "files": [
            {
                "file": p.name,
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in sorted(out_path.iterdir())
            if p.is_file() and p.name != "artifact_manifest.json"
        ],
    }
    manifest_path = out_path / "artifact_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    exported["manifest"] = str(manifest_path)

    return {
        "status": "PASSED",
        "character": mesh_asset.display_name,
        "frames": final_anim.frame_count,
        "fps": float(final_anim.fps),
        "joints": len(target_skel.joints),
        "exports": exported,
        "verification": qa_report,
    }
