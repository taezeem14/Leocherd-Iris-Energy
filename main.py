#!/usr/bin/env python3
"""
Leocherd Iris Energy - Central Command-Line Interface (CLI).
Universal Python-First AI Video-to-3D Rigging Engine.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from iris.core.config import get_settings
from iris.core.logging import get_logger
from iris.core.pipeline import ExecutionContext, Pipeline
from iris.export import AssetExportStage
from iris.motion.reconstruction import MotionProcessingStage
from iris.pose.estimator import PoseEstimationStage
from iris.retargeting.animation import AnimationGenerationStage
from iris.retargeting.retargeter import RetargetingStage
from iris.rigging.topology import SkeletonReconstructionStage
from iris.video.ingestion import VideoIngestionService, VideoIngestionStage

logger = get_logger("iris.cli")


def cmd_inspect_video(args: argparse.Namespace) -> None:
    video_path = args.video_path
    print("=" * 65)
    print(" LEOCHERD IRIS ENERGY - VIDEO CONTAINER INSPECTION")
    print("=" * 65)
    try:
        service = VideoIngestionService()
        meta = service.probe(video_path)
        print(f" File Path              : {meta.path}")
        print(f" File Size              : {meta.file_size_bytes / (1024*1024):.2f} MB")
        print(f" Resolution             : {meta.width} x {meta.height} (Aspect Ratio: {meta.aspect_ratio:.2f})")
        print(f" Frame Rate             : {meta.fps:.2f} FPS")
        print(f" Total Frames           : {meta.frame_count}")
        print(f" Duration               : {meta.duration_sec:.2f} seconds")
        print(f" Codec / FourCC         : {meta.codec}")
        print("-" * 65)
        if meta.warnings:
            print(" Advisories:")
            for w in meta.warnings:
                print(f"   [!] {w}")
        else:
            print(" [OK] Video container is structurally valid and ready for 3D reconstruction.")
        print("=" * 65)
    except Exception as e:
        logger.error(f"Video inspection failed: {e}")
        sys.exit(1)


def cmd_reconstruct(args: argparse.Namespace) -> None:
    video_path = args.video_path
    morphology = args.morphology or "human"
    target_fps = args.fps or 15
    out_dir = args.output_dir or "outputs"
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    skinning_method = getattr(args, "skinning_method", "heat_diffusion")
    retarget_to = getattr(args, "retarget_to", None)

    max_frames = args.max_frames

    print("=" * 65)
    print(" LEOCHERD IRIS ENERGY - 3D RIGGING & RECONSTRUCTION PIPELINE")
    print("=" * 65)
    print(f" Input Video            : {video_path}")
    print(f" Creature Morphology    : {morphology}")
    if retarget_to:
        print(f" Retargeting Target     : {retarget_to}")
    print(f" Skinning Method        : {skinning_method}")
    print(f" Processing Rate        : {target_fps} FPS")
    print(f" Max Frames             : {max_frames if max_frames else 'All'}")
    print(f" Target Exports         : {', '.join(formats).upper()}")
    print(f" Destination Directory  : {out_dir}")
    print("-" * 65)

    overrides = {}
    if max_frames:
        overrides["max_frames"] = max_frames
    pose_json = getattr(args, "pose_json", None)
    if pose_json:
        overrides["learned_pose_json"] = pose_json
    pose_backend = getattr(args, "pose_backend", "auto")
    if pose_backend:
        overrides["pose_backend"] = pose_backend

    context = ExecutionContext(
        input_path=video_path,
        output_dir=out_dir,
        morphology_name=morphology,
        target_fps=target_fps,
        skinning_method=skinning_method,
        retarget_to=retarget_to,
        config_overrides=overrides,
    )

    pipeline = Pipeline("IrisEndToEndReconstruction")
    pipeline.add_stage(VideoIngestionStage())
    pipeline.add_stage(PoseEstimationStage())
    pipeline.add_stage(MotionProcessingStage())
    pipeline.add_stage(SkeletonReconstructionStage())
    pipeline.add_stage(AnimationGenerationStage())
    pipeline.add_stage(RetargetingStage())
    pipeline.add_stage(AssetExportStage(formats=formats))

    try:
        result = pipeline.execute(context)
        print("-" * 65)
        print(" RECONSTRUCTION SUCCESSFUL!")
        print(f" Duration               : {result.end_time - result.start_time:.2f} seconds")
        print(" Exported 3D Assets:")
        for fmt, path in result.exported_assets.items():
            print(f"   [{fmt.upper():<7}] -> {path}")
        print("=" * 65)
    except Exception as e:
        logger.error(f"Reconstruction failed: {e}")
        sys.exit(1)


def cmd_import_kaggle(args: argparse.Namespace) -> None:
    json_path = args.json_path
    morphology = args.morphology or "human"
    out_dir = args.output_dir or "outputs"
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]

    print("=" * 65)
    print(" LEOCHERD IRIS ENERGY - IMPORT KAGGLE GPU 3D MOTION")
    print("=" * 65)
    print(f" Kaggle JSON File       : {json_path}")
    print(f" Creature Morphology    : {morphology}")
    print(f" Target Exports         : {', '.join(formats).upper()}")
    print(f" Destination Directory  : {out_dir}")
    print("-" * 65)

    from iris.models.adapters.kaggle_import import KagglePoseImportAdapter

    adapter = KagglePoseImportAdapter(json_path)
    poses = adapter.estimate_sequence([])
    fps = adapter.data.get("fps", 15)

    context = ExecutionContext(
        input_path=json_path,
        output_dir=out_dir,
        morphology_name=morphology,
        target_fps=int(fps),
    )
    context.pose_sequence = poses

    pipeline = Pipeline("IrisKaggleReconstruction")
    pipeline.add_stage(MotionProcessingStage())
    pipeline.add_stage(SkeletonReconstructionStage())
    pipeline.add_stage(AnimationGenerationStage())
    pipeline.add_stage(AssetExportStage(formats=formats))

    try:
        result = pipeline.execute(context)
        print("-" * 65)
        print(" RECONSTRUCTION FROM KAGGLE GPU DATA SUCCESSFUL!")
        print(f" Duration               : {result.end_time - result.start_time:.2f} seconds")
        print(" Exported 3D Assets:")
        for fmt, path in result.exported_assets.items():
            print(f"   [{fmt.upper():<7}] -> {path}")
        print("=" * 65)
    except Exception as e:
        logger.error(f"Kaggle import failed: {e}")
        sys.exit(1)


def cmd_run_server(args: argparse.Namespace) -> None:
    import uvicorn

    settings = get_settings()
    host = args.host or settings.api_host
    port = args.port or settings.api_port
    print(f"[*] Starting Leocherd Iris Energy REST Service on http://{host}:{port} ...")
    uvicorn.run("iris.api.main:app", host=host, port=port, reload=args.reload)


def cmd_mesh_reconstruct(args: argparse.Namespace) -> None:
    video_path = args.video_path
    method = args.method or "depth_anything"
    out_dir = args.output_dir or "outputs/surface_mesh"
    step = args.frame_interval or 15
    max_f = args.max_frames or 10

    print("=" * 65)
    print(" LEOCHERD IRIS ENERGY - 3D SURFACE & MESH RECONSTRUCTION")
    print("=" * 65)
    print(f" Input Video            : {video_path}")
    print(f" Reconstruction Method  : {method.upper()}")
    print(f" Frame Step Interval    : {step}")
    print(f" Max Evaluated Frames   : {max_f}")
    print(f" Destination Directory  : {out_dir}")
    print("-" * 65)

    try:
        if method == "sfm":
            from iris.mesh.sfm_reconstruction import VideoStructureFromMotion
            sfm = VideoStructureFromMotion()
            res = sfm.process_video(video_path, out_dir, frame_step=step, max_pairs=max_f)
        else:
            from iris.mesh.surface_reconstruction import MonocularDepthReconstructor
            recon = MonocularDepthReconstructor()
            res = recon.process_video(video_path, out_dir, frame_interval=step, max_frames=max_f)

        print("-" * 65)
        print(" 3D SURFACE RECONSTRUCTION SUCCESSFUL!")
        for k, v in res.items():
            print(f"   [{k.upper():<18}] -> {v}")
        print("=" * 65)
    except Exception as e:
        logger.error(f"3D mesh reconstruction failed: {e}")
        sys.exit(1)


def cmd_creature_reconstruct(args: argparse.Namespace) -> None:
    from iris.mesh.creature_rig import CreatureReconstructionPipeline

    image_path = args.image_path
    anim_source = getattr(args, "animation", None)
    out_dir = args.output_dir or "outputs/creature_rig"
    formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]

    print("=" * 65)
    print(" LEOCHERD IRIS ENERGY - 2D CREATURE IMAGE TO 3D SKINNED RIG")
    print("=" * 65)
    print(f" Creature Image        : {image_path}")
    print(f" Motion Source         : {anim_source or 'Default Creature Pose / Sway'}")
    print(f" Target Engine Formats : {', '.join(formats).upper()}")
    print(f" Destination Directory : {out_dir}")
    print("-" * 65)

    pipeline = CreatureReconstructionPipeline()
    res = pipeline.process_creature(
        image_path=image_path,
        output_dir=out_dir,
        animation_source_json=anim_source,
        export_formats=formats,
    )

    print("-" * 65)
    print(" 🎉 CREATURE 3D RIGGING & SKINNED MESH RECONSTRUCTION SUCCESSFUL!")
    print(" Exported Multi-Engine Production Assets:")
    for k, v in res.items():
        print(f"   [{k.upper():<14}] -> {v}")
    print("=" * 65)
    print("👉 View instantly in browser: python main.py view")
    print("👉 Or drag creature_rigged.gltf into http://localhost:8000/viewer")
    print("=" * 65)


def cmd_view(args: argparse.Namespace) -> None:
    import webbrowser
    import uvicorn
    from iris.core.config import get_settings

    settings = get_settings()
    host = args.host or settings.api_host
    port = args.port or settings.api_port
    url = f"http://{host}:{port}/viewer"

    print("=" * 65)
    print(" LEOCHERD IRIS ENERGY - WEB 3D SKELETAL & MOCAP VIEWER")
    print("=" * 65)
    print(f" Serving Viewer at     : {url}")
    print(f" Drop Zone Ready For   : .gltf, .glb, .obj")
    print("=" * 65)

    webbrowser.open(url)
    uvicorn.run("iris.api.main:app", host=host, port=port, reload=False)


def cmd_diagnostics(args: argparse.Namespace) -> None:
    from scripts.system_diagnostics import inspect_system, print_report

    profile = inspect_system()
    print_report(profile)


def _load_adjustment_spec(args: argparse.Namespace):
    import json
    from iris.rigging.finalizer import RigAdjustmentSpec

    raw: dict = {}
    if getattr(args, "adjust_json", None):
        raw = json.loads(Path(args.adjust_json).read_text(encoding="utf-8"))
    if getattr(args, "target_height", None) is not None:
        raw["target_height_m"] = float(args.target_height)
    if getattr(args, "enforce_symmetry", False):
        raw["enforce_symmetry"] = True
    if getattr(args, "ground_snap", True) is False:
        raw["ground_snap"] = False
    for attr, key in [
        ("shoulder_scale", "shoulder_width_scale"),
        ("hip_scale", "hip_width_scale"),
        ("arm_scale", "arm_length_scale"),
        ("leg_scale", "leg_length_scale"),
    ]:
        val = getattr(args, attr, None)
        if val is not None and abs(float(val) - 1.0) > 1e-6:
            raw[key] = float(val)
    return RigAdjustmentSpec(**raw) if raw else None


def cmd_finalize_rig(args: argparse.Namespace) -> None:
    """Customer rig-finalization workflow: inspect and adjust a generated rig before motion transfer."""
    import json
    from iris.mesh.creature_rig import CreatureImageAnalyzer, CreatureRigBuilder
    from iris.rigging.finalizer import RigAdjustmentSpec, RigFinalizer
    from iris.rigging.studio_rig import StudioHumanoidRig

    src = args.rig_source
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if src.lower() in ("studio_hero", "athletic_runner", "armored_sentinel"):
        skel = StudioHumanoidRig.build_skeleton()
    elif src.lower().endswith(".json"):
        skel = RigFinalizer.load_rig(src)
    else:
        profile, _ = CreatureImageAnalyzer.analyze_image(src)
        skel = CreatureRigBuilder.build_skeleton(profile)

    spec = _load_adjustment_spec(args) or RigAdjustmentSpec()
    final_skel, diff = RigFinalizer.finalize(skel, spec)
    out_rig = out_dir / "finalized_rig_data.json"
    out_report = out_dir / "finalized_rig_inspection.json"
    RigFinalizer.save_rig(final_skel, out_rig)
    out_report.write_text(json.dumps(diff, indent=2), encoding="utf-8")

    b, a = diff["before"], diff["after"]
    print("=" * 70)
    print(" LEOCHERD IRIS ENERGY - RIG FINALIZATION REPORT")
    print("=" * 70)
    print(f" Rig Name             : {a['rig_name']} ({a['joint_count']} joints / {a['bone_count']} bones)")
    print(f" Height Span (m)      : {b['joint_height_span_m']:.3f}m -> {a['joint_height_span_m']:.3f}m")
    print(f" Ground Min Y (m)     : {b['ground_min_y_m']:.4f}m -> {a['ground_min_y_m']:.4f}m")
    print(f" Shoulder / Hip (m)   : {a['shoulder_span_m']}m / {a['hip_span_m']}m")
    print(f" Bilateral Asym Max   : {b['max_bilateral_asymmetry_m']:.4f}m -> {a['max_bilateral_asymmetry_m']:.4f}m")
    print(f" Saved Finalized Rig  : {out_rig}")
    print(f" Saved Inspection Log : {out_report}")
    if a["warnings"]:
        for w in a["warnings"]:
            print(f" [WARN] {w}")
    print("=" * 70)


def cmd_studio_pipeline(args: argparse.Namespace) -> None:
    """Single-command customer workflow: MP4 + character -> optional rig finalization -> verified studio exports."""
    from iris.studio_workflow import StudioWorkflowError, run_studio_workflow

    spec = _load_adjustment_spec(args)
    print("=" * 70)
    print(" LEOCHERD IRIS ENERGY - UNIFIED STUDIO PIPELINE")
    print("=" * 70)
    print(f" Input Video            : {args.video_path or 'N/A (--finalize-only)'}")
    print(f" Character Target       : {args.character}")
    if getattr(args, "rig_json", None):
        print(f" Finalized Rig JSON     : {args.rig_json}")
    print(f" Mode                   : {'Inspect & Finalize Rest Rig' if args.finalize_only else 'Full MP4 Motion + Export'}")
    print(f" Output Directory       : {args.output_dir}")
    print("-" * 70)
    try:
        res = run_studio_workflow(
            video_path=args.video_path,
            character=args.character,
            output_dir=args.output_dir,
            fps=args.fps,
            max_frames=args.max_frames,
            export_blender_fbx=not args.skip_blender,
            verify=not args.no_verify,
            rig_json=getattr(args, "rig_json", None),
            adjustment_spec=spec,
            finalize_only=args.finalize_only,
        )
        print(f" [OK] {res['character']} ({res['joints']} joints, {res['frames']} frames @ {res['fps']:.1f} FPS)")
        for k, v in res["exports"].items():
            print(f"   [{k.upper():<16}] -> {v}")
        print(f" Verification Status    : {res['verification']['status']}")
        print("=" * 70)
    except StudioWorkflowError as exc:
        print(f"\n[ERROR] {exc}\n")
        sys.exit(1)
    except Exception as exc:
        logger.error(f"Studio pipeline failed: {exc}")
        sys.exit(1)


def cmd_verify_exports(args: argparse.Namespace) -> None:
    """Runs the full automated QA suite across exported glTF, .blend, .fbx, OBJ/MTL, and BVH assets."""
    from scripts.verify_production_bundle import verify_bundle

    report = verify_bundle(Path(args.directory))
    print("=" * 70)
    print(f" LEOCHERD IRIS ENERGY - PRODUCTION EXPORT VERIFICATION: {report['status']}")
    print("=" * 70)
    k = report["checks"].get("khronos_gltf_validator", {})
    if k:
        print(
            f" Khronos glTF-Validator ({k.get('validator_version')}): "
            f"{k.get('errors')} errors, {k.get('warnings')} warnings, {k.get('infos')} infos, {k.get('hints')} hints"
        )
    bl = report["checks"].get("blender_blend", {})
    if bl:
        print(
            f" Blender .blend : frames {bl['frame_start']}..{bl['frame_end']} @ {bl['fps']} FPS | "
            f"action {bl['action_frame_range']} | bones={bl['bone_count']} | cubes={bl['cube_count']}"
        )
    fbx = report["checks"].get("blender_fbx", {})
    if fbx:
        print(
            f" Unreal/Unity .fbx: raw_meshes={len(fbx['raw_mesh_models'])} | raw_cubes={fbx['raw_cube_count']} | "
            f"clean_import_cubes={fbx['clean_import_cube_count']} | bones={fbx['bone_count']}"
        )
    if report["failures"]:
        for f in report["failures"]:
            print(f" [FAIL] {f}")
        sys.exit(1)
    print("=" * 70)


def cmd_models(args: argparse.Namespace) -> None:
    from iris.models.downloads import ModelDownloader
    from iris.models.registry import MODEL_REGISTRY

    downloader = ModelDownloader()
    keys = list(MODEL_REGISTRY.keys()) if args.model == "all" else [args.model]
    if args.action == "list":
        for k in keys:
            meta = MODEL_REGISTRY[k]
            status = "CACHED" if downloader.is_downloaded(k) else "NOT_DOWNLOADED"
            print(
                f" - {k} (v{meta.version}, {meta.size_mb:.1f} MB, {meta.license}) "
                f"[{status}] sha256={meta.sha256 or 'n/a'}"
            )
            print(f"     url={meta.source_url}")
    elif args.action == "download":
        for k in keys:
            p = downloader.ensure_model(k, force_download=args.force)
            info = downloader.verify_model(k)
            print(f" [{ 'OK' if info['checksum_ok'] else 'WARN' }] {k} -> {p} (sha256={info['actual_sha256']})")
            if not info["checksum_ok"]:
                sys.exit(1)
    elif args.action == "verify":
        all_ok = True
        for k in keys:
            info = downloader.verify_model(k)
            tag = "OK" if info["checksum_ok"] else "FAIL"
            if not info["checksum_ok"]:
                all_ok = False
            print(
                f" [{tag}] {k} v{info['version']} | exists={info['exists']} | "
                f"size={info['size_mb']} MB | sha256={info['actual_sha256']}"
            )
        if not all_ok:
            sys.exit(1)


def cmd_swap_mesh(args: argparse.Namespace) -> None:
    from iris.rigging.studio_swap import swap_studio_mesh

    src_p = Path(args.source_dir)
    if not src_p.exists():
        print(f"[ERROR] Source rig directory not found: {src_p}")
        print("        Run `python main.py creature-workflow <video.mp4> --morphology human|quadruped -o <dir>` first.")
        sys.exit(1)
    if not args.mesh.lower().startswith("preset:") and not Path(args.mesh).exists():
        print(f"[ERROR] Custom studio mesh file not found: {args.mesh}")
        print("        Provide an existing Wavefront `.obj` path or a preset (`preset:armored_ox`, `preset:stylized_studio`).")
        sys.exit(1)

    print("=" * 68)
    print(" LEOCHERD IRIS ENERGY - STUDIO MESH REPLACEMENT & RETARGET VERIFIER")
    print("=" * 68)
    print(f" Source Rig Dir   : {args.source_dir}")
    print(f" Replacement Mesh : {args.mesh}")
    print(f" Output Directory : {args.output_dir}")
    print("-" * 68)
    try:
        report = swap_studio_mesh(
            source_dir=args.source_dir,
            mesh_spec=args.mesh,
            output_dir=args.output_dir,
            auto_fit_obj=not args.no_auto_fit,
            run_blender=not args.skip_blender,
            texture_override=getattr(args, "texture", None),
            forward_axis=getattr(args, "forward_axis", "+Z"),
        )
    except Exception as exc:
        print(f"[ERROR] Studio mesh swap failed: {exc}")
        print("        Ensure the source directory contains `*_rig_data.json` and `*_anim_data.json` from Iris export.")
        sys.exit(1)
    print(f" Status           : {report['status']}")
    print(f" Swapped Mesh     : {report['swapped_mesh_stats']['vertex_count']} verts / {report['swapped_mesh_stats']['triangle_count']} tris")
    print(f" Rig Preservation : max_pos_delta={report['rig_preservation']['max_joint_pos_delta_m']} m | max_rot_delta={report['rig_preservation']['max_joint_rot_delta_deg']} deg")
    print(f" Khronos glTF     : {report['khronos_gltf'].get('numErrors')} errors / {report['khronos_gltf'].get('numWarnings')} warnings")
    print(f" Outputs          : {report['outputs']['gltf']}")
    if report["outputs"].get("blend"):
        print(f"                    {report['outputs']['blend']}")
    if report["outputs"].get("fbx"):
        print(f"                    {report['outputs']['fbx']}")
    elif not args.skip_blender:
        print(" [NOTE] Blender executable not found; `.gltf` exported cleanly. Set `IRIS_BLENDER_EXECUTABLE` to bake `.blend`/`.fbx`.")
    print("=" * 68)
    if report["status"] != "PASSED":
        sys.exit(1)


VALID_WORKFLOW_MORPHOLOGIES = {
    "auto", "human", "biped", "quadruped", "avian", "serpentine", "insect", "aquatic", "tentacular", "discover",
}


def cmd_creature_workflow(args: argparse.Namespace) -> None:
    """
    Main end-to-end Iris Energy v1 customer workflow:
      MP4 -> video analysis & pose tracking -> rig + skinned low-poly proxy mesh ->
      studio_rig_manifest.json + glTF/BVH/Blender/FBX -> optional studio mesh swap.
    """
    import subprocess
    from iris.models.downloads import compute_file_sha256
    from iris.rigging.studio_swap import swap_studio_mesh, write_studio_rig_manifest

    vid_p = Path(args.video_path).resolve()
    if not vid_p.exists() or not vid_p.is_file():
        print(f"[ERROR] Input video file not found: {args.video_path}")
        print("        Check the path and pass a readable MP4/MOV/WEBM file, e.g.:")
        print("        python main.py creature-workflow data/real_creatures/real_cow_front.mp4 --morphology quadruped -o outputs/my_cow")
        sys.exit(1)

    morph_norm = (args.morphology or "auto").lower().strip()
    if morph_norm not in VALID_WORKFLOW_MORPHOLOGIES:
        print(f"[ERROR] Unsupported morphology '{args.morphology}'.")
        print("        v1 Supported   : human, quadruped")
        print("        Partial / Exp. : avian, serpentine, insect, aquatic, discover, auto")
        sys.exit(1)

    if args.pose_json and not Path(args.pose_json).exists():
        print(f"[ERROR] Specified --pose-json file not found: {args.pose_json}")
        sys.exit(1)

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_sha = compute_file_sha256(vid_p)

    print("=" * 68)
    print(" LEOCHERD IRIS ENERGY - V1 CREATURE-TO-RIG & STUDIO WORKFLOW")
    print("=" * 68)
    print(f" Input Video      : {vid_p.name} (SHA-256: {vid_sha})")
    print(f" Morphology Mode  : {morph_norm}")
    if morph_norm not in ("human", "biped", "quadruped"):
        print(" [NOTE] Only 'human' and 'quadruped' (cow) are v1 supported body plans; other modes are partial/experimental.")
    print(f" Pose Backend     : {args.pose_backend}")
    print(f" Output Directory : {out_dir}")
    print("-" * 68)

    overrides = {"pose_backend": args.pose_backend}
    if args.max_frames:
        overrides["max_frames"] = args.max_frames
    if args.pose_json:
        overrides["learned_pose_json"] = args.pose_json
    if getattr(args, "initial_box", None):
        vals = [float(x.strip()) for x in str(args.initial_box).split(",") if x.strip()]
        if len(vals) != 4:
            print("[ERROR] --initial-box must be 4 comma-separated pixel coords: x1,y1,x2,y2")
            sys.exit(1)
        overrides["initial_box"] = vals

    ctx = ExecutionContext(
        input_path=str(vid_p),
        output_dir=str(out_dir),
        morphology_name=morph_norm,
        target_fps=args.fps,
        skinning_method="heat_diffusion",
        config_overrides=overrides,
    )
    pipe = Pipeline("IrisMainCreatureWorkflow")
    pipe.add_stage(VideoIngestionStage())
    pipe.add_stage(PoseEstimationStage())
    pipe.add_stage(MotionProcessingStage())
    pipe.add_stage(SkeletonReconstructionStage())
    pipe.add_stage(AnimationGenerationStage())
    pipe.add_stage(AssetExportStage(formats=["gltf", "glb", "bvh", "blender"]))

    try:
        res = pipe.execute(ctx)
    except Exception as exc:
        print(f"[ERROR] Workflow failed: {exc}")
        if "model" in str(exc).lower() or "onnx" in str(exc).lower():
            print("        Verify neural checkpoints with: python main.py models download && python main.py models verify")
        elif "video" in str(exc).lower() or "frame" in str(exc).lower():
            print("        Inspect the input container with: python main.py inspect-video <video.mp4>")
        sys.exit(1)

    manifest = write_studio_rig_manifest(
        res.skeleton,
        out_dir / "studio_rig_manifest.json",
        morphology=res.morphology_name,
        fps=res.animation.fps,
        frame_count=res.animation.frame_count,
    )

    gltf_path = Path(res.exported_assets["gltf"])
    glb_path = Path(res.exported_assets["glb"]) if "glb" in res.exported_assets else None
    blend_path = Path(res.exported_assets["blender"])
    fbx_path = out_dir / f"{vid_p.stem}.fbx"
    rig_json = out_dir / f"{gltf_path.stem}_rig_data.json"
    anim_json = out_dir / f"{gltf_path.stem}_anim_data.json"

    import json
    import numpy as np

    diag = (res.config_overrides or {}).get("creature_tracking_diagnostics", {})
    # Compute reproducible motion-quality & confidence/limitations reports (Section 9 deliverable)
    elapsed_sec = max(1e-4, float(res.end_time - res.start_time))
    n_fr = int(res.animation.frame_count)
    root_tr = np.asarray(res.animation.root_translations, dtype=np.float32)
    root_disp = float(np.linalg.norm(root_tr[-1] - root_tr[0])) if n_fr >= 2 else 0.0
    max_joint_rom = {}
    for jn, qs in res.animation.rotations.items():
        arr = np.asarray(qs, dtype=np.float32)
        if len(arr) >= 2:
            dots = np.clip(np.abs(np.sum(arr * arr[0:1], axis=1)), 0.0, 1.0)
            angs = np.degrees(2.0 * np.arccos(dots))
            max_joint_rom[jn] = round(float(np.max(angs)), 2)

    mq_report = {
        "input_video": str(vid_p.name),
        "input_sha256": vid_sha,
        "morphology": res.morphology_name,
        "skeleton_name": res.skeleton.name,
        "joint_count": len(res.skeleton.joints),
        "bone_count": len(res.skeleton.bones),
        "frame_count": n_fr,
        "fps": float(res.animation.fps),
        "processing_wall_sec": round(elapsed_sec, 2),
        "processing_fps": round(n_fr / elapsed_sec, 2),
        "root_displacement_m": round(root_disp, 4),
        "detector_hit_rate": diag.get("detector_hit_rate"),
        "bbox_sources": diag.get("bbox_sources"),
        "motion_mode": diag.get("motion_mode"),
        "mean_2d_keypoint_confidence": diag.get("mean_2d_keypoint_confidence"),
        "median_bill_confidence": diag.get("median_bill_confidence"),
        "temporal_2d_jitter_pct_frame": diag.get("temporal_2d_jitter_pct_frame"),
        "detected_posture_mode": diag.get("detected_posture_mode"),
        "per_joint_max_rotation_deg": max_joint_rom,
        "metric_disclaimer": "Runtime workflow report reflects tracking continuity and rig kinematics, NOT independent ground-truth accuracy.",
    }
    mq_path = out_dir / "motion_quality_report.json"
    mq_path.write_text(json.dumps(mq_report, indent=2), encoding="utf-8")

    cl_report = {
        "input_video": str(vid_p.name),
        "input_sha256": vid_sha,
        "morphology": res.morphology_name,
        "motion_mode": diag.get("motion_mode"),
        "pose_backend": diag.get("inference_backend", args.pose_backend),
        "pose_model_file": diag.get("pose_model_file"),
        "pose_model_sha256": diag.get("pose_model_sha256"),
        "detector_model_file": diag.get("detector_model_file"),
        "detected_viewpoint": diag.get("detected_viewpoint", diag.get("viewpoint", "monocular")),
        "detected_posture_mode": diag.get("detected_posture_mode"),
        "tracking_gap_frames": diag.get("tracking_gap_frames"),
        "bbox_sources": diag.get("bbox_sources"),
        "median_bill_confidence": diag.get("median_bill_confidence"),
        "inferred_held_frame_counts": diag.get("inferred_held_frame_counts"),
        "inferred_wingtip_frames": diag.get("inferred_wingtip_frames"),
        "per_joint_visibility": diag.get("per_joint_visibility", {}),
        "occluded_far_side_joints": diag.get("occluded_far_side_joints", diag.get("occluded_or_inferred_joints", [])),
        "limitations": diag.get("limitations", [
            "Monocular single-camera video cannot directly observe hidden depth or far-side occluded joints.",
        ]),
        "license_notice": diag.get("license_notice", "Check docs/ASSET_LICENSING.md for model/dataset commercial terms."),
    }
    cl_path = out_dir / "confidence_and_limitations_report.json"
    cl_path.write_text(json.dumps(cl_report, indent=2), encoding="utf-8")

    blender_exe = get_settings().blender_executable
    blender_bin = Path(blender_exe) if blender_exe else None
    baked_fbx = False
    if not args.skip_blender and blender_bin is not None and blender_bin.exists():
        project_root = Path(__file__).resolve().parent
        proc = subprocess.run(
            [
                str(blender_bin), "--background", "--python", str(project_root / "blender" / "automate_rig.py"), "--",
                "--mesh", str(gltf_path.resolve()),
                "--rig", str(rig_json.resolve()),
                "--anim", str(anim_json.resolve()),
                "--output", str(blend_path.resolve()),
                "--export-fbx", str(fbx_path.resolve()),
            ],
            capture_output=True, text=True, check=False,
        )
        baked_fbx = fbx_path.exists() and proc.returncode == 0
        if not baked_fbx:
            print(f" [WARN] Blender bake exited with code {proc.returncode}; glTF & BVH are still ready.")
    elif not args.skip_blender:
        print(f" [NOTE] Blender not found at '{blender_bin}'. Exported glTF/BVH; set IRIS_BLENDER_EXECUTABLE to bake .blend/.fbx.")

    print(f" [OK] Rig & Proxy : {res.skeleton.name} ({len(res.skeleton.joints)}J/{len(res.skeleton.bones)}B, {res.animation.frame_count}f @ {res.animation.fps:.0f}fps)")
    print(f" [OK] glTF        : {gltf_path}")
    if glb_path and glb_path.exists():
        print(f" [OK] GLB         : {glb_path}")
    print(f" [OK] BVH         : {res.exported_assets['bvh']}")
    if baked_fbx:
        print(f" [OK] Blender     : {blend_path}")
        print(f" [OK] FBX         : {fbx_path}")
    print(f" [OK] Manifest    : {out_dir / 'studio_rig_manifest.json'}")
    print(f" [OK] Motion Rep  : {mq_path}")
    print(f" [OK] Conf/Limits : {cl_path}")
    if diag.get("occluded_far_side_joints"):
        print(f" [INFO] Viewpoint : {diag.get('detected_viewpoint', 'monocular')} | Inferred/occluded joints: {', '.join(diag['occluded_far_side_joints'])}")
    print(" [INFO] Monocular : 3D depth is inferred from a single camera; check observed-vs-inferred diagnostics.")

    if args.swap_mesh:
        swap_out = out_dir / "studio_swapped"
        swap_rep = swap_studio_mesh(out_dir, args.swap_mesh, swap_out, run_blender=not args.skip_blender)
        print(
            f" [OK] Studio Swap : {swap_rep['status']} ({args.swap_mesh}) | "
            f"rot_delta={swap_rep['rig_preservation']['max_joint_rot_delta_deg']} deg -> {swap_out}"
        )
    print("=" * 68)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="iris",
        description=(
            "Leocherd Iris Energy v1 - MP4-to-3D Rig, Skinned Proxy Mesh, and Studio Mesh Swap Pipeline "
            "(v1 supported: human, quadruped/cow; partial/experimental: avian, serpentine, aquatic, insect, discover)."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # inspect-video
    p_inspect = subparsers.add_parser("inspect-video", help="Inspect video metadata and compatibility")
    p_inspect.add_argument("video_path", help="Path to input video file (.mp4, .mov, etc.)")
    p_inspect.set_defaults(func=cmd_inspect_video)

    # reconstruct
    p_recon = subparsers.add_parser("reconstruct", help="Run end-to-end 3D rigging and reconstruction")
    p_recon.add_argument("video_path", help="Path to input video file")
    p_recon.add_argument(
        "--morphology",
        "-m",
        default="human",
        help="Creature morphology: auto, human, quadruped, avian, serpentine, insect, aquatic, tentacular, discover (default: human)",
    )
    p_recon.add_argument("--fps", type=int, default=15, help="Sampling frame rate (default: 15)")
    p_recon.add_argument("--max-frames", type=int, default=None, help="Maximum number of frames to extract and process")
    p_recon.add_argument("--output-dir", "-o", default="outputs", help="Output directory")
    p_recon.add_argument("--formats", default="gltf,bvh,blender", help="Comma-separated export formats")
    p_recon.add_argument(
        "--skinning-method",
        choices=["heat_diffusion", "volumetric", "geodesic", "lbs"],
        default="heat_diffusion",
        help="Skin weighting method: heat_diffusion, volumetric, geodesic, lbs (default: heat_diffusion)",
    )
    p_recon.add_argument(
        "--retarget-to",
        default=None,
        help="Cross-morphology retargeting target: human, quadruped, avian, serpentine, insect, aquatic, tentacular (default: None)",
    )
    p_recon.add_argument(
        "--pose-json",
        default=None,
        help="Optional learned 2D pose JSON (iris_learned_pose_2d_v1) exported from Kaggle GPU experiments",
    )
    p_recon.add_argument(
        "--pose-backend",
        choices=["auto", "local_onnx", "kaggle_gpu", "silhouette"],
        default="auto",
        help="Pose inference backend: auto (ONNX learned model for human/quadruped), local_onnx, kaggle_gpu, or silhouette",
    )
    p_recon.set_defaults(func=cmd_reconstruct)

    # import-kaggle
    p_kaggle = subparsers.add_parser("import-kaggle", help="Generate 3D rigs and animation from Kaggle GPU exported JSON")
    p_kaggle.add_argument("json_path", help="Path to Kaggle exported iris_kaggle_pose_data.json")
    p_kaggle.add_argument(
        "--morphology",
        "-m",
        default="human",
        help="Creature morphology: auto, human, quadruped, avian, serpentine, insect, aquatic, tentacular, discover (default: human)",
    )
    p_kaggle.add_argument("--output-dir", "-o", default="outputs/kaggle_export", help="Output directory")
    p_kaggle.add_argument("--formats", default="gltf,bvh,blender", help="Comma-separated export formats")
    p_kaggle.set_defaults(func=cmd_import_kaggle)

    # creature-reconstruct
    p_creature = subparsers.add_parser("creature-reconstruct", help="Reconstruct 3D skinned mesh and rig from 2D creature image")
    p_creature.add_argument("image_path", help="Path to creature image / concept art (.jpg, .png, etc.)")
    p_creature.add_argument("--animation", "-a", default=None, help="Optional animation JSON or mocap to retarget onto creature")
    p_creature.add_argument("--output-dir", "-o", default="outputs/creature_rig", help="Output directory")
    p_creature.add_argument("--formats", default="gltf,blend,fbx,bvh", help="Comma-separated export formats (gltf,blend,fbx,bvh)")
    p_creature.set_defaults(func=cmd_creature_reconstruct)

    # view
    p_view = subparsers.add_parser("view", help="Launch interactive 3D Web Viewer in browser")
    p_view.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    p_view.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    p_view.set_defaults(func=cmd_view)

    # run-server
    p_server = subparsers.add_parser("run-server", help="Launch FastAPI REST service")
    p_server.add_argument("--host", default="127.0.0.1", help="API Host")
    p_server.add_argument("--port", type=int, default=8000, help="API Port")
    p_server.add_argument("--reload", action="store_true", help="Enable auto-reload")
    p_server.set_defaults(func=cmd_run_server)

    # mesh-reconstruct
    p_mesh = subparsers.add_parser("mesh-reconstruct", help="Extract 3D point cloud and surface mesh from video (Depth Anything / SfM)")
    p_mesh.add_argument("video_path", help="Path to input video file")
    p_mesh.add_argument(
        "--method",
        choices=["depth_anything", "sfm"],
        default="depth_anything",
        help="Reconstruction method: depth_anything (AI Depth) or sfm (Structure-from-Motion)",
    )
    p_mesh.add_argument("--frame-interval", type=int, default=15, help="Sampling frame interval (default: 15)")
    p_mesh.add_argument("--max-frames", type=int, default=10, help="Maximum keyframes to extract for 3D meshing")
    p_mesh.add_argument("--output-dir", "-o", default="outputs/surface_mesh", help="Output directory")
    p_mesh.set_defaults(func=cmd_mesh_reconstruct)

    # diagnostics
    p_diag = subparsers.add_parser("diagnostics", help="Run system hardware and environment diagnostics")
    p_diag.set_defaults(func=cmd_diagnostics)

    # finalize-rig (Customer Rig-Finalization Workflow)
    p_fin = subparsers.add_parser(
        "finalize-rig",
        help="Inspect and adjust a generated rig JSON, studio preset, or bipedal concept image before motion transfer",
    )
    p_fin.add_argument("rig_source", help="Path to `_rig_data.json`, bipedal image, or `studio_hero`")
    p_fin.add_argument("--output-dir", "-o", default="outputs/finalized_rig", help="Output directory")
    p_fin.add_argument("--adjust-json", default=None, help="Optional JSON file matching RigAdjustmentSpec")
    p_fin.add_argument("--target-height", type=float, default=None, help="Normalize skeleton height in meters")
    p_fin.add_argument("--shoulder-scale", type=float, default=1.0, help="Scale shoulder width cleanly across arm chains")
    p_fin.add_argument("--hip-scale", type=float, default=1.0, help="Scale hip width cleanly across leg chains")
    p_fin.add_argument("--arm-scale", type=float, default=1.0, help="Scale arm segment lengths")
    p_fin.add_argument("--leg-scale", type=float, default=1.0, help="Scale leg segment lengths")
    p_fin.add_argument("--enforce-symmetry", action="store_true", help="Mirror paired L/R joints cleanly across X=0")
    p_fin.add_argument("--no-ground-snap", dest="ground_snap", action="store_false", help="Keep original vertical elevation")
    p_fin.set_defaults(func=cmd_finalize_rig, ground_snap=True)

    # studio-pipeline (Unified Milestone 5 customer CLI)
    p_studio = subparsers.add_parser(
        "studio-pipeline",
        help="Single-command workflow: MP4 + bipedal/studio character -> optional rig finalization -> verified glTF, BVH, .blend, .fbx",
    )
    p_studio.add_argument("video_path", nargs="?", default=None, help="Path to input MP4/MOV video (optional if --finalize-only)")
    p_studio.add_argument(
        "--character",
        "-c",
        default="athletic_runner",
        help="Supported target character: 'athletic_runner', 'armored_sentinel', or a front-view bipedal concept image (.png/.jpg)",
    )
    p_studio.add_argument("--rig-json", default=None, help="Path to a previously inspected/finalized `_rig_data.json`")
    p_studio.add_argument("--finalize-only", action="store_true", help="Inspect/adjust & preview rest rig without baking animation")
    p_studio.add_argument("--adjust-json", default=None, help="Optional JSON file with RigAdjustmentSpec edits")
    p_studio.add_argument("--target-height", type=float, default=None, help="Scale target rig height in meters")
    p_studio.add_argument("--shoulder-scale", type=float, default=1.0, help="Scale shoulder width")
    p_studio.add_argument("--hip-scale", type=float, default=1.0, help="Scale hip width")
    p_studio.add_argument("--arm-scale", type=float, default=1.0, help="Scale arm length")
    p_studio.add_argument("--leg-scale", type=float, default=1.0, help="Scale leg length")
    p_studio.add_argument("--enforce-symmetry", action="store_true", help="Snap paired L/R joints to exact X symmetry")
    p_studio.add_argument("--fps", type=int, default=15, help="Sampling frame rate (default: 15)")
    p_studio.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for quick preview runs")
    p_studio.add_argument("--output-dir", "-o", default="outputs/studio_run", help="Output directory")
    p_studio.add_argument("--skip-blender", action="store_true", help="Skip headless Blender .blend/.fbx baking")
    p_studio.add_argument("--no-verify", action="store_true", help="Skip post-export Khronos & Unity QA checks")
    p_studio.set_defaults(func=cmd_studio_pipeline)

    # verify-exports
    p_verify = subparsers.add_parser(
        "verify-exports",
        help="Run automated QA verification (Khronos glTF-Validator, Blender .blend, FBX, OBJ/MTL, BVH)",
    )
    p_verify.add_argument("directory", nargs="?", default="outputs/creature_dwarf", help="Export directory to audit")
    p_verify.set_defaults(func=cmd_verify_exports)

    # models (checkpoint registry, download, and SHA-256 verification)
    p_models = subparsers.add_parser(
        "models",
        help="List, download, or SHA-256 verify registered neural pose/detection checkpoints",
    )
    p_models.add_argument("action", choices=["list", "download", "verify"], default="list", nargs="?")
    p_models.add_argument("--model", default="all", help="Specific model key or 'all' (default: all)")
    p_models.add_argument("--force", action="store_true", help="Force re-download even if cached locally")
    p_models.set_defaults(func=cmd_models)

    # swap-mesh (Studio-replaceable mesh swap onto any exported Iris rig)
    p_swap = subparsers.add_parser(
        "swap-mesh",
        help="Replace the proxy mesh on any exported Iris creature rig with a studio .obj or preset mesh while preserving exact rig & animation",
    )
    p_swap.add_argument("source_dir", help="Directory containing Iris exported *_rig_data.json & *_anim_data.json")
    p_swap.add_argument("--mesh", "-m", required=True, help="Path to custom studio .obj mesh OR preset:armored_ox / preset:stylized_studio")
    p_swap.add_argument("--output-dir", "-o", default="outputs/studio_swapped", help="Destination directory for swapped exports")
    p_swap.add_argument("--no-auto-fit", action="store_true", help="Do not auto-fit external OBJ bounds to skeleton rest pose")
    p_swap.add_argument("--texture", default=None, help="Optional custom diffuse PNG texture override (auto-reads companion .mtl map_Kd if omitted)")
    p_swap.add_argument("--forward-axis", choices=["+Z", "-Z", "+X", "-X"], default="+Z", help="Authored forward axis of external OBJ (default: +Z)")
    p_swap.add_argument("--skip-blender", action="store_true", help="Skip headless Blender .blend/.fbx export")
    p_swap.set_defaults(func=cmd_swap_mesh)

    # creature-workflow (Unified end-to-end customer MP4 -> rig + skinned mesh + manifest + optional studio swap)
    p_cw = subparsers.add_parser(
        "creature-workflow",
        help="Main end-to-end creature MP4-to-rig, skinned proxy mesh, studio manifest, and optional studio mesh swap workflow",
    )
    p_cw.add_argument("video_path", help="Path to input creature MP4 video")
    p_cw.add_argument(
        "--morphology",
        "-m",
        default="auto",
        help="Body plan: auto, human, quadruped, avian, serpentine, insect, aquatic, discover (default: auto)",
    )
    p_cw.add_argument("--pose-backend", choices=["auto", "local_onnx", "kaggle_gpu", "silhouette"], default="auto")
    p_cw.add_argument("--pose-json", default=None, help="Optional pre-computed learned 2D pose JSON")
    p_cw.add_argument("--initial-box", default=None, help="Optional initial bird/creature box x1,y1,x2,y2 (px) if frame 0 misses detection")
    p_cw.add_argument("--swap-mesh", default=None, help="Optional studio replacement mesh (.obj or preset:armored_ox / preset:stylized_studio)")
    p_cw.add_argument("--fps", type=int, default=15, help="Processing FPS (default: 15)")
    p_cw.add_argument("--max-frames", type=int, default=None, help="Optional frame cap")
    p_cw.add_argument("--output-dir", "-o", default="outputs/creature_workflow_run", help="Output directory")
    p_cw.add_argument("--skip-blender", action="store_true", help="Skip Blender bake during optional studio swap")
    p_cw.set_defaults(func=cmd_creature_workflow)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


cli = main


if __name__ == "__main__":
    main()
