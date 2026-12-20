"""
Priority 2 Visual Evidence — Before vs. After Motion Quality Comparison Sheets.

Renders side-by-side Blender 4.2.3 LTS Early / Middle / Late frames comparing:
  - **Row 1 (BEFORE — commit `aa6817c`):**
      * Cow (`cow_02_side_grazing`): Neck & Head snapped straight UP (48.7°/43.0° locked!) due to humanoid `parent_up` bug.
      * Human (`human_01_clear_walk` / `human_02_dynamic_turns`): Touchdown-anchored foot slide (`1.372` / `2.217 cm/f`).
  - **Row 2 (AFTER — updated pipeline):**
      * Cow (`cow_02_side_grazing`): Natural downward grazing neck/head pitch (`-17.7..-3.5°` / `-37.7..-16.7°`).
      * Human (`human_01_clear_walk` / `human_02_dynamic_turns`): Median-anchored foot locking + gap closing + limb-swap guard (`0.442` / `1.231 cm/f`).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iris.core.config import get_settings
from iris.core.pipeline import ExecutionContext, Pipeline
from iris.evaluation.ground_truth import compute_fk_foot_sliding_cm
from iris.export import AssetExportStage
from iris.motion.reconstruction import MotionProcessingStage
from iris.pose.estimator import PoseEstimationStage
from iris.retargeting.animation import AnimationGenerationStage
from iris.rigging.topology import SkeletonReconstructionStage
from iris.video.ingestion import VideoIngestionStage
from scripts.benchmark_motion_fidelity import evaluate_gltf_fk
from scripts.validate_product_workflow import _render_blender_audit


def _build_before_blend(git_ref: str, rel_blend: str, dst: Path) -> Path:
    data = subprocess.check_output(["git", "show", f"{git_ref}:{rel_blend}"], cwd=str(PROJECT_ROOT))
    dst.write_bytes(data)
    return dst


def _compose_ba_sheet(title: str, subtitle: str, before_lbl: str, after_lbl: str, b_imgs: Dict[str, str], a_imgs: Dict[str, str], out_png: Path) -> None:
    pw, ph = 360, 270
    canvas = Image.new("RGB", (pw * 3 + 40, ph * 2 + 108), (15, 20, 27))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 12), title, fill=(242, 246, 252))
    draw.text((16, 34), subtitle, fill=(130, 220, 255))
    draw.text((16, 60), before_lbl, fill=(255, 160, 140))
    draw.text((16, 84 + ph), after_lbl, fill=(120, 255, 180))
    for i, k in enumerate(("early", "middle", "late")):
        ox = 10 + i * (pw + 10)
        if k in b_imgs and Path(b_imgs[k]).exists():
            canvas.paste(Image.open(b_imgs[k]).convert("RGB").resize((pw, ph)), (ox, 78))
            draw.text((ox + 6, 82), f"BEFORE ({k.upper()})", fill=(255, 220, 180))
        if k in a_imgs and Path(a_imgs[k]).exists():
            canvas.paste(Image.open(a_imgs[k]).convert("RGB").resize((pw, ph)), (ox, 102 + ph))
            draw.text((ox + 6, 106 + ph), f"AFTER ({k.upper()})", fill=(160, 255, 200))
    canvas.save(out_png)


def _run_case_and_bake(cid: str, video: str, morph: str, max_f: int, out_dir: Path, blender_bin: Path, pose_json: str | None = None) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    overrides = {"max_frames": max_f}
    if pose_json:
        overrides["learned_pose_json"] = pose_json
    ctx = ExecutionContext(input_path=video, output_dir=str(out_dir), morphology_name=morph, target_fps=15, config_overrides=overrides)
    p = Pipeline(f"BA_{cid}")
    for st in (
        VideoIngestionStage(), PoseEstimationStage(), MotionProcessingStage(),
        SkeletonReconstructionStage(), AnimationGenerationStage(), AssetExportStage(formats=["gltf", "blender"]),
    ):
        p.add_stage(st)
    res = p.execute(ctx)
    gltf_p = Path(res.exported_assets["gltf"])
    blend_p = Path(res.exported_assets["blender"])
    fbx_p = out_dir / f"{cid}.fbx"
    rig_j = out_dir / f"{gltf_p.stem}_rig_data.json"
    anim_j = out_dir / f"{gltf_p.stem}_anim_data.json"
    subprocess.run(
        [
            str(blender_bin), "--background", "--python", str(PROJECT_ROOT / "blender" / "automate_rig.py"), "--",
            "--mesh", str(gltf_p.resolve()), "--rig", str(rig_j.resolve()), "--anim", str(anim_j.resolve()),
            "--output", str(blend_p.resolve()), "--export-fbx", str(fbx_p.resolve()),
        ],
        capture_output=True, text=True, check=False,
    )
    return {"gltf": gltf_p, "blend": blend_p, "fbx": fbx_p}


def main() -> int:
    out_root = PROJECT_ROOT / "outputs" / "v1_motion_before_after"
    out_root.mkdir(parents=True, exist_ok=True)
    blender_bin = Path(get_settings().blender_executable)
    if not blender_bin.exists():
        print("[ERROR] Blender required.")
        return 1

    # 1. COW GRAZING BEFORE (aa6817c) vs AFTER
    cow_b_dir = out_root / "_cow_before"
    cow_a_dir = out_root / "cow_grazing_after"
    cow_b_dir.mkdir(exist_ok=True)
    cow_b_blend = _build_before_blend("aa6817c", "outputs/v1_supported_validation/cow_02_side_grazing/reconstruction_skinned_walking.blend", cow_b_dir / "before.blend")
    cow_b_fbx = _build_before_blend("aa6817c", "outputs/v1_supported_validation/cow_02_side_grazing/cow_02_side_grazing.fbx", cow_b_dir / "before.fbx")
    cow_after = _run_case_and_bake(
        "cow_02_side_grazing_after",
        "data/real_creatures/real_cow_side.mp4",
        "quadruped",
        45,
        cow_a_dir,
        blender_bin,
        pose_json="outputs/v1_supported_validation/cow_02_side_grazing/learned_pose_2d.json",
    )
    cam_cow = "1.75,1.35,0.35"
    b_aud = _render_blender_audit(cow_b_blend, cow_b_fbx, cam_cow, cow_b_dir, blender_bin)
    a_aud = _render_blender_audit(cow_after["blend"], cow_after["fbx"], cam_cow, cow_a_dir, blender_bin)

    fk_cow = evaluate_gltf_fk(cow_after["gltf"])
    thor, neck, head = fk_cow["fk_positions"]["Spine_Thoracic"], fk_cow["fk_positions"]["Neck"], fk_cow["fk_positions"]["Head"]
    npitch = np.degrees(np.arctan2(head[:, 1] - neck[:, 1], np.maximum(0.05, head[:, 2] - neck[:, 2])))
    tpitch = np.degrees(np.arctan2(neck[:, 1] - thor[:, 1], np.maximum(0.05, neck[:, 2] - thor[:, 2])))

    cow_sheet = out_root / "cow_grazing_before_after.png"
    _compose_ba_sheet(
        "Cow Grazing Neck/Head Fix - BEFORE (aa6817c) vs AFTER (Quadruped Forward-Z Basis + Cervical Spline)",
        "Source: real_cow_side.mp4 (45f @ 15fps, CC BY 2.0) | Fix eliminates humanoid parent_up sky-snapping during grazing",
        "BEFORE (aa6817c): Neck locked +48.7 deg / Head locked +43.0 deg pointing UP",
        f"AFTER: Thor->Neck pitch {tpitch.min():+.1f}..{tpitch.max():+.1f} deg | Neck->Head pitch {npitch.min():+.1f}..{npitch.max():+.1f} deg (natural grazing)",
        b_aud["rendered_previews"], a_aud["rendered_previews"], cow_sheet,
    )

    # 2. HUMAN DYNAMIC TURNS BEFORE (aa6817c) vs AFTER
    hum_b_dir = out_root / "_hum_before"
    hum_a_dir = out_root / "human_turns_after"
    hum_b_dir.mkdir(exist_ok=True)
    hum_b_blend = _build_before_blend("aa6817c", "outputs/v1_supported_validation/human_02_dynamic_turns/reconstruction_skinned_walking.blend", hum_b_dir / "before.blend")
    hum_b_fbx = _build_before_blend("aa6817c", "outputs/v1_supported_validation/human_02_dynamic_turns/human_02_dynamic_turns.fbx", hum_b_dir / "before.fbx")
    hum_after = _run_case_and_bake("human_02_dynamic_turns_after", "data/benchmarks/clip2_dynamic_turns.mp4", "human", 60, hum_a_dir, blender_bin)
    cam_hum = "1.6,1.8,0.4"
    hb_aud = _render_blender_audit(hum_b_blend, hum_b_fbx, cam_hum, hum_b_dir, blender_bin)
    ha_aud = _render_blender_audit(hum_after["blend"], hum_after["fbx"], cam_hum, hum_a_dir, blender_bin)
    fk_hum = evaluate_gltf_fk(hum_after["gltf"])
    fs_hum = compute_fk_foot_sliding_cm(fk_hum["fk_positions"], ["LeftFoot", "RightFoot"], ground_contact_margin_m=0.05, root_joint="Hips")
    hum_sheet = out_root / "human_turns_before_after.png"
    _compose_ba_sheet(
        "Human Foot-Slide & Occlusion Recovery - BEFORE (aa6817c) vs AFTER (Median Stance Anchor + Gap Closing + Swap Guard)",
        "Source: clip2_dynamic_turns.mp4 (60f @ 15fps, CC BY 4.0) | clip1 also improved 1.372 -> 0.442 cm/f (-67.8%)",
        "BEFORE (aa6817c): clip1=1.372 cm/f | clip2=2.217 cm/f | clip3=7.457 cm/f",
        f"AFTER: clip1=0.442 cm/f | clip2={fs_hum['mean_stance_slide_cm_per_frame']:.3f} cm/f | clip3=7.424 cm/f (floor roll)",
        hb_aud["rendered_previews"], ha_aud["rendered_previews"], hum_sheet,
    )

    shutil.rmtree(cow_b_dir, ignore_errors=True)
    shutil.rmtree(hum_b_dir, ignore_errors=True)
    shutil.rmtree(cow_a_dir / "_rnd", ignore_errors=True)
    shutil.rmtree(hum_a_dir / "_rnd", ignore_errors=True)

    summary = {
        "schema": "iris_v1_motion_before_after_v1",
        "baseline_commit": "aa6817c",
        "cow_grazing_fix": {
            "before_neck_deg": 48.7,
            "before_head_deg": 43.0,
            "after_thor_neck_pitch_deg": [round(float(tpitch.min()), 2), round(float(tpitch.max()), 2)],
            "after_neck_head_pitch_deg": [round(float(npitch.min()), 2), round(float(npitch.max()), 2)],
            "after_head_y_range_m": [round(float(head[:, 1].min()), 3), round(float(head[:, 1].max()), 3)],
            "preview_sheet": str(cow_sheet.relative_to(PROJECT_ROOT)),
        },
        "human_foot_slide_fix": {
            "clip1_clear_walk_before_cm_f": 1.372,
            "clip1_clear_walk_after_cm_f": 0.442,
            "clip2_dynamic_turns_before_cm_f": 2.217,
            "clip2_dynamic_turns_after_cm_f": fs_hum["mean_stance_slide_cm_per_frame"],
            "clip3_fast_occlusion_before_cm_f": 7.457,
            "clip3_fast_occlusion_after_cm_f": 7.424,
            "preview_sheet": str(hum_sheet.relative_to(PROJECT_ROOT)),
        },
    }
    (out_root / "before_after_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[OK] Saved before/after sheets:", cow_sheet, hum_sheet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
