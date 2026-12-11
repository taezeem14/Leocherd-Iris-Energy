"""
End-to-End Held-Out Real Creature Video Validation (`scripts/validate_real_creatures.py`).

Wires learned 2D creature pose JSON predictions produced by the Kaggle GPU
notebook (`outputs/kaggle_learned_pose/artifacts/learned_poses/*.json`) into Iris
Energy (`reconstruct --pose-json`), runs Blender 4.2.3 LTS headless mesh skinning,
deformation checks, and Early/Middle/Late visible-armature previews, audits glTF
with Khronos glTF-Validator + UnityRigProfile + FBX binary inspection, and
compiles `outputs/real_creature_validation/real_creature_validation_report.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iris.core.config import get_settings
from scripts.verify_all_creatures import run_single_morphology_case


def _compose_master_collage(sheets: List[tuple[str, Path]], out_path: Path) -> None:
    if not sheets:
        return
    cols = 2
    rows = (len(sheets) + cols - 1) // cols
    thumb_w, thumb_h = 760, 215
    canvas = Image.new("RGB", (cols * thumb_w + 30, rows * thumb_h + 60), (14, 18, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (20, 16),
        "Iris Energy - Held-Out Real CC Creature Validation (Learned Pose -> Blender Rig & Skinned Mesh)",
        fill=(242, 246, 252),
    )
    for idx, (label, spath) in enumerate(sheets):
        if not spath.exists():
            continue
        r, c = divmod(idx, cols)
        ox = 15 + c * thumb_w
        oy = 48 + r * thumb_h
        img = Image.open(spath).convert("RGB")
        img.thumbnail((thumb_w - 16, thumb_h - 24))
        canvas.paste(img, (ox, oy + 18))
        draw.text((ox + 4, oy), label, fill=(130, 220, 255))
    canvas.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate real held-out creature videos with learned Kaggle poses.")
    parser.add_argument(
        "--kaggle-artifacts",
        default="outputs/kaggle_learned_pose/artifacts",
        help="Path to downloaded Kaggle GPU artifacts directory",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/real_creature_validation",
        help="Output validation directory",
    )
    args = parser.parse_args()

    k_root = PROJECT_ROOT / args.kaggle_artifacts
    pose_dir = k_root / "learned_poses"
    if not pose_dir.exists():
        print(f"[ERROR] Missing Kaggle learned_poses directory: {pose_dir}")
        return 1

    blender_bin = Path(get_settings().blender_executable)
    if not blender_bin.exists():
        print(f"[ERROR] Blender executable not found at {blender_bin}")
        return 1

    out_root = PROJECT_ROOT / args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)
    vid_root = PROJECT_ROOT / "data" / "real_creatures"

    # Held-out real validation cases covering diverse views, backgrounds & occlusion
    cases = [
        (
            "01_cow_front_dlc",
            "quadruped",
            vid_root / "real_cow_front.mp4",
            pose_dir / "dlc_superanimal_real_cow_front.json",
            "1.75,1.35,0.35",
            "REAL_CC_BY_2_0_FRONT_DLC_SUPERANIMAL",
        ),
        (
            "02_cow_front_ap10k",
            "quadruped",
            vid_root / "real_cow_front.mp4",
            pose_dir / "ap10k_finetuned_real_cow_front.json",
            "1.75,1.35,0.35",
            "REAL_CC_BY_2_0_FRONT_AP10K_FINETUNED",
        ),
        (
            "03_cow_side_dlc",
            "quadruped",
            vid_root / "real_cow_side.mp4",
            pose_dir / "dlc_superanimal_real_cow_side.json",
            "1.75,1.35,0.35",
            "REAL_CC_BY_2_0_SIDE_DLC_SUPERANIMAL",
        ),
        (
            "04_cow_occluded_dlc",
            "quadruped",
            vid_root / "real_cow_occluded.mp4",
            pose_dir / "dlc_superanimal_real_cow_occluded.json",
            "1.75,1.35,0.35",
            "REAL_CC_BY_SA_3_0_OCCLUDED_DLC_SUPERANIMAL",
        ),
        (
            "05_avian_kite_dlc",
            "avian",
            vid_root / "real_avian_kite.mp4",
            pose_dir / "dlc_superanimal_real_avian_kite.json",
            "1.65,1.55,0.55",
            "REAL_CC_BY_SA_2_0_AVIAN_DLC_BIRD",
        ),
        (
            "06_serpentine_garter",
            "serpentine",
            vid_root / "real_serpentine_garter.mp4",
            pose_dir / "specialist_real_serpentine_garter.json",
            "1.95,0.45,1.65",
            "REAL_CC_BY_2_0_SERPENTINE_CLIPSEG_RAFT",
        ),
        (
            "07_insect_weevil",
            "insect",
            vid_root / "real_insect_weevil.mp4",
            pose_dir / "specialist_real_insect_weevil.json",
            "1.15,0.95,0.85",
            "REAL_CC0_INSECT_CLIPSEG_RAFT",
        ),
        (
            "08_insect_beetle_clutter",
            "insect",
            vid_root / "real_insect_beetle.mp4",
            pose_dir / "specialist_real_insect_beetle.json",
            "1.15,0.95,0.85",
            "REAL_CC_BY_SA_2_0_INSECT_CLUTTER_CLIPSEG_RAFT",
        ),
        (
            "09_aquatic_shark",
            "aquatic",
            vid_root / "real_aquatic_shark.mp4",
            pose_dir / "specialist_real_aquatic_shark.json",
            "1.95,1.35,0.55",
            "REAL_CC_BY_SA_3_0_AQUATIC_CLIPSEG_RAFT",
        ),
    ]

    metrics_path = k_root / "kaggle_experiment_metrics.json"
    kaggle_metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    reports: List[Dict[str, Any]] = []
    sheets: List[tuple[str, Path]] = []
    for cid, morph, vid_p, pose_p, cam_off, src_lbl in cases:
        if not pose_p.exists():
            print(f"[WARN] Skipping {cid}: missing learned pose JSON {pose_p}")
            reports.append({"case_id": cid, "morphology": morph, "status": "SKIPPED_MISSING_POSE", "pose_json": str(pose_p)})
            continue
        print(f"\n>>> Validating {cid} ({morph}) with learned pose {pose_p.name} ...")
        rep = run_single_morphology_case(
            cid, morph, morph, vid_p, cam_off, out_root / cid, blender_bin, src_lbl,
            learned_pose_json=str(pose_p.resolve()),
        )
        reports.append(rep)
        sheets.append((cid, PROJECT_ROOT / rep["preview_contact_sheet"]))
        print(
            f"    [{rep['status']}] {rep['skeleton']['joint_count']}J/{rep['skeleton']['bone_count']}B | "
            f"rot_joints={rep['motion_checks']['rotating_joints_gt_1deg']} | "
            f"mid_disp={rep['deformation_and_engine_checks']['blender_deformation']['deformation']['middle']['max_vertex_displacement_from_f1_m']}m"
        )

    collage_path = out_root / "real_creature_master_collage.png"
    _compose_master_collage(sheets, collage_path)

    agg = {
        "schema": "iris_real_creature_validation_v1",
        "kaggle_metrics_summary": {
            "ap10k_heldout_test": kaggle_metrics.get("quadruped_benchmark", {}).get("ap10k_heldout_test", {}),
            "multiview_3d_validation": kaggle_metrics.get("multiview_3d_validation", {}),
        },
        "cases": reports,
        "master_collage": str(collage_path.relative_to(PROJECT_ROOT)),
    }
    agg_path = out_root / "real_creature_validation_report.json"
    agg_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(f"\nSaved {agg_path} and {collage_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
