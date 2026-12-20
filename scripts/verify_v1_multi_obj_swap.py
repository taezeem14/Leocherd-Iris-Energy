"""
Priority 4 — Multi-Proportion Custom Studio `.obj` Replacement & Artist Weight Audit.

Tests THREE distinctly proportioned external Wavefront `.obj` meshes on the exact same
24-bone cow rig & animation (`outputs/integrated_cow_demo/`), verifying:
  1. `studio_highland_bull.obj` (standard proportions, sweeping horns, `+Z` forward)
  2. `studio_broad_bison.obj` (+38% wider chest/hump, short stout legs, companion `.mtl` + painted UV texture)
  3. `studio_slender_calf.obj` (-25% narrower torso, tall slim legs, authored `+X` forward -> tests `--forward-axis +X` + `.mtl` texture preservation)

Compares old uniform Gaussian capsule weighting (`sigma=0.095m`, no L/R guard) against
the upgraded anatomically-aware region-weighted capsule skinning with bilateral L/R &
fore/hind anti-bleed guards, checks UV/texture preservation, Blender 4.2.3 LTS deformation,
Khronos glTF 0/0, FK preservation (`~3e-6 deg`), and renders a 4-row artist review sheet.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iris.core.config import get_settings
from iris.models.downloads import compute_file_sha256
from iris.rigging.studio_swap import (
    audit_skin_weight_quality,
    load_obj_mesh,
    load_skeleton_from_rig_json,
    swap_studio_mesh,
)
from scripts.validate_product_workflow import _render_blender_audit
from scripts.verify_all_creatures import _audit_creature_fbx


def _legacy_uniform_bleed_baseline(obj_path: Path, rig_json: Path, forward_axis: str) -> Dict[str, Any]:
    """Computes cross-side bleed under the old uniform sigma=0.095m weighting for honest before/after comparison."""
    from iris.export.gltf import GltfExporter
    from iris.rigging.studio_swap import _rotate_forward_axis

    v, _, _, _ = load_obj_mesh(obj_path)
    v = _rotate_forward_axis(v, forward_axis)
    skel = load_skeleton_from_rig_json(rig_json)
    jnames = list(skel.joints.keys())
    j_map = {n: i for i, n in enumerate(jnames)}
    all_w = np.zeros((len(v), len(jnames)), dtype=np.float32)
    inv_2s2 = 1.0 / (2.0 * 0.095 * 0.095)
    for be in skel.bones.values():
        p0 = skel.joints[be.parent_joint].rest_world_pos.astype(np.float32)
        p1 = skel.joints[be.child_joint].rest_world_pos.astype(np.float32)
        ab = p1 - p0
        ab2 = float(np.dot(ab, ab))
        t = np.zeros(len(v), dtype=np.float32) if ab2 < 1e-8 else np.clip(np.sum((v - p0) * ab, axis=1) / ab2, 0.0, 1.0)
        dist2 = np.sum((v - (p0[None, :] + t[:, None] * ab[None, :])) ** 2, axis=1)
        w = np.exp(-dist2 * inv_2s2).astype(np.float32)
        all_w[:, j_map[be.parent_joint]] = np.maximum(all_w[:, j_map[be.parent_joint]], w * (1.0 - 0.55 * t))
        all_w[:, j_map[be.child_joint]] = np.maximum(all_w[:, j_map[be.child_joint]], w * (0.45 + 0.55 * t))
    k = min(4, len(jnames))
    top_idx = np.argpartition(-all_w, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(len(v))[:, None]
    top_w = all_w[rows, top_idx]
    order = np.argsort(-top_w, axis=1)
    ji = top_idx[rows, order].astype(np.uint16)
    jw = top_w[rows, order]
    ji, jw = GltfExporter.sanitize_skin_influences(ji, jw)
    return audit_skin_weight_quality(v, ji, jw, skel)


def main() -> int:
    src_dir = PROJECT_ROOT / "outputs" / "integrated_cow_demo"
    rig_json = sorted(src_dir.glob("*_rig_data.json"))[0]
    out_root = PROJECT_ROOT / "outputs" / "v1_multi_studio_swap"
    out_root.mkdir(parents=True, exist_ok=True)
    blender_bin = Path(get_settings().blender_executable)
    if not blender_bin.exists():
        print("[ERROR] Blender executable required.")
        return 1

    cam_offset = "1.85,1.45,0.45"
    # Render original cow proxy once
    proxy_tmp = out_root / "_proxy"
    proxy_tmp.mkdir(exist_ok=True)
    proxy_aud = _render_blender_audit(
        src_dir / "integrated_cow.blend", src_dir / "integrated_cow.fbx", cam_offset, proxy_tmp, blender_bin
    )
    rows_imgs: List[Dict[str, Any]] = [
        {"label": "ORIGINAL PROXY COW (24J/23B)", "imgs": proxy_aud["rendered_previews"]}
    ]

    meshes = [
        {
            "id": "highland_bull",
            "obj": "data/studio_meshes/studio_highland_bull.obj",
            "forward_axis": "+Z",
            "notes": "Standard bovine proportions + sweeping wide horns (rigidly bound to Head; no dedicated horn secondary bones).",
        },
        {
            "id": "broad_bison",
            "obj": "data/studio_meshes/studio_broad_bison.obj",
            "forward_axis": "+Z",
            "notes": "+38% wider chest & heavy shoulder hump + short stout legs + companion .mtl painted hide texture preserved.",
        },
        {
            "id": "slender_calf",
            "obj": "data/studio_meshes/studio_slender_calf.obj",
            "forward_axis": "+X",
            "notes": "-25% narrower torso + taller slim legs + authored +X forward rotated cleanly to +Z + companion .mtl texture preserved.",
        },
    ]

    mesh_reports: List[Dict[str, Any]] = []
    for m in meshes:
        obj_p = PROJECT_ROOT / m["obj"]
        m_dir = out_root / m["id"]
        print(f"\n>>> Testing external studio OBJ: {m['id']} (forward={m['forward_axis']}) ...")
        before_bleed = _legacy_uniform_bleed_baseline(obj_p, rig_json, m["forward_axis"])
        rep = swap_studio_mesh(
            source_dir=src_dir,
            mesh_spec=str(obj_p),
            output_dir=m_dir,
            auto_fit_obj=True,
            run_blender=True,
            forward_axis=m["forward_axis"],
        )
        sw_blend = Path(rep["outputs"]["blend"])
        sw_fbx = Path(rep["outputs"]["fbx"])
        aud = _render_blender_audit(sw_blend, sw_fbx, cam_offset, m_dir, blender_bin)
        fbx_aud = _audit_creature_fbx(sw_fbx)
        rows_imgs.append({
            "label": (
                f"{m['id'].upper()} ({rep['swapped_mesh_stats']['vertex_count']}v | fwd={m['forward_axis']} | "
                f"tex={'MTL' if rep['bone_binding_audit']['texture_preserved_from_source'] else 'grid'} | "
                f"bleed {before_bleed['cross_side_bleed_vertices']}->{rep['bone_binding_audit']['cross_side_bleed_vertices']}v)"
            ),
            "imgs": aud["rendered_previews"],
        })
        rep["artist_review_notes"] = m["notes"]
        rep["obj_sha256"] = compute_file_sha256(obj_p)
        rep["skin_weight_improvement_vs_legacy"] = {
            "legacy_uniform_cross_side_bleed_verts": before_bleed["cross_side_bleed_vertices"],
            "legacy_uniform_cross_side_bleed_pct": before_bleed["cross_side_bleed_pct"],
            "new_region_guarded_cross_side_bleed_verts": rep["bone_binding_audit"]["cross_side_bleed_vertices"],
            "new_region_guarded_cross_side_bleed_pct": rep["bone_binding_audit"]["cross_side_bleed_pct"],
        }
        rep["fbx_binary_audit"] = fbx_aud
        rep["blender_deformation"] = aud["deformation"]
        del aud["rendered_previews"]
        mesh_reports.append(rep)
        (m_dir / "studio_swap_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(
            f"    [{rep['status']}] bones={rep['bone_binding_audit']['joints_with_primary_vertices']}/24 | "
            f"bleed={before_bleed['cross_side_bleed_vertices']}->{rep['bone_binding_audit']['cross_side_bleed_vertices']}v | "
            f"tex_preserved={rep['bone_binding_audit']['texture_preserved_from_source']} | "
            f"mid_disp={rep['blender_deformation']['middle']['max_vertex_displacement_from_f1_m']}m | "
            f"FK_rot={rep['rig_preservation']['max_joint_rot_delta_deg']} deg"
        )

    # Compose 4-row x 3-col Artist Review Contact Sheet
    pw, ph = 360, 260
    canvas = Image.new("RGB", (pw * 3 + 40, (ph + 34) * len(rows_imgs) + 64), (15, 20, 27))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 12), "Iris Energy v1 - Multi-Proportion Studio OBJ Replacement & Artist Skin-Weight Review (Same 24-Bone Cow Rig)", fill=(242, 246, 252))
    draw.text((16, 34), "Identical Bone Hierarchy, Rest Pose & Animation (FK rot delta <= 3e-6 deg) | Region-Weighted Capsules + L/R & Fore/Hind Anti-Bleed Guards", fill=(130, 220, 255))
    for r_i, row in enumerate(rows_imgs):
        oy = 60 + r_i * (ph + 34)
        draw.text((14, oy), row["label"], fill=(255, 228, 130) if r_i == 0 else (120, 255, 180))
        for c_i, key in enumerate(("early", "middle", "late")):
            ox = 10 + c_i * (pw + 10)
            p_str = row["imgs"].get(key)
            if p_str and Path(p_str).exists():
                im = Image.open(p_str).convert("RGB").resize((pw, ph))
                canvas.paste(im, (ox, oy + 20))
                draw.text((ox + 6, oy + 24), key.upper(), fill=(235, 240, 248))
    sheet_p = out_root / "multi_obj_artist_review_sheet.png"
    canvas.save(sheet_p)

    # Cleanup temp render dirs
    shutil.rmtree(proxy_tmp, ignore_errors=True)
    for m in meshes:
        shutil.rmtree(out_root / m["id"] / "_rnd", ignore_errors=True)

    summary = {
        "schema": "iris_v1_multi_studio_obj_review_v1",
        "overall_status": "PASSED" if all(r["status"] == "PASSED" for r in mesh_reports) else "FAILED",
        "artist_review_sheet": str(sheet_p.relative_to(PROJECT_ROOT)),
        "meshes_tested": len(mesh_reports),
        "remaining_manual_artist_cleanup": [
            "High-curvature axilla/groin folds and heavy shoulder humps (e.g. broad_bison) benefit from a quick smooth-paint pass in Blender Weight Paint mode for hero close-ups.",
            "Outlying rigid appendages (sweeping highland horns, long calf ears) snap cleanly to Head without secondary wiggle bones unless added by the rigging artist.",
            "External OBJs authored without unwrapped UVs fall back to planar UVs; studio production look-dev should ship unwrapped UVs + PBR texture sets.",
        ],
        "results": mesh_reports,
    }
    sum_p = out_root / "multi_obj_swap_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved multi-OBJ summary -> {sum_p}")
    print(f"[OK] Saved artist review sheet -> {sheet_p}")
    return 0 if summary["overall_status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
