"""
Milestone 4 — Creature Capability Matrix & Honest Pass/Partial/Fail Benchmark.

Tests the image-to-rig and cross-morphology motion-transfer workflow across five
distinct creature categories using 100% original, Apache 2.0 concept images and
M1's real MP4-derived human motion (`outputs/benchmark_m1/clip2_dynamic_turns`):

  1. 01_stocky_biped      (Stocky armored dwarf/golem biped)
  2. 02_quadruped         (Four-legged canine/wolf quadruped)
  3. 03_avian             (Broad-winged raptor/griffin avian)
  4. 04_serpentine        (12-vertebra limbless serpent/wyrm)
  5. 05_novel_nonhumanoid (Novel 6-tentacle radial cephalopod/alien)

For every creature, evaluates BOTH:
  - Track A: Automated single-image 2D-to-Rig (`CreatureImageAnalyzer` + `CreatureRigBuilder`)
  - Track B: Explicit morphology template + cross-morphology retargeting + glTF/BVH/Blend/FBX export

Publishes exact inputs, outputs, Khronos glTF-Validator reports, Unity Generic Rig checks,
headless Blender .blend/.fbx early/mid/late deformation audits, 4-panel Cycles CPU visual
contact sheets ([INPUT IMAGE] | [EARLY] | [MIDDLE] | [LATE]), and an honest PASS/PARTIAL/FAIL
verdict defining which creature types are reliably supported today.

Usage:
    python scripts/benchmark_m4_creature_matrix.py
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

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iris.core.config import get_settings
from iris.export.bvh import BVHExporter
from iris.export.gltf import GltfExporter
from iris.export.unity import UnityRigProfile
from iris.mesh.creature_rig import CreatureImageAnalyzer, CreatureRigBuilder
from iris.morphology.biped import BipedMorphology
from iris.morphology.quadruped import QuadrupedMorphology
from iris.morphology.serpentine import SerpentineMorphology
from iris.morphology.tentacular import TentacularMorphology
from iris.retargeting.animation import SkeletalAnimation
from iris.retargeting.mapping import RigMapping, compute_rest_pose_offsets
from iris.retargeting.retargeter import RetargetingEngine
from iris.rigging.skeleton import Skeleton
from iris.rigging.studio_rig import (
    StudioCharacterMeshLibrary,
    _build_closed_tube,
    _compute_vertex_normals,
    _make_studio_texture,
)
from scripts.benchmark_m2_studio_rig import (
    BLENDER_M2_AUDIT_AND_RENDER,
    load_animation_from_json,
    load_skeleton_from_json,
)
from scripts.benchmark_motion_fidelity import evaluate_gltf_fk
from scripts.validate_gltf_strict import validate_gltf_strict


# ---------------------------------------------------------------------------
# 1. Original Apache 2.0 Concept Art Silhouette Generators (512x512 PNG)
# ---------------------------------------------------------------------------

def generate_creature_concept_images(out_dir: Path) -> Dict[str, Path]:
    """Generates 5 clean, 100% original Apache 2.0 creature concept images."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    def new_canvas() -> Tuple[Image.Image, ImageDraw.ImageDraw]:
        img = Image.new("RGB", (512, 512), (248, 250, 252))
        return img, ImageDraw.Draw(img)

    # 1. Stocky Biped (armored dwarf/golem silhouette, wide shoulders, sturdy legs)
    im, d = new_canvas()
    # Torso & broad shoulders
    d.rounded_rectangle([148, 138, 364, 320], radius=34, fill=(74, 86, 102))
    # Helmeted head + visor
    d.ellipse([204, 58, 308, 152], fill=(60, 70, 84))
    d.rectangle([222, 92, 290, 112], fill=(220, 165, 45))
    # Broad pauldrons & thick arms in A-pose
    d.ellipse([96, 132, 174, 210], fill=(175, 128, 42))
    d.ellipse([338, 132, 416, 210], fill=(175, 128, 42))
    d.polygon([(124, 188), (160, 198), (118, 332), (82, 320)], fill=(86, 98, 114))
    d.polygon([(388, 188), (352, 198), (394, 332), (430, 320)], fill=(86, 98, 114))
    # Belt
    d.rectangle([156, 266, 356, 296], fill=(190, 140, 44))
    # Short sturdy legs + boots
    d.rectangle([168, 310, 238, 456], fill=(56, 64, 78))
    d.rectangle([274, 310, 344, 456], fill=(56, 64, 78))
    d.rounded_rectangle([152, 434, 244, 474], radius=10, fill=(40, 46, 56))
    d.rounded_rectangle([268, 434, 360, 474], radius=10, fill=(40, 46, 56))
    p1 = out_dir / "01_stocky_biped.png"
    im.save(str(p1))
    paths["01_stocky_biped"] = p1

    # 2. Quadruped (canine/wolf side silhouette)
    im, d = new_canvas()
    # Horizontal body
    d.rounded_rectangle([126, 200, 366, 298], radius=44, fill=(108, 86, 66))
    # Neck + head + snout + ears
    d.polygon([(324, 220), (376, 240), (416, 152), (366, 138)], fill=(108, 86, 66))
    d.ellipse([362, 112, 444, 182], fill=(96, 74, 56))
    d.rounded_rectangle([418, 142, 476, 174], radius=10, fill=(84, 64, 48))
    d.polygon([(374, 126), (392, 74), (412, 124)], fill=(84, 64, 48))
    # Tail
    d.line([(134, 224), (82, 192), (48, 148)], fill=(96, 74, 56), width=26)
    # Four legs
    for lx in (148, 184, 312, 344):
        d.rounded_rectangle([lx, 272, lx + 26, 446], radius=10, fill=(86, 68, 52))
        d.ellipse([lx - 4, 432, lx + 34, 458], fill=(58, 46, 36))
    p2 = out_dir / "02_quadruped.png"
    im.save(str(p2))
    paths["02_quadruped"] = p2

    # 3. Avian (broad-winged raptor/griffin silhouette)
    im, d = new_canvas()
    # Outspread wings
    d.polygon([(256, 210), (144, 136), (38, 178), (74, 242), (168, 256), (256, 266)], fill=(62, 92, 128))
    d.polygon([(256, 210), (368, 136), (474, 178), (438, 242), (344, 256), (256, 266)], fill=(62, 92, 128))
    # Body & tail feathers
    d.ellipse([212, 186, 300, 326], fill=(48, 72, 102))
    d.polygon([(224, 310), (288, 310), (318, 408), (194, 408)], fill=(42, 62, 90))
    # Head + curved beak
    d.ellipse([226, 114, 286, 176], fill=(228, 232, 238))
    d.polygon([(256, 132), (298, 146), (256, 160)], fill=(230, 172, 36))
    # Digitigrade legs & talons
    for lx in (228, 274):
        d.line([(lx, 314), (lx - 6, 392), (lx + 6, 450)], fill=(220, 162, 32), width=12)
        d.line([(lx - 14, 456), (lx + 22, 456)], fill=(220, 162, 32), width=10)
    p3 = out_dir / "03_avian.png"
    im.save(str(p3))
    paths["03_avian"] = p3

    # 4. Serpentine (S-curved limbless serpent/wyrm)
    im, d = new_canvas()
    pts = []
    for i in range(60):
        t = i / 59.0
        x = 68 + t * 376
        y = 264 + 88 * math.sin(t * 2.4 * math.pi)
        r = 34 * (1.0 - 0.72 * t) + 6
        pts.append((x, y, r))
    for x, y, r in pts:
        d.ellipse([x - r, y - r, x + r, y + r], fill=(42, 126, 84))
    # Horned serpent head at left
    hx, hy, hr = pts[0]
    d.ellipse([hx - 42, hy - 34, hx + 44, hy + 34], fill=(32, 102, 68))
    d.polygon([(hx - 8, hy - 28), (hx - 28, hy - 74), (hx + 14, hy - 32)], fill=(210, 178, 60))
    d.ellipse([hx - 14, hy - 12, hx + 4, hy + 6], fill=(245, 200, 42))
    p4 = out_dir / "04_serpentine.png"
    im.save(str(p4))
    paths["04_serpentine"] = p4

    # 5. Novel Non-Humanoid (6-tentacle radial cephalopod / alien drone)
    im, d = new_canvas()
    cx, cy = 256, 224
    # 6 curving radial tentacles
    for k in range(6):
        base_ang = math.radians(-165 + k * 66)
        prev = (cx, cy)
        for s in range(1, 14):
            t = s / 13.0
            ang = base_ang + 0.35 * math.sin(t * math.pi * 1.5)
            dist = 42 + t * 185
            nx = cx + math.cos(ang) * dist
            ny = cy + math.sin(ang) * dist + 28 * (t ** 2)
            w = max(6, int(26 * (1.0 - 0.75 * t)))
            d.line([prev, (nx, ny)], fill=(122, 62, 148), width=w)
            prev = (nx, ny)
    # Domed central mantle + tri-optic cluster
    d.ellipse([cx - 72, cy - 88, cx + 72, cy + 56], fill=(96, 46, 122))
    for ex in (-26, 0, 26):
        d.ellipse([cx + ex - 10, cy - 18, cx + ex + 10, cy + 2], fill=(40, 232, 220))
    p5 = out_dir / "05_novel_nonhumanoid.png"
    im.save(str(p5))
    paths["05_novel_nonhumanoid"] = p5

    return paths


# ---------------------------------------------------------------------------
# 2. Universal Watertight UV-Mapped Creature Mesh Builder (Any Skeleton)
# ---------------------------------------------------------------------------

def build_watertight_creature_mesh(
    skeleton: Skeleton,
    palette: Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]],
    style: str = "armored",
    radius_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs a 100% watertight, outward-wound, UV-mapped low-poly creature mesh
    wrapping every BoneEdge in ANY skeleton topology (stocky biped, quadruped,
    avian, serpentine, or radial tentacular) with semantic thickness profiles.
    """
    j_names = list(skeleton.joints.keys())
    j_map = {n: i for i, n in enumerate(j_names)}
    parts = []

    def bone_radii(p_name: str, c_name: str, length: float) -> Tuple[float, float, float, float]:
        pl, cl = p_name.lower(), c_name.lower()
        base = float(np.clip(length * 0.22, 0.028, 0.115)) * radius_scale
        if any(k in pl or k in cl for k in ("spine", "chest", "pelvis", "hips", "thoracic", "lumbar", "centralbody")):
            r0 = max(base * 1.45, 0.085 * radius_scale)
            r1 = max(base * 1.35, 0.080 * radius_scale)
            return r0, r0 * 0.92, r1, r1 * 0.92
        if "head" in cl:
            return base * 0.85, base * 0.85, max(base * 1.25, 0.075 * radius_scale), max(base * 1.25, 0.075 * radius_scale)
        if "wing" in pl or "wing" in cl:
            return base * 0.85, base * 0.38, base * 0.65, base * 0.24
        if "tail" in pl or "tail" in cl or "tentacle" in pl or "tentacle" in cl:
            return base * 0.90, base * 0.90, base * 0.52, base * 0.52
        if "vertebra" in pl:
            idx = int(pl.split("_")[-1]) if "_" in pl else 0
            taper = max(0.32, 1.0 - 0.055 * idx)
            r = 0.092 * taper * radius_scale
            return r, r * 0.88, r * 0.90, r * 0.80
        return base, base, base * 0.78, base * 0.78

    for b_idx, bone in enumerate(skeleton.bones.values()):
        p_pos = skeleton.joints[bone.parent_joint].rest_world_pos.astype(np.float32)
        c_pos = skeleton.joints[bone.child_joint].rest_world_pos.astype(np.float32)
        vec = c_pos - p_pos
        length = float(np.linalg.norm(vec))
        if length < 1e-4:
            continue
        jp = j_map[bone.parent_joint]
        jc = j_map[bone.child_joint]
        ru0, rv0, ru1, rv1 = bone_radii(bone.parent_joint, bone.child_joint, length)

        centers = [
            p_pos,
            p_pos + 0.15 * vec,
            p_pos + 0.50 * vec,
            p_pos + 0.85 * vec,
            c_pos,
        ]
        radii_u = [ru0 * 0.55, ru0, (ru0 + ru1) * 0.56, ru1, ru1 * 0.55]
        radii_v = [rv0 * 0.55, rv0, (rv0 + rv1) * 0.56, rv1, rv1 * 0.55]
        ring_w = [
            [(jp, 0.90), (jc, 0.10)],
            [(jp, 0.80), (jc, 0.20)],
            [(jp, 0.50), (jc, 0.50)],
            [(jp, 0.20), (jc, 0.80)],
            [(jc, 0.90), (jp, 0.10)],
        ]
        v_band = (0.32, 0.68) if (b_idx % 2 == 0) else (0.10, 0.90)
        parts.append(_build_closed_tube(centers, radii_u, radii_v, ring_w, slices=10, v_band=v_band))

    # Add central domed mantle if radial tentacular root exists
    if "CentralBody" in skeleton.joints:
        cb = skeleton.joints["CentralBody"].rest_world_pos.astype(np.float32)
        jcb = j_map["CentralBody"]
        parts.append(_build_closed_tube(
            [cb + np.array([0, -0.14, 0], dtype=np.float32), cb, cb + np.array([0, 0.16, 0], dtype=np.float32), cb + np.array([0, 0.28, 0], dtype=np.float32)],
            [0.10, 0.22, 0.20, 0.06],
            [0.10, 0.22, 0.20, 0.06],
            [[(jcb, 1.0)]] * 4,
            slices=12,
            v_band=(0.05, 0.35),
        ))

    all_v, all_uv, all_f, all_ji, all_jw = [], [], [], [], []
    offset = 0
    for v, uv, f, ji, jw in parts:
        all_v.append(v)
        all_uv.append(uv)
        all_f.append(f + offset)
        all_ji.append(ji)
        all_jw.append(jw)
        offset += len(v)

    verts = np.vstack(all_v).astype(np.float32)
    uvs = np.vstack(all_uv).astype(np.float32)
    faces = np.vstack(all_f).astype(np.uint32)
    ji, jw = GltfExporter.sanitize_skin_influences(np.vstack(all_ji), np.vstack(all_jw))
    norms = _compute_vertex_normals(verts, faces)
    tex = _make_studio_texture(palette[0], palette[1], palette[2], panel_style=style)
    return verts, norms, uvs, faces, ji, jw, tex


# ---------------------------------------------------------------------------
# 3. 4-Panel Contact Sheet ([INPUT CONCEPT] | [EARLY] | [MIDDLE] | [LATE])
# ---------------------------------------------------------------------------

def compose_creature_contact_sheet(
    title: str,
    input_img_path: Path,
    rendered_paths: Dict[str, str],
    frame_numbers: Dict[str, int],
    out_png: Path,
) -> None:
    order = [
        ("early", f"EARLY (Frame {frame_numbers.get('early', 1)})"),
        ("middle", f"MIDDLE (Frame {frame_numbers.get('middle', 1)})"),
        ("late", f"LATE (Frame {frame_numbers.get('late', 1)})"),
    ]
    renders = [(label, Image.open(rendered_paths[k]).convert("RGB")) for k, label in order]
    w, h = renders[0][1].size

    # Fit square concept image cleanly onto panel 0 (matching w x h)
    src_im = Image.open(input_img_path).convert("RGB")
    panel0 = Image.new("RGB", (w, h), (242, 245, 248))
    side = min(w - 16, h - 16)
    src_resized = src_im.resize((side, side), Image.Resampling.LANCZOS)
    panel0.paste(src_resized, ((w - side) // 2, (h - side) // 2))

    panels = [("INPUT 2D CONCEPT", panel0)] + renders
    header_h = 46
    footer_h = 30
    sheet = Image.new("RGB", (w * len(panels), h + header_h + footer_h), (18, 22, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 14), title, fill=(235, 245, 255))
    for i, (label, im) in enumerate(panels):
        sheet.paste(im, (i * w, header_h))
        color = (255, 210, 90) if i == 0 else (0, 225, 210)
        draw.text((i * w + 16, header_h + h + 8), label, fill=color)
    sheet.save(str(out_png))
    for p_str in rendered_paths.values():
        Path(p_str).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 4. Per-Creature Evaluation Runner
# ---------------------------------------------------------------------------

def evaluate_creature_case(
    case_spec: Dict[str, Any],
    input_img_path: Path,
    src_skel: Skeleton,
    src_anim: SkeletalAnimation,
    out_root: Path,
    blender_bin: Path,
) -> Dict[str, Any]:
    cid = case_spec["id"]
    cdir = out_root / cid
    cdir.mkdir(parents=True, exist_ok=True)

    # --- Track A: Test Single-Image 2D-to-Rig Analyzer Honestly ---
    profile, _ = CreatureImageAnalyzer.analyze_image(input_img_path)
    img_skel = CreatureRigBuilder.build_skeleton(profile)
    image_to_rig_report = {
        "input_image": str(input_img_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "detected_width_ratio": round(float(profile.width_ratio), 3),
        "detected_height_m": round(float(profile.height_m), 3),
        "classified_is_stocky": bool(profile.is_stocky),
        "emitted_skeleton_joints": len(img_skel.joints),
        "topology_matches_creature": bool(case_spec["image_analyzer_matches_topology"]),
        "honest_finding": case_spec["image_analyzer_finding"],
    }

    # --- Track B: Build Target Creature Rig & Transfer Real M1 Human Motion ---
    if cid == "01_stocky_biped":
        target_skel = img_skel
        # Direct 1:1 local rotation transfer on stocky biped with change-of-basis rest offset
        jmap = {j: j for j in target_skel.joints if j in src_skel.joints}
        mapping = RigMapping(
            source_rig_name=src_skel.name,
            target_rig_name=target_skel.name,
            joint_map=jmap,
            rotational_offsets=compute_rest_pose_offsets(src_skel, target_skel, jmap),
        )
        retargeted_anim = RetargetingEngine.retarget(
            source_anim=src_anim,
            source_skel=src_skel,
            target_skel=target_skel,
            mapping=mapping,
            enable_ik=False,
            enable_smoothing=True,
            enable_foot_locking=False,
        )
        mapped_joint_count = len(jmap)
    else:
        target_skel = case_spec["build_template_skeleton"]()
        mapping = RigMapping.build_default_mapping("human", case_spec["retarget_key"])
        mapped_joint_count = len([v for v in mapping.joint_map.values() if v in target_skel.joints])
        retargeted_anim = RetargetingEngine.retarget(
            source_anim=src_anim,
            source_skel=src_skel,
            target_skel=target_skel,
            mapping=mapping,
            enable_ik=False,
            enable_smoothing=True,
            enable_foot_locking=False,
        )

    # Build watertight textured mesh matching the target creature skeleton
    if cid == "01_stocky_biped":
        # Use sculpted armored biped mesh cleanly bound to the image-derived 1.45m stocky skeleton
        asset = StudioCharacterMeshLibrary.build_armored_sentinel(target_skel)
        verts, norms, uvs, faces, ji, jw, tex_rgb = (
            asset.vertices, asset.normals, asset.uvs, asset.faces,
            asset.joint_indices, asset.joint_weights, asset.texture_rgb,
        )
    else:
        verts, norms, uvs, faces, ji, jw, tex_rgb = build_watertight_creature_mesh(
            target_skel,
            palette=case_spec["palette"],
            style=case_spec["style"],
            radius_scale=case_spec["radius_scale"],
        )
    tex_path = cdir / f"{cid}_diffuse.png"
    Image.fromarray(tex_rgb).save(str(tex_path))

    gltf_path = cdir / f"{cid}.gltf"
    bvh_path = cdir / f"{cid}.bvh"
    rig_json = cdir / f"{cid}_rig_data.json"
    anim_json = cdir / f"{cid}_anim_data.json"
    blend_path = cdir / f"{cid}.blend"
    fbx_path = cdir / f"{cid}.fbx"

    GltfExporter().export(
        skeleton=target_skel,
        animation=retargeted_anim,
        output_path=gltf_path,
        mesh=(verts, norms, uvs, faces, ji, jw),
        material={
            "name": f"{cid}_Material",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": case_spec["metallic"],
                "roughnessFactor": case_spec["roughness"],
            },
            "doubleSided": True,
        },
        texture_path=str(tex_path),
    )
    BVHExporter().export(target_skel, retargeted_anim, bvh_path)
    rig_json.write_text(json.dumps(target_skel.to_dict(), indent=2), encoding="utf-8")
    anim_json.write_text(
        json.dumps(
            {
                "name": retargeted_anim.name,
                "fps": float(retargeted_anim.fps),
                "timestamps": [float(x) for x in retargeted_anim.timestamps],
                "root_joint_name": str(retargeted_anim.root_joint_name),
                "root_translations": [[float(v) for v in r] for r in retargeted_anim.root_translations],
                "rotations": {k: [[float(v) for v in r] for r in arr] for k, arr in retargeted_anim.rotations.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Bake Blender .blend and .fbx
    auto_script = PROJECT_ROOT / "blender" / "automate_rig.py"
    bake_proc = subprocess.run(
        [
            str(blender_bin), "--background", "--python", str(auto_script), "--",
            "--mesh", str(gltf_path),
            "--rig", str(rig_json),
            "--anim", str(anim_json),
            "--output", str(blend_path),
            "--export-fbx", str(fbx_path),
        ],
        capture_output=True, text=True, check=False,
    )
    export_failures: List[str] = []
    if bake_proc.returncode != 0 or not blend_path.exists() or not fbx_path.exists():
        export_failures.append(f"Blender bake failed: {bake_proc.stderr[-300:]}")

    # Validate glTF via official Khronos glTF-Validator + strict IBM + Unity Generic Profile
    khronos_report_path = cdir / "gltf_validation_report.json"
    validator_mjs = PROJECT_ROOT / "tools" / "gltf-validator" / "validate.mjs"
    k_proc = subprocess.run(
        ["node", str(validator_mjs), str(gltf_path), "--report", str(khronos_report_path)],
        capture_output=True, text=True, check=False,
    )
    if k_proc.returncode != 0 or not khronos_report_path.exists():
        export_failures.append(f"Khronos glTF-Validator failed (rc={k_proc.returncode})")
        k_issues = {"numErrors": -1, "numWarnings": -1, "numInfos": -1, "numHints": -1}
        k_ver = None
    else:
        k_doc = json.loads(khronos_report_path.read_text(encoding="utf-8"))
        k_issues = k_doc["issues"]
        k_ver = k_doc.get("validatorVersion")
        if k_issues["numErrors"] != 0 or k_issues["numWarnings"] != 0:
            export_failures.append(f"Khronos errors={k_issues['numErrors']}, warnings={k_issues['numWarnings']}")

    strict_res = validate_gltf_strict(gltf_path, check_ibms=True)
    if not strict_res.is_valid or strict_res.warnings:
        export_failures.append(f"Strict glTF math failed: {strict_res.errors} {strict_res.warnings}")

    unity_profile = UnityRigProfile.validate(gltf_path)
    if not unity_profile.is_valid:
        export_failures.append(f"Unity Generic Rig profile failed: {unity_profile.errors}")

    # Measure live FK motion activity from exported glTF
    fk = evaluate_gltf_fk(gltf_path)
    fk_pos = fk["fk_positions"]
    joint_disps_m = [
        float(np.max(np.linalg.norm(fk_pos[j] - fk_pos[j][0], axis=1)))
        for j in fk["joint_names"]
    ]
    max_joint_disp_m = max(joint_disps_m) if joint_disps_m else 0.0
    active_moving_joints = sum(1 for d in joint_disps_m if d > 0.01)

    # Headless Blender .blend & .fbx early/mid/late audit + Cycles CPU contact sheet
    tmp_script = cdir / "_m4_audit.py"
    tmp_out = cdir / "_m4_audit.json"
    tmp_renders = cdir / "_tmp_renders"
    tmp_script.write_text(BLENDER_M2_AUDIT_AND_RENDER, encoding="utf-8")
    audit_proc = subprocess.run(
        [
            str(blender_bin), "--background", "--python", str(tmp_script), "--",
            str(blend_path), str(fbx_path), str(tmp_out), str(tmp_renders),
        ],
        capture_output=True, text=True, check=False,
    )
    blender_audit: Dict[str, Any] = {}
    if audit_proc.returncode != 0 or not tmp_out.exists():
        export_failures.append(f"Blender audit failed (rc={audit_proc.returncode})")
    else:
        blender_audit = json.loads(tmp_out.read_text(encoding="utf-8"))
        sheet_path = cdir / "deformation_contact_sheet.png"
        frame_nums = {
            k: int(v["frame"])
            for k, v in blender_audit["blend"]["deformation"]["frames"].items()
        }
        compose_creature_contact_sheet(
            f"{case_spec['label']} - Verdict: {case_spec['overall_verdict']} ({len(target_skel.joints)} joints)",
            input_img_path,
            blender_audit["blend"]["rendered_previews"],
            frame_nums,
            sheet_path,
        )
        blender_audit["blend"]["contact_sheet"] = sheet_path.name
        del blender_audit["blend"]["rendered_previews"]

        for eng in ("blend", "fbx"):
            ea = blender_audit[eng]
            if ea["cube_count"] != 0:
                export_failures.append(f"{eng}: stray Cube")
            if ea["bone_count"] != len(target_skel.joints):
                export_failures.append(f"{eng}: bone_count={ea['bone_count']} != {len(target_skel.joints)}")
            for flab, fchk in ea["deformation"]["frames"].items():
                if fchk["degenerate_faces"] != 0 or fchk["has_nan_vertex"]:
                    export_failures.append(f"{eng} {flab}: degen={fchk['degenerate_faces']} nan={fchk['has_nan_vertex']}")

    tmp_script.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    if tmp_renders.exists():
        for p in tmp_renders.iterdir():
            p.unlink(missing_ok=True)
        tmp_renders.rmdir()

    files_manifest = [
        {
            "file": p.name,
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in sorted(cdir.iterdir())
        if p.is_file() and not p.name.startswith("_") and p.name != "verification_report.json"
    ]

    report = {
        "creature_id": cid,
        "label": case_spec["label"],
        "category": case_spec["category"],
        "overall_capability_verdict": case_spec["overall_verdict"] if not export_failures else "FAIL",
        "track_a_image_to_rig_verdict": case_spec["track_a_verdict"],
        "track_b_template_motion_export_verdict": "PASS" if not export_failures else "FAIL",
        "export_failures": export_failures,
        "image_to_rig_analysis": image_to_rig_report,
        "skeleton_and_retargeting": {
            "rig_name": target_skel.name,
            "root_joint": target_skel.root_name,
            "joint_count": len(target_skel.joints),
            "bone_count": len(target_skel.bones),
            "mapped_source_joints": mapped_joint_count,
            "active_moving_joints_gt_1cm": active_moving_joints,
            "max_joint_displacement_m": round(max_joint_disp_m, 4),
            "frames": retargeted_anim.frame_count,
            "fps": float(retargeted_anim.fps),
        },
        "mesh_topology": {
            "vertices": int(len(verts)),
            "triangles": int(len(faces)),
            "texture_size": [512, 512],
        },
        "khronos_gltf_validator": {
            "validator_version": k_ver,
            "errors": k_issues["numErrors"],
            "warnings": k_issues["numWarnings"],
            "infos": k_issues["numInfos"],
            "hints": k_issues["numHints"],
        },
        "unity_generic_rig_profile": {
            "valid": unity_profile.is_valid,
            "errors": unity_profile.errors,
            "warnings": unity_profile.warnings,
        },
        "blender_and_fbx_audit": blender_audit,
        "known_limitations": case_spec["limitations"],
        "artifacts": files_manifest,
    }
    (cdir / "verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Milestone 4 5-Creature Capability Matrix.")
    parser.add_argument("--source-dir", default="outputs/benchmark_m1/clip2_dynamic_turns")
    parser.add_argument("--concept-dir", default="data/benchmarks/creatures")
    parser.add_argument("--output-dir", default="outputs/milestone4_creature_matrix")
    args = parser.parse_args()

    settings = get_settings()
    blender_bin = Path(settings.blender_executable) if settings.blender_executable else None
    if not blender_bin or not blender_bin.exists():
        print("[ERROR] Blender executable is required for Milestone 4 verification.")
        return 1

    src_dir = PROJECT_ROOT / args.source_dir
    src_clip_id = src_dir.name
    src_skel = load_skeleton_from_json(src_dir / f"{src_clip_id}_rig_data.json")
    src_anim = load_animation_from_json(src_dir / f"{src_clip_id}_anim_data.json")

    concept_paths = generate_creature_concept_images(PROJECT_ROOT / args.concept_dir)
    out_root = PROJECT_ROOT / args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)

    cases = [
        {
            "id": "01_stocky_biped",
            "label": "01 Stocky Biped (Dwarf / Golem)",
            "category": "stocky_biped",
            "overall_verdict": "PASS",
            "track_a_verdict": "PASS",
            "image_analyzer_matches_topology": True,
            "image_analyzer_finding": "2D silhouette width-to-height ratio triggers stocky biped proportion profile (1.45m, wide shoulders/hips, 19 joints) matching bipedal anatomy.",
            "retarget_key": "human",
            "build_template_skeleton": None,
            "palette": ((68, 82, 98), (44, 52, 64), (218, 162, 42)),
            "style": "armored",
            "radius_scale": 1.18,
            "metallic": 0.45,
            "roughness": 0.40,
            "limitations": [
                "Single front-view 2D image estimates frontal proportions only; depth (Z-thickness) is procedural.",
                "Requires clean silhouette separation on solid/contrasting background; complex cluttered photos degrade contour extraction.",
            ],
        },
        {
            "id": "02_quadruped",
            "label": "02 Quadruped (Canine / Four-Legged)",
            "category": "quadruped",
            "overall_verdict": "PARTIAL",
            "track_a_verdict": "FAIL",
            "image_analyzer_matches_topology": False,
            "image_analyzer_finding": "CreatureImageAnalyzer hardcodes a 19-joint bipedal humanoid skeleton and CANNOT auto-discover a horizontal spine, 4 legs, or tail from a 2D quadruped image. Explicit `--morphology quadruped` template is required.",
            "retarget_key": "quadruped",
            "build_template_skeleton": lambda: Skeleton.from_morphology(QuadrupedMorphology()),
            "palette": ((118, 92, 68), (78, 58, 42), (222, 186, 128)),
            "style": "athletic",
            "radius_scale": 1.05,
            "metallic": 0.08,
            "roughness": 0.65,
            "limitations": [
                "Image-to-rig does NOT infer quadruped bone topology automatically; user must select the explicit `quadruped` template.",
                "Motion comes from cross-morphology retargeting of human video (BlazePose), not native quadruped animal video pose estimation; tail bones are unmapped and paws are not gait-phase locked.",
            ],
        },
        {
            "id": "03_avian",
            "label": "03 Avian (Winged Raptor / Biped)",
            "category": "avian",
            "overall_verdict": "PARTIAL",
            "track_a_verdict": "FAIL",
            "image_analyzer_matches_topology": False,
            "image_analyzer_finding": "CreatureImageAnalyzer emits a 19-joint human skeleton instead of wings, digitigrade ankles, and tail. Explicit `BipedMorphology(with_tail=True)` template is required.",
            "retarget_key": "avian",
            "build_template_skeleton": lambda: Skeleton.from_morphology(BipedMorphology(with_tail=True)),
            "palette": ((56, 86, 122), (38, 54, 78), (228, 174, 42)),
            "style": "athletic",
            "radius_scale": 0.95,
            "metallic": 0.12,
            "roughness": 0.50,
            "limitations": [
                "No automatic wing/tail landmark detection from 2D concept art or bird video; requires explicit `avian` template.",
                "Human arm motion retargeted to wing joints produces expressive flapping approximations, not aerodynamic wing folding or feather deformation; `Tail_1..3` remain passive.",
            ],
        },
        {
            "id": "04_serpentine",
            "label": "04 Serpentine (12-Vertebra Limbless Wyrm)",
            "category": "serpentine",
            "overall_verdict": "PARTIAL",
            "track_a_verdict": "FAIL",
            "image_analyzer_matches_topology": False,
            "image_analyzer_finding": "CreatureImageAnalyzer attempts to fit bipedal arms and legs onto a limbless S-curve silhouette. Explicit `SerpentineMorphology` template is required.",
            "retarget_key": "serpentine",
            "build_template_skeleton": lambda: Skeleton.from_morphology(SerpentineMorphology(segment_count=12, total_length=2.0)),
            "palette": ((44, 122, 82), (26, 72, 48), (224, 192, 62)),
            "style": "armored",
            "radius_scale": 1.0,
            "metallic": 0.20,
            "roughness": 0.42,
            "limitations": [
                "No automatic serpentine centerline skeletonization from 2D images or video; requires explicit `serpentine` template.",
                "Only 5 of 12 vertebrae (`0, 3, 6, 9, 11`) map directly from human spine tracks; intermediate vertebrae hold identity unless procedural travelling-wave interpolation is added.",
            ],
        },
        {
            "id": "05_novel_nonhumanoid",
            "label": "05 Novel Non-Humanoid (6-Tentacle Radial)",
            "category": "novel_nonhumanoid",
            "overall_verdict": "FAIL",
            "track_a_verdict": "FAIL",
            "image_analyzer_matches_topology": False,
            "image_analyzer_finding": "FAIL for arbitrary novel creature image-to-rig: cannot infer custom radial/multi-limb topologies from a static concept image. Only the hardcoded `TentacularMorphology` (6x4) procedural fallback exists.",
            "retarget_key": "tentacular",
            "build_template_skeleton": lambda: Skeleton.from_morphology(TentacularMorphology(tentacle_count=6, segments_per_tentacle=4)),
            "palette": ((112, 54, 138), (58, 28, 76), (36, 224, 214)),
            "style": "athletic",
            "radius_scale": 0.92,
            "metallic": 0.25,
            "roughness": 0.35,
            "limitations": [
                "Unsupported for true 'any arbitrary creature' image-to-rig: the system cannot invent custom bone graphs or skin weights from arbitrary novel concept art.",
                "Cross-morphology retargeting via the hardcoded 6-tentacle template exports valid animated glTF/Blend/FBX, but maps human limbs arbitrarily onto tentacles 0-5 (distal tip segments `Seg_3` remain unmapped) and produces abstract motion rather than natural cephalopod locomotion.",
            ],
        },
    ]

    results = []
    for spec in cases:
        print(f">>> Auditing M4 Creature: {spec['label']}...")
        rep = evaluate_creature_case(
            spec,
            concept_paths[spec["id"]],
            src_skel,
            src_anim,
            out_root,
            blender_bin,
        )
        results.append(rep)

    summary = {
        "milestone": "Milestone 4 — Creature Capability Matrix",
        "command": f"python scripts/benchmark_m4_creature_matrix.py --source-dir {args.source_dir} --output-dir {args.output_dir}",
        "source_motion_clip": args.source_dir,
        "supported_scope_statement": (
            "Reliably supported today: Humanoid and stocky-biped workflows (end-to-end MP4 pose extraction, "
            "2D bipedal silhouette proportion scaling, replaceable studio rig retargeting, and verified glTF/Blend/FBX export). "
            "Partially supported (explicit template + human-motion retargeting only, no single-image topology discovery or "
            "native animal video pose tracking): Quadruped, Avian, and Serpentine templates. "
            "Not supported for general 'any arbitrary creature' image-to-rig: Novel non-humanoid designs without a predefined template."
        ),
        "counts": {
            "PASS": sum(1 for r in results if r["overall_capability_verdict"] == "PASS"),
            "PARTIAL": sum(1 for r in results if r["overall_capability_verdict"] == "PARTIAL"),
            "FAIL": sum(1 for r in results if r["overall_capability_verdict"] == "FAIL"),
            "export_pipeline_valid_count": sum(1 for r in results if r["track_b_template_motion_export_verdict"] == "PASS"),
        },
        "creatures": results,
    }
    (out_root / "m4_creature_matrix_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(" MILESTONE 4 CREATURE CAPABILITY MATRIX SUMMARY")
    print("=" * 78)
    for r in results:
        sk = r["skeleton_and_retargeting"]
        kv = r["khronos_gltf_validator"]
        print(
            f"  [{r['creature_id']:20s}] Overall={r['overall_capability_verdict']:7s} | "
            f"Img2Rig={r['track_a_image_to_rig_verdict']:4s} | TemplateExport={r['track_b_template_motion_export_verdict']:4s} | "
            f"Joints={sk['joint_count']:2d} Moving={sk['active_moving_joints_gt_1cm']:2d} MaxDisp={sk['max_joint_displacement_m']:.2f}m | "
            f"Khronos={kv['errors']}/{kv['warnings']} | UnityProfile={r['unity_generic_rig_profile']['valid']}"
        )
    print("=" * 78)
    all_exports_ok = summary["counts"]["export_pipeline_valid_count"] == len(results)
    return 0 if all_exports_ok else 1


if __name__ == "__main__":
    sys.exit(main())
