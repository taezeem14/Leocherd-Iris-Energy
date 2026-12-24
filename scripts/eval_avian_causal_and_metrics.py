#!/usr/bin/env python3
"""
M1 Avian Causal & Motion-Fidelity Evaluation Runner (`scripts/eval_avian_causal_and_metrics.py`).

Runs the updated NO-SINE, patch-tracked Iris avian pipeline end-to-end on real held-out
chicken clips, verifies:
  1. Box-source tracking counts (`yolox_detected`, `tracked_from_last_good`, `first_det_backheld`,
     `user_initial_box`, `central_fallback_no_detection`).
  2. Real-clip causal checks: repeated still frame -> still rig; reversed detections -> reversed rig.
  3. 2D-to-3D motion consistency Pearson `r` (clearly labeled pipeline consistency, NOT independent GT!).
  4. Ground-contact stance foot sliding (`cm/frame`), bone-length CV (`%`), temporal jitter.
  5. Optional independent hand-labelled PCK@0.10 / PCK@0.05 / NME evaluation via `--labels <json>`.
  6. 3-panel preview video (`SOURCE | 2D KEYPOINTS + BBOX | 3D IRIS RIG NO-SINE`) + contact sheet.
  7. Khronos glTF/GLB validation + headless Blender 4.2.3 LTS `.blend` AND `.fbx` round-trip audits.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from iris.core.config import get_settings
from iris.core.pipeline import ExecutionContext
from iris.models.adapters.onnx_creature_pose import CUB_AVIAN_SKELETON_EDGES
from iris.models.downloads import compute_file_sha256
from iris.pose.learned_pose import LearnedCreaturePoseLifter
from iris.retargeting.animation import AnimationGenerationStage
from scripts.render_bird_preview import _draw_scene_frame, _load_gltf_or_glb, _read_accessor, _trs_mat
from scripts.verify_m1_avian import _run_khronos


BOX_COLORS_BGR = {
    "yolox_detected": (80, 235, 110),
    "tracked_from_last_good": (0, 210, 255),
    "first_det_backheld": (255, 190, 60),
    "user_initial_box": (255, 120, 220),
    "central_fallback_no_detection": (60, 60, 255),
}


def _safe_corr(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if len(a) < 4 or np.std(a) < 1e-6 or np.std(b) < 1e-6:
        return None
    val = float(np.corrcoef(a, b)[0, 1])
    return round(val, 4) if math.isfinite(val) else None


def _eval_glb_world_joints(glb_path: Path, max_frames: int) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    doc, blob, tex_rgb = _load_gltf_or_glb(glb_path)
    nodes = doc["nodes"]
    skin = doc["skins"][0]
    joint_nodes: List[int] = skin["joints"]
    joint_names = [nodes[ni].get("name", f"J{i}") for i, ni in enumerate(joint_nodes)]
    n_j = len(joint_nodes)

    parent_of: Dict[int, int] = {}
    for ni, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parent_of[ch] = ni

    anim = doc["animations"][0]
    samplers = anim["samplers"]
    n_frames = _read_accessor(doc, blob, samplers[0]["input"]).shape[0]
    n_eval = min(n_frames, max_frames)
    trans_tracks: Dict[int, np.ndarray] = {}
    rot_tracks: Dict[int, np.ndarray] = {}
    for ch in anim["channels"]:
        s = samplers[ch["sampler"]]
        data = _read_accessor(doc, blob, s["output"])
        t_node = ch["target"]["node"]
        if ch["target"]["path"] == "translation":
            trans_tracks[t_node] = data
        elif ch["target"]["path"] == "rotation":
            rot_tracks[t_node] = data

    j_pos_all = np.zeros((n_eval, n_j, 3), dtype=np.float32)
    for t_i in range(n_eval):
        world_mats: Dict[int, np.ndarray] = {}

        def _get_world(ni: int) -> np.ndarray:
            if ni in world_mats:
                return world_mats[ni]
            nd = nodes[ni]
            t_v = trans_tracks[ni][t_i] if ni in trans_tracks else np.array(nd.get("translation", [0, 0, 0]), dtype=np.float32)
            q_v = rot_tracks[ni][t_i] if ni in rot_tracks else np.array(nd.get("rotation", [0, 0, 0, 1]), dtype=np.float32)
            loc = _trs_mat(t_v, q_v)
            p = parent_of.get(ni)
            wm = (_get_world(p) @ loc) if p is not None else loc
            world_mats[ni] = wm
            return wm

        for ji, ni in enumerate(joint_nodes):
            j_pos_all[t_i, ji] = _get_world(ni)[:3, 3]

    extra = {"doc": doc, "blob": blob, "tex_rgb": tex_rgb, "parent_of": parent_of, "joint_nodes": joint_nodes, "trans_tracks": trans_tracks, "rot_tracks": rot_tracks, "n_eval": n_eval}
    return joint_names, j_pos_all, extra


def _compute_foot_sliding_and_bone_cv(joint_names: List[str], j_pos: np.ndarray, parent_of: Dict[int, int], joint_nodes: List[int]) -> Dict[str, Any]:
    name_to_i = {n: i for i, n in enumerate(joint_names)}
    node_to_j = {ni: ji for ji, ni in enumerate(joint_nodes)}

    # Bone length CV across all frames
    max_cv = 0.0
    for ji, ni in enumerate(joint_nodes):
        p = parent_of.get(ni)
        if p is not None and p in node_to_j:
            pj = node_to_j[p]
            lens = np.linalg.norm(j_pos[:, ji] - j_pos[:, pj], axis=1)
            mean_l = float(np.mean(lens))
            if mean_l > 1e-4:
                max_cv = max(max_cv, float(np.std(lens) / mean_l * 100.0))

    # Foot sliding in cm/frame (stance frames where foot is within 1.5 cm of clip min foot height)
    foot_slides: Dict[str, Optional[float]] = {}
    all_slides: List[float] = []
    for fn in ("LeftFoot", "RightFoot"):
        if fn not in name_to_i or len(j_pos) < 2:
            foot_slides[fn] = None
            continue
        fp = j_pos[:, name_to_i[fn], :]
        min_y = float(np.min(fp[:, 1]))
        stance = (fp[:-1, 1] - min_y < 0.015) & (fp[1:, 1] - min_y < 0.015)
        if not np.any(stance):
            foot_slides[fn] = 0.0
            continue
        dxz = np.linalg.norm(fp[1:, [0, 2]] - fp[:-1, [0, 2]], axis=1) * 100.0  # m -> cm
        s_vals = dxz[stance]
        foot_slides[fn] = round(float(np.mean(s_vals)), 3)
        all_slides.extend(s_vals.tolist())

    return {
        "max_bone_length_cv_pct": round(max_cv, 4),
        "stance_foot_sliding_cm_per_frame": round(float(np.mean(all_slides)), 3) if all_slides else None,
        "per_foot_sliding_cm_per_frame": foot_slides,
    }


def _compute_real_clip_causal_checks(pose_doc: Dict[str, Any]) -> Dict[str, Any]:
    frames = pose_doc.get("frames", [])
    if len(frames) < 4:
        return {"ran": False}
    lifter = LearnedCreaturePoseLifter()

    def _run(doc: Dict[str, Any]):
        seq, skel, _ = lifter.lift_from_dict(doc, morphology_override="avian")
        ctx = ExecutionContext(input_path="eval", output_dir="outputs", morphology_name="avian", target_fps=15)
        ctx.skeleton = skel
        ctx.pose_sequence = seq
        ctx = AnimationGenerationStage().run(ctx)
        return seq, ctx.animation

    # 1. Still-frame invariance using real frame 0 repeated N times
    still_doc = dict(pose_doc)
    still_doc["frames"] = [dict(frames[0], frame_index=i, timestamp_sec=i / 15.0) for i in range(min(24, len(frames)))]
    _, anim_s = _run(still_doc)
    still_root_disp = float(np.linalg.norm(anim_s.root_translations[-1] - anim_s.root_translations[0]))
    still_max_deg = 0.0
    for qs in anim_s.rotations.values():
        dots = np.clip(np.abs(np.sum(qs * qs[0:1], axis=1)), 0.0, 1.0)
        still_max_deg = max(still_max_deg, float(np.max(np.degrees(2.0 * np.arccos(dots)))))

    # 2. Reversed-clip invariance on actual clip detections
    rev_doc = dict(pose_doc)
    rev_doc["frames"] = [dict(fr, frame_index=i, timestamp_sec=i / 15.0) for i, fr in enumerate(reversed(frames))]
    seq_f, anim_f = _run(pose_doc)
    seq_r, anim_r = _run(rev_doc)
    hy_f = np.array([f.joints["Head"].y for f in seq_f])
    hy_r = np.array([f.joints["Head"].y for f in reversed(seq_r)])
    rev_head_r = _safe_corr(hy_f, hy_r)
    rev_root_max_err = float(np.max(np.abs(anim_f.root_translations - anim_r.root_translations[::-1])))

    return {
        "ran": True,
        "still_frame_max_rot_deg": round(still_max_deg, 5),
        "still_frame_root_disp_m": round(still_root_disp, 6),
        "still_frame_pass": bool(still_max_deg < 0.05 and still_root_disp < 1e-5),
        "reversed_head_y_corr": rev_head_r,
        "reversed_root_max_err_m": round(rev_root_max_err, 6),
        "reversed_pass": bool((rev_head_r is None or rev_head_r > 0.99) and rev_root_max_err < 1e-4),
    }


def _render_three_panel_preview(
    src_video: Path,
    pose_doc: Dict[str, Any],
    glb_path: Path,
    out_mp4: Path,
    sheet_png: Path,
    label: str,
    max_frames: int,
    tw: int = 426,
    th: int = 320,
) -> Dict[str, Any]:
    doc, blob, tex_rgb = _load_gltf_or_glb(glb_path)
    nodes = doc["nodes"]
    prim = doc["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    pos_rest = _read_accessor(doc, blob, attrs["POSITION"])
    j_idx = _read_accessor(doc, blob, attrs["JOINTS_0"]).astype(np.int32)
    j_wts = _read_accessor(doc, blob, attrs["WEIGHTS_0"]).astype(np.float32)
    faces = _read_accessor(doc, blob, prim["indices"]).reshape(-1, 3).astype(np.int32)
    if tex_rgb is not None and "TEXCOORD_0" in attrs:
        uvs = _read_accessor(doc, blob, attrs["TEXCOORD_0"])
        f_uv = (uvs[faces[:, 0]] + uvs[faces[:, 1]] + uvs[faces[:, 2]]) / 3.0
        th_i, tw_i = tex_rgb.shape[:2]
        uu = np.clip(np.mod(f_uv[:, 0], 1.0) * (tw_i - 1), 0, tw_i - 1).astype(np.int32)
        vv = np.clip(np.mod(f_uv[:, 1], 1.0) * (th_i - 1), 0, th_i - 1).astype(np.int32)
        face_rgb = tex_rgb[vv, uu].astype(np.float32)
    else:
        face_rgb = np.full((len(faces), 3), [215, 200, 175], dtype=np.float32)

    skin = doc["skins"][0]
    joint_nodes: List[int] = skin["joints"]
    n_j = len(joint_nodes)
    ibms = np.transpose(_read_accessor(doc, blob, skin["inverseBindMatrices"]).reshape(n_j, 4, 4), (0, 2, 1)).astype(np.float32)
    parent_of: Dict[int, int] = {}
    for ni, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parent_of[ch] = ni
    node_to_j = {ni: ji for ji, ni in enumerate(joint_nodes)}
    bone_pairs = [(node_to_j[parent_of[ni]], ji) for ji, ni in enumerate(joint_nodes) if parent_of.get(ni) in node_to_j]

    anim = doc["animations"][0]
    samplers = anim["samplers"]
    n_frames = _read_accessor(doc, blob, samplers[0]["input"]).shape[0]
    n_eval = min(n_frames, max_frames, len(pose_doc.get("frames", [])))
    trans_tracks: Dict[int, np.ndarray] = {}
    rot_tracks: Dict[int, np.ndarray] = {}
    for ch in anim["channels"]:
        data = _read_accessor(doc, blob, samplers[ch["sampler"]]["output"])
        t_node = ch["target"]["node"]
        if ch["target"]["path"] == "translation":
            trans_tracks[t_node] = data
        elif ch["target"]["path"] == "rotation":
            rot_tracks[t_node] = data

    def _eval(t_i: int):
        wm_cache: Dict[int, np.ndarray] = {}

        def _gw(ni: int) -> np.ndarray:
            if ni in wm_cache:
                return wm_cache[ni]
            nd = nodes[ni]
            tv = trans_tracks[ni][t_i] if ni in trans_tracks else np.array(nd.get("translation", [0, 0, 0]), dtype=np.float32)
            qv = rot_tracks[ni][t_i] if ni in rot_tracks else np.array(nd.get("rotation", [0, 0, 0, 1]), dtype=np.float32)
            loc = _trs_mat(tv, qv)
            p = parent_of.get(ni)
            wm = (_gw(p) @ loc) if p is not None else loc
            wm_cache[ni] = wm
            return wm

        j_mats = np.zeros((n_j, 4, 4), dtype=np.float32)
        j_pos = np.zeros((n_j, 3), dtype=np.float32)
        for ji, ni in enumerate(joint_nodes):
            wm = _gw(ni)
            j_mats[ji] = wm @ ibms[ji]
            j_pos[ji] = wm[:3, 3]
        homo = np.hstack([pos_rest, np.ones((len(pos_rest), 1), dtype=np.float32)])
        v_out = np.zeros((len(pos_rest), 3), dtype=np.float32)
        for k in range(4):
            v_out += j_wts[:, k:k + 1] * np.einsum("vij,vj->vi", j_mats[j_idx[:, k], :3, :], homo)
        return v_out, j_pos

    v0, _ = _eval(0)
    mn, mx = v0.min(axis=0), v0.max(axis=0)
    center = 0.5 * (mn + mx)
    dist = max(0.35, float(np.linalg.norm(mx - mn))) * 1.95
    eye_side = center + np.array([dist * 1.05, dist * 0.14, 0.0], dtype=np.float32)

    cap = cv2.VideoCapture(str(src_video))
    src_frames: List[np.ndarray] = []
    while len(src_frames) < n_eval:
        ok, fr = cap.read()
        if not ok:
            break
        src_frames.append(fr)
    cap.release()

    kpt_names = pose_doc.get("keypoint_names", [])
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (tw * 3, th))
    rows: List[np.ndarray] = []
    for t_i in range(n_eval):
        fr_src = src_frames[min(t_i, len(src_frames) - 1)]
        sh, sw = fr_src.shape[:2]
        p_src = cv2.resize(fr_src, (tw, th))

        p_kp = fr_src.copy()
        fdoc = pose_doc["frames"][t_i]
        bsrc = fdoc.get("detector_label", "unknown")
        bcol = BOX_COLORS_BGR.get(bsrc, (200, 200, 200))
        bx1, by1, bx2, by2 = [int(round(v)) for v in fdoc.get("bbox_xyxy", [0, 0, sw, sh])]
        cv2.rectangle(p_kp, (bx1, by1), (bx2, by2), bcol, 2)
        kdict = fdoc.get("keypoints_2d", {})
        pts_px = []
        for kn in kpt_names:
            kd = kdict.get(kn)
            pts_px.append((int(round(kd["x_px"])), int(round(kd["y_px"])), float(kd["confidence"])) if kd else (0, 0, 0.0))
        for e0, e1 in CUB_AVIAN_SKELETON_EDGES:
            if e0 < len(pts_px) and e1 < len(pts_px) and pts_px[e0][2] >= 0.20 and pts_px[e1][2] >= 0.20:
                cv2.line(p_kp, pts_px[e0][:2], pts_px[e1][:2], (255, 220, 60), 2, cv2.LINE_AA)
        for px, py, pc in pts_px:
            cc = (80, 255, 110) if pc >= 0.20 else (60, 80, 255)
            cv2.circle(p_kp, (px, py), 4 if pc >= 0.20 else 3, cc, -1, cv2.LINE_AA)
        p_kp = cv2.resize(p_kp, (tw, th))

        vp, jp = _eval(t_i)
        p_3d = _draw_scene_frame(vp, faces, face_rgb, jp, bone_pairs, eye_side, center, tw, th, draw_rig=True)

        cv2.putText(p_src, f"SOURCE: {label} f{t_i + 1}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2)
        cv2.putText(p_kp, f"2D KPT [{bsrc[:16]}]", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, bcol, 2)
        cv2.putText(p_3d, f"IRIS 3D (NO SINE) f{t_i + 1}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 255, 180), 2)
        row = np.hstack([p_src, p_kp, p_3d])
        vw.write(row)
        rows.append(row)
    vw.release()

    if rows:
        idxs = [0, len(rows) // 4, len(rows) // 2, (3 * len(rows)) // 4, len(rows) - 1]
        idxs = sorted(set(idxs))
        sheet = np.vstack([rows[i] for i in idxs])
        cv2.imwrite(str(sheet_png), sheet)

    return {
        "ok": out_mp4.exists() and sheet_png.exists(),
        "frames_rendered": n_eval,
        "three_panel_mp4": str(out_mp4),
        "contact_sheet_png": str(sheet_png),
    }


def _audit_blender_asset(asset_path: Path, is_fbx: bool = False) -> Dict[str, Any]:
    blender_exe = get_settings().blender_executable
    blender_bin = Path(blender_exe) if blender_exe else None
    if blender_bin is None or not blender_bin.exists() or not asset_path.exists():
        return {"ran": False}
    loader = (
        f"bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.fbx(filepath={json.dumps(str(asset_path))});"
        if is_fbx
        else ""
    )
    expr = (
        f"import bpy, json; {loader} s=bpy.context.scene; "
        "arms=[o for o in s.objects if o.type=='ARMATURE']; "
        "ms=[o for o in s.objects if o.type=='MESH']; "
        "dg=bpy.context.evaluated_depsgraph_get(); "
        "act=arms[0].animation_data.action if (arms and arms[0].animation_data) else None; "
        "f0=int(act.frame_range[0]) if act else s.frame_start; "
        "f1=int(act.frame_range[1]) if act else s.frame_end; "
        "s.frame_set(f0); m0=[v.co.copy() for v in ms[0].evaluated_get(dg).data.vertices] if ms else []; "
        "s.frame_set((f0+f1)//2); m1=[v.co.copy() for v in ms[0].evaluated_get(dg).data.vertices] if ms else []; "
        "d=max(((a-b).length for a,b in zip(m0,m1)), default=0.0); "
        "has_tex=any(n.type=='TEX_IMAGE' and n.image is not None for mat in bpy.data.materials if mat.use_nodes for n in mat.node_tree.nodes); "
        "print('BLENDER_AUDIT:' + json.dumps({'bones': len(arms[0].data.bones) if arms else 0, 'verts': len(m0), 'frame_start': f0, 'frame_end': f1, 'frames': f1 - f0 + 1, 'max_vert_disp_m': round(d, 5), 'has_image_texture': has_tex}))"
    )
    cmd = [str(blender_bin), "--background"] + ([] if is_fbx else [str(asset_path)]) + ["--python-expr", expr]
    ap = subprocess.run(cmd, capture_output=True, text=True, check=False)
    for line in ap.stdout.splitlines():
        if line.startswith("BLENDER_AUDIT:"):
            return {"ran": True, "returncode": ap.returncode, **json.loads(line[len("BLENDER_AUDIT:"):])}
    return {"ran": True, "returncode": ap.returncode, "stderr_tail": ap.stderr[-250:]}


def evaluate_hand_labels(pose_doc: Dict[str, Any], labels_path: Path) -> Dict[str, Any]:
    """Evaluates predicted 2D keypoints against labelled frames (`PCK@0.10`, `PCK@0.05`, allowed px thresholds, `NME`, `px`)."""
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    f_map = {int(fr["frame_index"]): fr for fr in pose_doc.get("frames", [])}
    hits_10, hits_05, norm_errs, px_errs = [], [], [], []
    scales_px: List[float] = []
    per_kp_norm: Dict[str, List[float]] = {}
    per_kp_px: Dict[str, List[float]] = {}
    frames_evaluated = 0
    for entry in labels.get("frames", []):
        fi = int(entry["frame_index"])
        if fi not in f_map:
            continue
        bx1, by1, bx2, by2 = entry["bbox_xyxy"]
        scale = max(1.0, float(bx2 - bx1), float(by2 - by1))
        pred_kpts = f_map[fi]["keypoints_2d"]
        matched_any = False
        for kn, gt_xy in entry["keypoints_px"].items():
            if kn not in pred_kpts or gt_xy is None:
                continue
            matched_any = True
            err_px = math.hypot(pred_kpts[kn]["x_px"] - gt_xy[0], pred_kpts[kn]["y_px"] - gt_xy[1])
            err = err_px / scale
            hits_10.append(err <= 0.10)
            hits_05.append(err <= 0.05)
            norm_errs.append(err)
            px_errs.append(err_px)
            per_kp_norm.setdefault(kn, []).append(err)
            per_kp_px.setdefault(kn, []).append(err_px)
        if matched_any:
            frames_evaluated += 1
            scales_px.append(scale)

    def _allowed_stats(mult: float) -> Optional[Dict[str, Any]]:
        if not scales_px:
            return None
        vals = [s * mult for s in scales_px]
        return {
            "formula": f"{mult:.2f} * max(bbox_width, bbox_height)",
            "min_px": round(float(np.min(vals)), 2),
            "median_px": round(float(np.median(vals)), 2),
            "mean_px": round(float(np.mean(vals)), 2),
            "max_px": round(float(np.max(vals)), 2),
        }

    return {
        "ran": bool(norm_errs),
        "labels_file": str(labels_path),
        "annotator": labels.get("annotator", "unspecified"),
        "provenance_note": labels.get("provenance_note", labels.get("note", "")),
        "frames_evaluated": frames_evaluated,
        "samples": len(norm_errs),
        "pck_0_10": round(float(np.mean(hits_10)), 4) if hits_10 else None,
        "pck_0_05": round(float(np.mean(hits_05)), 4) if hits_05 else None,
        "pck_0_10_allowed_px": _allowed_stats(0.10),
        "pck_0_05_allowed_px": _allowed_stats(0.05),
        "nme": round(float(np.mean(norm_errs)), 4) if norm_errs else None,
        "mean_err_px": round(float(np.mean(px_errs)), 2) if px_errs else None,
        "median_err_px": round(float(np.median(px_errs)), 2) if px_errs else None,
        "per_keypoint_samples": {k: len(v) for k, v in sorted(per_kp_norm.items())},
        "per_keypoint_mean_px": {k: round(float(np.mean(v)), 2) for k, v in sorted(per_kp_px.items())},
        "per_keypoint_nme": {k: round(float(np.mean(v)), 4) for k, v in sorted(per_kp_norm.items())},
        "per_keypoint_pck_0_10": {k: round(float(np.mean([e <= 0.10 for e in v])), 4) for k, v in sorted(per_kp_norm.items())},
        "per_keypoint_pck_0_05": {k: round(float(np.mean([e <= 0.05 for e in v])), 4) for k, v in sorted(per_kp_norm.items())},
    }


def run_clip(clip_path: Path, out_root: Path, label: str, max_frames: int, license_str: str, source_str: str, initial_box: Optional[str] = None, labels_path: Optional[Path] = None, reuse_existing: bool = False) -> Dict[str, Any]:
    clip_dir = (out_root / label).resolve()
    clip_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    reuse = bool(reuse_existing and (clip_dir / "learned_pose_2d.json").exists() and next(iter(clip_dir.glob("reconstruction_*.glb")), None) and next(iter(clip_dir.glob("*.fbx")), None))
    if not reuse:
        for stale in clip_dir.iterdir():
            if stale.is_file():
                stale.unlink(missing_ok=True)
        cmd = [
            sys.executable, str(PROJECT_ROOT / "main.py"), "creature-workflow",
            str(clip_path), "--morphology", "avian",
            "--max-frames", str(max_frames),
            "--fps", "15",
            "--output-dir", str(clip_dir),
        ]
        if initial_box:
            cmd.extend(["--initial-box", initial_box])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return {"clip": label, "status": "FAIL", "returncode": proc.returncode, "stderr": proc.stderr[-800:], "stdout": proc.stdout[-800:]}
    wall = round(time.time() - t0, 2)

    pose_p = clip_dir / "learned_pose_2d.json"
    mq_p = clip_dir / "motion_quality_report.json"
    cl_p = clip_dir / "confidence_and_limitations_report.json"
    pose_doc = json.loads(pose_p.read_text(encoding="utf-8")) if pose_p.exists() else {}
    mq = json.loads(mq_p.read_text(encoding="utf-8")) if mq_p.exists() else {}
    cl = json.loads(cl_p.read_text(encoding="utf-8")) if cl_p.exists() else {}

    gltf_p = next(iter(clip_dir.glob("reconstruction_*.gltf")), None)
    glb_p = next(iter(clip_dir.glob("reconstruction_*.glb")), None)
    blend_p = next(iter(clip_dir.glob("reconstruction_*.blend")), None)
    fbx_p = next(iter(clip_dir.glob("*.fbx")), None)

    gltf_val = _run_khronos(gltf_p) if gltf_p else {"ran": False}
    glb_val = _run_khronos(glb_p) if glb_p else {"ran": False}
    blend_audit = _audit_blender_asset(blend_p, is_fbx=False) if blend_p else {"ran": False}
    fbx_audit = _audit_blender_asset(fbx_p, is_fbx=True) if fbx_p else {"ran": False}

    kine_metrics: Dict[str, Any] = {}
    corr_2d_3d: Dict[str, Optional[float]] = {}
    preview_info: Dict[str, Any] = {"ok": False}
    if glb_p and pose_doc.get("frames"):
        j_names, j_pos, extra = _eval_glb_world_joints(glb_p, max_frames)
        kine_metrics = _compute_foot_sliding_and_bone_cv(j_names, j_pos, extra["parent_of"], extra["joint_nodes"])
        nm_i = {n: i for i, n in enumerate(j_names)}
        f_sub = pose_doc["frames"][: len(j_pos)]
        head_2d_y = np.array([fr["keypoints_2d"]["crown"]["y_norm"] for fr in f_sub], dtype=np.float32)
        back_2d_x = np.array([fr["keypoints_2d"]["back"]["x_norm"] for fr in f_sub], dtype=np.float32)
        lf_2d_x = np.array([fr["keypoints_2d"]["left_leg"]["x_norm"] for fr in f_sub], dtype=np.float32)
        rf_2d_x = np.array([fr["keypoints_2d"]["right_leg"]["x_norm"] for fr in f_sub], dtype=np.float32)
        if "Head" in nm_i:
            corr_2d_3d["head_y_vs_neg_2d_crown_y_r"] = _safe_corr(-head_2d_y, j_pos[:, nm_i["Head"], 1])
        if "Hips" in nm_i:
            corr_2d_3d["hips_x_vs_2d_back_x_r"] = _safe_corr(back_2d_x, j_pos[:, nm_i["Hips"], 0])
        if "LeftFoot" in nm_i:
            corr_2d_3d["left_foot_z_vs_2d_leg_x_abs_r"] = abs(_safe_corr(lf_2d_x - back_2d_x, j_pos[:, nm_i["LeftFoot"], 2]) or 0.0) if _safe_corr(lf_2d_x - back_2d_x, j_pos[:, nm_i["LeftFoot"], 2]) is not None else None
        if "RightFoot" in nm_i:
            corr_2d_3d["right_foot_z_vs_2d_leg_x_abs_r"] = abs(_safe_corr(rf_2d_x - back_2d_x, j_pos[:, nm_i["RightFoot"], 2]) or 0.0) if _safe_corr(rf_2d_x - back_2d_x, j_pos[:, nm_i["RightFoot"], 2]) is not None else None

        preview_info = _render_three_panel_preview(
            clip_path,
            pose_doc,
            glb_p,
            clip_dir / "three_panel_source_2d_3d.mp4",
            clip_dir / "contact_sheet_three_panel.png",
            label=label,
            max_frames=max_frames,
        )

    causal = _compute_real_clip_causal_checks(pose_doc) if pose_doc.get("frames") else {"ran": False}
    hand_gt = evaluate_hand_labels(pose_doc, labels_path) if (labels_path and labels_path.exists() and pose_doc) else {"ran": False, "note": "No independent hand-labelled frames provided for this public clip."}

    roms = mq.get("per_joint_max_rotation_deg", {})
    return {
        "clip": label,
        "status": "PASS" if (blend_p and fbx_p and glb_p and gltf_val.get("errors", -1) == 0 and glb_val.get("errors", -1) == 0 and causal.get("still_frame_pass", False) and causal.get("reversed_pass", False)) else "PARTIAL",
        "license": license_str,
        "source": source_str,
        "input_sha256": compute_file_sha256(clip_path),
        "wall_seconds": wall,
        "motion_mode": cl.get("motion_mode"),
        "posture_mode": mq.get("detected_posture_mode"),
        "detector_hit_rate": mq.get("detector_hit_rate"),
        "bbox_sources": mq.get("bbox_sources"),
        "mean_2d_confidence": mq.get("mean_2d_keypoint_confidence"),
        "median_bill_confidence": mq.get("median_bill_confidence"),
        "temporal_2d_jitter_pct": mq.get("temporal_2d_jitter_pct_frame"),
        "inferred_held_frame_counts": cl.get("inferred_held_frame_counts"),
        "occluded_or_inferred": cl.get("occluded_far_side_joints", []),
        "leg_max_rom_deg": round(max([roms.get(j, 0.0) for j in ("LeftThigh", "LeftKnee", "LeftAnkle", "RightThigh", "RightKnee", "RightAnkle")] or [0.0]), 2),
        "wing_max_rom_deg": round(max([roms.get(j, 0.0) for j in ("LeftWing_Base", "LeftWing_Mid", "RightWing_Base", "RightWing_Mid")] or [0.0]), 2),
        "head_max_rom_deg": round(max([roms.get(j, 0.0) for j in ("Neck", "Head")] or [0.0]), 2),
        "kinematics": kine_metrics,
        "pipeline_2d_to_3d_consistency_r": corr_2d_3d,
        "pipeline_consistency_disclaimer": "Measures agreement between 2D detections and lifted 3D rig (NOT independent human-labelled GT).",
        "causal_invariance_checks": causal,
        "independent_hand_labels": hand_gt,
        "khronos_gltf": gltf_val,
        "khronos_glb": glb_val,
        "blender_blend_audit": blend_audit,
        "blender_fbx_audit": fbx_audit,
        "exports": {
            "blend": str(blend_p.resolve().relative_to(PROJECT_ROOT.resolve())) if blend_p else None,
            "fbx": str(fbx_p.resolve().relative_to(PROJECT_ROOT.resolve())) if fbx_p else None,
            "gltf": str(gltf_p.resolve().relative_to(PROJECT_ROOT.resolve())) if gltf_p else None,
            "glb": str(glb_p.resolve().relative_to(PROJECT_ROOT.resolve())) if glb_p else None,
        },
        "preview": {
            **preview_info,
            "single_bird_crop_mp4": str(clip_dir / "single_bird_crop.mp4") if (clip_dir / "single_bird_crop.mp4").exists() else None,
        },
    }


def _parse_kv_map(raw: Optional[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not raw:
        return out
    for part in raw.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "m1_avian_causal_eval"))
    ap.add_argument("--max-frames", type=int, default=45)
    ap.add_argument("--clips", default="real_rooster_clear,real_chicken_kanagawa_2025,real_hen_and_chicks,real_rooster_walking,real_cock_and_hens_yard")
    ap.add_argument("--labels", default=None, help="Single labels JSON path (when running one clip).")
    ap.add_argument("--labels-map", default=None, help="Semicolon-separated clip=path map.")
    ap.add_argument("--initial-box-map", default=None, help="Semicolon-separated clip=x1,y1,x2,y2 map.")
    ap.add_argument("--reuse-existing", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((PROJECT_ROOT / "data" / "real_creatures" / "avian_m1" / "manifest.json").read_text(encoding="utf-8"))
    by_name = {e["name"]: e for e in manifest}
    wanted = [c.strip() for c in args.clips.split(",") if c.strip()]
    lbl_map = _parse_kv_map(args.labels_map)
    box_map = _parse_kv_map(args.initial_box_map)

    results = []
    for name in wanted:
        entry = by_name.get(name)
        if not entry:
            print(f"[SKIP] Unknown clip: {name}")
            continue
        cp = PROJECT_ROOT / "data" / "real_creatures" / "avian_m1" / entry["file"]
        mf = 90 if name == "real_chicken_kanagawa_2025" and args.max_frames >= 90 else (60 if name == "real_chicken_kanagawa_2025" and args.max_frames < 90 else args.max_frames)
        lp_str = lbl_map.get(name) or args.labels
        lp = Path(lp_str) if lp_str else None
        if lp is None:
            auto_lp = PROJECT_ROOT / "data" / "real_creatures" / "avian_m1" / f"{name}_grid_labels.json"
            if auto_lp.exists():
                lp = auto_lp
        ibox = box_map.get(name)
        print(f"\n=== Causal Eval: {name} (max_frames={mf}, initial_box={ibox}, labels={lp.name if lp else None}) ===", flush=True)
        res = run_clip(cp, out_root, name, mf, entry["license"], entry["source"], initial_box=ibox, labels_path=lp, reuse_existing=args.reuse_existing)
        print(json.dumps({
            "clip": res["clip"],
            "status": res["status"],
            "bbox_sources": res.get("bbox_sources"),
            "bill_conf_med": res.get("median_bill_confidence"),
            "still_pass": res.get("causal_invariance_checks", {}).get("still_frame_pass"),
            "rev_pass": res.get("causal_invariance_checks", {}).get("reversed_pass"),
            "head_r": res.get("pipeline_2d_to_3d_consistency_r", {}).get("head_y_vs_neg_2d_crown_y_r"),
            "slide_cm": res.get("kinematics", {}).get("stance_foot_sliding_cm_per_frame"),
            "label_pck10": res.get("independent_hand_labels", {}).get("pck_0_10"),
            "label_err_px": res.get("independent_hand_labels", {}).get("mean_err_px"),
            "fbx_tex": res.get("blender_fbx_audit", {}).get("has_image_texture"),
        }), flush=True)
        results.append(res)

    rep = {
        "benchmark": "M1 Avian No-Sine Causal & Tracking Evaluation",
        "motion_mode": "measured_video_only_no_sine_generation",
        "clips_evaluated": len(results),
        "clips_passed": sum(1 for r in results if r["status"] == "PASS"),
        "results": results,
    }
    rep_p = out_root / "m1_avian_causal_report.json"
    rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {rep_p}", flush=True)


if __name__ == "__main__":
    main()
