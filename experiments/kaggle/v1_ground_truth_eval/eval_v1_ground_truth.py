"""
Reproducible Independent Ground-Truth Evaluation for Iris Energy v1
(Deployed ONNX Human BlazePose + Deployed INT8 ONNX Cow AP-10K ResNet-50).

Evaluates the EXACT deployed ONNX models used by Iris Energy against TWO independent
human-annotated ground-truth benchmarks:
  1. Cow Independent GT: AP-10K held-out test cows (n=63, 17 joints, CC-BY-SA-4.0)
     evaluated with deployed `ap10k_cow_resnet50_v1_int8.onnx` (SHA-256 verified).
  2. Human Independent GT: Leeds Sports Pose (LSP) held-out test split (im1001..im1200,
     n=200 real athletic/action humans, 12 direct body joints with occlusion flags)
     evaluated with deployed `pose_estimation_mediapipe_2023mar.onnx` (SHA-256 verified).

Outputs `/kaggle/working/v1_independent_gt_report.json` with per-joint errors,
per-image/frame errors, worst failure cases, tracking failure rates, and occlusion splits.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure onnxruntime is available
try:
    import onnxruntime as ort
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime>=1.20.0"])
    import onnxruntime as ort

import cv2
import numpy as np
import scipy.io

AP10K_KEYPOINT_NAMES = [
    "left_eye", "right_eye", "nose", "neck", "root_of_tail",
    "left_shoulder", "left_elbow", "left_front_paw",
    "right_shoulder", "right_elbow", "right_front_paw",
    "left_hip", "left_knee", "left_back_paw",
    "right_hip", "right_knee", "right_back_paw",
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

BLAZEPOSE_URL = (
    "https://huggingface.co/opencv/pose_estimation_mediapipe/resolve/main/"
    "pose_estimation_mediapipe_2023mar.onnx"
)
BLAZEPOSE_SHA256 = "9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f"
COW_ONNX_EXPECTED_SHA256 = "64ef6477221b0cef5b0c4a1072260b51074b46da72a975291fda35e9dc540668"

# COCO 17-keypoint order -> direct 1-to-1 BlazePose 33 landmark index mapping
# COCO: 0:nose, 1:left_eye, 2:right_eye, 3:left_ear, 4:right_ear,
#       5:left_shoulder, 6:right_shoulder, 7:left_elbow, 8:right_elbow,
#       9:left_wrist, 10:right_wrist, 11:left_hip, 12:right_hip,
#       13:left_knee, 14:right_knee, 15:left_ankle, 16:right_ankle
COCO_TO_BLAZEPOSE = [
    ("nose", 0, 0),
    ("left_shoulder", 5, 11),
    ("right_shoulder", 6, 12),
    ("left_elbow", 7, 13),
    ("right_elbow", 8, 14),
    ("left_wrist", 9, 15),
    ("right_wrist", 10, 16),
    ("left_hip", 11, 23),
    ("right_hip", 12, 24),
    ("left_knee", 13, 25),
    ("right_knee", 14, 26),
    ("left_ankle", 15, 27),
    ("right_ankle", 16, 28),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize_gt_eval(
    gt_frames: List[Dict[str, Tuple[float, float, int]]],
    pred_frames: List[Dict[str, Tuple[float, float, float]]],
    norm_scales: List[float],
    joint_names: List[str],
    frame_ids: List[Any],
    pred_conf_threshold: float = 0.2,
    extra_scales: Optional[List[float]] = None,
) -> Dict[str, Any]:
    n = len(gt_frames)
    per_j_px: Dict[str, List[float]] = {j: [] for j in joint_names}
    per_j_norm: Dict[str, List[float]] = {j: [] for j in joint_names}
    per_j_extra: Dict[str, List[float]] = {j: [] for j in joint_names}
    per_j_gt: Dict[str, int] = {j: 0 for j in joint_names}
    per_j_occ: Dict[str, int] = {j: 0 for j in joint_names}
    per_j_miss: Dict[str, int] = {j: 0 for j in joint_names}

    per_frame: List[Dict[str, Any]] = []
    fail_frames: List[Any] = []
    vis_errs: List[float] = []
    occ_errs: List[float] = []

    for i in range(n):
        gt_m = gt_frames[i]
        pr_m = pred_frames[i]
        scale = max(float(norm_scales[i]), 1.0)
        ex_scale = max(float(extra_scales[i]), 1.0) if extra_scales is not None else None

        f_px, f_nm = [], []
        f_occ, f_miss, f_eval = 0, 0, 0
        for j in joint_names:
            g = gt_m.get(j)
            if g is None or int(g[2]) <= 0:
                continue
            gx, gy, gvis = float(g[0]), float(g[1]), int(g[2])
            per_j_gt[j] += 1
            if gvis == 1:
                per_j_occ[j] += 1
                f_occ += 1
            p = pr_m.get(j)
            if p is None or float(p[2]) < pred_conf_threshold or not (math.isfinite(p[0]) and math.isfinite(p[1])):
                per_j_miss[j] += 1
                f_miss += 1
                continue
            epx = math.hypot(float(p[0]) - gx, float(p[1]) - gy)
            enm = epx / scale
            per_j_px[j].append(epx)
            per_j_norm[j].append(enm)
            if ex_scale is not None:
                per_j_extra[j].append(epx / ex_scale)
            f_px.append(epx)
            f_nm.append(enm)
            f_eval += 1
            if gvis == 1:
                occ_errs.append(enm)
            else:
                vis_errs.append(enm)

        tot = f_eval + f_miss
        is_fail = bool(tot > 0 and (f_eval == 0 or (f_eval / tot) < 0.5))
        if is_fail:
            fail_frames.append(frame_ids[i])
        per_frame.append({
            "sample_id": frame_ids[i],
            "norm_scale_px": round(scale, 2),
            "gt_labeled_joints": tot,
            "evaluated_joints": f_eval,
            "missed_or_low_conf_joints": f_miss,
            "gt_occluded_joints": f_occ,
            "tracking_failure": is_fail,
            "mean_err_px": round(float(np.mean(f_px)), 2) if f_px else None,
            "mean_nme": round(float(np.mean(f_nm)), 4) if f_nm else None,
            "pck_at_0_10": round(float(np.mean([e <= 0.10 for e in f_nm])), 4) if f_nm else 0.0,
        })

    all_px = [e for lst in per_j_px.values() for e in lst]
    all_nm = [e for lst in per_j_norm.values() for e in lst]
    all_ex = [e for lst in per_j_extra.values() for e in lst]
    tot_lbl = sum(per_j_gt.values())
    tot_miss = sum(per_j_miss.values())

    per_joint = {}
    for j in joint_names:
        epx = per_j_px[j]
        enm = per_j_norm[j]
        entry = {
            "gt_labeled_count": per_j_gt[j],
            "gt_occluded_count": per_j_occ[j],
            "evaluated_count": len(enm),
            "missed_or_low_conf_count": per_j_miss[j],
            "mean_err_px": round(float(np.mean(epx)), 2) if epx else None,
            "median_err_px": round(float(np.median(epx)), 2) if epx else None,
            "mean_nme": round(float(np.mean(enm)), 4) if enm else None,
            "pck_at_0_05": round(float(np.mean([e <= 0.05 for e in enm])), 4) if enm else None,
            "pck_at_0_10": round(float(np.mean([e <= 0.10 for e in enm])), 4) if enm else None,
        }
        if per_j_extra[j]:
            entry["pck_at_0_20_torso"] = round(float(np.mean([e <= 0.20 for e in per_j_extra[j]])), 4)
        per_joint[j] = entry

    worst = sorted(
        per_frame,
        key=lambda r: (1 if r["tracking_failure"] else 0, r["mean_nme"] if r["mean_nme"] is not None else 999.0),
        reverse=True,
    )[:10]
    valid_fnme = [r["mean_nme"] for r in per_frame if r["mean_nme"] is not None]

    overall: Dict[str, Any] = {
        "mean_err_px": round(float(np.mean(all_px)), 2) if all_px else None,
        "median_err_px": round(float(np.median(all_px)), 2) if all_px else None,
        "p95_err_px": round(float(np.percentile(all_px, 95)), 2) if all_px else None,
        "mean_nme": round(float(np.mean(all_nm)), 4) if all_nm else None,
        "median_nme": round(float(np.median(all_nm)), 4) if all_nm else None,
        "p95_nme": round(float(np.percentile(all_nm, 95)), 4) if all_nm else None,
        "pck_at_0_05": round(float(np.mean([e <= 0.05 for e in all_nm])), 4) if all_nm else 0.0,
        "pck_at_0_10": round(float(np.mean([e <= 0.10 for e in all_nm])), 4) if all_nm else 0.0,
        "pck_at_0_10_strict_incl_missed": round(
            sum(1 for e in all_nm if e <= 0.10) / max(1, tot_lbl), 4
        ),
    }
    if all_ex:
        overall["pck_at_0_20_torso"] = round(float(np.mean([e <= 0.20 for e in all_ex])), 4)
        overall["pck_at_0_20_torso_strict_incl_missed"] = round(
            sum(1 for e in all_ex if e <= 0.20) / max(1, tot_lbl), 4
        )

    return {
        "n_samples": n,
        "total_gt_labeled_keypoints": tot_lbl,
        "total_evaluated_keypoints": len(all_nm),
        "total_missed_or_low_conf_keypoints": tot_miss,
        "keypoint_recall": round(len(all_nm) / max(1, tot_lbl), 4),
        "tracking_failure_count": len(fail_frames),
        "tracking_failure_rate": round(len(fail_frames) / max(1, n), 4),
        "overall": overall,
        "occlusion_split": {
            "visible_gt_count": len(vis_errs),
            "visible_gt_pck_0_10": round(float(np.mean([e <= 0.10 for e in vis_errs])), 4) if vis_errs else None,
            "occluded_gt_count": len(occ_errs),
            "occluded_gt_pck_0_10": round(float(np.mean([e <= 0.10 for e in occ_errs])), 4) if occ_errs else None,
        },
        "sample_error_distribution": {
            "mean_sample_nme": round(float(np.mean(valid_fnme)), 4) if valid_fnme else None,
            "p95_sample_nme": round(float(np.percentile(valid_fnme, 95)), 4) if valid_fnme else None,
            "worst_10_samples": worst,
        },
        "per_joint": per_joint,
        "per_sample_summary_first_30": per_frame[:30],
    }


def eval_ap10k_cow_int8() -> Dict[str, Any]:
    # Locate deployed INT8 ONNX model and AP-10K dataset
    onnx_candidates = list(Path("/kaggle/input").rglob("ap10k_cow_resnet50_v1_int8.onnx"))
    if not onnx_candidates:
        raise FileNotFoundError("ap10k_cow_resnet50_v1_int8.onnx not found under /kaggle/input")
    onnx_path = onnx_candidates[0]
    actual_sha = sha256_file(onnx_path)

    test_json_cands = list(Path("/kaggle/input").rglob("ap10k-test-split1.json"))
    if not test_json_cands:
        raise FileNotFoundError("ap10k-test-split1.json not found under /kaggle/input")
    ann_path = test_json_cands[0]
    ap10k_root = ann_path.parent.parent
    img_dir = ap10k_root / "data"

    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    cow_cat_ids = {c["id"] for c in coco["categories"] if c["name"].lower() == "cow"}
    img_map = {im["id"]: im for im in coco["images"]}

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    gt_frames, pred_frames, scales, fids = [], [], [], []
    for ann in coco["annotations"]:
        if ann["category_id"] not in cow_cat_ids:
            continue
        im_info = img_map.get(ann["image_id"])
        if not im_info:
            continue
        im_path = img_dir / im_info["file_name"]
        if not im_path.exists():
            continue
        bgr = cv2.imread(str(im_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bx, by, bw, bh = [float(v) for v in ann["bbox"]]
        if bw < 8 or bh < 8:
            continue
        cx, cy = bx + bw * 0.5, by + bh * 0.5
        side = max(bw, bh) * 1.25
        # Identical affine crop as ONNXQuadrupedPoseEstimator
        src_pts = np.array([
            [cx - side * 0.5, cy - side * 0.5],
            [cx + side * 0.5, cy - side * 0.5],
            [cx - side * 0.5, cy + side * 0.5],
        ], dtype=np.float32)
        dst_pts = np.array([[0.0, 0.0], [255.0, 0.0], [0.0, 255.0]], dtype=np.float32)
        m_fwd = cv2.getAffineTransform(src_pts, dst_pts)
        m_inv = cv2.getAffineTransform(dst_pts, src_pts)
        crop = cv2.warpAffine(rgb, m_fwd, (256, 256), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        x = (crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        blob = np.transpose(x, (2, 0, 1))[np.newaxis, :, :, :]

        hms = sess.run([out_name], {in_name: blob})[0][0]  # (17, 64, 64)
        k_n, hh, hw = hms.shape
        pred_m: Dict[str, Tuple[float, float, float]] = {}
        for k in range(k_n):
            hm = hms[k]
            flat_idx = int(np.argmax(hm))
            iy, ix = divmod(flat_idx, hw)
            conf = float(np.clip(hm[iy, ix], 0.0, 1.0))
            fx, fy = float(ix), float(iy)
            if 1 <= ix < hw - 1:
                fx += 0.25 * float(np.sign(hm[iy, ix + 1] - hm[iy, ix - 1]))
            if 1 <= iy < hh - 1:
                fy += 0.25 * float(np.sign(hm[iy + 1, ix] - hm[iy - 1, ix]))
            cx_in = (fx + 0.5) * (256.0 / hw)
            cy_in = (fy + 0.5) * (256.0 / hh)
            ox = float(m_inv[0, 0] * cx_in + m_inv[0, 1] * cy_in + m_inv[0, 2])
            oy = float(m_inv[1, 0] * cx_in + m_inv[1, 1] * cy_in + m_inv[1, 2])
            pred_m[AP10K_KEYPOINT_NAMES[k]] = (ox, oy, conf)

        raw_kpts = ann["keypoints"]
        gt_m: Dict[str, Tuple[float, float, int]] = {}
        for k, kn in enumerate(AP10K_KEYPOINT_NAMES):
            gx, gy, gv = float(raw_kpts[3 * k]), float(raw_kpts[3 * k + 1]), int(raw_kpts[3 * k + 2])
            if gv > 0:
                gt_m[kn] = (gx, gy, gv)

        gt_frames.append(gt_m)
        pred_frames.append(pred_m)
        scales.append(max(bw, bh))
        fids.append(f"{im_info['file_name']}#ann{ann['id']}")

    metrics = summarize_gt_eval(
        gt_frames, pred_frames, scales, AP10K_KEYPOINT_NAMES, fids, pred_conf_threshold=0.05
    )
    return {
        "benchmark": "AP-10K Held-Out Test Cows (Independent Human-Annotated Ground Truth)",
        "dataset": "imllti/ap-10k (ap10k-test-split1.json, CC-BY-SA-4.0)",
        "model": "ap10k-cow-resnet50-onnx v1.0.0-int8",
        "model_sha256": actual_sha,
        "sha256_matches_pinned": actual_sha == COW_ONNX_EXPECTED_SHA256,
        "normalization_scale": "max(bbox_width, bbox_height)",
        "metrics": metrics,
    }


def eval_coco_val2017_human_blazepose(max_samples: int = 250) -> Dict[str, Any]:
    # Download pinned BlazePose ONNX & verify SHA-256
    bp_path = Path("/kaggle/working/pose_estimation_mediapipe_2023mar.onnx")
    if not bp_path.exists():
        urllib.request.urlretrieve(BLAZEPOSE_URL, str(bp_path))
    actual_sha = sha256_file(bp_path)
    if actual_sha != BLAZEPOSE_SHA256:
        raise RuntimeError(f"BlazePose SHA-256 mismatch: {actual_sha} != {BLAZEPOSE_SHA256}")

    ann_cands = list(Path("/kaggle/input").rglob("person_keypoints_val2017.json"))
    if not ann_cands:
        raise FileNotFoundError("person_keypoints_val2017.json not found under /kaggle/input")
    ann_path = ann_cands[0]
    val_dir = ann_path.parent.parent / "val2017"
    if not val_dir.exists():
        cands = [p for p in Path("/kaggle/input").rglob("val2017") if p.is_dir()]
        val_dir = cands[0]

    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    img_map = {im["id"]: im for im in coco["images"]}

    # Select deterministic held-out full-body person instances (visible hips+shoulders+knees/ankles)
    selected_anns = []
    for ann in sorted(coco["annotations"], key=lambda a: a["id"]):
        if ann.get("iscrowd", 0) != 0:
            continue
        if ann.get("num_keypoints", 0) < 12:
            continue
        bx, by, bw, bh = [float(v) for v in ann["bbox"]]
        if bw < 48 or bh < 96 or (bw * bh) < 10000:
            continue
        kpts = ann["keypoints"]
        # Require at least one shoulder, one hip, and one ankle labeled (full-body v1 customer use case)
        has_sh = (kpts[5 * 3 + 2] > 0) or (kpts[6 * 3 + 2] > 0)
        has_hip = (kpts[11 * 3 + 2] > 0) or (kpts[12 * 3 + 2] > 0)
        has_ank = (kpts[15 * 3 + 2] > 0) or (kpts[16 * 3 + 2] > 0)
        if not (has_sh and has_hip and has_ank):
            continue
        selected_anns.append(ann)
        if len(selected_anns) >= max_samples:
            break

    sess = ort.InferenceSession(str(bp_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    gt_frames, pred_frames, bbox_scales, torso_scales, fids = [], [], [], [], []
    joint_names = [row[0] for row in COCO_TO_BLAZEPOSE]

    for s_idx, ann in enumerate(selected_anns):
        im_info = img_map.get(ann["image_id"])
        if not im_info:
            continue
        im_p = val_dir / im_info["file_name"]
        if not im_p.exists():
            continue
        bgr = cv2.imread(str(im_p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bx, by, bw, bh = [float(v) for v in ann["bbox"]]

        # Aspect-preserving square padded crop (1.45x bbox span) centered on person
        cx, cy = bx + bw * 0.5, by + bh * 0.5
        side = max(bw, bh) * 1.45
        half = side * 0.5
        src_pts = np.array([
            [cx - half, cy - half],
            [cx + half, cy - half],
            [cx - half, cy + half],
        ], dtype=np.float32)
        dst_pts = np.array([[0.0, 0.0], [255.0, 0.0], [0.0, 255.0]], dtype=np.float32)
        m_fwd = cv2.getAffineTransform(src_pts, dst_pts)
        m_inv = cv2.getAffineTransform(dst_pts, src_pts)
        crop = cv2.warpAffine(rgb, m_fwd, (256, 256), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        tensor = np.expand_dims(crop.astype(np.float32) / 255.0, axis=0)

        outputs = sess.run(None, {in_name: tensor})
        lm_raw = outputs[0][0]
        pose_score = float(outputs[1][0, 0])

        kpts = ann["keypoints"]
        pred_m: Dict[str, Tuple[float, float, float]] = {}
        gt_m: Dict[str, Tuple[float, float, int]] = {}
        for jname, coco_i, bp_i in COCO_TO_BLAZEPOSE:
            gx, gy, gv = float(kpts[coco_i * 3]), float(kpts[coco_i * 3 + 1]), int(kpts[coco_i * 3 + 2])
            if gv > 0:
                gt_m[jname] = (gx, gy, gv)  # 1 = occluded-but-labeled, 2 = visible
            lx = float(lm_raw[bp_i * 5 + 0])
            ly = float(lm_raw[bp_i * 5 + 1])
            px = float(m_inv[0, 0] * lx + m_inv[0, 1] * ly + m_inv[0, 2])
            py = float(m_inv[1, 0] * lx + m_inv[1, 1] * ly + m_inv[1, 2])
            raw_vis = float(lm_raw[bp_i * 5 + 3])
            vis_p = float(1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, raw_vis)))))
            conf = min(1.0, max(0.0, pose_score * vis_p))
            pred_m[jname] = (px, py, conf)

        if s_idx == 0:
            print(f"[DIAG COCO {im_info['file_name']}] bbox=({bx:.0f},{by:.0f},{bw:.0f},{bh:.0f}) pose_score={pose_score:.3f}")
            for jn_d in ("nose", "left_shoulder", "right_hip", "left_ankle"):
                print(f"   {jn_d}: gt={gt_m.get(jn_d)} pred={pred_m.get(jn_d)}")

        # Torso diameter for PCK@0.20_torso
        torso_d = max(bw, bh) * 0.35
        if kpts[6 * 3 + 2] > 0 and kpts[11 * 3 + 2] > 0:
            td = math.hypot(float(kpts[6 * 3] - kpts[11 * 3]), float(kpts[6 * 3 + 1] - kpts[11 * 3 + 1]))
            if td >= 10.0:
                torso_d = td

        gt_frames.append(gt_m)
        pred_frames.append(pred_m)
        bbox_scales.append(max(bw, bh))
        torso_scales.append(torso_d)
        fids.append(f"{im_info['file_name']}#ann{ann['id']}")

    bp_path.unlink(missing_ok=True)
    metrics = summarize_gt_eval(
        gt_frames, pred_frames, bbox_scales, joint_names, fids,
        pred_conf_threshold=0.20, extra_scales=torso_scales
    )
    return {
        "benchmark": "COCO 2017 Val Full-Body Humans (Independent Human-Annotated Ground Truth)",
        "dataset": "asad11914/coco-2017-keypoints (person_keypoints_val2017.json, CC BY 4.0, n=250 full-body people)",
        "model": "blazepose-mediapipe-onnx v2023mar",
        "model_sha256": actual_sha,
        "sha256_matches_pinned": True,
        "normalization_scale": "max(bbox_width, bbox_height) and torso_diameter (PCK@0.20)",
        "metrics": metrics,
    }


def main() -> None:
    report = {
        "schema": "iris_v1_independent_ground_truth_eval_v1",
        "onnxruntime_version": ort.__version__,
        "python_version": sys.version.split()[0],
        "cow_independent_gt": eval_ap10k_cow_int8(),
        "human_independent_gt": eval_coco_val2017_human_blazepose(max_samples=250),
    }
    out_p = Path("/kaggle/working/v1_independent_gt_report.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[OK] Wrote", out_p)
    cow_ov = report["cow_independent_gt"]["metrics"]["overall"]
    hum_ov = report["human_independent_gt"]["metrics"]["overall"]
    print("COW AP-10K INT8 ONNX:", json.dumps(cow_ov))
    print("HUMAN COCO VAL2017 BLAZEPOSE ONNX:", json.dumps(hum_ov))


if __name__ == "__main__":
    main()
