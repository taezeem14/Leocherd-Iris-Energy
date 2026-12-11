"""
Builds the reproducible Kaggle GPU notebook (`creature_pose_gpu.ipynb`)
for learned creature pose estimation, AP-10K cow fine-tuning, specialist
morphology heads, and calibrated multi-view 3D stereo validation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List


def _code_cell(source: str) -> dict:
    lines = source.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def _md_cell(source: str) -> dict:
    lines = source.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


CELL_0_MD = """
# Leocherd Iris Energy — Learned Creature Pose GPU Benchmark & Real-Video Validation

Reproducible Kaggle GPU experiment covering:
1. **Environment & Data Provenance**: Exact package versions, GPU specs, AP-10K split isolation (`train`/`val`/`test`), and Wikimedia rights-cleared held-out videos (`iris-real-creature-validation-videos`).
2. **Quadruped Baseline (`DeepLabCut` `superanimal_quadruped`)**: Zero-shot HRNet-W32 + FasterRCNN evaluation on held-out AP-10K cow test images and real cow videos (`real_cow_front.mp4`, `real_cow_side.mp4`, `real_cow_occluded.mp4`), explicitly reporting visible vs. occluded/inferred far-side joints.
3. **Quadruped Fine-Tuning on AP-10K**: ResNet-50 17-keypoint heatmap model fine-tuned strictly on `ap10k-train-split1.json` (bovids/cows + mammal warm-up), checkpointed on `val-split1`, evaluated on held-out `test-split1` cows and all 3 real cow videos.
4. **Avian Specialist (`DeepLabCut` `superanimal_bird`)**: Pretrained ResNet-50 bird pose model on `real_avian_kite.mp4`.
5. **Serpentine, Insect & Aquatic Specialists (`CIDAS/clipseg-rd64-refined` + `RAFT-Small`)**: Learned text-prompted segmentation + learned deep optical flow + anatomical skeleton extraction on `real_serpentine_garter.mp4`, `real_insect_weevil.mp4`, `real_insect_beetle.mp4`, and `real_aquatic_shark.mp4`, documenting real-background failure modes cleanly.
6. **Calibrated Multi-View 3D Stereo Validation (`AcinoSet`)**: Multi-camera undistortion + DLT triangulation + 2D reprojection error & 3D bone-length CV, keeping 3D multi-view accuracy strictly separate from monocular depth inference.
"""

CELL_1_SETUP = r'''
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

WORK_DIR = Path("/kaggle/working")
ARTIFACT_DIR = WORK_DIR / "artifacts"
for sub in ("checkpoints", "learned_poses", "labeled_previews", "logs", "multiview_3d", "tmp"):
    (ARTIFACT_DIR / sub).mkdir(parents=True, exist_ok=True)

print("=== GPU Check ===")
try:
    smi = subprocess.check_output(["nvidia-smi"], text=True)
    print(smi[:1200])
except Exception as exc:
    smi = f"nvidia-smi error: {exc}"
    print(smi)

import torch
print("Preinstalled PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
PRE_TORCH = torch.__version__

print("=== Installing DeepLabCut 3.0.3 & dependencies ===")
pip_cmd = [
    sys.executable, "-m", "pip", "install", "-q",
    "deeplabcut==3.0.3",
    "dlclibrary>=0.0.12",
    "albumentations<=1.4.3",
    "timm>=0.9.0",
    "pycocotools>=2.0.7",
    "imageio-ffmpeg>=0.4.9",
]
proc = subprocess.run(pip_cmd, capture_output=True, text=True)
print("pip exit code:", proc.returncode)
if proc.returncode != 0:
    print("pip stderr tail:", proc.stderr[-1500:])

import importlib
import torchvision
import cv2
import numpy as np
import pandas as pd
import scipy
import deeplabcut
import dlclibrary
import transformers

assert torch.cuda.is_available(), "CUDA GPU is required for this Kaggle experiment!"
DEVICE = torch.device("cuda")

env_info = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "cuda_version": torch.version.cuda,
    "gpu_name": torch.cuda.get_device_name(0),
    "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
    "deeplabcut": getattr(deeplabcut, "__version__", "unknown"),
    "dlclibrary": getattr(dlclibrary, "__version__", "unknown"),
    "cv2": cv2.__version__,
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scipy": scipy.__version__,
    "transformers": transformers.__version__,
    "nvidia_smi_header": smi.splitlines()[:10],
}
(ARTIFACT_DIR / "logs" / "env_versions.json").write_text(json.dumps(env_info, indent=2))
print(json.dumps(env_info, indent=2))

# Discover mounted Kaggle datasets dynamically
INPUT_ROOT = Path("/kaggle/input")
print("=== /kaggle/input entries ===")
for p in sorted(INPUT_ROOT.rglob("*"))[:80]:
    if p.is_dir() and len(p.relative_to(INPUT_ROOT).parts) <= 3:
        print(" ", p)

video_hits = list(INPUT_ROOT.rglob("real_cow_front.mp4"))
assert video_hits, "Could not find real_cow_front.mp4 under /kaggle/input!"
VIDEO_DIR = video_hits[0].parent

train_hits = list(INPUT_ROOT.rglob("ap10k-train-split1.json"))
assert train_hits, "Could not find ap10k-train-split1.json under /kaggle/input!"
AP10K_ANN_DIR = train_hits[0].parent
AP10K_VAL_JSON = next(AP10K_ANN_DIR.rglob("ap10k-val-split1.json"))
AP10K_TEST_JSON = next(AP10K_ANN_DIR.rglob("ap10k-test-split1.json"))
img_hits = list(INPUT_ROOT.rglob("000000000001.jpg"))
assert img_hits, "Could not locate AP-10K images under /kaggle/input!"
AP10K_IMG_DIR = img_hits[0].parent

print("VIDEO_DIR:", VIDEO_DIR)
print("AP10K_ANN_DIR:", AP10K_ANN_DIR)
print("AP10K_IMG_DIR:", AP10K_IMG_DIR)
print("Videos found:", sorted([p.name for p in VIDEO_DIR.glob("*.mp4")]))
'''

CELL_2_HELPERS = r'''
import math
import urllib.request
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_video_frames(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    frames_bgr = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames_bgr.append(frame)
    cap.release()
    return frames_bgr, fps


def save_contact_sheet(frames_bgr, kpts_list, skeleton_edges, title, out_path: Path, conf_thresh: float = 0.2):
    n = len(frames_bgr)
    if n == 0:
        return
    idxs = [0, n // 2, n - 1]
    labels = [f"Early (f0)", f"Middle (f{n//2})", f"Late (f{n-1})"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#11161d")
    fig.suptitle(title, color="#f2f6fc", fontsize=13, fontweight="bold")
    for ax, idx, lbl in zip(axes, idxs, labels):
        rgb = cv2.cvtColor(frames_bgr[idx], cv2.COLOR_BGR2RGB)
        ax.imshow(rgb)
        if kpts_list is not None and idx < len(kpts_list):
            pts = np.asarray(kpts_list[idx], dtype=np.float32)  # (K, 3) x,y,c
            for a, b in skeleton_edges:
                if a < len(pts) and b < len(pts):
                    if pts[a, 2] >= conf_thresh and pts[b, 2] >= conf_thresh:
                        ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]],
                                color="#39e5b6", linewidth=2.0, alpha=0.9)
            vis = pts[:, 2] >= conf_thresh
            low = (pts[:, 2] > 0.01) & (pts[:, 2] < conf_thresh)
            if np.any(vis):
                ax.scatter(pts[vis, 0], pts[vis, 1], c="#00ff88", s=26, edgecolors="#0b1015", linewidths=0.8, zorder=5)
            if np.any(low):
                ax.scatter(pts[low, 0], pts[low, 1], c="#ff6b6b", marker="x", s=22, zorder=4)
            mean_c = float(np.mean(pts[:, 2])) if len(pts) else 0.0
            n_vis = int(np.sum(vis))
            ax.set_title(f"{lbl} | vis={n_vis}/{len(pts)} conf={mean_c:.2f}", color="#dbe4f0", fontsize=10)
        else:
            ax.set_title(lbl, color="#dbe4f0", fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, facecolor="#11161d")
    plt.close(fig)


def write_labeled_mp4(frames_bgr, kpts_list, skeleton_edges, fps: float, out_path: Path, conf_thresh: float = 0.2):
    if not frames_bgr:
        return
    h, w = frames_bgr[0].shape[:2]
    tmp_avi = ARTIFACT_DIR / "tmp" / (out_path.stem + ".mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_avi), fourcc, max(fps, 1.0), (w, h))
    for i, frame in enumerate(frames_bgr):
        canvas = frame.copy()
        if kpts_list is not None and i < len(kpts_list):
            pts = np.asarray(kpts_list[i], dtype=np.float32)
            for a, b in skeleton_edges:
                if a < len(pts) and b < len(pts) and pts[a, 2] >= conf_thresh and pts[b, 2] >= conf_thresh:
                    p1 = (int(round(pts[a, 0])), int(round(pts[a, 1])))
                    p2 = (int(round(pts[b, 0])), int(round(pts[b, 1])))
                    cv2.line(canvas, p1, p2, (182, 229, 57), 2, cv2.LINE_AA)
            for k in range(len(pts)):
                x, y, c = float(pts[k, 0]), float(pts[k, 1]), float(pts[k, 2])
                if not (np.isfinite(x) and np.isfinite(y)):
                    continue
                pos = (int(round(x)), int(round(y)))
                if c >= conf_thresh:
                    cv2.circle(canvas, pos, 4, (136, 255, 0), -1, cv2.LINE_AA)
                elif c > 0.01:
                    cv2.circle(canvas, pos, 3, (90, 90, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"f{i}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 2, cv2.LINE_AA)
        writer.write(canvas)
    writer.release()
    # Re-encode with imageio-ffmpeg / ffmpeg if available so browsers/players open cleanly
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ffmpeg_exe, "-y", "-i", str(tmp_avi), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(out_path)],
            check=True, capture_output=True
        )
    except Exception:
        shutil.copy2(tmp_avi, out_path)


def compute_pose_sequence_metrics(kpts_seq: np.ndarray, bbox_seq, width: int, height: int, keypoint_names: list):
    # kpts_seq: (T, K, 3) with x, y, conf
    T, K, _ = kpts_seq.shape
    confs = np.nan_to_num(kpts_seq[:, :, 2], nan=0.0)
    valid_mask = confs >= 0.2
    frame_has_any = np.sum(valid_mask, axis=1) >= max(3, K // 6)
    detection_rate = float(np.mean(frame_has_any))

    diag_ref = float(math.hypot(width, height))
    if bbox_seq:
        diags = [math.hypot(max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])) for b in bbox_seq if b is not None]
        if diags:
            diag_ref = float(np.median(diags))

    # Normalized temporal jitter: second finite difference magnitude / bbox_diag
    jitter_vals = []
    if T >= 3:
        xy = kpts_seq[:, :, :2]
        accel = xy[2:] - 2.0 * xy[1:-1] + xy[:-2]
        v_tri = valid_mask[2:] & valid_mask[1:-1] & valid_mask[:-2]
        if np.any(v_tri):
            norms = np.linalg.norm(accel, axis=2) / max(diag_ref, 1.0)
            jitter_vals = norms[v_tri].tolist()

    per_kpt = {}
    for k_idx, name in enumerate(keypoint_names):
        c_k = confs[:, k_idx]
        per_kpt[name] = {
            "mean_conf": round(float(np.mean(c_k)), 4),
            "frac_above_0_2": round(float(np.mean(c_k >= 0.2)), 4),
            "frac_above_0_5": round(float(np.mean(c_k >= 0.5)), 4),
        }

    return {
        "frames": int(T),
        "keypoints": int(K),
        "detection_rate": round(detection_rate, 4),
        "mean_keypoint_confidence": round(float(np.mean(confs)), 4),
        "fraction_visible_conf_ge_0_2": round(float(np.mean(valid_mask)), 4),
        "fraction_visible_conf_ge_0_5": round(float(np.mean(confs >= 0.5)), 4),
        "temporal_jitter_pct_bbox": round(float(np.mean(jitter_vals) * 100.0), 4) if jitter_vals else None,
        "per_keypoint_summary": per_kpt,
    }


def load_dlc_h5(h5_path: Path):
    df = pd.read_hdf(h5_path)
    nlevels = df.columns.nlevels
    if nlevels == 4:
        ind = df.columns.get_level_values("individuals")[0]
        sub = df.xs(ind, level="individuals", axis=1)
    else:
        sub = df
    scorer = sub.columns.get_level_values(0)[0]
    sub = sub.xs(scorer, level=0, axis=1)
    bodyparts = list(dict.fromkeys(sub.columns.get_level_values(0)))
    T = len(sub)
    arr = np.zeros((T, len(bodyparts), 3), dtype=np.float32)
    for idx, bp in enumerate(bodyparts):
        for c_i, coord in enumerate(("x", "y", "likelihood")):
            if (bp, coord) in sub.columns:
                arr[:, idx, c_i] = pd.to_numeric(sub[(bp, coord)], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    return arr, bodyparts


def export_learned_pose_json(
    out_path: Path,
    clip_name: str,
    model_name: str,
    morphology: str,
    width: int,
    height: int,
    fps: float,
    keypoint_names: list,
    skeleton_edges: list,
    kpts_seq: np.ndarray,
    bbox_seq: list,
    notes: dict,
):
    frames_out = []
    for t in range(len(kpts_seq)):
        kp_dict = {}
        for k_idx, name in enumerate(keypoint_names):
            x, y, c = float(kpts_seq[t, k_idx, 0]), float(kpts_seq[t, k_idx, 1]), float(kpts_seq[t, k_idx, 2])
            if not (np.isfinite(x) and np.isfinite(y)):
                x, y, c = 0.0, 0.0, 0.0
            kp_dict[name] = {
                "x_px": round(x, 2),
                "y_px": round(y, 2),
                "x_norm": round(x / max(width, 1), 5),
                "y_norm": round(y / max(height, 1), 5),
                "confidence": round(max(0.0, min(1.0, c)), 4),
            }
        bbox_val = [round(float(v), 2) for v in bbox_seq[t]] if (bbox_seq and t < len(bbox_seq) and bbox_seq[t] is not None) else None
        frames_out.append({
            "frame_index": int(t),
            "timestamp_sec": round(float(t / max(fps, 1e-6)), 4),
            "bbox_xyxy": bbox_val,
            "keypoints_2d": kp_dict,
        })
    payload = {
        "schema": "iris_learned_pose_2d_v1",
        "clip": clip_name,
        "model": model_name,
        "morphology": morphology,
        "width": int(width),
        "height": int(height),
        "fps": float(fps),
        "frame_count": int(len(frames_out)),
        "keypoint_names": keypoint_names,
        "skeleton_edges": [[int(a), int(b)] for a, b in skeleton_edges],
        "coordinate_space": "2D image pixels (depth NOT directly observed unless multi-view calibrated)",
        "notes": notes,
        "frames": frames_out,
    }
    out_path.write_text(json.dumps(payload, indent=2))
'''

CELL_3_AP10K_INSPECT = r'''
with open(AP10K_ANN_DIR / "ap10k-train-split1.json", "r") as f:
    ap_train = json.load(f)
with open(AP10K_VAL_JSON, "r") as f:
    ap_val = json.load(f)
with open(AP10K_TEST_JSON, "r") as f:
    ap_test = json.load(f)

cat_id_to_name = {c["id"]: c["name"] for c in ap_train["categories"]}
cat_name_to_id = {c["name"]: c["id"] for c in ap_train["categories"]}
AP10K_KPT_NAMES = ap_train["categories"][0]["keypoints"]
AP10K_SKELETON = [[int(a - 1), int(b - 1)] for a, b in ap_train["categories"][0]["skeleton"]]

train_img_ids = {im["id"] for im in ap_train["images"]}
val_img_ids = {im["id"] for im in ap_val["images"]}
test_img_ids = {im["id"] for im in ap_test["images"]}
assert not (train_img_ids & test_img_ids), "Train/test image ID leakage detected!"
assert not (train_img_ids & val_img_ids), "Train/val image ID leakage detected!"
assert not (val_img_ids & test_img_ids), "Val/test image ID leakage detected!"

def count_cats(anns):
    return Counter(cat_id_to_name[a["category_id"]] for a in anns)

c_tr, c_va, c_te = count_cats(ap_train["annotations"]), count_cats(ap_val["annotations"]), count_cats(ap_test["annotations"])
cow_summary = {
    "train_total_anns": len(ap_train["annotations"]),
    "val_total_anns": len(ap_val["annotations"]),
    "test_total_anns": len(ap_test["annotations"]),
    "cow_train_anns": c_tr.get("cow", 0),
    "cow_val_anns": c_va.get("cow", 0),
    "cow_test_anns": c_te.get("cow", 0),
    "buffalo_train_anns": c_tr.get("buffalo", 0),
    "bison_train_anns": c_tr.get("bison", 0),
    "keypoints": AP10K_KPT_NAMES,
    "strict_disjoint_splits": True,
}
print("AP-10K Summary:", json.dumps(cow_summary, indent=2))
print("Top 12 train categories:", c_tr.most_common(12))
'''

CELL_4_DLC_QUADRUPED = r'''
# 1) Run DeepLabCut pretrained superanimal_quadruped (hrnet_w32 + fasterrcnn_resnet50_fpn_v2)
# on held-out real cow videos AND held-out AP-10K cow test split.

DLC_COW_DIR = ARTIFACT_DIR / "tmp" / "dlc_quadruped_videos"
DLC_COW_DIR.mkdir(parents=True, exist_ok=True)
COW_VIDEOS = [
    VIDEO_DIR / "real_cow_front.mp4",
    VIDEO_DIR / "real_cow_side.mp4",
    VIDEO_DIR / "real_cow_occluded.mp4",
]
for v in COW_VIDEOS:
    shutil.copy2(v, DLC_COW_DIR / v.name)

copied_cows = [str(DLC_COW_DIR / v.name) for v in COW_VIDEOS]
print("Running DeepLabCut superanimal_quadruped on:", copied_cows)
t0 = time.time()
deeplabcut.video_inference_superanimal(
    videos=copied_cows,
    superanimal_name="superanimal_quadruped",
    model_name="hrnet_w32",
    detector_name="fasterrcnn_resnet50_fpn_v2",
    video_adapt=False,
    max_individuals=1,
    pcutoff=0.15,
    bbox_threshold=0.5,
    dest_folder=str(DLC_COW_DIR),
    create_labeled_video=True,
)
print(f"DLC superanimal_quadruped real-video inference finished in {time.time() - t0:.1f}s")

DLC_QUAD_EDGES = [
    ("nose", "left_eye"), ("nose", "right_eye"),
    ("left_eye", "left_earbase"), ("right_eye", "right_earbase"),
    ("nose", "neck_end"), ("neck_end", "neck_base"),
    ("neck_base", "back_base"), ("back_base", "back_middle"),
    ("back_middle", "back_end"), ("back_end", "tail_base"), ("tail_base", "tail_end"),
    ("front_left_thai", "front_left_knee"), ("front_left_knee", "front_left_paw"),
    ("front_right_thai", "front_right_knee"), ("front_right_knee", "front_right_paw"),
    ("back_left_thai", "back_left_knee"), ("back_left_knee", "back_left_paw"),
    ("back_right_thai", "back_right_knee"), ("back_right_knee", "back_right_paw"),
]

dlc_quad_video_results = {}
dlc_quad_arrays = {}

for v_path in COW_VIDEOS:
    stem = v_path.stem
    h5_candidates = sorted(DLC_COW_DIR.glob(f"{stem}*.h5"))
    assert h5_candidates, f"Missing DLC .h5 output for {stem}!"
    kpts_arr, bp_names = load_dlc_h5(h5_candidates[0])
    dlc_quad_arrays[stem] = (kpts_arr, bp_names)

    bp_idx = {n: i for i, n in enumerate(bp_names)}
    edges_idx = [(bp_idx[a], bp_idx[b]) for a, b in DLC_QUAD_EDGES if a in bp_idx and b in bp_idx]

    frames_bgr, fps = read_video_frames(v_path)
    H, W = frames_bgr[0].shape[:2]

    # Build tight bbox sequence from high-confidence keypoints
    bboxes = []
    for t in range(len(kpts_arr)):
        v = kpts_arr[t, :, 2] >= 0.2
        if np.sum(v) >= 3:
            xs, ys = kpts_arr[t, v, 0], kpts_arr[t, v, 1]
            bboxes.append([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())])
        else:
            bboxes.append(None)

    metrics = compute_pose_sequence_metrics(kpts_arr, bboxes, W, H, bp_names)

    # Save DLC labeled mp4 & clean contact sheet PNG
    labeled_mp4s = sorted(DLC_COW_DIR.glob(f"{stem}*labeled*.mp4"))
    out_mp4 = ARTIFACT_DIR / "labeled_previews" / f"dlc_superanimal_quadruped_{stem}.mp4"
    write_labeled_mp4(frames_bgr, kpts_arr, edges_idx, fps, out_mp4, conf_thresh=0.2)
    out_png = ARTIFACT_DIR / "labeled_previews" / f"dlc_superanimal_quadruped_{stem}_contact.png"
    save_contact_sheet(
        frames_bgr, kpts_arr, edges_idx,
        f"DLC SuperAnimal Quadruped (hrnet_w32) — {v_path.name}",
        out_png, conf_thresh=0.2,
    )

    # Specifically inspect hind/far-side legs for front-facing occlusion analysis
    hind_kpts = ["back_left_thai", "back_left_knee", "back_left_paw",
                 "back_right_thai", "back_right_knee", "back_right_paw", "tail_base", "tail_end"]
    hind_report = {k: metrics["per_keypoint_summary"].get(k, {}) for k in hind_kpts}
    metrics["hind_and_far_side_joints"] = hind_report
    metrics["raw_dlc_mp4_present"] = bool(labeled_mp4s)
    dlc_quad_video_results[v_path.name] = metrics

    export_learned_pose_json(
        ARTIFACT_DIR / "learned_poses" / f"dlc_superanimal_{stem}.json",
        v_path.name,
        "deeplabcut_superanimal_quadruped_hrnet_w32",
        "quadruped",
        W, H, fps, bp_names, edges_idx, kpts_arr, bboxes,
        notes={
            "checkpoint": "mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped (hrnet_w32 + fasterrcnn_resnet50_fpn_v2)",
            "video_adapt": False,
        },
    )

# Also benchmark zero-shot DLC superanimal_quadruped on AP-10K held-out cow test split!
# Map AP-10K names -> SuperAnimal MasterName (from DeepLabCut conversion_table_quadruped.csv)
AP10K_TO_SUPERANIMAL = {
    "nose": "nose",
    "left_eye": "left_eye",
    "right_eye": "right_eye",
    "neck": "neck_base",
    "root_of_tail": "tail_base",
    "left_shoulder": "front_left_thai",
    "left_front_paw": "front_left_paw",
    "right_shoulder": "front_right_thai",
    "right_front_paw": "front_right_paw",
    "left_hip": "back_left_thai",
    "left_knee": "back_left_knee",
    "left_back_paw": "back_left_paw",
    "right_hip": "back_right_thai",
    "right_knee": "back_right_knee",
    "right_back_paw": "back_right_paw",
}

cow_cat_id = cat_name_to_id["cow"]
test_img_map = {im["id"]: im for im in ap_test["images"]}
cow_test_anns = [a for a in ap_test["annotations"] if a["category_id"] == cow_cat_id and sum(a["keypoints"][2::3]) >= 5]

# Render padded 512x512 frames into temporary MJPG AVI so DLC processes test cows with official preprocessing
DLC_AP10K_DIR = ARTIFACT_DIR / "tmp" / "dlc_ap10k_cow_test"
DLC_AP10K_DIR.mkdir(parents=True, exist_ok=True)
test_avi = DLC_AP10K_DIR / "ap10k_cow_test_seq.avi"
CANVAS = 512
writer = cv2.VideoWriter(str(test_avi), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (CANVAS, CANVAS))
test_transforms = []
for ann in cow_test_anns:
    im_info = test_img_map[ann["image_id"]]
    img = cv2.imread(str(AP10K_IMG_DIR / im_info["file_name"]))
    h_im, w_im = img.shape[:2]
    bx, by, bw, bh = ann["bbox"]
    pad = 0.35 * max(bw, bh)
    cx1 = max(0, int(math.floor(bx - pad)))
    cy1 = max(0, int(math.floor(by - pad)))
    cx2 = min(w_im, int(math.ceil(bx + bw + pad)))
    cy2 = min(h_im, int(math.ceil(by + bh + pad)))
    crop = img[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    scale = min((CANVAS - 32) / max(cw, 1), (CANVAS - 32) / max(ch, 1))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((CANVAS, CANVAS, 3), 114, dtype=np.uint8)
    px = (CANVAS - nw) // 2
    py = (CANVAS - nh) // 2
    canvas[py:py + nh, px:px + nw] = resized
    writer.write(canvas)
    test_transforms.append((ann, cx1, cy1, scale, px, py))
writer.release()

deeplabcut.video_inference_superanimal(
    videos=[str(test_avi)],
    superanimal_name="superanimal_quadruped",
    model_name="hrnet_w32",
    detector_name="fasterrcnn_resnet50_fpn_v2",
    video_adapt=False,
    max_individuals=1,
    pcutoff=0.05,
    bbox_threshold=0.4,
    dest_folder=str(DLC_AP10K_DIR),
    create_labeled_video=False,
)
dlc_test_h5 = sorted(DLC_AP10K_DIR.glob("ap10k_cow_test_seq*.h5"))[0]
dlc_test_preds, dlc_test_bps = load_dlc_h5(dlc_test_h5)
dlc_bp_map = {n: i for i, n in enumerate(dlc_test_bps)}

def eval_dlc_on_ap10k(transforms, preds_arr):
    hits_05, hits_10, total_vis = 0, 0, 0
    detected_frames = 0
    per_kpt_hits = defaultdict(lambda: [0, 0])  # hits@0.1, total
    for i, (ann, cx1, cy1, scale, px, py) in enumerate(transforms):
        norm_scale = max(float(ann["bbox"][2]), float(ann["bbox"][3]), 1.0)
        kpt_gt = np.array(ann["keypoints"], dtype=np.float32).reshape(-1, 3)
        if np.sum(preds_arr[i, :, 2] >= 0.1) >= 3:
            detected_frames += 1
        for k_i, k_name in enumerate(AP10K_KPT_NAMES):
            sa_name = AP10K_TO_SUPERANIMAL.get(k_name)
            if sa_name is None or sa_name not in dlc_bp_map:
                continue
            gx, gy, gv = float(kpt_gt[k_i, 0]), float(kpt_gt[k_i, 1]), int(kpt_gt[k_i, 2])
            if gv <= 0:
                continue
            sa_idx = dlc_bp_map[sa_name]
            px_c, py_c, conf = preds_arr[i, sa_idx]
            total_vis += 1
            per_kpt_hits[k_name][1] += 1
            if conf <= 0.01:
                continue
            pred_x = (float(px_c) - px) / scale + cx1
            pred_y = (float(py_c) - py) / scale + cy1
            err = math.hypot(pred_x - gx, pred_y - gy) / norm_scale
            if err <= 0.05:
                hits_05 += 1
            if err <= 0.10:
                hits_10 += 1
                per_kpt_hits[k_name][0] += 1
    return {
        "n_test_cows": len(transforms),
        "mapped_keypoints": len(AP10K_TO_SUPERANIMAL),
        "detector_recall": round(detected_frames / max(len(transforms), 1), 4),
        "evaluated_visible_kpts": int(total_vis),
        "pck_at_0_05": round(hits_05 / max(total_vis, 1), 4),
        "pck_at_0_10": round(hits_10 / max(total_vis, 1), 4),
        "per_keypoint_pck_0_10": {k: round(v[0] / max(v[1], 1), 4) for k, v in per_kpt_hits.items()},
    }

dlc_ap10k_cow_eval = eval_dlc_on_ap10k(test_transforms, dlc_test_preds)
print("DLC SuperAnimal Zero-Shot on AP-10K Cow Held-Out Test:", json.dumps(dlc_ap10k_cow_eval, indent=2))
print("DLC SuperAnimal on Real Cow Videos:", json.dumps(dlc_quad_video_results, indent=2))
'''

CELL_5_AP10K_FINETUNE = r'''
# 2) Fine-Tune a PyTorch ResNet-50 17-Keypoint Pose Estimator strictly on AP-10K train split
# (Stage 1: all AP-10K quadruped training images -> Stage 2: Bovidae/Cow fine-tuning on train split),
# validated on ap10k-val-split1.json, and evaluated on held-out ap10k-test-split1.json + real cow videos.

import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights

INPUT_SIZE = 256
HEATMAP_SIZE = 64
NUM_KPTS = 17
# AP-10K L/R symmetric swap indices:
# ['L_Eye'(0),'R_Eye'(1),'Nose'(2),'Neck'(3),'Root of tail'(4),
#  'L_Shoulder'(5),'L_Elbow'(6),'L_F_Paw'(7),'R_Shoulder'(8),'R_Elbow'(9),'R_F_Paw'(10),
#  'L_Hip'(11),'L_Knee'(12),'L_B_Paw'(13),'R_Hip'(14),'R_Knee'(15),'R_B_Paw'(16)]
FLIP_PAIRS = [(0, 1), (5, 8), (6, 9), (7, 10), (11, 14), (12, 15), (13, 16)]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def get_affine_transform(center, scale_wh, rot_deg, output_wh):
    w_s, h_s = scale_wh
    w_o, h_o = output_wh
    rad = math.radians(rot_deg)
    cs, sn = math.cos(rad), math.sin(rad)
    # src points -> dst points
    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src_dir_x = np.array([0.5 * w_s * cs, 0.5 * w_s * sn], dtype=np.float32)
    src_dir_y = np.array([-0.5 * h_s * sn, 0.5 * h_s * cs], dtype=np.float32)
    dst_dir_x = np.array([0.5 * w_o, 0.0], dtype=np.float32)
    dst_dir_y = np.array([0.0, 0.5 * h_o], dtype=np.float32)
    src[0] = center
    src[1] = center + src_dir_x
    src[2] = center + src_dir_y
    dst_c = np.array([0.5 * w_o, 0.5 * h_o], dtype=np.float32)
    dst[0] = dst_c
    dst[1] = dst_c + dst_dir_x
    dst[2] = dst_c + dst_dir_y
    return cv2.getAffineTransform(src, dst)


class AP10KDataset(Dataset):
    def __init__(self, coco_dict, category_filter=None, augment=False):
        self.img_map = {im["id"]: im for im in coco_dict["images"]}
        self.samples = []
        for ann in coco_dict["annotations"]:
            cname = cat_id_to_name.get(ann["category_id"], "")
            if category_filter is not None and cname not in category_filter:
                continue
            if sum(1 for v in ann["keypoints"][2::3] if v > 0) < 3:
                continue
            self.samples.append(ann)
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ann = self.samples[idx]
        im_info = self.img_map[ann["image_id"]]
        img = cv2.imread(str(AP10K_IMG_DIR / im_info["file_name"]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        bx, by, bw, bh = ann["bbox"]
        center = np.array([bx + 0.5 * bw, by + 0.5 * bh], dtype=np.float32)
        side = max(bw, bh, 32.0) * 1.25
        scale = np.array([side, side], dtype=np.float32)

        kpts = np.array(ann["keypoints"], dtype=np.float32).reshape(NUM_KPTS, 3)
        rot = 0.0
        if self.augment:
            scale *= np.random.uniform(0.85, 1.2)
            rot = np.random.uniform(-22.0, 22.0) if np.random.rand() < 0.7 else 0.0
            center += np.random.uniform(-0.06, 0.06, size=2).astype(np.float32) * scale
            if np.random.rand() < 0.5:
                w_im = img.shape[1]
                img = img[:, ::-1].copy()
                center[0] = w_im - 1.0 - center[0]
                kpts[:, 0] = w_im - 1.0 - kpts[:, 0]
                for l_i, r_i in FLIP_PAIRS:
                    kpts[[l_i, r_i]] = kpts[[r_i, l_i]]

        M = get_affine_transform(center, scale, rot, (INPUT_SIZE, INPUT_SIZE))
        patch = cv2.warpAffine(img, M, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR)
        if self.augment:
            gain = np.random.uniform(0.82, 1.18, size=(1, 1, 3)).astype(np.float32)
            patch = np.clip(patch.astype(np.float32) * gain, 0, 255).astype(np.uint8)

        x = (patch.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = np.transpose(x, (2, 0, 1))

        heatmaps = np.zeros((NUM_KPTS, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
        weights = np.zeros((NUM_KPTS,), dtype=np.float32)
        stride = INPUT_SIZE / HEATMAP_SIZE
        sigma = 2.0
        gx_grid = np.arange(HEATMAP_SIZE, dtype=np.float32)[None, :]
        gy_grid = np.arange(HEATMAP_SIZE, dtype=np.float32)[:, None]

        for k in range(NUM_KPTS):
            if kpts[k, 2] <= 0:
                continue
            pt = M @ np.array([kpts[k, 0], kpts[k, 1], 1.0], dtype=np.float32)
            hx, hy = pt[0] / stride, pt[1] / stride
            if 0 <= hx < HEATMAP_SIZE and 0 <= hy < HEATMAP_SIZE:
                heatmaps[k] = np.exp(-((gx_grid - hx) ** 2 + (gy_grid - hy) ** 2) / (2.0 * sigma * sigma))
                weights[k] = 1.0

        return (
            torch.from_numpy(x),
            torch.from_numpy(heatmaps),
            torch.from_numpy(weights),
            np.asarray(ann["bbox"], dtype=np.float32),
            M.astype(np.float32),
            kpts,
        )


class SimpleResNetPoseHead(nn.Module):
    def __init__(self, num_keypoints=17):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4,
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(2048, 256, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.final_layer = nn.Conv2d(256, num_keypoints, kernel_size=1)

    def forward(self, x):
        f = self.stem(x)
        f = self.deconv(f)
        return self.final_layer(f)


def decode_heatmaps(hms_np: np.ndarray, inv_M: np.ndarray):
    # hms_np: (K, H, W)
    K, H, W = hms_np.shape
    stride = INPUT_SIZE / W
    out = np.zeros((K, 3), dtype=np.float32)
    for k in range(K):
        hm = hms_np[k]
        flat = int(np.argmax(hm))
        py, px = divmod(flat, W)
        conf = float(np.clip(hm[py, px], 0.0, 1.0))
        # Sub-pixel quadratic refinement around peak
        dx = 0.0
        dy = 0.0
        if 1 <= px < W - 1:
            dx = 0.25 * np.sign(hm[py, px + 1] - hm[py, px - 1])
        if 1 <= py < H - 1:
            dy = 0.25 * np.sign(hm[py + 1, px] - hm[py - 1, px])
        x_in, y_in = (px + dx + 0.5) * stride, (py + dy + 0.5) * stride
        orig = inv_M @ np.array([x_in, y_in, 1.0], dtype=np.float32)
        out[k] = [orig[0], orig[1], conf]
    return out


def evaluate_ap10k_model(model, coco_dict, category_filter):
    ds = AP10KDataset(coco_dict, category_filter=category_filter, augment=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    model.eval()
    hits_05, hits_10, tot = 0, 0, 0
    hits_mapped_05, hits_mapped_10, tot_mapped = 0, 0, 0
    per_kpt = defaultdict(lambda: [0, 0])
    with torch.no_grad():
        for xb, _, _, bboxes, Ms, kpts_gts in loader:
            hms = model(xb.to(DEVICE)).cpu().numpy()
            Ms_np = Ms.numpy()
            gts_np = kpts_gts.numpy()
            bb_np = bboxes.numpy()
            for b in range(len(xb)):
                inv_M = cv2.invertAffineTransform(Ms_np[b])
                preds = decode_heatmaps(hms[b], inv_M)
                norm_s = max(float(bb_np[b, 2]), float(bb_np[b, 3]), 1.0)
                for k in range(NUM_KPTS):
                    if gts_np[b, k, 2] <= 0:
                        continue
                    err = math.hypot(preds[k, 0] - gts_np[b, k, 0], preds[k, 1] - gts_np[b, k, 1]) / norm_s
                    tot += 1
                    per_kpt[AP10K_KPT_NAMES[k]][1] += 1
                    if err <= 0.05:
                        hits_05 += 1
                    if err <= 0.10:
                        hits_10 += 1
                        per_kpt[AP10K_KPT_NAMES[k]][0] += 1
                    if AP10K_KPT_NAMES[k] in AP10K_TO_SUPERANIMAL:
                        tot_mapped += 1
                        if err <= 0.05:
                            hits_mapped_05 += 1
                        if err <= 0.10:
                            hits_mapped_10 += 1
    return {
        "n_samples": len(ds),
        "pck_at_0_05_all17": round(hits_05 / max(tot, 1), 4),
        "pck_at_0_10_all17": round(hits_10 / max(tot, 1), 4),
        "pck_at_0_05_mapped15": round(hits_mapped_05 / max(tot_mapped, 1), 4),
        "pck_at_0_10_mapped15": round(hits_mapped_10 / max(tot_mapped, 1), 4),
        "per_keypoint_pck_0_10": {k: round(v[0] / max(v[1], 1), 4) for k, v in per_kpt.items()},
    }


def train_epochs(model, train_loader, val_loader, epochs, lr, tag):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    history = []
    best_pck = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, steps = 0.0, 0
        for xb, yb, wb, _, _, _ in train_loader:
            xb, yb, wb = xb.to(DEVICE), yb.to(DEVICE), wb.to(DEVICE)
            pred = model(xb)
            loss = ((pred - yb) ** 2 * wb[:, :, None, None]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += float(loss.item())
            steps += 1
        sched.step()
        val_res = evaluate_ap10k_model(model, ap_val, {"cow"})
        row = {
            "stage": tag,
            "epoch": ep,
            "train_loss": round(tr_loss / max(steps, 1), 6),
            "val_cow_pck_0_10": val_res["pck_at_0_10_all17"],
            "val_cow_pck_0_05": val_res["pck_at_0_05_all17"],
        }
        history.append(row)
        print(row)
        if val_res["pck_at_0_10_all17"] >= best_pck:
            best_pck = val_res["pck_at_0_10_all17"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    return history, best_state, best_pck


pose_model = SimpleResNetPoseHead(NUM_KPTS).to(DEVICE)
baseline_untrained_cow = evaluate_ap10k_model(pose_model, ap_test, {"cow"})

# Stage 1: Quadruped representation warm-up on AP-10K train split (all mammals)
ds_all_train = AP10KDataset(ap_train, category_filter=None, augment=True)
loader_all_train = DataLoader(ds_all_train, batch_size=48, shuffle=True, num_workers=2, pin_memory=True)
hist1, state1, _ = train_epochs(pose_model, loader_all_train, None, epochs=6, lr=3e-4, tag="stage1_ap10k_quadrupeds")
if state1:
    pose_model.load_state_dict({k: v.to(DEVICE) for k, v in state1.items()})
after_stage1_test = evaluate_ap10k_model(pose_model, ap_test, {"cow"})

# Stage 2: Strict bovid/cow specialization (only AP-10K train cow/buffalo/bison)
bovid_cats = {"cow", "buffalo", "bison"} & set(cat_name_to_id.keys())
ds_bovid_train = AP10KDataset(ap_train, category_filter=bovid_cats, augment=True)
loader_bovid_train = DataLoader(ds_bovid_train, batch_size=16, shuffle=True, num_workers=2, pin_memory=True)
hist2, state2, best_val_pck = train_epochs(pose_model, loader_bovid_train, None, epochs=18, lr=1e-4, tag="stage2_bovid_cow_finetune")
if state2:
    pose_model.load_state_dict({k: v.to(DEVICE) for k, v in state2.items()})

finetuned_cow_test = evaluate_ap10k_model(pose_model, ap_test, {"cow"})
ckpt_path = ARTIFACT_DIR / "checkpoints" / "ap10k_cow_resnet50_best.pt"
torch.save({
    "model_state_dict": state2 or pose_model.state_dict(),
    "keypoints": AP10K_KPT_NAMES,
    "skeleton_edges": AP10K_SKELETON,
    "input_size": INPUT_SIZE,
    "heatmap_size": HEATMAP_SIZE,
    "cow_test_eval": finetuned_cow_test,
}, ckpt_path)

# Run fine-tuned cow model + FasterRCNN COCO cow detector (class 21) on real cow videos
det_model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT).to(DEVICE).eval()
ap10k_real_cow_results = {}

for v_path in COW_VIDEOS:
    stem = v_path.stem
    frames_bgr, fps = read_video_frames(v_path)
    H, W = frames_bgr[0].shape[:2]
    kpts_seq = np.zeros((len(frames_bgr), NUM_KPTS, 3), dtype=np.float32)
    bboxes = []
    pose_model.eval()
    prev_box = [0.1 * W, 0.1 * H, 0.9 * W, 0.9 * H]
    det_hits = 0

    with torch.no_grad():
        for t, frame_bgr in enumerate(frames_bgr):
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(rgb.transpose(2, 0, 1)).float().to(DEVICE) / 255.0
            det_out = det_model([img_t])[0]
            # COCO class 21 = cow; fallback 19/20 = horse/sheep if confused on occluded rear
            scores = det_out["scores"].cpu().numpy()
            labels = det_out["labels"].cpu().numpy()
            boxes = det_out["boxes"].cpu().numpy()
            best_box = None
            best_s = 0.0
            for sc, lb, bx in zip(scores, labels, boxes):
                if lb == 21 and sc >= 0.45 and sc > best_s:
                    best_box = bx.tolist()
                    best_s = float(sc)
            if best_box is not None:
                det_hits += 1
                prev_box = best_box
            else:
                best_box = prev_box
            bboxes.append(best_box)

            x1, y1, x2, y2 = best_box
            bw, bh = max(x2 - x1, 20.0), max(y2 - y1, 20.0)
            center = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float32)
            side = max(bw, bh) * 1.25
            M = get_affine_transform(center, (side, side), 0.0, (INPUT_SIZE, INPUT_SIZE))
            patch = cv2.warpAffine(rgb, M, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR)
            x_in = ((patch.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
            hm = pose_model(torch.from_numpy(x_in[None]).to(DEVICE)).cpu().numpy()[0]
            inv_M = cv2.invertAffineTransform(M)
            kpts_seq[t] = decode_heatmaps(hm, inv_M)

    metrics = compute_pose_sequence_metrics(kpts_seq, bboxes, W, H, AP10K_KPT_NAMES)
    metrics["coco_cow_detector_rate"] = round(det_hits / max(len(frames_bgr), 1), 4)
    ap10k_real_cow_results[v_path.name] = metrics

    write_labeled_mp4(
        frames_bgr, kpts_seq, AP10K_SKELETON, fps,
        ARTIFACT_DIR / "labeled_previews" / f"ap10k_finetuned_{stem}.mp4", conf_thresh=0.25,
    )
    save_contact_sheet(
        frames_bgr, kpts_seq, AP10K_SKELETON,
        f"AP-10K Fine-Tuned ResNet50 Cow Pose — {v_path.name}",
        ARTIFACT_DIR / "labeled_previews" / f"ap10k_finetuned_{stem}_contact.png", conf_thresh=0.25,
    )
    export_learned_pose_json(
        ARTIFACT_DIR / "learned_poses" / f"ap10k_finetuned_{stem}.json",
        v_path.name,
        "ap10k_cow_resnet50_finetuned",
        "quadruped",
        W, H, fps, AP10K_KPT_NAMES, AP10K_SKELETON, kpts_seq, bboxes,
        notes={
            "train_split": "ap10k-train-split1.json (all quadrupeds warmup -> bovid specialization)",
            "held_out_test_pck_0_10": finetuned_cow_test["pck_at_0_10_all17"],
        },
    )

print("AP-10K Cow Held-Out Comparison:")
print("  Baseline ResNet50 (untrained head):", baseline_untrained_cow["pck_at_0_10_all17"])
print("  After Stage1 AP-10K quadrupeds:", after_stage1_test["pck_at_0_10_all17"])
print("  After Stage2 Bovid/Cow Fine-Tune (All17):", finetuned_cow_test["pck_at_0_10_all17"])
print("  After Stage2 (Mapped15 vs DLC):", finetuned_cow_test["pck_at_0_10_mapped15"], "vs DLC", dlc_ap10k_cow_eval["pck_at_0_10"])
'''

CELL_6_AVIAN_AND_SPECIALISTS = r'''
# 3) Avian Specialist (DeepLabCut superanimal_bird) +
# 4) Serpentine, Insect, Aquatic Specialists (CLIPSeg Apache-2.0 + RAFT-Small Optical Flow + Anatomical Extractor)

avian_results = {}
AVI_VID = VIDEO_DIR / "real_avian_kite.mp4"
DLC_BIRD_DIR = ARTIFACT_DIR / "tmp" / "dlc_avian"
DLC_BIRD_DIR.mkdir(parents=True, exist_ok=True)
shutil.copy2(AVI_VID, DLC_BIRD_DIR / AVI_VID.name)

BIRD_EDGES = [
    ("bill", "forehead"), ("forehead", "crown"), ("crown", "nape"),
    ("nape", "upper_neck"), ("upper_neck", "lower_half_neck"), ("lower_half_neck", "upper_spine"),
    ("upper_spine", "back"), ("back", "lower_spine"), ("lower_spine", "tail_tip"),
    ("left_wing_shoulder", "left_wing_elbow"), ("left_wing_elbow", "left_wrist"), ("left_wrist", "left_wing_tip"),
    ("right_wing_shoulder", "right_wing_elbow"), ("right_wing_elbow", "right_wrist"), ("right_wrist", "right_wing_tip"),
    ("left_leg", "left_foot"), ("right_leg", "right_foot"),
]

try:
    deeplabcut.video_inference_superanimal(
        videos=[str(DLC_BIRD_DIR / AVI_VID.name)],
        superanimal_name="superanimal_bird",
        model_name="resnet_50",
        detector_name="fasterrcnn_mobilenet_v3_large_fpn",
        video_adapt=False,
        max_individuals=1,
        pcutoff=0.15,
        bbox_threshold=0.30,
        dest_folder=str(DLC_BIRD_DIR),
        create_labeled_video=True,
    )
    bird_h5 = sorted(DLC_BIRD_DIR.glob("real_avian_kite*.h5"))[0]
    bird_kpts, bird_bps = load_dlc_h5(bird_h5)
    bp_map = {n: i for i, n in enumerate(bird_bps)}
    b_edges = [(bp_map[a], bp_map[b]) for a, b in BIRD_EDGES if a in bp_map and b in bp_map]
    frames_bgr, fps = read_video_frames(AVI_VID)
    H, W = frames_bgr[0].shape[:2]
    b_boxes = []
    for t in range(len(bird_kpts)):
        v = bird_kpts[t, :, 2] >= 0.2
        if np.sum(v) >= 3:
            xs, ys = bird_kpts[t, v, 0], bird_kpts[t, v, 1]
            b_boxes.append([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())])
        else:
            b_boxes.append(None)
    avian_results["dlc_superanimal_bird"] = compute_pose_sequence_metrics(bird_kpts, b_boxes, W, H, bird_bps)
    write_labeled_mp4(
        frames_bgr, bird_kpts, b_edges, fps,
        ARTIFACT_DIR / "labeled_previews" / "dlc_superanimal_bird_real_avian_kite.mp4", conf_thresh=0.2,
    )
    save_contact_sheet(
        frames_bgr, bird_kpts, b_edges,
        "DLC SuperAnimal Bird (resnet_50) — real_avian_kite.mp4",
        ARTIFACT_DIR / "labeled_previews" / "dlc_superanimal_bird_real_avian_kite_contact.png", conf_thresh=0.2,
    )
    export_learned_pose_json(
        ARTIFACT_DIR / "learned_poses" / "dlc_superanimal_real_avian_kite.json",
        AVI_VID.name, "deeplabcut_superanimal_bird_resnet_50", "avian",
        W, H, fps, bird_bps, b_edges, bird_kpts, b_boxes,
        notes={"checkpoint": "DeepLabCut/DeepLabCutModelZoo-SuperAnimal-Bird"},
    )
except Exception as exc:
    avian_results["dlc_superanimal_bird"] = {"status": "ERROR", "error": str(exc)}
    print("DLC superanimal_bird failed:", exc)

print("Avian DLC result:", json.dumps({k: v if k != "per_keypoint_summary" else "..." for k, v in avian_results.get("dlc_superanimal_bird", {}).items()}, indent=2))

# Learned CLIPSeg (Apache-2.0) + Learned RAFT-Small Optical Flow for Serpentine, Insect, Aquatic (and Avian cross-check)
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

clipseg_proc = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
clipseg_model = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined").to(DEVICE).eval()
raft_weights = Raft_Small_Weights.DEFAULT
raft_model = raft_small(weights=raft_weights).to(DEVICE).eval()
raft_transforms = raft_weights.transforms()


def run_clipseg_and_raft(frames_bgr, prompt: str, neg_prompt: str = "background surface texture"):
    n = len(frames_bgr)
    H, W = frames_bgr[0].shape[:2]
    pos_probs_seq = np.zeros((n, H, W), dtype=np.float32)
    neg_probs_seq = np.zeros((n, H, W), dtype=np.float32)
    flow_mag_seq = np.zeros((n, H, W), dtype=np.float32)

    # Batch CLIPSeg in chunks of 16 frames on GPU (contrastive foreground vs background prompts)
    rgb_list = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
    with torch.no_grad():
        for start in range(0, n, 16):
            batch_imgs = rgb_list[start:start + 16]
            in_pos = clipseg_proc(text=[prompt] * len(batch_imgs), images=batch_imgs, padding="max_length", return_tensors="pt")
            in_pos = {k: v.to(DEVICE) for k, v in in_pos.items()}
            lp = clipseg_model(**in_pos).logits
            if lp.ndim == 2:
                lp = lp.unsqueeze(0)
            p_pos = F.interpolate(torch.sigmoid(lp).unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
            pos_probs_seq[start:start + 16] = p_pos

            in_neg = clipseg_proc(text=[neg_prompt] * len(batch_imgs), images=batch_imgs, padding="max_length", return_tensors="pt")
            in_neg = {k: v.to(DEVICE) for k, v in in_neg.items()}
            ln = clipseg_model(**in_neg).logits
            if ln.ndim == 2:
                ln = ln.unsqueeze(0)
            p_neg = F.interpolate(torch.sigmoid(ln).unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
            neg_probs_seq[start:start + 16] = p_neg

        # RAFT-Small optical flow (pad to multiple of 8)
        pad_h = (8 - H % 8) % 8
        pad_w = (8 - W % 8) % 8
        for t in range(1, n):
            im1 = torch.from_numpy(rgb_list[t - 1].transpose(2, 0, 1))[None].to(DEVICE)
            im2 = torch.from_numpy(rgb_list[t].transpose(2, 0, 1))[None].to(DEVICE)
            if pad_h or pad_w:
                im1 = F.pad(im1, (0, pad_w, 0, pad_h))
                im2 = F.pad(im2, (0, pad_w, 0, pad_h))
            im1_t, im2_t = raft_transforms(im1, im2)
            flow = raft_model(im1_t, im2_t)[-1][0, :, :H, :W]
            mag = torch.linalg.norm(flow, dim=0).cpu().numpy()
            flow_mag_seq[t] = mag
    if n >= 2:
        flow_mag_seq[0] = flow_mag_seq[1]
    return pos_probs_seq, neg_probs_seq, flow_mag_seq


def extract_mask_and_skeleton(pos_prob: np.ndarray, neg_prob: np.ndarray, flow_mag: np.ndarray, morph: str, prev_head=None):
    H, W = pos_prob.shape
    raw_peak = float(np.max(pos_prob))
    # Contrastive semantic map + subtle motion saliency boost (for moving small/water creatures)
    flow_med = float(np.median(flow_mag))
    flow_rel = np.clip((flow_mag - flow_med) / max(flow_med + 1.5, 2.0), 0.0, 1.0)
    contrast = np.clip(pos_prob - 0.65 * neg_prob, 0.0, 1.0)
    # Border prior downweights top-edge water caustics/corners slightly if flow is background noise
    prob_map = np.clip(contrast + 0.25 * flow_rel * np.maximum(0.25, pos_prob + 0.15), 0.0, 1.0)
    peak_prob = float(np.max(prob_map))
    if peak_prob < 0.06:
        return None, None, np.zeros((H, W), dtype=np.uint8), raw_peak, 0.0
    thresh = max(0.05, peak_prob * 0.55)
    mask = (prob_map >= thresh).astype(np.uint8)
    # Keep largest connected component to suppress isolated background speckles
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best_mask = np.zeros_like(mask)
    if n_lbl > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_id = int(np.argmax(areas)) + 1
        if stats[best_id, cv2.CC_STAT_AREA] >= 40:
            best_mask = (lbls == best_id).astype(np.uint8)
    area_frac = float(np.mean(best_mask))
    ys, xs = np.where(best_mask > 0)
    if len(xs) < 25:
        return None, None, best_mask, raw_peak, area_frac

    pts_xy = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    mean_xy = pts_xy.mean(axis=0)
    centered = pts_xy - mean_xy
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, 1]
    minor = eigvecs[:, 0]
    proj_maj = centered @ major
    proj_min = centered @ minor

    # Disambiguate head/anterior end consistently using prev_head
    end_pos = mean_xy + major * np.percentile(proj_maj, 96)
    end_neg = mean_xy + major * np.percentile(proj_maj, 4)
    if prev_head is not None:
        if np.linalg.norm(end_neg - prev_head) < np.linalg.norm(end_pos - prev_head):
            major = -major
            proj_maj = -proj_maj
    else:
        # Compare motion near both ends
        r = max(12.0, 0.12 * float(np.ptp(proj_maj)))
        d_pos = np.linalg.norm(pts_xy - end_pos, axis=1) <= r
        d_neg = np.linalg.norm(pts_xy - end_neg, axis=1) <= r
        m_pos = float(np.mean(flow_mag[ys[d_pos], xs[d_pos]])) if np.any(d_pos) else 0.0
        m_neg = float(np.mean(flow_mag[ys[d_neg], xs[d_neg]])) if np.any(d_neg) else 0.0
        if m_neg > m_pos * 1.1:
            major = -major
            proj_maj = -proj_maj

    box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

    if morph == "serpentine":
        N = 12
        qs = np.linspace(98, 2, N)  # Head -> Tail
        edges_pts = []
        for q_i in range(N):
            lo = np.percentile(proj_maj, max(0, qs[q_i] - 5))
            hi = np.percentile(proj_maj, min(100, qs[q_i] + 5))
            sel = (proj_maj >= lo) & (proj_maj <= hi)
            if np.sum(sel) >= 3:
                c_xy = pts_xy[sel].mean(axis=0)
                c_conf = float(np.mean(prob_map[ys[sel], xs[sel]]))
            else:
                t_val = np.percentile(proj_maj, qs[q_i])
                c_xy = mean_xy + major * t_val
                c_conf = peak_prob * 0.5
            edges_pts.append([c_xy[0], c_xy[1], c_conf])
        return np.array(edges_pts, dtype=np.float32), box, best_mask, raw_peak, area_frac

    if morph == "aquatic":
        # 14 keypoints: 8 spine (snout->tail) + left/right pectoral fins (8,9) + left/right pelvic (10,11) + tail dorsal/ventral (12,13)
        spine_qs = np.linspace(98, 2, 8)
        kpts = []
        for q in spine_qs:
            lo = np.percentile(proj_maj, max(0, q - 6))
            hi = np.percentile(proj_maj, min(100, q + 6))
            sel = (proj_maj >= lo) & (proj_maj <= hi)
            c_xy = pts_xy[sel].mean(axis=0) if np.sum(sel) >= 3 else (mean_xy + major * np.percentile(proj_maj, q))
            c_conf = float(np.mean(prob_map[ys[sel], xs[sel]])) if np.sum(sel) >= 3 else peak_prob * 0.4
            kpts.append([c_xy[0], c_xy[1], c_conf])
        # Lateral fin extrema around mid-body
        mid_sel = (proj_maj >= np.percentile(proj_maj, 35)) & (proj_maj <= np.percentile(proj_maj, 75))
        if np.sum(mid_sel) >= 10:
            p_max_idx = int(np.argmax(proj_min[mid_sel]))
            p_min_idx = int(np.argmin(proj_min[mid_sel]))
            pt_l = pts_xy[mid_sel][p_max_idx]
            pt_r = pts_xy[mid_sel][p_min_idx]
            d_pt = pts_xy[mid_sel][int(np.argmax(np.abs(proj_min[mid_sel])))]
        else:
            pt_l = kpts[2][:2]
            pt_r = kpts[2][:2]
            d_pt = kpts[3][:2]
        # Pelvic/tail fins
        tail_pt = kpts[7][:2]
        tail_sel = proj_maj <= np.percentile(proj_maj, 15)
        if np.sum(tail_sel) >= 6:
            tu = pts_xy[tail_sel][int(np.argmax(proj_min[tail_sel]))]
            td = pts_xy[tail_sel][int(np.argmin(proj_min[tail_sel]))]
        else:
            tu = tail_pt
            td = tail_pt
        conf_mid = float(np.mean(prob_map[ys, xs]))
        kpts.extend([
            [pt_l[0], pt_l[1], conf_mid * 0.85],
            [pt_r[0], pt_r[1], conf_mid * 0.85],
            [d_pt[0], d_pt[1], conf_mid * 0.75],
            [kpts[4][0], kpts[4][1], conf_mid * 0.7],
            [tu[0], tu[1], conf_mid * 0.8],
            [td[0], td[1], conf_mid * 0.8],
        ])
        return np.array(kpts, dtype=np.float32), box, best_mask, raw_peak, area_frac

    if morph == "insect":
        # 24 keypoints: Head(0), Thorax(1), Abdomen_mid(2), Abdomen_tip(3), L_Ant(4), R_Ant(5),
        # plus 6 leg roots (6,9,12,15,18,21) and 6 tarsus tips / mid segments estimated from peripheral extremities.
        spine_qs = [92, 62, 34, 8]
        kpts = []
        for q in spine_qs:
            lo = np.percentile(proj_maj, max(0, q - 8))
            hi = np.percentile(proj_maj, min(100, q + 8))
            sel = (proj_maj >= lo) & (proj_maj <= hi)
            c_xy = pts_xy[sel].mean(axis=0) if np.sum(sel) >= 3 else (mean_xy + major * np.percentile(proj_maj, q))
            c_conf = float(np.mean(prob_map[ys[sel], xs[sel]])) if np.sum(sel) >= 3 else peak_prob * 0.4
            kpts.append([c_xy[0], c_xy[1], c_conf])
        # Antennae estimates forward of head
        body_len = float(np.ptp(proj_maj))
        perp = np.array([-major[1], major[0]], dtype=np.float32)
        h_pt = np.array(kpts[0][:2], dtype=np.float32)
        ant_l = h_pt + 0.14 * body_len * major + 0.12 * body_len * perp
        ant_r = h_pt + 0.14 * body_len * major - 0.12 * body_len * perp
        kpts.append([ant_l[0], ant_l[1], kpts[0][2] * 0.5])
        kpts.append([ant_r[0], ant_r[1], kpts[0][2] * 0.5])
        # 6 leg bands (front/mid/hind x left/right) probing peripheral mask pixels around thorax
        band_centers = [72, 56, 40]
        thorax_pt = np.array(kpts[1][:2], dtype=np.float32)
        for q_b in band_centers:
            sel_b = (proj_maj >= np.percentile(proj_maj, q_b - 10)) & (proj_maj <= np.percentile(proj_maj, q_b + 10))
            for sign in (1.0, -1.0):
                root = thorax_pt + (0.04 * body_len * sign * perp)
                side_sel = sel_b & ((proj_min * sign) > 0)
                if np.sum(side_sel) >= 4:
                    far_i = int(np.argmax(proj_min[side_sel] * sign))
                    tip = pts_xy[side_sel][far_i]
                    tip_c = float(prob_map[int(tip[1]), int(tip[0])])
                else:
                    tip = root + 0.28 * body_len * sign * perp
                    tip_c = 0.08
                mid = 0.5 * (root + tip)
                kpts.extend([
                    [root[0], root[1], kpts[1][2] * 0.8],
                    [mid[0], mid[1], tip_c * 0.85],
                    [tip[0], tip[1], tip_c],
                ])
        return np.array(kpts, dtype=np.float32), box, best_mask, raw_peak, area_frac

    raise ValueError(f"Unknown morph {morph}")


SPECIALIST_SPECS = [
    ("real_serpentine_garter.mp4", "serpentine", "snake", "rock and stone",
     ["head", "neck", "spine_1", "spine_2", "spine_3", "spine_4", "spine_5", "spine_6", "spine_7", "spine_8", "tail_base", "tail_tip"],
     [(i, i + 1) for i in range(11)]),
    ("real_insect_weevil.mp4", "insect", "beetle", "gray floor surface",
     ["head", "thorax", "abdomen_mid", "abdomen_tip", "ant_l", "ant_r",
      "leg_fl_root", "leg_fl_mid", "leg_fl_tip", "leg_fr_root", "leg_fr_mid", "leg_fr_tip",
      "leg_ml_root", "leg_ml_mid", "leg_ml_tip", "leg_mr_root", "leg_mr_mid", "leg_mr_tip",
      "leg_hl_root", "leg_hl_mid", "leg_hl_tip", "leg_hr_root", "leg_hr_mid", "leg_hr_tip"],
     [(0, 1), (1, 2), (2, 3), (0, 4), (0, 5),
      (1, 6), (6, 7), (7, 8), (1, 9), (9, 10), (10, 11),
      (1, 12), (12, 13), (13, 14), (1, 15), (15, 16), (16, 17),
      (1, 18), (18, 19), (19, 20), (1, 21), (21, 22), (22, 23)]),
    ("real_insect_beetle.mp4", "insect", "stag beetle", "brown tree bark",
     ["head", "thorax", "abdomen_mid", "abdomen_tip", "ant_l", "ant_r",
      "leg_fl_root", "leg_fl_mid", "leg_fl_tip", "leg_fr_root", "leg_fr_mid", "leg_fr_tip",
      "leg_ml_root", "leg_ml_mid", "leg_ml_tip", "leg_mr_root", "leg_mr_mid", "leg_mr_tip",
      "leg_hl_root", "leg_hl_mid", "leg_hl_tip", "leg_hr_root", "leg_hr_mid", "leg_hr_tip"],
     [(0, 1), (1, 2), (2, 3), (0, 4), (0, 5),
      (1, 6), (6, 7), (7, 8), (1, 9), (9, 10), (10, 11),
      (1, 12), (12, 13), (13, 14), (1, 15), (15, 16), (16, 17),
      (1, 18), (18, 19), (19, 20), (1, 21), (21, 22), (22, 23)]),
    ("real_aquatic_shark.mp4", "aquatic", "shark", "coral reef water surface",
     ["snout", "head", "gill_arch", "mid_body", "peduncle", "tail_base", "tail_mid", "tail_tip",
      "pectoral_l", "pectoral_r", "dorsal_fin", "pelvic_center", "caudal_upper", "caudal_lower"],
     [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7),
      (2, 8), (2, 9), (3, 10), (7, 12), (7, 13)]),
]

specialist_results = {}

for vid_name, morph, prompt, neg_prompt, kpt_names, edges in SPECIALIST_SPECS:
    v_path = VIDEO_DIR / vid_name
    frames_bgr, fps = read_video_frames(v_path)
    H, W = frames_bgr[0].shape[:2]
    probs_seq, neg_probs_seq, flow_seq = run_clipseg_and_raft(frames_bgr, prompt, neg_prompt=neg_prompt)

    K = len(kpt_names)
    kpts_seq = np.zeros((len(frames_bgr), K, 3), dtype=np.float32)
    bboxes = []
    masks = []
    peak_probs = []
    area_fracs = []
    ious = []
    prev_head = None

    for t in range(len(frames_bgr)):
        kp, bx, msk, p_max, a_fr = extract_mask_and_skeleton(
            probs_seq[t], neg_probs_seq[t], flow_seq[t], morph, prev_head=prev_head
        )
        peak_probs.append(p_max)
        area_fracs.append(a_fr)
        masks.append(msk)
        bboxes.append(bx)
        if kp is not None:
            kpts_seq[t] = kp
            prev_head = kp[0, :2].copy()
        if t > 0:
            inter = np.sum((masks[t] > 0) & (masks[t - 1] > 0))
            union = np.sum((masks[t] > 0) | (masks[t - 1] > 0))
            ious.append(float(inter / max(union, 1)))

    seq_metrics = compute_pose_sequence_metrics(kpts_seq, bboxes, W, H, kpt_names)
    # Length CV of body axis (head->tail)
    body_lens = [float(np.linalg.norm(kpts_seq[t, -1 if morph != "insect" else 3, :2] - kpts_seq[t, 0, :2]))
                 for t in range(len(frames_bgr)) if kpts_seq[t, 0, 2] >= 0.2]
    len_cv = float(np.std(body_lens) / max(np.mean(body_lens), 1e-6) * 100.0) if len(body_lens) >= 3 else 100.0

    # Mean RAFT foreground flow
    fg_flows = [float(np.mean(flow_seq[t][masks[t] > 0])) for t in range(1, len(frames_bgr)) if np.any(masks[t] > 0)]

    spec_summary = {
        **seq_metrics,
        "clipseg_prompt": prompt,
        "mean_peak_prob": round(float(np.mean(peak_probs)), 4),
        "mean_mask_area_frac": round(float(np.mean(area_fracs)), 4),
        "mask_temporal_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "body_axis_length_cv_pct": round(len_cv, 2),
        "mean_raft_fg_flow_px": round(float(np.mean(fg_flows)), 3) if fg_flows else 0.0,
        "background_spill_warning": bool(np.mean(area_fracs) > 0.42 or (np.mean(ious) if ious else 0.0) < 0.45),
    }
    specialist_results[vid_name] = spec_summary

    stem = v_path.stem
    write_labeled_mp4(
        frames_bgr, kpts_seq, edges, fps,
        ARTIFACT_DIR / "labeled_previews" / f"specialist_{stem}.mp4", conf_thresh=0.18,
    )
    save_contact_sheet(
        frames_bgr, kpts_seq, edges,
        f"CLIPSeg + RAFT-Small Specialist ({morph}) — {vid_name}",
        ARTIFACT_DIR / "labeled_previews" / f"specialist_{stem}_contact.png", conf_thresh=0.18,
    )
    export_learned_pose_json(
        ARTIFACT_DIR / "learned_poses" / f"specialist_{stem}.json",
        vid_name, f"clipseg_rd64_plus_raft_small_{morph}", morph,
        W, H, fps, kpt_names, edges, kpts_seq, bboxes,
        notes={
            "segmentation_model": "CIDAS/clipseg-rd64-refined (Apache-2.0)",
            "flow_model": "torchvision raft_small",
            "warning": "Mask-derived anatomy; thin legs/fins under clutter may infer from template priors",
        },
    )

print("Specialist Results:", json.dumps(
    {k: {kk: vv for kk, vv in v.items() if kk != "per_keypoint_summary"} for k, v in specialist_results.items()},
    indent=2,
))
'''

CELL_7_ACINOSET_3D = r'''
# 5) Calibrated Multi-View 3D Validation Case (African-Robotics-Unit/AcinoSet)
# Separately validates true calibrated stereo 3D triangulation using synchronized DeepLabCut 2D detections
# and calibrated camera intrinsics/extrinsics, contrasting against monocular inferred depth.

ACINO_URLS = {
    "calib": "https://raw.githubusercontent.com/African-Robotics-Unit/AcinoSet/master/data/4_cam_scene_static_sba.json",
    "cam3": "https://raw.githubusercontent.com/African-Robotics-Unit/AcinoSet/master/data/Ex1Cam3EncSyncDLC_resnet101_human_pretrainedFeb18shuffle1_103000.csv",
    "cam4": "https://raw.githubusercontent.com/African-Robotics-Unit/AcinoSet/master/data/Ex1Cam4EncSyncDLC_resnet101_human_pretrainedFeb18shuffle1_103000.csv",
}
acino_dir = ARTIFACT_DIR / "tmp" / "acinoset"
acino_dir.mkdir(parents=True, exist_ok=True)

def fetch_url(url: str, dst: Path):
    urllib.request.urlretrieve(url, dst)
    return dst

calib_path = fetch_url(ACINO_URLS["calib"], acino_dir / "4_cam_scene_static_sba.json")
cam3_path = fetch_url(ACINO_URLS["cam3"], acino_dir / "cam3.csv")
cam4_path = fetch_url(ACINO_URLS["cam4"], acino_dir / "cam4.csv")

calib_data = json.loads(calib_path.read_text())
def parse_mat(rows):
    if isinstance(rows[0], str):
        return np.array([[float(v) for v in r.split()] for r in rows], dtype=np.float64)
    return np.array(rows, dtype=np.float64)

# Note: 4_cam_scene_static_sba.json stores calibrated cameras; check best matching camera pair among len(cameras)
cams_calib = []
for c in calib_data["cameras"]:
    K = parse_mat(c["k"])
    D = np.array(c["d"], dtype=np.float64).reshape(-1)
    R = parse_mat(c["r"])
    t = np.array(c["t"], dtype=np.float64).reshape(3, 1)
    cams_calib.append((K, D, R, t))

df3 = pd.read_csv(cam3_path, header=[0, 1, 2], index_col=0)
df4 = pd.read_csv(cam4_path, header=[0, 1, 2], index_col=0)
scorer3 = df3.columns.get_level_values(0)[0]
scorer4 = df4.columns.get_level_values(0)[0]
joints_3d = list(dict.fromkeys(df3[scorer3].columns.get_level_values(0)))
common_frames = df3.index.intersection(df4.index)

def triangulate_pair(cam_a, cam_b, use_fisheye=True, max_frames=300):
    Ka, Da, Ra, ta = cam_a
    Kb, Db, Rb, tb = cam_b
    Pa = np.hstack([Ra, ta])
    Pb = np.hstack([Rb, tb])
    reproj_errs_a, reproj_errs_b = [], []
    pts_3d_all = np.full((len(common_frames[:max_frames]), len(joints_3d), 3), np.nan, dtype=np.float64)

    for fi, frame_id in enumerate(common_frames[:max_frames]):
        for ji, jname in enumerate(joints_3d):
            x3 = float(df3.loc[frame_id, (scorer3, jname, "x")])
            y3 = float(df3.loc[frame_id, (scorer3, jname, "y")])
            l3 = float(df3.loc[frame_id, (scorer3, jname, "likelihood")])
            x4 = float(df4.loc[frame_id, (scorer4, jname, "x")])
            y4 = float(df4.loc[frame_id, (scorer4, jname, "y")])
            l4 = float(df4.loc[frame_id, (scorer4, jname, "likelihood")])
            if l3 < 0.85 or l4 < 0.85:
                continue
            p3 = np.array([[[x3, y3]]], dtype=np.float64)
            p4 = np.array([[[x4, y4]]], dtype=np.float64)
            if use_fisheye:
                u3 = cv2.fisheye.undistortPoints(p3, Ka, Da).reshape(2, 1)
                u4 = cv2.fisheye.undistortPoints(p4, Kb, Db).reshape(2, 1)
            else:
                u3 = cv2.undistortPoints(p3, Ka, Da).reshape(2, 1)
                u4 = cv2.undistortPoints(p4, Kb, Db).reshape(2, 1)
            X_h = cv2.triangulatePoints(Pa, Pb, u3, u4)
            X = (X_h[:3, 0] / X_h[3, 0]).astype(np.float64)
            pts_3d_all[fi, ji] = X
            # Project back to distorted pixels
            X_obj = X.reshape(1, 1, 3)
            rvec_a, _ = cv2.Rodrigues(Ra)
            rvec_b, _ = cv2.Rodrigues(Rb)
            if use_fisheye:
                proj_a, _ = cv2.fisheye.projectPoints(X_obj, rvec_a, ta, Ka, Da)
                proj_b, _ = cv2.fisheye.projectPoints(X_obj, rvec_b, tb, Kb, Db)
            else:
                proj_a, _ = cv2.projectPoints(X_obj, rvec_a, ta, Ka, Da)
                proj_b, _ = cv2.projectPoints(X_obj, rvec_b, tb, Kb, Db)
            reproj_errs_a.append(float(np.linalg.norm(proj_a.reshape(2) - np.array([x3, y3]))))
            reproj_errs_b.append(float(np.linalg.norm(proj_b.reshape(2) - np.array([x4, y4]))))
    return pts_3d_all, reproj_errs_a, reproj_errs_b

# Evaluate camera pair mapping cleanly (check all ordered pairs of len(cams_calib) under fisheye vs pinhole)
best_res = None
for i in range(len(cams_calib)):
    for j in range(len(cams_calib)):
        if i == j:
            continue
        for fish in (True, False):
            pts3d, ea, eb = triangulate_pair(cams_calib[i], cams_calib[j], use_fisheye=fish, max_frames=200)
            if ea and eb:
                med = float(np.median(ea + eb))
                if best_res is None or med < best_res[0]:
                    best_res = (med, i, j, fish, pts3d, ea, eb)

med_err, idx_a, idx_b, used_fisheye, pts3d_arr, errs_a, errs_b = best_res
# Rigid 3D bone lengths in meters across valid frames
BONE_PAIRS_3D = [
    ("hip1", "knee1"), ("knee1", "ankle1"),
    ("hip2", "knee2"), ("knee2", "ankle2"),
    ("shoulder1", "elbow1"), ("elbow1", "wrist1"),
    ("shoulder2", "elbow2"), ("elbow2", "wrist2"),
    ("forehead", "chin"),
]
j_map = {n: i for i, n in enumerate(joints_3d)}
bone_stats_3d = {}
cvs = []
for a, b in BONE_PAIRS_3D:
    ia, ib = j_map[a], j_map[b]
    valid = ~np.isnan(pts3d_arr[:, ia, 0]) & ~np.isnan(pts3d_arr[:, ib, 0])
    if np.sum(valid) >= 10:
        lens = np.linalg.norm(pts3d_arr[valid, ia] - pts3d_arr[valid, ib], axis=1)
        cv = float(np.std(lens) / max(np.mean(lens), 1e-6) * 100.0)
        cvs.append(cv)
        bone_stats_3d[f"{a}->{b}"] = {
            "mean_m": round(float(np.mean(lens)), 4),
            "std_m": round(float(np.std(lens)), 4),
            "cv_pct": round(cv, 2),
            "valid_frames": int(np.sum(valid)),
        }

acinoset_summary = {
    "source": "African-Robotics-Unit/AcinoSet (4_cam_scene_static_sba.json + Ex1Cam3/Ex1Cam4 synced DLC detections)",
    "camera_count_in_json": len(cams_calib),
    "matched_calib_indices": [idx_a, idx_b],
    "camera_model": "fisheye" if used_fisheye else "pinhole",
    "frames_evaluated": int(pts3d_arr.shape[0]),
    "triangulated_joint_observations": len(errs_a),
    "mean_2d_reprojection_error_px": round(float(np.mean(errs_a + errs_b)), 3),
    "median_2d_reprojection_error_px": round(med_err, 3),
    "mean_3d_bone_length_cv_pct": round(float(np.mean(cvs)), 2) if cvs else None,
    "bone_length_stats_3d": bone_stats_3d,
}
(ARTIFACT_DIR / "multiview_3d" / "acinoset_multiview_3d.json").write_text(json.dumps(acinoset_summary, indent=2))

# Render summary figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor="#11161d")
ax1.hist(errs_a + errs_b, bins=30, color="#39e5b6", edgecolor="#0b1015")
ax1.set_facecolor("#161d26")
ax1.set_title(f"AcinoSet 2D Reprojection Error (median={med_err:.2f} px)", color="#f2f6fc")
ax1.set_xlabel("Error (pixels @ 1920x1080)", color="#dbe4f0")
ax1.tick_params(colors="#dbe4f0")

names_b = list(bone_stats_3d.keys())
means_b = [bone_stats_3d[k]["mean_m"] for k in names_b]
stds_b = [bone_stats_3d[k]["std_m"] for k in names_b]
ax2.barh(names_b, means_b, xerr=stds_b, color="#58a6ff", ecolor="#ff7b72", capsize=3)
ax2.set_facecolor("#161d26")
ax2.set_title("Calibrated 3D Triangulated Bone Lengths (+/- 1 std, m)", color="#f2f6fc")
ax2.tick_params(colors="#dbe4f0")
plt.tight_layout()
fig.savefig(ARTIFACT_DIR / "labeled_previews" / "acinoset_multiview_3d_summary.png", dpi=140, facecolor="#11161d")
plt.close(fig)

print("AcinoSet Calibrated 3D Summary:", json.dumps(acinoset_summary, indent=2))
'''

CELL_8_SUMMARY = r'''
# 6) Consolidate complete experiment metrics & verify all artifacts

master_report = {
    "experiment": "Leocherd Iris Energy Learned Creature Pose GPU Benchmark",
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "environment": env_info,
    "datasets": {
        "real_videos_kaggle": "mtaezeemtariqmatta/iris-real-creature-validation-videos",
        "ap10k_kaggle": "imllti/ap-10k (CC-BY-SA-4.0)",
        "acinoset_multiview": "African-Robotics-Unit/AcinoSet",
        "ap10k_split_summary": cow_summary,
    },
    "quadruped_benchmark": {
        "ap10k_heldout_test": {
            "dlc_superanimal_quadruped_zeroshot_15kpt": dlc_ap10k_cow_eval,
            "ap10k_untrained_resnet50_baseline": baseline_untrained_cow,
            "ap10k_stage1_all_quadrupeds_test": after_stage1_test,
            "ap10k_stage2_cow_finetuned_test": finetuned_cow_test,
            "training_history": hist1 + hist2,
        },
        "real_cow_videos_dlc_superanimal": dlc_quad_video_results,
        "real_cow_videos_ap10k_finetuned": ap10k_real_cow_results,
    },
    "avian_benchmark": avian_results,
    "non_quadruped_specialists": specialist_results,
    "multiview_3d_validation": acinoset_summary,
    "artifact_inventory": {
        "checkpoints": sorted([p.name for p in (ARTIFACT_DIR / "checkpoints").glob("*")]),
        "learned_poses": sorted([p.name for p in (ARTIFACT_DIR / "learned_poses").glob("*")]),
        "labeled_previews_png": sorted([p.name for p in (ARTIFACT_DIR / "labeled_previews").glob("*.png")]),
        "labeled_previews_mp4": sorted([p.name for p in (ARTIFACT_DIR / "labeled_previews").glob("*.mp4")]),
        "multiview_3d": sorted([p.name for p in (ARTIFACT_DIR / "multiview_3d").glob("*")]),
    },
}

out_json = ARTIFACT_DIR / "kaggle_experiment_metrics.json"
out_json.write_text(json.dumps(master_report, indent=2))
shutil.rmtree(ARTIFACT_DIR / "tmp", ignore_errors=True)
print("Saved consolidated metrics to:", out_json)
print("Inventory:", json.dumps(master_report["artifact_inventory"], indent=2))
'''


def main() -> None:
    cells: List[dict] = [
        _md_cell(CELL_0_MD),
        _code_cell(CELL_1_SETUP),
        _code_cell(CELL_2_HELPERS),
        _code_cell(CELL_3_AP10K_INSPECT),
        _code_cell(CELL_4_DLC_QUADRUPED),
        _code_cell(CELL_5_AP10K_FINETUNE),
        _code_cell(CELL_6_AVIAN_AND_SPECIALISTS),
        _code_cell(CELL_7_ACINOSET_3D),
        _code_cell(CELL_8_SUMMARY),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    out_path = Path(__file__).resolve().parent / "creature_pose_gpu.ipynb"
    out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Wrote {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
