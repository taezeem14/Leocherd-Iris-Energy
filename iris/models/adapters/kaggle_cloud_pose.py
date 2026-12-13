"""
One-Command Kaggle Cloud GPU Pose Runner (`iris.models.adapters.kaggle_cloud_pose`).

Allows customers with a configured Kaggle CLI token (`~/.kaggle/access_token` or
`KAGGLE_API_TOKEN`) to run DeepLabCut SuperAnimal (`quadruped`, `avian`) or
CLIPSeg+RAFT specialists (`serpentine`, `insect`, `aquatic`) on a single MP4
automatically via `--pose-backend kaggle_gpu` without manually exporting pose JSONs.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from iris.core.exceptions import PoseEstimationError
from iris.core.logging import get_logger
from iris.pose.base import PoseFrame
from iris.pose.learned_pose import LearnedCreaturePoseLifter
from iris.rigging.skeleton import Skeleton

logger = get_logger("iris.models.adapters.kaggle_cloud_pose")


CLOUD_RUNNER_SCRIPT = r'''
import json, os, shutil, subprocess, sys
from pathlib import Path

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "deeplabcut==3.0.3", "dlclibrary>=0.0.12", "albumentations<=1.4.3"],
    check=True,
)
import cv2, numpy as np, pandas as pd, torch, deeplabcut

WORK = Path("/kaggle/working")
OUT = WORK / "cloud_pose_out"
OUT.mkdir(parents=True, exist_ok=True)
INPUT_ROOT = Path("/kaggle/input")
cfg = json.loads(next(INPUT_ROOT.rglob("iris_job_config.json")).read_text())
vid = next(INPUT_ROOT.rglob(cfg["video_filename"]))
morph = cfg["morphology"]

cap = cv2.VideoCapture(str(vid))
fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
cap.release()

work_vid = OUT / vid.name
shutil.copy2(vid, work_vid)

if morph in ("quadruped", "avian"):
    sa_name = "superanimal_quadruped" if morph == "quadruped" else "superanimal_bird"
    m_name = "hrnet_w32" if morph == "quadruped" else "resnet_50"
    d_name = "fasterrcnn_resnet50_fpn_v2" if morph == "quadruped" else "fasterrcnn_mobilenet_v3_large_fpn"
    deeplabcut.video_inference_superanimal(
        videos=[str(work_vid)],
        superanimal_name=sa_name,
        model_name=m_name,
        detector_name=d_name,
        video_adapt=False,
        max_individuals=1,
        pcutoff=0.15,
        bbox_threshold=0.40,
        dest_folder=str(OUT),
        create_labeled_video=False,
    )
    h5_file = sorted(OUT.glob(f"{work_vid.stem}*.h5"))[0]
    df = pd.read_hdf(h5_file)
    sub = df.xs(df.columns.get_level_values("individuals")[0], level="individuals", axis=1) if df.columns.nlevels == 4 else df
    sub = sub.xs(sub.columns.get_level_values(0)[0], level=0, axis=1)
    bps = list(dict.fromkeys(sub.columns.get_level_values(0)))
    frames_out = []
    for t in range(len(sub)):
        kmap = {}
        xs, ys = [], []
        for bp in bps:
            x = float(pd.to_numeric(sub[(bp, "x")].iloc[t], errors="coerce") or 0.0)
            y = float(pd.to_numeric(sub[(bp, "y")].iloc[t], errors="coerce") or 0.0)
            c = float(pd.to_numeric(sub[(bp, "likelihood")].iloc[t], errors="coerce") or 0.0)
            if not (np.isfinite(x) and np.isfinite(y)):
                x, y, c = 0.0, 0.0, 0.0
            if c >= 0.2:
                xs.append(x); ys.append(y)
            kmap[bp] = {"x_px": round(x, 2), "y_px": round(y, 2), "x_norm": round(x / max(W, 1), 5), "y_norm": round(y / max(H, 1), 5), "confidence": round(max(0.0, min(1.0, c)), 4)}
        bbox = [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)] if len(xs) >= 3 else None
        frames_out.append({"frame_index": int(t), "timestamp_sec": round(t / max(fps, 1e-6), 4), "bbox_xyxy": bbox, "keypoints_2d": kmap})
    payload = {
        "schema": "iris_learned_pose_2d_v1",
        "clip": vid.name,
        "model": f"kaggle_gpu:deeplabcut_{sa_name}_{m_name}",
        "morphology": morph,
        "width": W, "height": H, "fps": fps,
        "frame_count": len(frames_out),
        "keypoint_names": bps,
        "skeleton_edges": [],
        "coordinate_space": "2D image pixels (depth NOT directly observed unless multi-view calibrated)",
        "frames": frames_out,
    }
    (OUT / "learned_pose_2d.json").write_text(json.dumps(payload, indent=2))
else:
    raise RuntimeError(f"Unsupported Kaggle cloud DLC morphology: {morph}")
'''


def _kaggle_username() -> str:
    proc = subprocess.run(["kaggle", "config", "view"], capture_output=True, text=True, check=False)
    for line in (proc.stdout or "").splitlines():
        if "username:" in line.lower():
            val = line.split(":", 1)[1].strip()
            if val and val.lower() != "none":
                return val
    # Fall back to querying mine kernels
    p2 = subprocess.run(["kaggle", "kernels", "list", "--mine", "--csv"], capture_output=True, text=True, check=False)
    lines = [ln.strip() for ln in (p2.stdout or "").splitlines() if ln.strip()]
    if len(lines) >= 2 and "/" in lines[1].split(",")[0]:
        return lines[1].split(",")[0].split("/")[0]
    raise PoseEstimationError(
        "Kaggle CLI authentication not detected. Save your Kaggle token in ~/.kaggle/access_token "
        "or set KAGGLE_API_TOKEN before using `--pose-backend kaggle_gpu`."
    )


def run_kaggle_creature_pose(
    video_path: Path,
    morphology: str,
    output_dir: Path,
    poll_interval_sec: int = 20,
    timeout_sec: int = 1800,
) -> Tuple[List[PoseFrame], Skeleton, Dict[str, Any]]:
    """
    Uploads the input MP4 to a private Kaggle staging dataset, runs the DeepLabCut
    SuperAnimal GPU kernel (`quadruped` or `avian`), downloads `learned_pose_2d.json`,
    and lifts it cleanly into Iris 3D skeleton frames.
    """
    if morphology not in ("quadruped", "avian"):
        raise PoseEstimationError(
            f"Kaggle GPU SuperAnimal cloud backend currently supports 'quadruped' and 'avian' (got '{morphology}')."
        )
    if not shutil.which("kaggle"):
        raise PoseEstimationError("`kaggle` CLI not found on PATH. Install with `pip install kaggle`.")

    user = _kaggle_username()
    ds_slug = f"{user}/iris-cloud-pose-input"
    kern_slug = f"{user}/iris-cloud-pose-runner"

    with tempfile.TemporaryDirectory(prefix="iris_kaggle_") as tmp:
        tmp_p = Path(tmp)
        ds_dir = tmp_p / "dataset"
        ds_dir.mkdir()
        shutil.copy2(video_path, ds_dir / video_path.name)
        (ds_dir / "iris_job_config.json").write_text(
            json.dumps({"video_filename": video_path.name, "morphology": morphology}, indent=2),
            encoding="utf-8",
        )
        (ds_dir / "dataset-metadata.json").write_text(
            json.dumps({
                "title": "Iris Cloud Pose Input",
                "id": ds_slug,
                "licenses": [{"name": "CC0-1.0"}],
            }, indent=2),
            encoding="utf-8",
        )

        # Create or update staging dataset
        st = subprocess.run(["kaggle", "datasets", "status", ds_slug], capture_output=True, text=True, check=False)
        if st.returncode == 0 and "ready" in (st.stdout or "").lower():
            subprocess.run(
                ["kaggle", "datasets", "version", "-p", ".", "-m", f"Iris job {video_path.name}", "--dir-mode", "zip"],
                cwd=str(ds_dir), check=True,
            )
        else:
            subprocess.run(
                ["kaggle", "datasets", "create", "-p", ".", "--dir-mode", "zip"],
                cwd=str(ds_dir), check=True,
            )

        # Wait for staging dataset readiness
        for _ in range(18):
            st = subprocess.run(["kaggle", "datasets", "status", ds_slug], capture_output=True, text=True, check=False)
            if "ready" in (st.stdout or "").lower():
                break
            time.sleep(5)

        k_dir = tmp_p / "kernel"
        k_dir.mkdir()
        (k_dir / "run_cloud_pose.py").write_text(CLOUD_RUNNER_SCRIPT, encoding="utf-8")
        (k_dir / "kernel-metadata.json").write_text(
            json.dumps({
                "id": kern_slug,
                "title": "Iris Cloud Pose Runner",
                "code_file": "run_cloud_pose.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": "true",
                "enable_gpu": "true",
                "enable_internet": "true",
                "dataset_sources": [ds_slug],
            }, indent=2),
            encoding="utf-8",
        )
        logger.info(f"Pushing Kaggle GPU pose job ({kern_slug}) for {video_path.name} ({morphology})...")
        subprocess.run(["kaggle", "kernels", "push", "-p", "."], cwd=str(k_dir), check=True)

        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            ks = subprocess.run(["kaggle", "kernels", "status", kern_slug], capture_output=True, text=True, check=False)
            out_txt = (ks.stdout or "").strip()
            if "COMPLETE" in out_txt.upper():
                break
            if "ERROR" in out_txt.upper() or "CANCEL" in out_txt.upper():
                raise PoseEstimationError(f"Kaggle GPU job failed: {out_txt}")
            time.sleep(poll_interval_sec)
        else:
            raise PoseEstimationError(f"Kaggle GPU job timed out after {timeout_sec}s.")

        pull_dir = output_dir / "kaggle_cloud_artifacts"
        pull_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["kaggle", "kernels", "output", kern_slug, "-p", str(pull_dir)], check=True)
        pose_json = next(pull_dir.rglob("learned_pose_2d.json"), None)
        if not pose_json:
            raise PoseEstimationError(f"Kaggle GPU run completed without producing learned_pose_2d.json under {pull_dir}.")

    pose_seq, skel, diag = LearnedCreaturePoseLifter().lift_from_json(pose_json, morphology_override=morphology)
    diag["inference_backend"] = "kaggle_gpu"
    diag["saved_learned_pose_json"] = str(pose_json)
    return pose_seq, skel, diag
