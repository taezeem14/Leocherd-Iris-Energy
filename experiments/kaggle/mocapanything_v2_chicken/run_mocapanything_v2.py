"""
Private Kaggle GPU Runner: MoCapAnything V2 vs. Iris Chicken Custom Rig Comparison.

Runs `phongdaot/MocapAnything` (V2 `video2pose2rot`, MIT code & weights; note third-party
`briaai/RMBG-1.4` license & Truebones Zoo training-data notice documented in report) on
public Wikimedia chicken videos (`real_rooster_clear.mp4`, `real_hen_and_chicks.mp4`,
`real_chicken_kanagawa_2025.mp4`) using our exported Iris chicken FBX rig (`IrisChicken.fbx`)
through the official `examples/custom_rig/` workflow.

Saves all generated `.bvh`, `.npy`, `*_final.mp4` previews, timing/VRAM telemetry,
and full stage logs to `/kaggle/working/mocapanything_v2_out/`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "mocapanything_v2_out"
OUT.mkdir(parents=True, exist_ok=True)
INPUT_ROOT = Path("/kaggle/input")

LOG_LINES = []


def run_cmd(cmd, cwd=None, env=None, label="", check=True, timeout=1800):
    print(f"\n>>> [{label}] {cmd}", flush=True)
    t0 = time.time()
    p = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        shell=isinstance(cmd, str),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines = []
    try:
        assert p.stdout is not None
        for line in p.stdout:
            print(line, end="", flush=True)
            lines.append(line)
            if time.time() - t0 > timeout:
                p.kill()
                lines.append(f"\n[TIMEOUT after {timeout}s]\n")
                break
        rc = p.wait(timeout=10)
    except Exception as exc:
        p.kill()
        rc = -9
        lines.append(f"\n[EXCEPTION: {exc}]\n")
    dt = round(time.time() - t0, 2)
    full = "".join(lines)
    tail = full[-4000:]
    print(f"<<< [{label}] rc={rc} ({dt}s)", flush=True)
    LOG_LINES.append({"label": label, "cmd": str(cmd), "rc": rc, "sec": dt, "tail": tail})
    (OUT / f"{label}.log").write_text(full, encoding="utf-8")
    if check and rc != 0:
        raise RuntimeError(f"Step '{label}' failed with rc={rc}")
    return type("Res", (), {"returncode": rc, "stdout": full})()


report = {"status": "started", "stages": LOG_LINES, "licenses": {
    "mocapanything_v2_code": "MIT",
    "mocapanything_v2_weights": "MIT",
    "dinov2_large": "Apache-2.0 (Meta)",
    "rmbg_1_4": "BRIA AI license (NON-COMMERCIAL unless licensed separately!)",
    "truebones_zoo_training_data": "Truebones Zoo terms (NOT MIT; restricts redistribution)",
    "test_videos": "Wikimedia Commons (real_rooster_clear CC BY-SA 4.0, real_hen_and_chicks CC BY-SA 4.0, real_chicken_kanagawa_2025 CC BY 4.0)",
}}

try:
    import torch
    report["gpu"] = {
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch_version": torch.__version__,
    }

    # 1. Locate private test dataset files
    fbx_hits = list(INPUT_ROOT.rglob("IrisChicken.fbx"))
    walk_hits = list(INPUT_ROOT.rglob("IrisChicken-Walk.fbx"))
    assert fbx_hits, f"IrisChicken.fbx missing under {INPUT_ROOT}"
    vid_names = ["real_rooster_clear.mp4", "real_hen_and_chicks.mp4", "real_chicken_kanagawa_2025.mp4"]
    found_vids = {vn: next(INPUT_ROOT.rglob(vn), None) for vn in vid_names}
    print("Found inputs:", fbx_hits[0], {k: str(v) for k, v in found_vids.items()}, flush=True)

    # 2. Download portable Blender 4.2.3 LTS (Linux x64) for custom-rig preprocessing & mesh render
    blender_dir = WORK / "blender"
    blender_bin = blender_dir / "blender-4.2.3-linux-x64" / "blender"
    if not blender_bin.exists():
        blender_dir.mkdir(parents=True, exist_ok=True)
        run_cmd(
            "wget -q https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz -O /tmp/blender.tar.xz "
            "&& tar -xf /tmp/blender.tar.xz -C /kaggle/working/blender && rm -f /tmp/blender.tar.xz",
            label="01_install_blender",
        )
    assert blender_bin.exists(), f"Blender binary missing at {blender_bin}"
    run_cmd(f"{blender_bin} --version", label="01b_blender_check", check=False, timeout=60)

    # 3. Clone MoCapAnything V2 repo
    repo_dir = WORK / "MocapAnything"
    if not repo_dir.exists():
        run_cmd(f"git clone --depth 1 https://github.com/phongdaot/MocapAnything.git {repo_dir}", label="02_clone_repo")

    # 4. Install dependencies (preserve Kaggle CUDA torch!)
    run_cmd(
        f"{sys.executable} -m pip install -q roma trimesh scikit-image huggingface_hub transformers imageio-ffmpeg pyyaml timm einops gradio matplotlib scipy opencv-python pillow tqdm",
        label="03_pip_deps",
    )

    # 5. Download MoCapAnything V2 pretrained weights from Hugging Face
    ckpt_dir = repo_dir / "checkpoints"
    run_cmd(
        f"{sys.executable} -c \"from huggingface_hub import snapshot_download; "
        f"snapshot_download('kehong/MoCapAnythingV2-weights', local_dir='{ckpt_dir}')\"",
        label="04_download_weights",
    )
    print("Downloaded checkpoints:", [p.name for p in ckpt_dir.rglob("*") if p.is_file()][:20], flush=True)

    # 6. Stage our IrisChicken FBX rig & real internet chicken videos
    rig_dir = repo_dir / "Truebone_Z-OO" / "IrisChicken"
    rig_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fbx_hits[0], rig_dir / "IrisChicken.fbx")
    shutil.copyfile(walk_hits[0] if walk_hits else fbx_hits[0], rig_dir / "IrisChicken-Walk.fbx")

    vid_dir = repo_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    for vn, vp in found_vids.items():
        if vp is not None:
            # Filename prefix MUST match rig folder name: `IrisChicken#<name>.mp4`
            shutil.copyfile(vp, vid_dir / f"IrisChicken#{vn}")

    # Supply explicit Blender-space facing direction (`[0, -1, 0]` verified locally on IrisChicken.fbx:
    # Blender Z-up imports Hips=[0,0.055,0.255], Head=[0,-0.175,0.475], Beak=[0,-0.236,0.464], Tail_3=[0,0.222,0.415])
    align_dir = repo_dir / "examples" / "custom_rig" / "align_ref" / "IrisChicken"
    align_dir.mkdir(parents=True, exist_ok=True)
    run_cmd(
        f"{sys.executable} -c \"import numpy as np; np.save('{align_dir}/front.npy', np.array([0.0, -1.0, 0.0], dtype=np.float32))\"",
        label="05_write_front_npy",
    )

    # Record cloned repo commit SHA & GPU status
    git_sha = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    report["mocapanything_commit"] = git_sha
    report["front_npy_blender_space"] = [0.0, -1.0, 0.0]

    # 7. Run custom rig preprocessing (`examples/custom_rig/run.sh IrisChicken`)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["BLENDER"] = str(blender_bin)
    env["BLENDER_BIN"] = str(blender_bin)
    env["PYTHON"] = sys.executable
    env["ALIGN_REF_DIR"] = str(repo_dir / "examples" / "custom_rig" / "align_ref")
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    run_cmd("bash examples/custom_rig/run.sh IrisChicken", cwd=repo_dir, env=env, label="06_custom_rig_preprocess", check=False, timeout=600)

    # If preprocessing halted on leaf-bone removal, log details cleanly and try without fix_fbx leaf deletion!
    if not (repo_dir / "zoo" / "species_info_dict.npy").exists():
        print("[RETRY] species_info_dict.npy missing; retrying with skip-fix_fbx stages...", flush=True)
        run_cmd(
            "STAGES='move_fbx,extract_char,align_faces,rotate_bvh,extract_pose,species_info,scale_cache,render_videos,extract_frames,preprocess_image_only' "
            "DATA_ROOT=Truebone_Z-OO ZOO_ROOT=zoo ALIGN_REF_DIR=examples/custom_rig/align_ref "
            "bash preprocess/run_pipeline.sh",
            cwd=repo_dir,
            env=env,
            label="06b_retry_skip_fix_fbx",
            check=False,
            timeout=1200,
        )

    # Capture directory diagnostics inside zoo/characters_face_zplus/
    chars_dir = repo_dir / "zoo" / "characters_face_zplus"
    if chars_dir.exists():
        report["aligned_chars_listing"] = sorted(str(p.relative_to(repo_dir)) for p in chars_dir.rglob("*") if p.is_file())[:40]
        fn = chars_dir / "IrisChicken" / "front.npy"
        if fn.exists():
            import numpy as np
            report["used_front_npy"] = np.load(fn).tolist()

    # 8. Run MoCapAnything V2 `video2pose2rot` inference!
    inf_p = run_cmd(
        f"{sys.executable} -m inference.video2pose2rot --config examples/custom_rig/inference.yaml",
        cwd=repo_dir,
        env=env,
        label="07_video2pose2rot_inference",
        check=False,
        timeout=1200,
    )

    # Collect every generated artifact (.mp4, .bvh, .npy, .json) into /kaggle/working/mocapanything_v2_out/
    collected = []
    out_inf = repo_dir / "outputs" / "custom_rig"
    if out_inf.exists():
        for fp in out_inf.rglob("*"):
            if fp.is_file() and fp.suffix.lower() in (".mp4", ".bvh", ".npy", ".png", ".json"):
                dst = OUT / "predictions" / fp.relative_to(out_inf)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(fp, dst)
                collected.append(str(dst.relative_to(OUT)))

    # Record nvidia-smi snapshot & cleanup huge cloned repo/blender before Kaggle zips outputs
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
        report["gpu"]["nvidia_smi"] = smi
    except Exception:
        pass
    report["collected_files"] = collected
    report["status"] = "COMPLETE_WITH_OUTPUTS" if collected else "RAN_NO_PREDICTION_FILES"

    # Cleanup large caches so Kaggle output download stays lightweight
    shutil.rmtree(repo_dir, ignore_errors=True)
    shutil.rmtree(blender_dir, ignore_errors=True)

except Exception as exc:
    report["status"] = "FAILED"
    report["error"] = str(exc)
    print("FATAL:", exc, flush=True)

(OUT / "mocapanything_v2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({"status": report["status"], "n_files": len(report.get("collected_files", []))}, indent=2), flush=True)
