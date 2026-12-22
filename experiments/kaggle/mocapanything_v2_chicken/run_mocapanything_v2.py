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

    # 7. Run custom rig preprocessing Stages 1-8 (proven rc=0 in 103s on Kaggle v2!)
    # Note: Stage 9 (render_bvh_videos_fast) launches Blender EEVEE OpenGL which hangs/cancels
    # Kaggle headless containers, so we render zoo/image/ via pure-Python CPU painter's Z-buffer below!
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["BLENDER"] = str(blender_bin)
    env["BLENDER_BIN"] = ""
    env["PYTHON"] = sys.executable
    env["ALIGN_REF_DIR"] = str(repo_dir / "examples" / "custom_rig" / "align_ref")
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    run_cmd(
        "STAGES='move_fbx,fix_fbx,extract_char,align_faces,rotate_bvh,extract_pose,species_info,scale_cache' "
        "DATA_ROOT=Truebone_Z-OO ZOO_ROOT=zoo ALIGN_REF_DIR=examples/custom_rig/align_ref "
        "bash preprocess/run_pipeline.sh",
        cwd=repo_dir,
        env=env,
        label="06_preprocess_stages_1_to_8",
        check=True,
        timeout=600,
    )

    # 7b. Pure-Python CPU renderer for zoo/image/ (zero Blender EEVEE/OpenGL dependency!)
    cpu_render_py = WORK / "cpu_render_zoo_images.py"
    cpu_render_py.write_text(r'''
import os, sys, glob, math, shutil
from pathlib import Path
import numpy as np
import cv2
import trimesh

repo_dir = Path("/kaggle/working/MocapAnything")
sys.path.insert(0, str(repo_dir))
from utils.mesh import BVH, extract_mesh_from_bvh
from utils.common import get_diameter

zoo_root = repo_dir / "zoo"
char_dir = zoo_root / "characters_face_zplus" / "IrisChicken"
bvh_files = sorted(glob.glob(str(zoo_root / "bvh" / "*" / "*.bvh")))
print(f"CPU rendering {len(bvh_files)} BVH views into zoo/image/ ...", flush=True)

skin_path = char_dir / "skinning_weights.npy"
if not skin_path.exists():
    skin_path = char_dir / "skin_weights.npy"
base_obj = char_dir / "base_mesh.obj"
base_tm = trimesh.load(str(base_obj), force="mesh", process=False)
faces = np.asarray(base_tm.faces, dtype=np.int32)

# Check if diffuse PNG texture exists next to base_mesh.obj
tex_rgb = None
uvs = getattr(base_tm.visual, "uv", None)
for cand in sorted(char_dir.glob("*.png")):
    img = cv2.imread(str(cand))
    if img is not None:
        tex_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        print(f"Using texture {cand.name} {tex_rgb.shape}", flush=True)
        break
if tex_rgb is not None and uvs is not None and len(uvs) == len(base_tm.vertices):
    f_uv = (uvs[faces[:, 0]] + uvs[faces[:, 1]] + uvs[faces[:, 2]]) / 3.0
    th_i, tw_i = tex_rgb.shape[:2]
    uu = np.clip(np.mod(f_uv[:, 0], 1.0) * (tw_i - 1), 0, tw_i - 1).astype(np.int32)
    vv = np.clip((1.0 - np.mod(f_uv[:, 1], 1.0)) * (th_i - 1), 0, th_i - 1).astype(np.int32)
    face_rgb = tex_rgb[vv, uu].astype(np.float32)
else:
    face_rgb = np.full((len(faces), 3), [196, 154, 110], dtype=np.float32)

def render_frame(verts, faces, face_rgb, size=512):
    # Camera placed at negative Z looking toward +Z (matches render_bvh_videos_fast.py!)
    mn, mx = verts.min(axis=0), verts.max(axis=0)
    center = 0.5 * (mn + mx)
    span = max(0.3, float(np.linalg.norm(mx - mn)))
    eye = center + np.array([0.0, span * 0.12, -span * 2.1], dtype=np.float32)
    fwd = center - eye
    fwd /= max(1e-6, float(np.linalg.norm(fwd)))
    up0 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, up0)
    right /= max(1e-6, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    rel = verts - eye
    xc, yc, zc = rel @ right, rel @ up, rel @ fwd
    f_len = 0.5 * size / math.tan(math.radians(36.0 * 0.5))
    zs = np.maximum(zc, 0.05)
    px = (0.5 * size + (xc / zs) * f_len).astype(np.float32)
    py = (0.5 * size - (yc / zs) * f_len).astype(np.float32)
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fl[fl < 1e-8] = 1.0
    fn /= fl
    key = np.array([0.45, 0.65, -0.60], dtype=np.float32); key /= np.linalg.norm(key)
    diff = np.clip(0.38 + 0.72 * np.maximum(0.0, fn @ key), 0.25, 1.15)[:, None]
    srgb = np.clip(face_rgb * diff, 0, 255).astype(np.uint8)
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    depths = (zc[faces[:, 0]] + zc[faces[:, 1]] + zc[faces[:, 2]]) / 3.0
    for fi in np.argsort(-depths):
        if depths[fi] <= 0.05:
            continue
        i0, i1, i2 = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        tri = np.array([[px[i0], py[i0]], [px[i1], py[i1]], [px[i2], py[i2]]], dtype=np.int32)
        c = srgb[fi]
        cv2.fillConvexPoly(canvas, tri, (int(c[2]), int(c[1]), int(c[0])), lineType=cv2.LINE_AA)
    return canvas

for bp in bvh_files:
    bp_p = Path(bp)
    motion_name = bp_p.parent.name
    view = bp_p.stem
    anim, _, _ = BVH.load(bp)
    bl = np.linalg.norm(anim.offsets, axis=1)
    diam, _ = get_diameter(anim.parents, bl)
    scale = 1.0 / max(diam, 1e-4)
    tmp_mesh = Path("/tmp/ma_mesh_seq") / motion_name / view
    if tmp_mesh.exists():
        shutil.rmtree(tmp_mesh)
    tmp_mesh.mkdir(parents=True, exist_ok=True)
    extract_mesh_from_bvh(
        bp, str(base_obj), str(tmp_mesh), str(skin_path),
        unicube=False, vis_skeleton=False, return_root_pos=True,
        mesh_format="obj", scale=scale, mesh_scale=1.0, azim=0.0,
    )
    img_dir = zoo_root / "image" / motion_name / view
    img_dir.mkdir(parents=True, exist_ok=True)
    objs = sorted(tmp_mesh.glob("*.obj"))
    # Keep first 16 frames per yaw view (plenty for DINOv2 reference embeddings, super fast!)
    for idx, op in enumerate(objs[:16]):
        tm = trimesh.load(str(op), force="mesh", process=False)
        fr = render_frame(np.asarray(tm.vertices, dtype=np.float32), faces if len(tm.faces) == len(faces) else np.asarray(tm.faces, dtype=np.int32), face_rgb)
        cv2.imwrite(str(img_dir / f"{idx:06d}.png"), fr)
    shutil.rmtree(tmp_mesh, ignore_errors=True)
    print(f"  rendered {motion_name}/{view}: {min(len(objs), 16)} PNGs", flush=True)
''', encoding="utf-8")
    run_cmd(f"{sys.executable} {cpu_render_py}", cwd=repo_dir, env=env, label="06b_cpu_render_zoo_images", check=True, timeout=600)

    # 7c. Stage 14b: DINOv2 + RMBG reference embeddings on GPU
    run_cmd(
        "STAGES='preprocess_image_only' DATA_ROOT=Truebone_Z-OO ZOO_ROOT=zoo bash preprocess/run_pipeline.sh",
        cwd=repo_dir,
        env=env,
        label="06c_preprocess_image_only",
        check=True,
        timeout=600,
    )

    # Disable Blender EEVEE mesh render inside inference.yaml so video2pose2rot finishes cleanly
    # and exports .bvh, .npy, .glb, and skeleton comparison .mp4!
    inf_yaml = repo_dir / "examples" / "custom_rig" / "inference.yaml"
    if inf_yaml.exists():
        txt = inf_yaml.read_text(encoding="utf-8")
        txt = txt.replace('blender_path: "./blender_mocapanything.sh"', 'blender_path: null')
        inf_yaml.write_text(txt, encoding="utf-8")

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

    # Collect every generated artifact (.mp4, .bvh, .npy, .glb, .png, .json) into /kaggle/working/mocapanything_v2_out/
    collected = []
    out_inf = repo_dir / "outputs" / "custom_rig"
    if out_inf.exists():
        for fp in out_inf.rglob("*"):
            if fp.is_file() and fp.suffix.lower() in (".mp4", ".bvh", ".npy", ".glb", ".png", ".json"):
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
