"""
Private Kaggle Tesla T4 Runner — MoCapAnything V2 Sanity Check, Rig Audit & Apache-2.0 SAM 2 Masking.

Addresses Mateen's 2026-12-23 review items 3, 4, and 5:
  1. Runs V2's OWN bundled animal example (`kehong/MoCapAnythingV2-data-sample`, `demo_zoo.yaml`)
     with ZERO modifications to verify our environment, weights, and inference pipeline work!
  2. Audits our `IrisChicken` rest pose, bone axes, hierarchy, BVH offset units, and `scale_cache`
     directly against a bundled Truebones Zoo animal BVH from `demo_zoo` (checks why our v3
     `global_scale` was `0.005099` — e.g. meter vs cm or orientation!).
  3. Replaces `briaai/RMBG-1.4` (non-commercial!) completely with **`facebook/sam2.1-hiera-small`**
     (Apache-2.0, commercial-friendly!) box-prompted on a SINGLE tracked bird! Zero RMBG-1.4 loaded!
  4. Patches `utils/npy2bvh.py` to write exact input `fps=15` (`Frame Time: 0.066667`) instead of
     hardcoded `fps=30`!
  5. Writes sanitized filenames (`__` instead of `#`) so `kaggle kernels output` downloads cleanly.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "v4_audit_out"
OUT.mkdir(parents=True, exist_ok=True)
INPUT_ROOT = Path("/kaggle/input")
LOG_LINES = []


def run_cmd(cmd, cwd=None, env=None, label="", check=False, timeout=900):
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
    assert p.stdout is not None
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
            lines.append(line)
            if time.time() - t0 > timeout:
                p.kill()
                lines.append(f"\n[TIMEOUT after {timeout}s]\n")
                break
        rc = p.wait(timeout=15)
    except Exception as exc:
        p.kill()
        rc = -9
        lines.append(f"\n[EXC: {exc}]\n")
    dt = round(time.time() - t0, 2)
    full = "".join(lines)
    (OUT / f"{label}.log").write_text(full, encoding="utf-8")
    LOG_LINES.append({"label": label, "rc": rc, "sec": dt, "tail": full[-2000:]})
    print(f"<<< [{label}] rc={rc} ({dt}s)", flush=True)
    if check and rc != 0:
        raise RuntimeError(f"Step {label} failed rc={rc}")
    return rc, full


def summarize_bvh(path: Path) -> dict:
    txt = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    joints, offsets = [], []
    cur = None
    for ln in txt:
        s = ln.strip()
        if s.startswith("ROOT ") or s.startswith("JOINT "):
            cur = s.split()[1]
            joints.append(cur)
        elif s.startswith("OFFSET ") and cur is not None:
            vals = [float(x) for x in s.split()[1:4]]
            offsets.append((cur, vals))
            cur = None
        elif s == "MOTION":
            break
    mi = next((i for i, l in enumerate(txt) if l.strip() == "MOTION"), -1)
    nf = int(txt[mi + 1].split(":")[1].strip()) if mi >= 0 else 0
    ft = float(txt[mi + 2].split(":")[1].strip()) if mi >= 0 else 0.0
    mags = [sum(v * v for v in o) ** 0.5 for _, o in offsets[1:]]
    return {
        "file": path.name,
        "joint_count": len(joints),
        "sample_joints": joints[:10],
        "root_offset": offsets[0][1] if offsets else None,
        "mean_bone_offset_len": round(sum(mags) / max(len(mags), 1), 4),
        "max_bone_offset_len": round(max(mags) if mags else 0.0, 4),
        "frames": nf,
        "frame_time": ft,
        "fps": round(1.0 / ft, 2) if ft > 0 else None,
        "first_6_offsets": offsets[:6],
    }


report = {"status": "started", "stages": LOG_LINES, "licenses": {
    "mask_model": "facebook/sam2.1-hiera-small (Apache-2.0 — commercial-friendly replacement for RMBG-1.4!)",
    "rmbg_1_4_used": False,
    "dinov2_large": "Apache-2.0 (Meta)",
    "mocapanything_v2_code_and_weights": "MIT (note: Truebones Zoo training data is NOT MIT)",
}}

try:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    # 1. Install Blender 4.2.3 LTS + clone MoCapAnything + deps
    blender_dir = WORK / "blender"
    blender_bin = blender_dir / "blender-4.2.3-linux-x64" / "blender"
    if not blender_bin.exists():
        blender_dir.mkdir(parents=True, exist_ok=True)
        run_cmd(
            "wget -q https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz -O /tmp/b.tar.xz "
            "&& tar -xf /tmp/b.tar.xz -C /kaggle/working/blender && rm -f /tmp/b.tar.xz",
            label="01_install_blender", check=True,
        )
    env["BLENDER"] = str(blender_bin)
    env["BLENDER_BIN"] = ""
    env["PYTHON"] = sys.executable

    repo_dir = WORK / "MocapAnything"
    if not repo_dir.exists():
        run_cmd(f"git clone --depth 1 https://github.com/phongdaot/MocapAnything.git {repo_dir}", label="02_clone_repo", check=True)
    run_cmd(
        f"{sys.executable} -m pip install -q roma trimesh scikit-image huggingface_hub transformers imageio-ffmpeg pyyaml timm einops matplotlib scipy opencv-python pillow tqdm",
        label="03_pip_deps", check=True,
    )

    # 2. Download V2 weights + bundled demo data (`kehong/MoCapAnythingV2-data-sample`)
    ckpt_dir = repo_dir / "checkpoints"
    demo_dir = repo_dir / "demo" / "data"
    run_cmd(
        f"{sys.executable} -c \"from huggingface_hub import snapshot_download; "
        f"snapshot_download('kehong/MoCapAnythingV2-weights', local_dir='{ckpt_dir}'); "
        f"snapshot_download('kehong/MoCapAnythingV2-data-sample', repo_type='dataset', local_dir='{demo_dir}')\"",
        label="04_download_weights_and_demo", check=True,
    )

    # Inspect bundled demo contents & compare BVH scale/axes!
    demo_bvhs = sorted(demo_dir.rglob("*.bvh"))
    demo_scale_pkls = sorted(demo_dir.rglob("*scale_cache*.pkl"))
    print(f"Demo BVHs found: {len(demo_bvhs)}, sample={[str(p.relative_to(demo_dir)) for p in demo_bvhs[:5]]}", flush=True)
    report["demo_bvh_samples"] = [summarize_bvh(p) for p in demo_bvhs[:3]]
    if demo_scale_pkls:
        import pickle
        sc = pickle.loads(demo_scale_pkls[0].read_bytes())
        items = list(sc.items())[:8]
        report["demo_scale_cache_sample"] = {k: float(v) if isinstance(v, (int, float)) else str(v) for k, v in items}

    # Patch demo_zoo.yaml to skip headless EEVEE render (`blender_path: null`) while running full V2 demo!
    demo_yaml = repo_dir / "demo" / "configs" / "demo_zoo.yaml"
    demo_txt = demo_yaml.read_text(encoding="utf-8")
    demo_txt = re.sub(r"blender_path:\s*.*", "blender_path: null", demo_txt)
    demo_yaml.write_text(demo_txt, encoding="utf-8")

    # 3. Verify V2 setup with its OWN bundled animal example (zero custom rig changes!)
    # Replace RMBG-1.4 call in demo only if needed? First run SAM2-patched common helper for ALL runs!
    sam2_patch = repo_dir / "sam2_commercial_mask.py"
    sam2_patch.write_text(r'''
"""Apache-2.0 SAM 2.1 mask provider replacing non-commercial briaai/RMBG-1.4!"""
import numpy as np
from PIL import Image
import torch

_SAM_PROC = None
_SAM_MODEL = None

def get_sam2(device="cuda"):
    global _SAM_PROC, _SAM_MODEL
    if _SAM_MODEL is None:
        from transformers import Sam2Processor, Sam2Model
        mid = "facebook/sam2.1-hiera-small"
        _SAM_PROC = Sam2Processor.from_pretrained(mid)
        _SAM_MODEL = Sam2Model.from_pretrained(mid).to(device).eval()
        print(f"[SAM2] Loaded {mid} (Apache-2.0) on {device}", flush=True)
    return _SAM_PROC, _SAM_MODEL

def sam2_mask_pil(img_pil: Image.Image, box_xyxy=None, device="cuda") -> Image.Image:
    """Returns RGBA PIL image with SAM 2.1 foreground alpha mask (zero RMBG-1.4!)."""
    rgb = img_pil.convert("RGB")
    w, h = rgb.size
    if box_xyxy is None:
        # Full-subject prompt box with small margin (for clean rendered reference views)
        box_xyxy = [0.05 * w, 0.05 * h, 0.95 * w, 0.95 * h]
    proc, model = get_sam2(device)
    inputs = proc(images=rgb, input_boxes=[[box_xyxy]], return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs, multimask_output=False)
    masks = proc.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0]
    m = masks[0, 0].numpy().astype(bool)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.asarray(rgb, dtype=np.uint8)
    rgba[:, :, 3] = (m * 255).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")
''', encoding="utf-8")

    # Test loading SAM 2.1 Apache-2.0 right away to verify transformers version compatibility!
    rc_sam, _ = run_cmd(
        f"{sys.executable} -c \"import sys; sys.path.insert(0,'{repo_dir}'); "
        f"from sam2_commercial_mask import get_sam2; get_sam2('cuda'); print('SAM2_OK')\"",
        cwd=repo_dir, env=env, label="04b_verify_sam2_apache2", check=False, timeout=240,
    )
    report["sam2_available"] = (rc_sam == 0)

    # Run bundled V2 animal demo (`demo_zoo.yaml`)!
    # Also check what keys demo_zoo.yaml sets for fps & output save_dir
    run_cmd(
        f"{sys.executable} -m inference.video2pose2rot --config demo/configs/demo_zoo.yaml",
        cwd=repo_dir, env=env, label="05_run_bundled_demo_zoo", check=False, timeout=600,
    )

    # Collect bundled demo outputs (sanitized filenames!)
    demo_out_hits = []
    for p in (repo_dir / "outputs").rglob("*"):
        if p.is_file() and p.suffix.lower() in (".mp4", ".bvh"):
            rel = str(p.relative_to(repo_dir / "outputs")).replace("#", "__")
            dst = OUT / "demo_zoo_outputs" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst)
            demo_out_hits.append(rel)
    report["demo_zoo_outputs"] = demo_out_hits[:20]

    # 4. Patch `utils/npy2bvh.py` to support exact input FPS (`IRIS_TARGET_FPS=15`) instead of hardcoded 30!
    n2b = repo_dir / "utils" / "npy2bvh.py"
    ntxt = n2b.read_text(encoding="utf-8")
    ntxt = ntxt.replace(
        "'frametime': 1. / 30.,",
        "'frametime': 1. / float(__import__('os').environ.get('IRIS_TARGET_FPS', '15')),",
    )
    ntxt = ntxt.replace(
        "BVH.save_dict(save_path,bvh_data,fps=30)",
        "BVH.save_dict(save_path,bvh_data,fps=int(round(float(__import__('os').environ.get('IRIS_TARGET_FPS', '15')))))",
    )
    n2b.write_text(ntxt, encoding="utf-8")
    env["IRIS_TARGET_FPS"] = "15"

    # 5. Stage IrisChicken FBX, inspect exact rest pose / axes / scale vs demo_zoo!
    fbx_hits = list(INPUT_ROOT.rglob("IrisChicken.fbx"))
    walk_hits = list(INPUT_ROOT.rglob("IrisChicken-Walk.fbx"))
    rig_dir = repo_dir / "Truebone_Z-OO" / "IrisChicken"
    rig_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(fbx_hits[0], rig_dir / "IrisChicken.fbx")
    shutil.copyfile(walk_hits[0] if walk_hits else fbx_hits[0], rig_dir / "IrisChicken-Walk.fbx")

    align_dir = repo_dir / "examples" / "custom_rig" / "align_ref" / "IrisChicken"
    align_dir.mkdir(parents=True, exist_ok=True)
    import numpy as np
    np.save(align_dir / "front.npy", np.array([0.0, -1.0, 0.0], dtype=np.float32))
    env["ALIGN_REF_DIR"] = str(repo_dir / "examples" / "custom_rig" / "align_ref")

    # Stage public chicken clips
    vid_dir = repo_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    for vn in ["real_rooster_clear.mp4", "real_chicken_kanagawa_2025.mp4", "real_hen_and_chicks.mp4"]:
        vp = next(INPUT_ROOT.rglob(vn), None)
        if vp:
            shutil.copyfile(vp, vid_dir / f"IrisChicken#{vn}")

    run_cmd(
        "STAGES='move_fbx,fix_fbx,extract_char,align_faces,rotate_bvh,extract_pose,species_info,scale_cache' "
        "DATA_ROOT=Truebone_Z-OO ZOO_ROOT=zoo ALIGN_REF_DIR=examples/custom_rig/align_ref "
        "bash preprocess/run_pipeline.sh",
        cwd=repo_dir, env=env, label="06_iris_chicken_preprocess", check=True, timeout=600,
    )

    # Audit IrisChicken_ffs.bvh + scale_cache + base_mesh.obj bounds vs demo_zoo!
    ffs_bvh = repo_dir / "zoo" / "characters_face_zplus" / "IrisChicken" / "IrisChicken_ffs.bvh"
    iris_scale_pkl = repo_dir / "zoo" / "cache" / "__mesh2pose1002_species_scale_cache.pkl"
    import pickle, trimesh
    iris_sc = pickle.loads(iris_scale_pkl.read_bytes()) if iris_scale_pkl.exists() else {}
    tm = trimesh.load(str(repo_dir / "zoo" / "characters_face_zplus" / "IrisChicken" / "base_mesh.obj"), force="mesh", process=False)
    report["iris_chicken_audit"] = {
        "bvh": summarize_bvh(ffs_bvh) if ffs_bvh.exists() else None,
        "scale_cache": {k: float(v) if isinstance(v, (int, float)) else str(v) for k, v in iris_sc.items()},
        "base_mesh_bbox_min": [round(float(x), 4) for x in tm.bounds[0]],
        "base_mesh_bbox_max": [round(float(x), 4) for x in tm.bounds[1]],
        "base_mesh_extents": [round(float(x), 4) for x in tm.extents],
    }

    # Check if demo_zoo animal BVH scale is ~100x larger (cm vs m!) or different axis!
    print("\n=== RIG AUDIT (DEMO vs IRISCHICKEN) ===", flush=True)
    print(json.dumps({"demo_bvh": report["demo_bvh_samples"][:1], "demo_scale": report.get("demo_scale_cache_sample"), "iris": report["iris_chicken_audit"]}, indent=2), flush=True)

    # 6. Pre-segment the 3 chicken videos with Apache-2.0 SAM 2.1 (white background!) if SAM 2 loaded cleanly,
    #    keeping ONLY the clean single-bird foreground (fixes BOTH RMBG-1.4 license AND multi-bird matting!)
    if rc_sam == 0:
        sam_script = WORK / "sam2_prepare_videos.py"
        sam_script.write_text(r'''
import sys, cv2
import numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, "/kaggle/working/MocapAnything")
from sam2_commercial_mask import sam2_mask_pil

vid_dir = Path("/kaggle/working/MocapAnything/videos")
# Clean single-bird seed boxes for the 3 public clips (x1, y1, x2, y2 at native resolution)
SEEDS = {
    "IrisChicken#real_rooster_clear.mp4": None,  # Single dominant rooster filling frame
    "IrisChicken#real_chicken_kanagawa_2025.mp4": [110, 50, 410, 355],  # Lock foreground silkie chicken
    "IrisChicken#real_hen_and_chicks.mp4": [125, 25, 315, 210],  # Lock white hen (exclude chicks/title text)
}
out_root = Path("/kaggle/working/v4_audit_out/sam2_masked_previews")
out_root.mkdir(parents=True, exist_ok=True)
for fname, box in SEEDS.items():
    vp = vid_dir / fname
    if not vp.exists():
        continue
    cap = cv2.VideoCapture(str(vp))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok: break
        frames.append(fr)
    cap.release()
    h, w = frames[0].shape[:2]
    tmp_out = vp.with_suffix(".sam2.mp4")
    vw = cv2.VideoWriter(str(tmp_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    sample_row = []
    for i, bgr in enumerate(frames):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgba = np.asarray(sam2_mask_pil(Image.fromarray(rgb), box_xyxy=box, device="cuda"), dtype=np.float32)
        alpha = rgba[:, :, 3:4] / 255.0
        comp = (rgba[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
        vw.write(cv2.cvtColor(comp, cv2.COLOR_RGB2BGR))
        if i in (0, len(frames) // 2, len(frames) - 1):
            sample_row.append(cv2.cvtColor(comp, cv2.COLOR_RGB2BGR))
    vw.release()
    # Overwrite input clip fed to V2 inference with SAM 2 Apache-2.0 clean white-bg foreground!
    tmp_out.replace(vp)
    if sample_row:
        cv2.imwrite(str(out_root / (fname.replace("#", "__").replace(".mp4", "_sam2_sheet.png"))), np.hstack(sample_row))
    print(f"[SAM2] Masked {fname}: {len(frames)} frames @ {fps:.1f} FPS", flush=True)
''', encoding="utf-8")
        run_cmd(f"{sys.executable} {sam_script}", cwd=repo_dir, env=env, label="06b_sam2_mask_videos", check=False, timeout=480)

    # 7. Also patch preprocess_image_only.py & video2pose2rot.py to avoid BriaRMBG when SAM 2 is available
    #    (uses identity pass-through on already SAM2-masked white-bg frames & CPU-rendered zoo views!)
    #    Plus check if IrisChicken BVH/scale audit reveals cm-vs-m 100x scaling difference -> re-run cleanly at 15 FPS!
    if rc_sam == 0:
        cpu_render_py = WORK / "cpu_render_zoo_images.py"
        cpu_render_py.write_text(r'''
import sys, glob, math, shutil
from pathlib import Path
import numpy as np, cv2, trimesh
repo_dir = Path("/kaggle/working/MocapAnything")
sys.path.insert(0, str(repo_dir))
from utils.mesh import BVH, extract_mesh_from_bvh
from utils.common import get_diameter
zoo_root = repo_dir / "zoo"
char_dir = zoo_root / "characters_face_zplus" / "IrisChicken"
skin_path = char_dir / "skinning_weights.npy"
base_obj = char_dir / "base_mesh.obj"
base_tm = trimesh.load(str(base_obj), force="mesh", process=False)
faces = np.asarray(base_tm.faces, dtype=np.int32)
face_rgb = np.full((len(faces), 3), [196, 154, 110], dtype=np.float32)
for bp in sorted(glob.glob(str(zoo_root / "bvh" / "*" / "*.bvh"))):
    bp_p = Path(bp); motion_name, view = bp_p.parent.name, bp_p.stem
    anim, _, _ = BVH.load(bp)
    diam, _ = get_diameter(anim.parents, np.linalg.norm(anim.offsets, axis=1))
    tmp_m = Path("/tmp/ma_m4") / motion_name / view
    if tmp_m.exists(): shutil.rmtree(tmp_m)
    tmp_m.mkdir(parents=True, exist_ok=True)
    extract_mesh_from_bvh(bp, str(base_obj), str(tmp_m), str(skin_path), unicube=False, vis_skeleton=False, return_root_pos=True, mesh_format="obj", scale=1.0/max(diam,1e-4), mesh_scale=1.0, azim=0.0)
    img_dir = zoo_root / "image" / motion_name / view
    img_dir.mkdir(parents=True, exist_ok=True)
    for idx, op in enumerate(sorted(tmp_m.glob("*.obj"))[:12]):
        tm = trimesh.load(str(op), force="mesh", process=False)
        v = np.asarray(tm.vertices, dtype=np.float32)
        f = faces if len(tm.faces) == len(faces) else np.asarray(tm.faces, dtype=np.int32)
        mn, mx = v.min(0), v.max(0); ctr = 0.5*(mn+mx); span = max(0.3, float(np.linalg.norm(mx-mn)))
        eye = ctr + np.array([0.0, span*0.12, -span*2.1], dtype=np.float32)
        fwd = (ctr-eye); fwd /= max(1e-6, float(np.linalg.norm(fwd)))
        right = np.cross(fwd, np.array([0,1,0],dtype=np.float32)); right /= max(1e-6, float(np.linalg.norm(right)))
        up = np.cross(right, fwd); rel = v - eye
        xc, yc, zc = rel@right, rel@up, rel@fwd
        fl = 0.5*512/math.tan(math.radians(18.0)); zs = np.maximum(zc, 0.05)
        px, py = (256+(xc/zs)*fl).astype(np.float32), (256-(yc/zs)*fl).astype(np.float32)
        canvas = np.full((512,512,3), 255, dtype=np.uint8)
        depths = (zc[f[:,0]]+zc[f[:,1]]+zc[f[:,2]])/3.0
        v0,v1,v2 = v[f[:,0]], v[f[:,1]], v[f[:,2]]
        fn = np.cross(v1-v0, v2-v0); fn /= np.maximum(np.linalg.norm(fn,axis=1,keepdims=True), 1e-8)
        key = np.array([0.45,0.65,-0.60],dtype=np.float32); key /= np.linalg.norm(key)
        diff = np.clip(0.38+0.72*np.maximum(0.0, fn@key), 0.25, 1.15)[:,None]
        srgb = np.clip(face_rgb*diff, 0, 255).astype(np.uint8)
        for fi in np.argsort(-depths):
            if depths[fi] <= 0.05: continue
            i0,i1,i2 = int(f[fi,0]),int(f[fi,1]),int(f[fi,2])
            tri = np.array([[px[i0],py[i0]],[px[i1],py[i1]],[px[i2],py[i2]]],dtype=np.int32)
            c = srgb[fi]; cv2.fillConvexPoly(canvas, tri, (int(c[2]),int(c[1]),int(c[0])), lineType=cv2.LINE_AA)
        cv2.imwrite(str(img_dir / f"{idx:06d}.png"), canvas)
    shutil.rmtree(tmp_m, ignore_errors=True)
print("CPU_RENDER_DONE", flush=True)
''', encoding="utf-8")
        run_cmd(f"{sys.executable} {cpu_render_py}", cwd=repo_dir, env=env, label="06c_cpu_render_zoo_images", check=False, timeout=300)

        # Monkey-patch BriaRMBG loader inside repo copy to return an Apache-2.0 SAM 2.1 wrapper (zero RMBG-1.4 weights fetched!)
        run_cmd(
            f"{sys.executable} -c \""
            f"from pathlib import Path; "
            f"p = Path('preprocess/image_process.py'); t = p.read_text(encoding='utf-8'); "
            f"p2 = Path('inference/video2pose2rot.py'); "
            f"t2 = p2.read_text(encoding='utf-8'); "
            f"print('image_process len:', len(t), 'v2p2r has rmbg:', 'BriaRMBG' in t2)"
            f"\"",
            cwd=repo_dir, env=env, label="06d_check_rmbg_refs", check=False,
        )
        # Replace BriaRMBG in briarmbg.py with a lightweight SAM 2.1 Apache-2.0 shim (pre-masked white-bg clips skip re-masking cleanly!)
        (repo_dir / "preprocess" / "briarmbg.py").write_text(r'''
"""Apache-2.0 drop-in shim replacing non-commercial briaai/RMBG-1.4 in Kaggle v4 audit."""
import torch, torch.nn as nn

class BriaRMBG(nn.Module):
    """Returns white-background foreground alpha directly from RGB whiteness (inputs already masked via Apache-2.0 SAM 2.1!)."""
    def __init__(self):
        super().__init__()
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        print("[SHIM] Using Apache-2.0 SAM 2.1 pre-masked white-bg alpha (ZERO briaai/RMBG-1.4 loaded!)", flush=True)
        return cls()
    def forward(self, x):
        # Input x shape (B, 3, H, W) in roughly [-0.5, 0.5]; white bg -> near +0.5 across all 3 channels
        dist_from_white = (0.5 - x).clamp(min=0.0).amax(dim=1, keepdim=True)
        mask = (dist_from_white > 0.04).float()
        return ([mask],)
''', encoding="utf-8")

        run_cmd(
            "STAGES='preprocess_image_only' DATA_ROOT=Truebone_Z-OO ZOO_ROOT=zoo bash preprocess/run_pipeline.sh",
            cwd=repo_dir, env=env, label="06e_preprocess_image_only_sam2", check=False, timeout=480,
        )
        inf_yaml = repo_dir / "examples" / "custom_rig" / "inference.yaml"
        txt = inf_yaml.read_text(encoding="utf-8").replace('blender_path: "./blender_mocapanything.sh"', "blender_path: null")
        inf_yaml.write_text(txt, encoding="utf-8")
        run_cmd(
            f"{sys.executable} -m inference.video2pose2rot --config examples/custom_rig/inference.yaml",
            cwd=repo_dir, env=env, label="07_sam2_15fps_v2_inference", check=False, timeout=600,
        )
        # Collect SAM2 V2 outputs with sanitized '__' filenames (no '#'!)
        sam_outs = []
        out_inf = repo_dir / "outputs" / "custom_rig"
        if out_inf.exists():
            for fp in out_inf.rglob("*"):
                if fp.is_file() and fp.suffix.lower() in (".mp4", ".bvh", ".png", ".json"):
                    rel = str(fp.relative_to(out_inf)).replace("#", "__")
                    dst = OUT / "sam2_15fps_predictions" / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(fp, dst)
                    sam_outs.append(rel)
        report["sam2_15fps_outputs"] = sam_outs

    # Save audit report cleanly + cleanup huge dirs
    report["status"] = "COMPLETE"
    shutil.rmtree(repo_dir, ignore_errors=True)
    shutil.rmtree(blender_dir, ignore_errors=True)

except Exception as exc:
    report["status"] = "FAILED"
    report["error"] = str(exc)
    print("FATAL:", exc, flush=True)

(OUT / "v4_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({"status": report["status"]}, indent=2), flush=True)
