# Leocherd Iris Energy v1 — Customer Quick-Start Guide

Leocherd Iris Energy turns a single-camera MP4 video into a rigged 3D skeleton, a skinned low-poly proxy mesh, and engine-ready exports (`.gltf`, `.bvh`, `.blend`, `.fbx`) plus a studio rig manifest (`studio_rig_manifest.json`) so a studio can swap in its own custom `.obj` character mesh while keeping the rig and animation intact.

> **Honest v1 Supported Scope:**
> - **v1 Supported Body Plans (Local ONNX CPU, zero manual pose JSON):** `human` (19-bone humanoid) and `quadruped` (24-bone cow/bovine).
> - **Partial / Experimental (Not v1 Production Supported):** `avian`, `serpentine`, `aquatic`, `insect`, and unsupervised `discover` (crab/octopus). See [`CREATURE_CAPABILITY_MATRIX.md`](CREATURE_CAPABILITY_MATRIX.md) for measured real-footage limits.
> - **Monocular Depth Notice:** Single-camera video observes 2D keypoints directly; 3D depth (`Z`) and occluded far-side limbs are inferred and explicitly flagged in the diagnostics output.

---

## 1. System Requirements

- **OS:** Windows 10/11, Linux, or macOS (x86_64 / ARM64)
- **Python:** 3.10 – 3.13 (`pip` enabled)
- **CPU / RAM:** 2+ cores, 8 GB RAM (CPU-only ONNX Runtime works out of the box; optional CUDA GPU accelerates inference)
- **Optional (for `.blend` & `.fbx` baking):** Blender `4.2+ LTS` installed locally (set `IRIS_BLENDER_EXECUTABLE=/path/to/blender` if not in default path)
- **Optional (for Khronos glTF QA):** Node.js 18+

---

## 2. Clean Install (30 seconds)

### Option A: From Release Wheel / Source Archive
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install --upgrade pip
pip install dist/leocherd_iris_energy-1.0.0-py3-none-any.whl
```

### Option B: From Git Checkout (Editable)
```bash
git clone https://github.com/taezeem14/Leocherd-Iris-Energy.git
cd Leocherd-Iris-Energy
python -m venv .venv

# Activate virtual environment:
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install --upgrade pip
pip install -e .
```

Verify the CLI is installed:

```bash
iris --help
# (or: python main.py --help)
```

---

## 3. Download & SHA-256 Verify Neural Checkpoints

Download the pinned local ONNX models (~102 MB total) and verify their SHA-256 checksums:

```bash
python main.py models download
python main.py models verify
```

Expected verified checkpoints:

| Model Key | Version | Size | License | Pinned SHA-256 |
| :--- | :--- | ---: | :--- | :--- |
| `blazepose-mediapipe-onnx` | `2023mar` | 5.3 MB | Apache-2.0 | `9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f` |
| `yolox-coco-detector-onnx` | `2022nov` | 34.2 MB | Apache-2.0 | `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063` |
| `ap10k-cow-resnet50-onnx` | `1.0.0-int8` | 62.6 MB | Apache-2.0 / AP-10K | `64ef6477221b0cef5b0c4a1072260b51074b46da72a975291fda35e9dc540668` |

---

## 4. One-Command Supported v1 Workflows

### A. Human MP4 → 19-Bone Rig, Skinned Proxy & Exports

```bash
python main.py creature-workflow data/benchmarks/clip1_clear_walk.mp4 --morphology human -o outputs/my_human_walk
```

### B. Cow / Quadruped MP4 → 24-Bone Rig, Skinned Proxy & Exports (Zero Manual Pose JSON)

```bash
python main.py creature-workflow data/real_creatures/real_cow_front.mp4 --morphology quadruped --pose-backend local_onnx -o outputs/my_cow_rig
```

*(Runs local CPU ONNX YOLOX detection + AP-10K ResNet-50 INT8 17-keypoint pose estimation automatically. Add `--max-frames 45` for a faster 3-second preview on low-core CPUs.)*

### C. Replace the Proxy Mesh with Your Own Custom Studio `.obj`

Keep the exact bone names, hierarchy, rest pose, and animation (`~3e-6°` FK rotation delta) while swapping in a custom studio `.obj` mesh (auto-reads companion `.mtl` `map_Kd` diffuse textures and supports `--forward-axis` alignment):

```bash
# Standard proportions (+Z forward)
python main.py swap-mesh outputs/my_cow_rig --mesh data/studio_meshes/studio_highland_bull.obj -o outputs/my_cow_custom_obj

# Stocky broad bison with painted .mtl texture preserved
python main.py swap-mesh outputs/my_cow_rig --mesh data/studio_meshes/studio_broad_bison.obj -o outputs/my_bison_obj

# Slender tall calf authored facing +X (rotated cleanly to +Z)
python main.py swap-mesh outputs/my_cow_rig --mesh data/studio_meshes/studio_slender_calf.obj --forward-axis +X -o outputs/my_calf_obj
```

Output directory contains:
- `studio_<mesh>.gltf` (Khronos-validated glTF 2.0 + diffuse PNG texture)
- `studio_<mesh>.blend` & `studio_<mesh>.fbx` (when Blender 4.2+ is installed)
- `studio_rig_manifest.json` (bone order, parent/child hierarchy, rest positions, retarget map)
- `studio_swap_report.json` (per-bone vertex binding audit, FK preservation delta, and manual artist cleanup advisories)

### D. Inspect & Verify Exports

```bash
python main.py verify-exports outputs/my_cow_rig
```

### E. Interactive Browser Preview (Optional)

```bash
python main.py view
```

---

## 5. Importing Into Blender, Unity, and Unreal Engine 5

- **Blender 4.2+ LTS:** Open the generated `.blend` directly, or run `blender --python blender/import_fbx_clean.py -- <file.fbx>`.
- **Unity 6 & Unreal Engine 5:** See [`ENGINE_IMPORT_GUIDE.md`](ENGINE_IMPORT_GUIDE.md) and run the automated round-trip harness on an engine workstation:
  ```powershell
  .\engines\verify_human_and_creature_engines.ps1 -RunUnity
  .\engines\verify_human_and_creature_engines.ps1 -RunUnreal -UE5ProjectPath "C:\UEProjects\IrisVerify\IrisVerify.uproject"
  ```

---

## 6. Troubleshooting & Recovery

| Message / Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `[ERROR] Input video file not found` | Incorrect path or missing clip | Verify the file path and run `python main.py inspect-video <file.mp4>` |
| `[ERROR] Workflow failed: ... model / onnx` | Missing or corrupted ONNX checkpoint | Run `python main.py models download --force` then `python main.py models verify` |
| `[NOTE] Blender not found at ...` | Blender 4.2+ not installed or non-default path | glTF/BVH still export cleanly. Install Blender 4.2+ and set `IRIS_BLENDER_EXECUTABLE`, or pass `--skip-blender` |
| `[ERROR] Unsupported morphology` | Typo in `--morphology` flag | Use `human` or `quadruped` (v1 supported), or `avian`, `serpentine`, `aquatic`, `insect`, `discover` (partial/experimental) |
| Slow CPU quadruped inference (~3s/frame on 2-core CPUs) | YOLOX 640×640 + ResNet-50 on legacy CPU | Use `--max-frames 45` for quick previews, or run on a CUDA GPU / Kaggle GPU (`--pose-backend kaggle_gpu`) |
