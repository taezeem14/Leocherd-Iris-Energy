# Leocherd Iris Energy — Customer Guide, Failure Recovery & Repeatable Release Checks (Milestone 5)

**Last Updated:** 2026-12-07

---

## 1. System Requirements & Supported Inputs

### Minimum & Recommended Hardware
| Component | Minimum (CPU Mode) | Recommended (Production / Engine QA) |
| :--- | :--- | :--- |
| **OS** | Windows 10/11 (64-bit), Ubuntu 20.04+, macOS 13+ | Windows 11 / Ubuntu 22.04 |
| **CPU / RAM** | Dual-core x86-64 CPU, 8 GB RAM | 6+ core CPU, 16+ GB RAM |
| **GPU** | Optional (CPU ONNX Runtime supported) | NVIDIA CUDA GPU (or free Kaggle GPU notebook) |
| **Python** | Python `3.10–3.13` | Python `3.11+` |
| **Blender (for `.blend`/`.fbx`)** | Blender `4.2 LTS` (headless CLI) | Blender `4.2 LTS` or `4.5 LTS` |
| **Node.js (for Khronos QA)** | Node `18+` (`tools/gltf-validator/`) | Node `20+` / `24+` |

### Supported Inputs (Honest Scope)
- **Video Containers:** `.mp4` (H.264 / `yuv420p` recommended), `.mov`, `.avi`, `.webm`.
- **Framing Requirements for Reliable Human Pose Extraction:**
  - Single primary human subject visible **head-to-toe** inside the frame (avoid cropping off the head or feet—cropped upper bodies cause BlazePose wrist/head hallucinations as observed on M1 `clip1_clear_walk.mp4`).
  - Recommended clip length: `2–15 seconds` at `15–30 FPS`.
- **Supported Characters / Morphologies:**
  - **Production-ready today:** Canonical `StudioHeroRig` presets (`athletic_runner`, `armored_sentinel`) and clean front-view **stocky/standard biped** concept images on contrasting backgrounds.
  - **Template-retargeting only (Partial):** `quadruped`, `avian`, `serpentine` templates via explicit `--retarget-to` flags (see [`docs/CREATURE_CAPABILITY_MATRIX.md`](CREATURE_CAPABILITY_MATRIX.md)).

---

## 2. Single-Command Customer Workflow (`studio-pipeline`)

Customers no longer need to coordinate separate extraction, retargeting, Blender baking, and QA scripts manually.

### Install
```bash
pip install -e .
```

### Run End-to-End MP4 + Character → Verified Production Exports
```bash
# Built-in Studio Hero (Athletic Runner)
python main.py studio-pipeline data/benchmarks/clip2_dynamic_turns.mp4 --character athletic_runner --output-dir outputs/my_runner

# Swap to Armored Sentinel on the exact same video with 1 flag
python main.py studio-pipeline data/benchmarks/clip2_dynamic_turns.mp4 --character armored_sentinel --output-dir outputs/my_sentinel

# Use your own clean bipedal concept image
python main.py studio-pipeline data/benchmarks/clip2_dynamic_turns.mp4 --character data/benchmarks/creatures/01_stocky_biped.png --output-dir outputs/my_biped
```

Every run writes self-contained, SHA-256 checksummed assets into `--output-dir`:
- `<character>.gltf` + `<character>_diffuse.png` (verified by official Khronos `glTF-Validator` & `UnityRigProfile`)
- `<character>.blend` (packed `512×512` texture, Dual Quaternion Skinning enabled, 0 stray cubes)
- `<character>.fbx` (embedded `512×512` texture, synchronized `GlobalSettings.TimeSpanStop`)
- `<character>.bvh`, `<character>_rig_data.json`, `<character>_anim_data.json`, `gltf_validation_report.json`, and `artifact_manifest.json`

### Preview Instantly in the Browser Viewer
```bash
python main.py view
```
Then drag any exported `.gltf` into `http://127.0.0.1:8000/viewer`.

---

## 3. Common Failure Messages & Recovery Steps

| Failure Symptom / Message | Root Cause | Recovery Action |
| :--- | :--- | :--- |
| `Input video not found` | Incorrect path or relative working directory | Verify file path or run `python main.py inspect-video <path>` first. |
| `Failed to read input video` / codec error | Unsupported proprietary container or 10-bit HEVC | Transcode to standard H.264 MP4: `ffmpeg -i input.mov -c:v libx264 -pix_fmt yuv420p out.mp4`. |
| `Blender executable not configured or not found` | Blender 4.2+ not installed or not on PATH | Install Blender 4.2+ LTS and set `IRIS_BLENDER_EXECUTABLE="C:\Path\To\blender.exe"`, or pass `--skip-blender` for glTF/BVH-only output. |
| Arms raised overhead / distorted upper body on cropped video | Subject's head or shoulders cropped outside video frame | Re-shoot or pad the source video so the subject's full head-to-toe silhouette stays inside frame. |
| `Could not isolate creature silhouette from background` | Complex photographic background on 2D concept image | Use a clean solid light or dark background with clear subject contrast (`.png` / `.jpg`). |
| `Khronos glTF-Validator failed` | Node.js dependencies missing under `tools/gltf-validator/` | Run `cd tools/gltf-validator && npm install` once, then re-run. |

---

## 4. Repeatable Release-Candidate Gate (`scripts/release_check.py`)

Run the single-command release gate before every tag or handoff:
```bash
python scripts/release_check.py
```
This script verifies:
1. Host toolchain (Python, Blender CLI, Khronos `glTF-Validator`).
2. Core unit test suite (`pytest` across studio rig, unified studio workflow, retargeting, and skeleton math).
3. Live single-command customer CLI execution (`main.py studio-pipeline`) using **100% rights-cleared inputs** (`clip2_dynamic_turns.mp4` CC BY 4.0 + Apache 2.0 `StudioHeroRig`).
4. Presence and status of Milestone 1–4 verification reports.
5. Commercial asset clearance audit (writes `outputs/milestone5_release_check/release_check_report.json`).

---

## 5. Commercial Asset Clearance & Replacement Status

- **Cleared Assets Used by All Active Benchmarks, Workflows & Release Checks:**
  - `data/benchmarks/clip1_clear_walk.mp4` (CC BY 2.0, Yoon et al. 2012)
  - `data/benchmarks/clip2_dynamic_turns.mp4` (CC BY 4.0, Wikimedia Commons)
  - `data/benchmarks/clip3_fast_occlusion.mp4` (CC BY 4.0, Wikimedia Commons)
  - `data/benchmarks/creatures/*.png` (100% original procedural Apache 2.0)
  - `iris/rigging/studio_rig.py` meshes & `512×512` textures (100% original procedural Apache 2.0)
- **Legacy Review Fixtures Explicitly Excluded from Commercial Distribution:**
  - `data/samples/creature_reference.jpg`, `data/samples/dance_animation_sample.json`, and `outputs/creature_dwarf/*` remain solely as historical technical-review fixtures documented in [`docs/LICENSING.md`](LICENSING.md) and are **never referenced** by `studio-pipeline`, M1–M4 benchmarks, or `scripts/release_check.py`.
