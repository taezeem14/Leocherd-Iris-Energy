# Leocherd Iris Energy — Customer Guide, Failure Recovery & Repeatable Release Checks (Milestone 5)

**Last Updated:** 2026-12-08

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

### Supported Inputs (Explicit M4 Scope)
- **Video Containers:** `.mp4` (H.264 / `yuv420p` recommended), `.mov`, `.avi`, `.webm`.
- **Framing Requirements for Reliable Human Pose Extraction:**
  - Single primary human subject visible **head-to-toe** inside the frame (avoid cropping off the head or feet—cropped upper bodies cause BlazePose wrist/head hallucinations as observed on M1 `clip1_clear_walk.mp4`).
  - Recommended clip length: `2–15 seconds` at `15–30 FPS`.
- **Supported Characters / Morphologies (Aligned Strictly with M4 Capability Matrix):**
  - **Supported Today:** Humanoid MP4s -> `StudioHeroRig` presets (`athletic_runner`, `armored_sentinel`) and clean front-view **stocky/standard biped** concept images on contrasting backgrounds.
  - **Template-Only Partial Support:** `quadruped`, `avian`, `serpentine` templates via explicit `--retarget-to` flags (template-conjugation retargeting only; no single-image unsupervised skeleton discovery or animal video tracking).
  - **Unsupported:** Arbitrary novel non-humanoid creatures from images or video (see [`docs/CREATURE_CAPABILITY_MATRIX.md`](CREATURE_CAPABILITY_MATRIX.md)).

---

## 2. Customer Two-Stage Rig-Finalization & Motion Transfer Workflow

Customers can now **inspect and adjust a rest rig** (proportions, symmetry, limb lengths, target height, per-joint offsets, and ground snapping) and preview the rest rig `.gltf` before baking final animation exports:

### Stage A — Inspect & Adjust Rest Rig Only (`finalize-only` or standalone `finalize-rig`)
```bash
# Option 1: Interactive inspection preview via studio-pipeline
python main.py studio-pipeline --character athletic_runner --finalize-only \
    --shoulder-scale 1.08 --enforce-symmetry --target-height 1.90 --output-dir outputs/my_runner

# Option 2: Adjust any existing *_rig_data.json (or downloaded Viewer Rig Finalizer JSON)
python main.py finalize-rig outputs/my_runner/studio_athletic_runner_rig_data.json \
    --hip-scale 1.05 --enforce-symmetry --output-dir outputs/my_runner/adjusted
```
- **REST Endpoint:** `POST /api/v1/rigs/finalize` accepts `rig_id` + `RigAdjustmentSpec` JSON and returns full before/after joint telemetry (`joint_height_span_m`, `shoulder_span_m`, `hip_span_m`, `max_bilateral_asymmetry_m`).
- **WebGL Viewer Rig Finalizer:** Open `python main.py view`, click **🛠️ Rig Finalizer** in `viewer/index.html` to inspect live bone spans & bilateral symmetry, dial proportion sliders, and download `rig_adjustment_spec.json` (`--adjust-json`).

### Stage B — End-to-End MP4 Motion Transfer onto Finalized Rig (`studio-pipeline`)
```bash
# Bake MP4 motion directly onto your finalized rig JSON
python main.py studio-pipeline data/benchmarks/clip2_dynamic_turns.mp4 \
    --character athletic_runner --rig-json outputs/my_runner/adjusted/finalized_rig_data.json \
    --output-dir outputs/my_runner
```

### Single-Command Quickstart (Direct Defaults)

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

## 4. Expanded Repeatable Release Gate (`scripts/release_check.py`)

Run the release gate before every tag or handoff:
```bash
# Local automated technical sub-gate + full release-blocker audit
python scripts/release_check.py

# Strict full product-release gate (fails unless live Unity + UE5 reports & occlusion pass on disk)
python scripts/release_check.py --require-full-release
```
This script verifies and distinguishes **Local Technical Sub-Gate** vs. **Full Product Release Readiness**:
1. Host toolchain (Python, Blender CLI, Khronos `glTF-Validator`, blocking Unity/UE5 PowerShell harnesses).
2. Expanded unit tests (`pytest` across studio rig, rig finalizer, API endpoint, motion recovery, workflows, retargeting, and skeleton math).
3. Two-stage customer Rig Finalizer + Motion Transfer CLI execution (`studio-pipeline --finalize-only` -> `finalize-rig` -> `studio-pipeline --rig-json`) using **100% rights-cleared inputs** (`clip2_dynamic_turns.mp4` CC BY 4.0 + Apache 2.0 `StudioHeroRig`).
4. Deep Milestone 1–4 metric & scope validation (BlazePose metric-scope disclosure, M1 clean/dynamic thresholds + non-trivial root travel + honest occlusion reporting, M2 `1.802 m` root travel swap identity, M3 live Blender + disk checks for live Unity/UE5 JSONs, M4 explicit creature scope).
5. Commercial asset clearance audit & explicit `release_blockers` reporting (`outputs/milestone5_release_check/release_check_report.json`).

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
