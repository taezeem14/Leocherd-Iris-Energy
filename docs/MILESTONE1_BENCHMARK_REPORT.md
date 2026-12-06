# Milestone 1 — Reproducible MP4-to-Rig Motion Fidelity Benchmark Report

**Date:** 2026-12-06  
**Overall Benchmark Status:** **PASSED** (`outputs/benchmark_m1/benchmark_summary.json`)

---

## 1. Exact Reproduction Command & Environment

### Single-Command Benchmark Reproduction
```bash
python scripts/benchmark_motion_fidelity.py --fps 15 --output-dir outputs/benchmark_m1
```

### Per-Clip Standalone Pipeline Commands
```bash
# Clip 1 — Clear Walk (CC BY 2.0)
python main.py reconstruct data/benchmarks/clip1_clear_walk.mp4 --morphology human --fps 15 --output-dir outputs/benchmark_m1/clip1_clear_walk --formats gltf,bvh,blender

# Clip 2 — Dynamic Turns (CC BY 4.0)
python main.py reconstruct data/benchmarks/clip2_dynamic_turns.mp4 --morphology human --fps 15 --output-dir outputs/benchmark_m1/clip2_dynamic_turns --formats gltf,bvh,blender

# Clip 3 — Fast Motion & Partial Occlusion (CC BY 4.0)
python main.py reconstruct data/benchmarks/clip3_fast_occlusion.mp4 --morphology human --fps 15 --output-dir outputs/benchmark_m1/clip3_fast_occlusion --formats gltf,bvh,blender
```

### Recorded Execution Environment
| Component | Version / Details |
| :--- | :--- |
| **OS / CPU** | Windows 10 (`10.0.19045`), Intel64 Family 6 Model 42 (CPU-only, no CUDA) |
| **Python** | `3.13.14` |
| **Inference Runtime** | `onnxruntime 1.20.1` (`CPUExecutionProvider`), `opencv-python-headless 5.1.0` |
| **Math Stack** | `numpy 2.4.6`, `scipy 1.18.1` |
| **Pose Model** | `data/models/pose_estimation_mediapipe_2023mar.onnx` (Apache 2.0, SHA-256 `9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f`) |
| **Blender Baking & Audit** | `Blender 4.2.3 LTS` (headless `--background`) |
| **glTF Validator** | Official Khronos `glTF-Validator 2.0.0-dev.3.10` (`tools/gltf-validator/validate.mjs`) |

---

## 2. Input Asset Provenance

Full attribution, URLs, and SHA-256 hashes are documented in [`data/benchmarks/PROVENANCE.md`](../data/benchmarks/PROVENANCE.md) and [`data/benchmarks/manifest.json`](../data/benchmarks/manifest.json).

1. **`clip1_clear_walk.mp4`** (*Clear Walk*, 640×426 @ 29.97 FPS, 4.50s, 135f): Open-access treadmill gait study by Yoon et al. (2012), *Journal of NeuroEngineering and Rehabilitation*, **CC BY 2.0**.
2. **`clip2_dynamic_turns.mp4`** (*Turns / Dynamic Movement*, 640×360 @ 29.97 FPS, 5.00s, 150f): Boryana Kaleyn 2024 Sofia World Cup turns (Wikimedia Commons, FloweringDagwood), **CC BY 4.0**.
3. **`clip3_fast_occlusion.mp4`** (*Fast Motion / Partial Occlusion*, 640×360 @ 29.97 FPS, 5.51s, 165f): Elzhana Taniyeva 2024 Sofia World Cup clubs handling (Wikimedia Commons, FloweringDagwood), **CC BY 4.0**.

---

## 3. Quantitative Motion Fidelity (Agreement With BlazePose Detections) & Export Verification

> **Important Scope Note:** The 2D reprojection and correlation metrics below measure **agreement between the exported FK rig and BlazePose detections from the same pipeline**—they are **not** independent optical motion-capture ground-truth accuracy.  
> **Strict Pass/Fail Enforcement:** `scripts/benchmark_motion_fidelity.py` fails automatically if Blender is unavailable, if the headless `.blend`/`.fbx` audit does not run or returns incomplete output, or if the official Khronos `glTF-Validator` exits with a non-zero status code.

All 3D metrics below are evaluated by **reading the actual exported `.gltf` file back from disk**, computing Forward Kinematics (FK) across every keyframe of the 19-bone skeleton, and comparing against the **raw unsmoothed 2D/3D BlazePose keypoints** detected directly from each MP4 frame (`<clip_id>_detected_keypoints.json`).

| Metric | Clip 1: Clear Walk | Clip 2: Dynamic Turns | Clip 3: Fast Motion / Occlusion |
| :--- | :---: | :---: | :---: |
| **Exported Keyframes (@ 15 FPS)** | 68 frames (4.47s) | 75 frames (4.93s) | 83 frames (5.47s) |
| **BlazePose Mean Confidence** | **0.875** (`95.6%` ≥ 0.45) | **0.825** (`96.0%` ≥ 0.45) | **0.672** (`75.9%` ≥ 0.45; 20 low-conf frames) |
| **2D Pose-Aligned Reprojection RMSE** | **19.95 px** (`4.68%` H) | **26.77 px** (`7.44%` H) | **26.13 px** (`7.26%` H) |
| **2D Pose-Aligned Reprojection p95** | 36.80 px | 54.19 px | 50.37 px |
| **2D Global-Camera Reprojection RMSE** | **19.64 px** (`4.61%` H) | **27.67 px** (`7.69%` H) | **48.78 px** (`13.55%` H) |
| **MP4 → Exported Rig Pearson $r$** | **0.9637** | **0.8978** | **0.8378** |
| **Exported FK Bone-Length Drift (Max)** | **0.000%** (raw: `80.26%`) | **0.000%** (raw: `166.27%`) | **0.000%** (raw: `135.57%`) |
| **Temporal Jitter — FK Mean 3D Jerk** | **277.95 m/s³** (raw `814.19`, **-65.9%**) | **510.51 m/s³** (raw `1391.94`, **-63.3%**) | **610.69 m/s³** (raw `2490.69`, **-75.5%**) |
| **Joint Angular Velocity (Mean / p95)** | 15.95°/f / 85.74°/f | 22.01°/f / 86.26°/f | 23.42°/f / 97.32°/f |
| **Foot Sliding (Stance Mean / Max)** | **4.38 cm/f** (max `12.50 cm/f`) | **5.05 cm/f** (max `11.44 cm/f`) | **9.68 cm/f** (max `31.04 cm/f`) |
| **Khronos glTF-Validator `2.0.0-dev.3.10`** | **0 err / 0 warn / 0 info** | **0 err / 0 warn / 0 info** | **0 err / 0 warn / 0 info** |
| **Blender `.blend` Audit** | **PASS** (19 bones, 0 cubes, live 1..68) | **PASS** (19 bones, 0 cubes, live 1..75) | **PASS** (19 bones, 0 cubes, live 1..83) |
| **Clean-Import `.fbx` Audit** | **PASS** (19 bones, 0 cubes, live 1..68) | **PASS** (19 bones, 0 cubes, live 1..75) | **PASS** (19 bones, 0 cubes, live 1..83) |
| **Overall Clip Verification** | **PASSED** | **PASSED** | **PASSED** |

### Proof That Motion Originates Directly From Each MP4
1. **High per-clip 2D-to-3D correlation:** Limb trajectories projected from the exported `.gltf` FK rig correlate strongly with detected 2D MP4 keypoints (**$r = 0.9637$** on walk, **$r = 0.8978$** on turns, **$r = 0.8378$** on fast motion/occlusion).
2. **Cross-clip FK divergence:** Comparing exported FK limb trajectories across the three clips yields substantial pairwise RMSD (`clip1 vs clip2 = 0.2376 m`, `clip1 vs clip3 = 0.2333 m`, `clip2 vs clip3 = 0.3477 m`), proving each MP4 generates a distinct animation driven by its source video.
3. **Live multi-interval deformation in `.blend` and `.fbx`:** Both Blender and clean-import FBX audits confirm non-zero pose matrix deltas across start→mid and mid→end intervals (`6.12–11.23` Frobenius norm) matching identically between `.blend` and `.fbx`.

---

## 4. Per-Clip Exported Artifacts & Reports

Each clip directory under `outputs/benchmark_m1/<clip_id>/` contains:
- `<clip_id>.gltf`, `<clip_id>.bvh`, `<clip_id>.blend`, `<clip_id>.fbx`
- `<clip_id>_rig_data.json`, `<clip_id>_anim_data.json`, `<clip_id>_detected_keypoints.json`
- `gltf_validation_report.json` (official Khronos `2.0.0-dev.3.10` output)
- `verification_report.json` (complete per-clip fidelity & pass/fail audit)

Aggregate summary: [`outputs/benchmark_m1/benchmark_summary.json`](../outputs/benchmark_m1/benchmark_summary.json).

---

## 5. Honest Notes on Where Quality Degrades or Tracking Fails

Testing on three real-world human videos exposed clear, concrete limitations that should be understood before Milestone 2:

1. **Clip 1 — Clear Walk (`clip1_clear_walk.mp4`):**
   - **Strengths:** Highest tracking stability (`95.6%` frames ≥ 0.45 confidence), tightest 2D reprojection (`19.64 px` global / `4.61%` of height), and strong MP4-to-rig fidelity ($r = 0.964$). Rigid skeleton enforcement reduced raw BlazePose bone stretch from `80.3%` down to `0.000%`.
   - **Degradation:** Brief confidence dip at frame `64` (`4.271s`, conf `0.190`) and worst reprojection at frame `22` (`1.468s`, `29.12 px`) during side-profile leg crossover. **Stance foot-sliding averages `4.38 cm/frame`** (`0.65–0.67 m/s`) because BlazePose outputs pelvis-centered 3D landmarks without world-space treadmill/floor foot-locking IK.

2. **Clip 2 — Dynamic Turns (`clip2_dynamic_turns.mp4`):**
   - **Strengths:** Tracks 96.0% of frames with `r = 0.898` and reduces raw 3D jerk by `63.3%` (`1391.9 → 510.5 m/s³`).
   - **Degradation:** During full-body 180°/360° spins, monocular depth ambiguity causes raw BlazePose bone stretch up to `166.3%` and elevates pose reprojection error to **`26.77 px` (`7.44%` H, p95 `54.19 px`)**, peaking at frame `57` (`3.804s`, `47.26 px`) right after the lowest-confidence turn frame `48` (`3.203s`, conf `0.131`). High rotational velocity (`p95 = 86.26°/frame`) occasionally introduces brief wrist/ankle snap during spin reversals.

3. **Clip 3 — Fast Motion & Partial Occlusion (`clip3_fast_occlusion.mp4`):**
   - **Strengths:** Still preserves overall pose structure (`r = 0.838`, `26.13 px` pelvis-aligned RMSE) and cuts raw 3D jerk by `75.5%` (`2490.7 → 610.7 m/s³`) with zero bone-length stretch.
   - **Tracking Failures / Degradation:** **20 of 83 frames (`24.1%`) fall below `0.45` confidence**, including a complete detection dropout (`conf = 0.0`) at frame `23` (`1.535s`) when rapid club handling and body crossing occlude the torso/limbs. Because the camera pans to follow the gymnast while BlazePose world coordinates remain pelvis-centered, **global-camera 2D RMSE jumps to `48.78 px` (`13.55%` H)**, peak jitter occurs at frame `17` (`1.135s`), worst pose reprojection occurs at frame `57` (`3.804s`, `53.80 px`), and **foot-sliding reaches `9.68 cm/frame` (max `31.04 cm/frame`)** during imputed/occluded transitions.

### Engineering Takeaways for Upcoming Milestones
- **Root Motion & Camera Pan:** Pelvis-centered monocular pose models do not recover true world-space root translation under camera pans; adding 2D hip-displacement / optical-flow root projection is needed for non-stationary camera clips.
- **Foot-Contact Locking:** Enabling contact-constrained foot IK (`iris/motion/foot_locking` + two-bone leg IK) during stance frames will directly reduce the `4.38–9.68 cm/frame` foot sliding measured above.
- **Turn & Occlusion Recovery:** Sampling at 30 FPS (rather than 15 FPS) with bidirectional spline/SLERP gap filling across `<0.45` confidence frames will reduce spin-reversal snap and high-jitter spikes.
