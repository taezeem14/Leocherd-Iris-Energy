# Milestone 1 — Reproducible MP4-to-Rig Motion Fidelity Benchmark Report

**Date:** 2026-12-08  
**Clean & Dynamic Clips Status:** **PASSED** (`clip1_clear_walk`, `clip2_dynamic_turns`)  
**Occlusion Stress Clip Status:** **FAILED** (`clip3_fast_occlusion`: honest confidence/foot-slide breach)  
**Aggregate Benchmark Report:** [`outputs/benchmark_m1/benchmark_summary.json`](../outputs/benchmark_m1/benchmark_summary.json) (`overall_status: PARTIAL_OCCLUSION_FAILURE`)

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
| **BlazePose Mean Confidence** | **0.875** (`95.59%` ≥ 0.45) | **0.825** (`96.00%` ≥ 0.45) | **0.672** (`75.90%` ≥ 0.45; **20/83 low-conf**) |
| **2D Pose-Aligned Reprojection RMSE** | **21.16 px** (`4.97%` H) | **27.40 px** (`7.61%` H) | **26.71 px** (`7.42%` H) |
| **2D Pose-Aligned Reprojection p95** | 38.67 px | 55.16 px | 53.03 px |
| **2D Global-Camera Reprojection RMSE** | **19.21 px** (`4.51%` H) | **26.39 px** (`7.33%` H) | **33.97 px** (`9.44%` H) |
| **MP4 → Exported Rig Pearson $r$** | **0.9585** | **0.8922** | **0.8258** |
| **Exported FK Bone-Length Drift (Max)** | **0.000%** (raw: `80.26%`) | **0.000%** (raw: `166.27%`) | **0.000%** (raw: `135.57%`) |
| **Recovered Metric Root Travel (Horiz / 3D Path)** | **`0.704 m` / `1.182 m`** (`span [0.161, 0.219] m`) | **`1.327 m` / `1.769 m`** (`span [0.216, 0.202] m`) | **`2.515 m` / `2.732 m`** (`span [0.773, 0.246] m`) |
| **Temporal Jitter — FK Mean 3D Jerk** | **292.7 m/s³** (raw `814.19`, **-64.0%**) | **488.4 m/s³** (raw `1391.94`, **-64.9%**) | **581.2 m/s³** (raw `2490.69`, **-76.7%**) |
| **Foot Sliding (Stance Mean / Max)** | **1.38 cm/f** (max `15.57 cm/f`) | **2.91 cm/f** (max `11.07 cm/f`) | **6.82 cm/f** (max `14.59 cm/f`) |
| **Khronos glTF-Validator `2.0.0-dev.3.10`** | **0 err / 0 warn / 0 info** | **0 err / 0 warn / 0 info** | **0 err / 0 warn / 0 info** |
| **Blender `.blend` & Clean `.fbx` Audit** | **PASS** (19 bones, 0 cubes, live 1..68) | **PASS** (19 bones, 0 cubes, live 1..75) | **PASS** (19 bones, 0 cubes, live 1..83) |
| **Overall Clip Verification (Strict Gate)** | **PASSED** | **PASSED** | **FAILED** *(conf `<0.72`, slide `>6.0 cm/f`)* |

### Quantitative Acceptance Thresholds Applied
- `min_blazepose_agreement_pearson_r >= 0.75`
- `max_pose_aligned_rmse_pct_height <= 8.5% H`
- `max_fk_bone_length_drift_pct <= 0.05%`
- `max_stance_foot_slide_mean_cm_per_frame <= 3.0 cm/f` (clean/dynamic clips; `<= 6.0 cm/f` occlusion stress cap)
- `min_root_3d_path_length_m >= 0.08 m` (`clip1`) / `>= 0.35 m` (`clip2`/`clip3`)
- `min_mean_detection_confidence >= 0.72` and `max_low_confidence_frame_pct <= 15.0%`

### Proof That Motion Originates Directly From Each MP4
1. **High per-clip 2D-to-3D correlation:** Limb trajectories projected from the exported `.gltf` FK rig correlate strongly with detected 2D MP4 keypoints (**$r = 0.9585$** on walk, **$r = 0.8922$** on turns, **$r = 0.8258$** on fast motion/occlusion).
2. **Cross-clip FK divergence:** Comparing exported FK limb trajectories across the three clips yields substantial pairwise RMSD (`clip1 vs clip2 = 0.2468 m`, `clip1 vs clip3 = 0.4105 m`, `clip2 vs clip3 = 0.4309 m`), proving each MP4 generates a distinct animation driven by its source video.
3. **Genuine Monocular Root Travel Recovery:** Using stabilized 2D `screen_x, screen_y` hip trajectories scaled by median 3D/2D torso height plus morphology-matched two-bone leg IK foot locking reduced clean/dynamic stance foot sliding from `4.38–5.05 cm/f` down to **`1.38 cm/f` (`clip1`) and `2.91 cm/f` (`clip2`)** while recovering **`1.327–1.769 m`** of real spatial root path traversal.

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
   - **Result: PASSED.** Highest tracking stability (`95.59%` frames ≥ 0.45 confidence), tightest 2D reprojection (`19.21 px` global / `4.51%` H), $r = 0.9585$, zero FK bone stretch, and **`1.38 cm/f` stance foot sliding** (down from `4.38 cm/f` prior to leg IK foot-locking).
2. **Clip 2 — Dynamic Turns (`clip2_dynamic_turns.mp4`):**
   - **Result: PASSED.** Tracks `96.0%` of frames ($r = 0.8922$), recovers **`1.327 m` horizontal (`1.769 m` 3D) root travel**, cuts raw 3D jerk by `64.9%`, and achieves **`2.91 cm/f` stance foot sliding** (within the `3.0 cm/f` threshold).
3. **Clip 3 — Fast Motion & Partial Occlusion (`clip3_fast_occlusion.mp4`):**
   - **Result: FAILED Strict Gate (Documented Occlusion Limit).** While camera-plane root recovery cut global-camera 2D RMSE from `48.78 px` down to `33.97 px` (`9.44%` H) and reduced stance foot-slide from `9.68` to **`6.82 cm/f`**, **`20 of 83` frames (`24.1%`) still fall below `0.45` confidence** (mean `0.672 < 0.72` threshold) and fast lateral camera panning exceeds the `6.0 cm/f` foot-slide ceiling.

### Current Engineering Boundaries
- **Monocular Z Depth:** Camera-plane `X/Y` root travel is recovered reliably; forward/backward camera Z-depth remains unrecoverable from single-camera BlazePose world landmarks without an external depth model or metric camera solver.
- **Heavy Self/Prop Occlusion:** Clips exceeding `~15%` low-confidence frames trigger predictable stance/pose degradation and fail the strict occlusion gate rather than silently passing.
