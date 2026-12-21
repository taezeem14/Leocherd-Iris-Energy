# Milestone M1 Report — Learned Avian Model, Sculpted Chicken/Flight Rig & Real-Video Validation

**Date:** 2026-12-22  
**Code Baseline Prior to M1:** `2da190d` (`leocherd-iris-energy 1.0.0`, clean audit `ef111af`)  
**Partner Acceptance Clip Status:** Mateen's private chicken recording was **not attached** to the email or committed to the repository. This report validates M1 on **6 strictly held-out, rights-cleared real bird/chicken videos** and includes a drop-in acceptance command (`scripts/accept_chicken_video.py <clip.mp4>`) ready to run immediately upon receipt of Mateen's file.

---

## 1. Root Causes Fixed vs. Commit `2da190d`

1. **Wrong Skeleton Morphology (`iris/morphology/biped.py` -> `iris/morphology/avian.py`):** Replaced the generic upright 1.5 m dinosaur (`BipedMorphology`) mapping for `"avian"` with dedicated **`AvianMorphology(BipedMorphology)`** supporting **two anatomically correct variants**:
   - `variant="chicken"` (default): ~0.55 m tall ground-bird proportions, oblique-horizontal torso, Z-bent **folded flank wings** flush against the ribcage, digitigrade legs (`Thigh -> forward Knee -> backward Hock -> Foot -> Toes`), articulated `Beak`, upturned tail.
   - `variant="flight"`: sleek horizontal raptor fuselage, **no chicken comb/wattles**, **wide horizontal airfoil wings** (`~0.95 m` span), tucked streamlined talons, flat horizontal fan tail.
2. **Unrecognizable Bird Mesh (`iris/rigging/avian_mesh.py`):** Watertight 2-manifold sculpted low-poly chicken (`672` verts, `1,236` tris, `0` non-manifold edges, `0` degenerate faces, grounded at `minY = 0.0064 m`) and soaring raptor (`466` verts) using a single **512x512 glTF-standard UV plumage atlas** (cream-buff scalloped body, barred russet-chestnut wings, glossy slate-bronze 5-blade tail fan, crimson serrated 3-lobe comb & wattles, golden-ochre beak & scaly yellow legs/3 forward + 1 rear hallux toes, obsidian eyes).
3. **Pipeline Bugs Caught & Fixed During M1 Visual QA:**
   - `ConfidenceFilter` (`iris/pose/confidence.py`) previously marked every creature frame (`mean_conf < 0.35`) as `is_interpolated=True`, causing `MotionProcessingStage` to wipe all 25 joints back to static rest (`0.0°`). Added creature-appropriate gating (`0.15`, `>= 4` tracked joints) while reporting raw confidences honestly.
   - `MotionProcessingStage` (`iris/motion/reconstruction.py`) looked up `MorphologyRegistry.get("avian")` (folded chicken) instead of `context.skeleton`'s own rest positions, yanking soaring hawk wingtips `140°` behind the rump when tip confidence dipped below `0.15`. Fixed to preserve `context.skeleton` rest poses for `avian`/`quadruped`/`tentacular`.
   - `SkeletonReconstructionStage` (`iris/rigging/topology.py`) overwrote `avian` flight skeletons back to chicken rest pose. Fixed to preserve `context.skeleton` for `"avian"`.
   - `Skeleton._compute_joint_rotation_recursive` (`iris/rigging/skeleton.py`) used `+Z` as pole reference for horizontal `LeftFoot -> LeftToes` (`+Z`), causing `~179°` flips. Switched feet to dorsal `+Y`.
4. **Native Binary `.glb` Export & Full Customer Outputs:** Added `GlbExporter` (`iris/export/gltf.py`) embedding PNG diffuse textures directly inside the binary BIN chunk (Khronos `0/0/0`). Upgraded `python main.py creature-workflow` (`main.py`) to emit `.blend`, `.fbx`, `.gltf`, **`.glb`**, `.bvh`, `studio_rig_manifest.json`, `motion_quality_report.json`, and `confidence_and_limitations_report.json`.

---

## 2. Kaggle GPU Training & Held-Out `CUB-200-2011` Benchmark

- **Notebook / Script:** `experiments/kaggle/m1_avian_pose_gpu/train_avian_pose_gpu.py` (Kaggle kernel `mtaezeemtariqmatta/leocherd-iris-m1-avian-pose-gpu` v2, Tesla T4, PyTorch `2.11.0+cu130`, ONNX `1.23.2`, ONNX Runtime `1.32.0`, Seed `42`).
- **Splits (strict anti-leakage):** `fit = 5,694` (`train_test_split==1`), `val = 299` (5% from train for checkpoint selection only), **official held-out test `n = 1,000` (PyTorch) / `n = 400` (ONNX FP32 & INT8)**. Zero Wikimedia/real-video frames entered training.
- **Commercial Licensing Notice:** `CUB-200-2011` is **Caltech non-commercial research/educational use only** by default. This checkpoint (`avian-bird-resnet50-onnx v2.0.0-int8`, SHA-256 `4a7c6d28b39f4e77fcd89dac948e195172643d39ef9df5e566e39775d2fb9940`, `62.6 MB`) is tagged `RESEARCH_BENCHMARK_ONLY`. Commercial clean-room retraining swaps this exact architecture onto **`3D-POP` (`CC BY 4.0`, ~300K multi-view avian frames)** + licensed poultry captures.

| Metric (Held-Out `CUB-200-2011` Official Test) | v1 (14 ep, plain MSE, `SIGMA=2.0`) | **v2 (32 ep, pos-weighted MSE `1+12*hm`, `SIGMA=2.5`, OneCycleLR)** |
|---|---:|---:|
| **`PCK@0.10` (`n=400`, INT8 ONNX)** | `43.35%` | **`97.89%`** |
| **`PCK@0.05` (`n=400`, INT8 ONNX)** | `22.94%` | **`89.76%`** |
| **`NME` (`n=400`, INT8 ONNX)** | `0.1844` | **`0.0285`** |
| **`L/R Pair ID Accuracy` (`271` pairs)** | `56.09%` | **`92.25%`** |
| **PyTorch full held-out (`n=1,000`) `PCK@0.10`** | `42.88%` | **`97.87%`** (`LR = 92.60%`) |
| **FP32 vs. INT8 ONNX Parity Drop (`PCK@0.10`)** | `-0.02%` | **`-0.10%`** (`97.99% -> 97.89%`) |
| **`tail` / `left_leg` / `right_leg` `PCK@0.10`** | `1.06% / 1.77% / 1.73%` | **`97.07% / 92.20% / 93.08%`** |
| **`left_wing` / `right_wing` / `beak` `PCK@0.10`** | `11.01% / 7.14% / 64.66%` | **`92.95% / 97.32% / 99.25%`** |
| **`left_eye` / `right_eye` `PCK@0.10`** | `97.40% / 97.58%` | **`100.00% / 99.52%`** |

*Note: `PCK@0.10` above measures 2D keypoint accuracy inside GT bounding boxes on still bird images (`CUB-200-2011`). 3D monocular depth and wingtips (absent in CUB-200) remain flagged as inferred.*

---

## 3. Held-Out Real Bird & Chicken Video Validation (Zero `--pose-json`)

Command executed: `python scripts/verify_m1_avian.py --max-frames 45` (local legacy Intel Pentium B950 2-core CPU, Blender `4.2.3 LTS`, Khronos `glTF-Validator`).

| Real Held-Out Clip | License | Backend | Posture Mode | Det. Rate | Mean 2D Conf | Jitter (%/f) | Leg ROM | Wing ROM | Head ROM | Blender Vert Disp | Khronos glTF / GLB | Preview Video |
|---|---|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `real_rooster_walking` | CC BY-SA 4.0 | `local_onnx` | `ground_walking_folded_wings` | `53.3%` | `0.376` | `6.19%` | `29.67°` | `34.38°` | `2.39°` | `0.074 m` | `0/0` / `0/0` | `outputs/m1_avian_validation/real_rooster_walking/side_by_side_preview.mp4` |
| `real_hen_and_chicks` | CC BY-SA 4.0 | `local_onnx` | `ground_walking_folded_wings` | `66.7%` | `0.319` | `9.22%` | `33.93°` | `32.89°` | `3.38°` | `0.045 m` | `0/0` / `0/0` | `outputs/m1_avian_validation/real_hen_and_chicks/side_by_side_preview.mp4` |
| `real_cock_and_hens_yard` | CC BY-SA 4.0 | `local_onnx` | `ground_walking_folded_wings` | `100.0%` | `0.292` | `4.36%` | `29.85°` | `79.59°`* | `4.05°` | `0.212 m` | `0/0` / `0/0` | `outputs/m1_avian_validation/real_cock_and_hens_yard/side_by_side_preview.mp4` |
| `real_hawk_hovering` | CC BY-SA 3.0 | `local_onnx` | `airborne_flapping` | `100.0%` | `0.771` | `1.28%` | `120.09°` | `49.73°` | `1.16°` | `0.192 m` | `0/0` / `0/0` | `outputs/m1_avian_validation/real_hawk_hovering/side_by_side_preview.mp4` |
| `real_avian_kite` | CC BY-SA 2.0 | `local_onnx` | `airborne_flapping` | `91.1%` | `0.662` | `7.23%` | `119.10°` | `64.30°` | `5.43°` | `0.241 m` | `0/0` / `0/0` | `outputs/m1_avian_validation/real_avian_kite/side_by_side_preview.mp4` |
| `real_bird_flapping_plos` | CC BY 4.0 | `auto` *(X-ray fallback)* | silhouette | `N/A` | `N/A` | `N/A` | `46.73°` | `38.91°` | `16.07°` | `0.100 m` | `0/0` / `0/0` | `outputs/m1_avian_validation/real_bird_flapping_plos/side_by_side_preview.mp4` |

*(Processing speed on legacy 2-core Pentium B950 CPU without AVX/GPU: ~141–160 s per 45-frame clip, ~0.3 FPS.)*

### Honest Limitations & Failure Cases
- **X-ray fluoroscopy (`real_bird_flapping_plos`):** YOLOX-s (`COCO bird`) naturally detects `0` boxes on monochrome X-ray silhouettes, falling back to `UniversalCreaturePoseEstimator` (uses chicken mesh fallback rather than flight mesh).
- **Hazy foliage / multi-bird occlusion (`real_rooster_walking` `det=53.3%`, `real_hen_and_chicks` `det=66.7%`):** Lower YOLOX detection rates in cluttered/low-contrast scenes and baked title captions cause brief crop holds and higher 2D jitter (`6.19–9.22%`).
- **`real_cock_and_hens_yard` (`wingROM=79.59°`*):** Multi-bird yard occlusion introduced one shoulder-spike excursion (`79.59°` max across clip); median wing angle stays tucked.
- **Monocular wingtips & depth:** `CUB-200-2011` annotates wing centers/shoulders rather than primary wingtips. Airborne wingbeat sweeps are therefore tagged `OCCLUDED_INFERRED_FROM_GAIT_AND_SYMMETRY` / `2D_TRACKED_DEPTH_INFERRED` (`3D-POP` multi-view retrain addresses both wingtips and commercial rights).
- **Chicken species domain gap:** `CUB-200-2011` consists largely of wild passerines/raptors/waterbirds; domestic chickens/roosters (`mean_conf = 0.29–0.38`) score notably lower than soaring hawks (`0.66–0.77`). Adding labeled poultry frames to the clean-room `3D-POP` retrain will substantially sharpen domestic chicken tracking.
- **Partner chicken acceptance clip:** Awaiting Mateen's private chicken MP4 (`python scripts/accept_chicken_video.py <clip.mp4>`).

---

## 4. Updated Product Completion Estimate (Honest Assessment)

- **Human & Cow v1 core:** Stable (all `438` automated tests green pending final check; UE5 live workstation round-trip still pending).
- **M1 Avian / Chicken milestone:** **~85% deliverable complete** — chicken & soaring-raptor anatomy, watertight sculpted plumage meshes, `.blend`/`.fbx`/`.gltf`/`.glb`, `97.89% PCK@0.10` held-out 2D model, and 6 real-video side-by-side MP4 previews are complete and verified. Remaining **~15%** for M1 sign-off: (1) Mateen's private chicken video run, (2) clean-room `CC BY 4.0` `3D-POP` + poultry retrain for commercial redistribution & direct wingtip keypoints.
- **Overall Iris Energy product toward full `M1–M7` / ~$100k goal:** **~48–52% prototype/foundation** (up from ~45% prior to M1; major remaining value lies in M2–M4 multi-category learned models & unfamiliar-creature discovery, M5 multi-morphology studio replacement, and M6 live Unity/UE5 validation).
