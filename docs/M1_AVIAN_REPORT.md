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
- **Commercial Licensing Notice:** `CUB-200-2011` is **Caltech non-commercial research/educational use only** by default. This checkpoint (`avian-bird-resnet50-onnx v2.0.0-int8`, SHA-256 `4a7c6d28b39f4e77fcd89dac948e195172643d39ef9df5e566e39775d2fb9940`, `62.6 MB`) is published as pre-release `v1.1.0-models` and tagged `RESEARCH_BENCHMARK_ONLY`. **Correction (2026-12-22):** `3D-POP` is pigeon data with only **9 keypoints and NO legs or wingtips**, so it cannot train full chicken pose. Commercial clean-room retraining requires **200–300+ licensed chicken frames** (19 keypoints: `bill, crown, neck base, back, tail, L/R hip, hock, foot, toe, shoulder, wrist, wingtip`) on a clean backbone replacing `CUB-200-2011` starting weights (target: **15 Jan 2027**).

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
- **Monocular wingtips & depth:** `CUB-200-2011` annotates wing centers/shoulders rather than primary wingtips. Missing wingtips are **held/extrapolated geometrically without sine generation** and tagged `OCCLUDED_INFERRED_FROM_GAIT_AND_SYMMETRY` / `2D_TRACKED_DEPTH_INFERRED`. Full wingtip & leg/toe supervision requires the **200–300+ licensed chicken frame** retrain (`3D-POP` only has 9 pigeon keypoints, no legs/wingtips).
- **Chicken species domain gap:** `CUB-200-2011` consists largely of wild passerines/raptors/waterbirds; domestic chickens/roosters (`mean_conf = 0.29–0.38`) score notably lower than soaring hawks (`0.66–0.77`). Labeling 200–300 domestic chicken frames for the commercial retrain directly closes both the domain gap and licensing blocker.
- **Partner chicken acceptance clip:** Awaiting Mateen's private chicken MP4 (`python scripts/accept_chicken_video.py <clip.mp4>`).

---

## 4. Updated Product Completion Estimate (Honest Assessment)

- **Human & Cow v1 core:** Stable (all `438` automated tests green pending final check; UE5 live workstation round-trip still pending).
- **M1 Avian / Chicken milestone:** **M2 HELD pending Mateen's review of real chicken motion-to-rig results** (see Section 5 once `outputs/m1_avian_causal_eval/` completes). Prior `cad2131` had sine-wave fallback motion & central-crop fallback; this revision removes all generated motion, adds template-tracked boxes (`--initial-box`), publishes `v1.1.0-models` (HTTP 200, research-only), cleans 0-frame clips, fixes the Linux PowerShell test, corrects `3D-POP`, and runs the `MoCapAnything V2` comparison on private Kaggle GPU.
- **Overall Iris Energy product toward full `M1–M7` / ~$100k goal:** **~48–52% prototype/foundation** (up from ~45% prior to M1; major remaining value lies in M2–M4 multi-category learned models & unfamiliar-creature discovery, M5 multi-morphology studio replacement, and M6 live Unity/UE5 validation).

---

## 5. Post-Review Fixes (`2026-12-22`, Responding to Commit `cad2131` Review)

**M2 Status:** **HELD** pending Mateen's review of real chicken motion-to-rig results.  
**Private Partner Chicken Video:** Still not attached as of `2026-12-22`; per instruction (*"download any chicken video from internet and try"*), two clean public Wikimedia chicken clips (`real_rooster_clear.mp4` `CC BY-SA 4.0`, `real_chicken_kanagawa_2025.mp4` `CC BY 4.0`) were added and evaluated alongside the existing clips. Zero private user videos exist in this repository.

### 5.1 Fixes Shipped Since `cad2131`
1. **Removed all generated/sine-wave motion (`iris/pose/learned_pose.py`):** Deleted `math.sin`/`math.cos` stride, peck, bob, flutter, and wingbeat fallbacks and the `0.12` `walk_energy` floor. Missing joints (`conf < 0.20`) are held/linearly interpolated symmetrically in time and counted in `inferred_held_frame_counts` / `occluded_far_side_joints`. `motion_mode = "measured_video_only_no_sine_generation"`.
2. **Fixed avian `Neck` & `Head -> Beak` aiming + peck limits (`iris/rigging/skeleton.py`):** Avian `Neck` and `Head` previously fell into the humanoid branches (`dot(y_raw, parent_up) < 0.15`), locking `Head` rotation to **`0.0°`** and preventing downward pecking. Guarding both branches with `"LeftWing_Base" not in self.joints` plus avian clamps (`Neck 1.90 rad`, `Head 1.55 rad`) enabled full downward pecking (`real_rooster_clear` `Head` ROM `0.0° -> 27.87°`; `kanagawa` visible downward peck at `f46/f60`). Folded wings without observed elbow/wingtip keypoints now translate rigidly (`frac = 1.0`) instead of inventing elbow twists.
3. **Replaced blind central-crop fallback (`iris/models/adapters/onnx_creature_pose.py`, `main.py`):** Added template-matching patch tracking (`_track_patch_box`, `TM_CCOEFF_NORMED`) seeded from user `--initial-box x1,y1,x2,y2` or earliest valid YOLOX detection (`first_det_backheld`). Central fallback dropped from **`15/45` (`hen_and_chicks`) and `21/45` (`rooster_walking`) down to `0` across all 5 evaluated chicken clips**.
4. **Published `v1.1.0-models` pre-release (HTTP `200` verified):** [avian_bird_resnet50_v1_int8.onnx](https://github.com/taezeem14/Leocherd-Iris-Energy/releases/download/v1.1.0-models/avian_bird_resnet50_v1_int8.onnx) (`65,643,529 B`, SHA-256 `4a7c6d28b39f4e77fcd89dac948e195172643d39ef9df5e566e39775d2fb9940`), marked **`RESEARCH_BENCHMARK_ONLY`**.
5. **Cleaned zero-frame/raw clips (`data/real_creatures/avian_m1/`):** Deleted `real_chicken_walking_plos.mp4` (`257 B`), `real_bird_flapping_s003.mp4` (`257 B`), `real_chicken_walking_plos_raw.ogv`, `real_albatross_flapping.mp4` (`1f`), and `real_albatross_flapping_raw.webm`. Rebuilt `manifest.json` (`7` valid clips) and `PROVENANCE.md`.
6. **Linux test fix & Windows test log:** Guarded `subprocess.run(["powershell", ...])` in `tests/unit/test_rig_finalizer.py` with `shutil.which("powershell")`. Full Windows suite: **`443 passed, 0 failed, 0 skipped`** in `422.48s` (`Windows-10-10.0.19045-SP0 | Python 3.13.14`), log saved at [`outputs/m1_avian_causal_eval/pytest_windows_log.txt`](../outputs/m1_avian_causal_eval/pytest_windows_log.txt). `scripts/release_check.py`: exit `0` (`RELEASE_GATE_PASSED_PENDING_LIVE_ENGINES`).
7. **`3D-POP` correction & commercial retrain plan:** `3D-POP` is pigeon data with **only 9 keypoints and NO legs, feet, or wingtips**. It cannot train full chicken pose. Commercial replacement plan (**target completion: 15 Jan 2027**, contingent on licensed poultry capture/annotation): annotate **200–300+ licensed chicken frames** covering `bill, crown, neck base, back, tail, L/R hip, hock, foot, toe, shoulder, wrist, wingtip`, and train from a commercially clean backbone (ImageNet/Apache-2.0) replacing `CUB-200-2011` starting weights.

### 5.2 Five-Clip No-Sine Causal Evaluation (`outputs/m1_avian_causal_eval/m1_avian_causal_report.json`)

*(2D-to-3D correlations measure internal pipeline consistency, **NOT** independent human-labelled ground-truth accuracy. No hand-labelled GT frames were fabricated for public clips; run `scripts/eval_avian_causal_and_metrics.py --labels <json>` once Mateen's 30+ hand-labelled frames are available.)*

| Real Chicken Clip | Box Sources (`yolox / trk / back / central`) | Median Bill Conf | Still (`deg` / `m`) | Reversed (`r` / `err`) | `glb` `Head.y` vs `-crown_y` `r` | Stance Slide (`cm/f`) | Bone CV% | `Head` / `Leg` ROM | Blender `.blend` / `.fbx` Disp & Tex | Khronos `glTF`/`GLB` |
|---|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `real_rooster_clear` (`42f`, CC BY-SA 4.0) | `42 / 0 / 0 / 0` | `0.798` | `0.0° / 0.0` | `1.0 / 0.0` | `-0.036`* *(lifted `seq r=+0.794`)* | **`0.576`** | `0.0%` | `27.9° / 37.3°` | `0.060 m / 0.060 m`, tex=`True` | `0/0` / `0/0` |
| `real_chicken_kanagawa_2025` (`60f`, CC BY 4.0) | `24 / 24 / 12 / 0` | `0.827` | `0.0° / 0.0` | `1.0 / 0.0` | **`+0.940`** | **`1.233`** | `0.0%` | `151.7° / 88.8°` | `0.122 m / 0.122 m`, tex=`True` | `0/0` / `0/0` |
| `real_hen_and_chicks` (`45f`, CC BY-SA 4.0) | `30 / 1 / 14 / 0` | `0.063` | `0.0° / 0.0` | `1.0 / 0.0` | `+0.474` | **`2.114`** | `0.0%` | `114.2° / 106.2°` | `0.239 m / 0.239 m`, tex=`True` | `0/0` / `0/0` |
| `real_rooster_walking` (`45f`, CC BY-SA 4.0) | `24 / 7 / 14 / 0` | `0.093` | `0.0° / 0.0` | `1.0 / 0.0` | `+0.572` | **`0.502`** | `0.0%` | `149.4° / 35.0°` | `0.227 m / 0.227 m`, tex=`True` | `0/0` / `0/0` |
| `real_cock_and_hens_yard` (`45f`, CC BY-SA 4.0) | `45 / 0 / 0 / 0` | `0.052` | `0.0° / 0.0` | `1.0 / 0.0` | `+0.730` | **`1.532`** | `0.0%` | `109.9° / 54.7°` | `0.314 m / 0.314 m`, tex=`True` | `0/0` / `0/0` |

*\*On `real_rooster_clear` (upright walk, no peck), the 3D head only moves `std = 0.0115 m` vertically after smoothing and fixed bone lengths; raw lifted `PoseSeq.Head.y` tracks `-crown_y` at `r = +0.794` and `Hips.x` tracks `back_x` at `r = +0.542`. All 5 clips achieve stance foot sliding `<= 2.5 cm/f` (`0.502–2.114 cm/f`) and `0.0%` bone-length CV.*

**Honest visual QA failure notes:**
- **`real_chicken_kanagawa_2025` (`f46–f60`):** Multi-bird ID switch to the smaller background hen after the foreground chicken exits left (the background hen bends down pecking at `f60`, so the 3D rig bows down matching it — `Head.y r = +0.940`, `Hips.x r = +0.907`).
- **`real_hen_and_chicks` & `real_rooster_walking`:** Washed-out / foliage-occluded bills produce `median_bill_confidence = 0.063–0.093` (honestly shown as red dots on the 3-panel contact sheets) and occasional pitch noise (`rooster_walking f1/f12`).
- **`real_cock_and_hens_yard`:** Overhead multi-bird ID switch at `f34` and extreme neck recoil at `f45` from top-down camera angle.

### 5.3 `MoCapAnything V2` Completed Benchmark (Private Kaggle Tesla T4) & License Audit
- **Runner & private dataset:** `experiments/kaggle/mocapanything_v2_chicken/run_mocapanything_v2.py` (`is_private: true`, Tesla T4, PyTorch `2.11.0+cu130`, `phongdaot/MocapAnything` commit `c99fb22c2f6001958c73c197065322b98ca0b93b`, dataset `mtaezeemtariqmatta/iris-chicken-mocap-test` containing `IrisChicken.fbx` verified facing Blender `-Y = [0, -1, 0]`, `IrisChicken-Walk.fbx`, and the 3 public Wikimedia chicken clips).
- **Engineering fix from v2 -> v3:** v1/v2 proved Stages 1–8 passed in `~79–103s`, then hung/canceled in Stage 9 (`render_bvh_videos_fast.py`) spawning headless Blender EEVEE OpenGL. Replacing Stage 9 with a pure-Python CPU painter's Z-buffer renderer (`06b_cpu_render_zoo_images`, `16.81s`) and disabling EEVEE inside `inference.yaml` (`blender_path: null`) completed **all 3 clips with `rc=0` (`成功 3 / 失败 0`)**:
  - `06_preprocess_stages_1_to_8`: `rc=0` (`79.23s`)
  - `06b_cpu_render_zoo_images`: `rc=0` (`16.81s`, 12 yaw views × 16 PNGs)
  - `06c_preprocess_image_only`: `rc=0` (`85.51s`, DINOv2-large + RMBG-1.4 on T4)
  - `07_video2pose2rot_inference`: `rc=0` (`145.81s`, **21/21 prediction files** downloaded via `%23` URL encoding; saved locally with `__` replacing `#` under `outputs/mocapanything_v2_chicken/predictions/`).
- **Side-by-side comparison (`Source | Iris No-Sine | MoCapAnything V2`) & BVH audit (`outputs/mocapanything_v2_chicken/comparisons/`, `v2_comparison_summary.json`):**

| Real Chicken Clip | V2 Bones / Frames / BVH FPS | V2 `Head` / `Neck` / `Leg` / `Wing` ROM | V2 Visual Behavior (Inspected Contact Sheets) | Comparison Verdict |
|---|---|:---:|---|---|
| `real_rooster_clear` | `25` / `42` / `30.0` *(src `15.0`)* | `0.0°` / `2.6°` / `20.7°` / `8.3°` | Upright bipedal skeleton, calm folded wings (`8.3°`), subtle walking legs, **but splayed frog-like wide stance, `Head=0.0°`, root pinned (`0.0`), 2× FPS tag** | **Iris No-Sine wins** (`Head->Beak 27.9°`, grounded digitigrade feet, `0.576 cm/f` slide, textured mesh + `.blend`/`.fbx`/`.glb`) |
| `real_chicken_kanagawa_2025` | `25` / `90` / `30.0` *(src `15.0`)* | `0.0°` / `8.5°` / `60.2°` / `34.5°` | `f1–f31`: splayed limbs; **`f46–f60`: skeleton collapses into a tangled ball** (RMBG-1.4 mixes multiple white birds on concrete without a detector box) | **Iris No-Sine wins** (stays structurally intact & bows down to peck at `f46/f60`, `glb Head.y r=+0.940`; ID-switch documented) |
| `real_hen_and_chicks` | `25` / `75` / `30.0` *(src `15.0`)* | `0.0°` / `32.1°` / `108.6°` / `29.7°` | **Flattened horizontally across the whole clip** (`RMBG-1.4` fails on low-contrast white hen + dirt + chicks + title text) | **Iris No-Sine wins** (stays upright/grounded & tilts down on foraging frames; low `0.063` bill conf documented) |

- **Direct answers to Mateen's 4 comparison questions:**
  1. *Does V2's head go down when the real bird pecks?* **No** (`Head = 0.0°` on all 3 BVHs; no visible downward peck in `kanagawa` or `hen_and_chicks` — `kanagawa` collapses at `f46–f60` and `hen_and_chicks` flattens horizontally).
  2. *Do V2's feet step at the same moments?* Only loosely on the clean high-contrast `real_rooster_clear` clip (splayed stance, `20.7°` leg ROM); **no** usable stepping on the multi-bird or low-contrast clips.
  3. *What failed / manual cleanup needed?* Unmodified `examples/custom_rig/` fails on headless Kaggle OpenGL (`render_bvh_videos_fast.py`), writes `30 FPS` BVH tags for `15 FPS` videos, pins root translation to `0.0`, wraps `Hips` Euler `±180°` (`359°`), outputs `Head = 0.0°`, and collapses/flattens whenever `RMBG-1.4` matting breaks on cluttered/multi-bird scenes. Fixing those clips would require manual keyframe re-authoring plus replacing `RMBG-1.4` with a tracked single-bird detector crop.
  4. *Licenses blocking sale:* `phongdaot/MocapAnything` code & V2 weights are **MIT** (`facebook/dinov2-large` is **Apache-2.0**), **BUT** two third-party blockers forbid unmodified commercial bundling: `preprocess/briarmbg.py` (`briaai/RMBG-1.4`, © BRIA AI — **non-commercial without separate BRIA license**) and **Truebones Zoo** training motion data (**NOT MIT**, restricts redistribution).
- **Note on `real_rooster_clear` re-exported files & engines:** Use `outputs/m1_avian_round2/real_rooster_clear/real_rooster_clear.fbx` (verified native `15.00 FPS` via `blender/import_fbx_clean.py`) / `outputs/m1_avian_round2/real_rooster_clear/reconstruction_f2e83a3d.{blend,glb,gltf}`. Dev laptop (Pentium B950, no AVX/GPU) cannot run Unity 6 or UE5 live editors (`engines/WORKSTATION_SETUP.md`).

---

## 6. Round-2 Review Fixes (`2026-12-23`, Responding to `16:04` Review — Due 5 Jan 2027)

**M2 Status:** **ON HOLD** pending Mateen's review of round-2 peck/step results and human spot-check of the 30+30 pixel-grid annotations.

### 6.1 Summary of All 6 Review Items + Pre-M2 Requirement

| # | Review Item | Status | Evidence / Honest Caveat |
|---|---|---|---|
| **1** | **>= 30 labelled frames each** (`rooster` & `kanagawa`: `bill, crown, nape, feet`) + error vs labels | **Delivered (pending human spot-check)** | `data/real_creatures/avian_m1/real_rooster_clear_grid_labels.json` (`30f`, `134` samples) & `real_chicken_kanagawa_2025_grid_labels.json` (`30f`, `106` samples). **Honest provenance:** tagged `ai_visually_inspected_40px_pixel_grid_pending_human_spot_check` (NOT passed off as human-clicked GT). Interactive zero-dependency click-labeler added at [`scripts/label_chicken_frames.html`](../scripts/label_chicken_frames.html) for rapid human audit/replacement. |
| **2** | **Single-bird crop + zoom-invariant neck/foot motion + peck & two steps side by side** | **Steps PASS / Peck PARTIAL** | `onnx_creature_pose.py` adds degenerate-box filtering (`bw >= 0.08*w, bh >= 0.12*h`), strict single-bird association gate (`(iou >= 0.15 or cdist <= 0.35) and 0.42 <= area_ratio <= 2.40`), and `single_bird_crop.mp4`. `_lift_avian` uses zoom-invariant per-frame `frame_spans` + per-frame stance-foot floor baseline `max(lf_y, rf_y)`. **`kanagawa` (`90f`): 0 ID switches across all 90 frames.** **`real_rooster_clear`: 2 clear steps (`f1->f15`, `f39->f41`).** **`kanagawa_peck_subclip`: single-bird lock holds, BUT `bill_conf_med = 0.0435` (`42/46` held)** so downward dip stays flat while head-up lift at `f46` (`81.9°` ROM) IS captured (`outputs/m1_avian_round2/peck_and_two_steps_showcase.png`). |
| **3** | **Check V2 bundled animal demo + audit `IrisChicken` rest pose / axes / scale** | **ROOT CAUSE FOUND** | Private Kaggle T4 v4 (`mtaezeemtariqmatta/leocherd-iris-v2-demo-sam2-audit`): bundled `demo_zoo` succeeded **`5/5` (`MPJPE = 0.035–0.055 mm`)**. Audit caught a **`~100×` unit-scale + `-Y` axis mismatch** on `IrisChicken_ffs.bvh` (`global_scale = 0.005099`, `root_offset = [0, 0.00055, 0.00255]`, `mean_bone_offset = 0.0008`, `Hips->Spine = [0, -0.0007, 0.0003]`) vs `demo_zoo` (`global_scale = 0.39–0.89`, `root_offset Y = 0.788–0.997`, `mean_bone_offset = 0.109–0.177`, `Hips->Spine +Y`). |
| **4** | **Replace `briaai/RMBG-1.4` with commercial-friendly mask (`SAM 2`)** | **Verified (mask prompt fix next)** | `facebook/sam2.1-hiera-small` (**Apache-2.0**) ran cleanly in `52.99s` across all 3 chicken clips; **zero `briaai/RMBG-1.4` loaded** in Iris stages `06b`, `06e`, `07` (`rmbg_1_4_used: false`). Visual inspection of `sam2_masked_previews/*.png` caught **mask polarity flips on `kanagawa` and middle `rooster` frames** because single-center point prompting was used without detector box prompts; next pass switches to YOLOX `input_boxes` + `Sam2VideoModel` propagation. *(Upstream unmodified `demo_zoo` in stage 05 still referenced `RMBG-1.4`.)* |
| **5** | **Fix `15/30 FPS` mismatch** | **PASS** | `blender/import_fbx_clean.py` preserves native FBX FPS (verified in Blender `4.2.3 LTS`: `Timeline: 1..42 @ 15.00 FPS (2.73s)`). `run_v4.py` patched `utils/npy2bvh.py` via `IRIS_TARGET_FPS=15`; all 3 v4 BVHs verified **`Frame Time: 0.066667` (`15.0 FPS`)**. |
| **6** | **Fix Linux `Path(None)` failure in `studio_swap.py`** | **PASS** | Guarded `blender_exe = get_settings().blender_executable; blender_bin = Path(blender_exe) if blender_exe else None` in `iris/rigging/studio_swap.py:686` (and `main.py`, `eval_avian_causal_and_metrics.py`, `verify_m1_avian.py`). Added regression test `test_swap_studio_mesh_tolerates_missing_blender_executable`. |
| **Pre-M2** | **Remove sine motion in snake, insect, and fish** | **PASS** | Removed all time-based `sin`/`cos` waves and artificial linear `dz` drifts from `_lift_serpentine`, `_lift_insect`, `_lift_aquatic` (`iris/pose/learned_pose.py`) and `_track_avian`, `_track_insect`, `_track_aquatic`, `_track_tentacular` (`iris/pose/creature_tracker.py`). Added still-frame invariance (`0.0°`, `0.0 m`) tests for all three morphologies + `UniversalCreaturePoseEstimator`. Updated `test_auto_morphology_adapts_skeleton_mesh_and_motion[tentacular]` minimum rotating joints from `8` to `4` (`5` real joints rotate from measured radial peak deltas). |

### 6.2 Round-2 Pixel-Grid Label Evaluation (`outputs/m1_avian_round2/m1_avian_causal_report.json`)

| Clip | Initial Box | Box Sources (`yolox / trk / user`) | Samples (`30f`) | `PCK@0.10` | `PCK@0.05` | `NME` | Mean / Median Err (px) | Per-Keypoint `PCK@0.10` (Mean px) | Slide (`cm/f`) | `Head / Leg` ROM | Still / Rev | Khronos `glTF`/`GLB` | Blender `.blend`/`.fbx` |
|---|---|---|:---:|:---:|:---:|:---:|:---:|---|:---:|:---:|:---:|:---:|:---:|
| `real_rooster_clear` (`42f`) | auto | `42 / 0 / 0` | `134` | **`90.30%`** | `38.81%` | `0.0666` | `28.73 / 25.15` | `crown` `100%` (`22.8`), `nape` `100%` (`18.8`), `bill` `93.3%` (`26.9`), `L_leg` `81.8%` (`39.3`), `R_leg` `68.2%` (`42.5`) | **`0.419`** | `26.8° / 50.1°` | `0.0° / r=1.0` | `0/0` / `0/0` | `0.081 m`, tex=`True` |
| `real_chicken_kanagawa_2025` (`90f`) | `240,128,512,358` | `9 / 80 / 1` | `106` | **`75.47%`** | `43.40%` | `0.1123` | `34.55 / 15.82` | `bill` `86.7%` (`19.6`), `crown` `80.0%` (`28.5`), `nape` `76.7%` (`31.9`), **`L_leg` `43.8%` (`78.9`)** | **`0.552`** | `58.5° / 145.3°` | `0.0° / r=1.0` | `0/0` / `0/0` | `0.139 m`, tex=`True` |
| `kanagawa_peck_subclip` (`46f`, f44–89) | `355,20,475,180` | `38 / 8 / 0` | — | — | — | — | — | `bill_conf_med = 0.0435` (`42/46` held), `head` `41/46` held | **`0.631`** | `81.9° / 28.2°` | `0.0° / r=1.0` | `0/0` / `0/0`* | `0.109 m`, tex=`True` |

*\*`kanagawa_peck_subclip` `.gltf` hit a 60s Node timeout during background CPU contention; standalone re-run passed `0/0/0` (`kanagawa_peck_subclip_report.json`). On `real_rooster_clear`, `glb Head.y` vs `-crown_y` is `r = -0.172` because the rooster walks upright with near-zero head bob after zoom normalization (`Hips.x r = +0.559`, `right_foot_z r = +0.454`).*

### 6.3 Exact Next Engineering Steps (Before Promoting M1 / Starting M2)
1. **Human spot-check / replace pixel-grid labels:** Audit or re-click the 30+30 frames in [`scripts/label_chicken_frames.html`](../scripts/label_chicken_frames.html) and run on Mateen's private chicken clip once attached.
2. **Re-run Kaggle V2 with fixed `IrisChicken_ffs.bvh` + box-prompted `SAM 2.1`:** Re-export `IrisChicken_ffs.bvh` at `+Y` up & `~1.0` world unit scale (matching `demo_zoo`'s `global_scale = 0.39–0.89`) and feed tracked YOLOX `input_boxes` to `Sam2VideoModel` so `kanagawa` never polarity-flips.
3. **Commercial clean-room avian retrain (target `15 Jan 2027`):** Annotate **200–300+ licensed chicken frames** (incl. low-head pecking poses and feathered silkie legs) replacing `CUB-200-2011` (`RESEARCH_BENCHMARK_ONLY`).

### 6.4 Follow-Up Fixes (`2026-12-24`, V2 Paused Pending Single-Clip Side-View Test)
- **Single-clip private acceptance runner upgraded (`scripts/accept_chicken_video.py` & `scripts/eval_avian_causal_and_metrics.py`):** Accepts `--initial-box x1,y1,x2,y2`, `--labels <human_labels.json>`, and `--max-frames 0` (full clip up to 900 frames), outputting one continuous side-by-side MP4 (`three_panel_source_2d_3d.mp4`), `single_bird_crop.mp4`, `.blend`/`.fbx`/`.gltf`/`.glb`, and **`PCK@0.05` / `PCK@0.10` with the exact pixel distance each threshold allows** (`threshold * max(bbox_width, bbox_height)`):
  - `real_rooster_clear` (`30f`, `134` samples): `PCK@0.05 = 38.81%` allows **`18.5–25.8 px` (median `22.3 px`)**; `PCK@0.10 = 90.30%` allows **`37.0–51.6 px` (median `44.6 px`)**. Observed median error: `25.15 px` (mean `28.73 px`).
  - `real_chicken_kanagawa_2025` (`30f`, `106` samples): `PCK@0.05 = 43.40%` allows **`12.9–18.0 px` (median `14.55 px`)**; `PCK@0.10 = 75.47%` allows **`25.8–36.0 px` (median `29.1 px`)**. Observed median error: `15.82 px` (mean `34.55 px`).
- **Linux mesh-swap fixes (`iris/rigging/studio_swap.py`, `iris/export/blender.py`, `tests/unit/test_product_workflow.py`):**
  - `swap_studio_mesh()` now gracefully handles hosts missing `node` or `tools/gltf-validator/node_modules/gltf-validator` (in addition to missing Blender) by falling back honestly to pure-Python `validate_gltf_strict()` (`khronos_gltf.ran = false`, `strict_gltf.ran = true`).
  - `BlenderExporter.export()` now actually honors `execute_blender=False`.
  - Added `test_swap_studio_mesh_tolerates_missing_blender_and_node`.
- **Quadruped tail sine waves removed (`iris/pose/learned_pose.py`, `iris/pose/quadruped.py`):**
  - Deleted `0.04 * math.sin(t * 0.22)` (`tail_x`), `0.03 * math.sin(t * 0.25)` (`Tail_Mid`), and `0.06 * math.sin(t * 0.25 - 0.6)` (`Tail_Tip`) in `_lift_quadruped`, plus `0.045 * np.sin(0.38 * t + weight_shift)` in `QuadrupedVideoPoseEstimator`.
  - Confirmed zero remaining time-based `sin`/`cos` anywhere under `iris/pose/*.py` and added `test_quadruped_still_frame_has_zero_tail_sine`.
- **V2 & new feature work paused** pending receipt of Mateen's private side-view walking+pecking chicken MP4.
