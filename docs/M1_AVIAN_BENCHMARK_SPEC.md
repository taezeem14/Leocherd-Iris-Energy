# M1 Avian / Chicken Benchmark Specification (Pre-Training Protocol)

**Status:** Frozen *before* M1 bird-pose model training and evaluation  
**Applies to:** Milestone M1 (*Improved learned bird model and chicken acceptance test*)  
**Date Defined:** 2026-12-22  
**Product Goal Alignment:** Section 7 (*Independent motion-quality benchmarks*) of Mateen's roadmap requires defining evaluation metrics and splits **before** training, keeping evaluation footage strictly separate from training data, separating independent ground truth from internal diagnostics, and clearly reporting failures and inferred joints.

---

## 1. Strict Train / Validation / Test Split Policy

| Purpose | Dataset / Clip | License | Included in Training? | Notes |
|---|---|---|---|---|
| **Training / Dev Split** | `CUB-200-2011` (`wenewone/cub2002011`) official train split (`train_test_split.txt == 1`) | Caltech research / non-commercial only *(commercial clean-room path requires **200–300+ licensed chicken frames** covering legs/toes/wingtips; **`3D-POP` only has 9 pigeon keypoints and NO legs or wingtips**)* | **YES** (train only) | 15 annotated avian keypoints (`back`, `beak`, `belly`, `breast`, `crown`, `forehead`, `left_eye`, `left_leg`, `left_wing`, `nape`, `right_eye`, `right_leg`, `right_wing`, `tail`, `throat`) |
| **Held-Out 2D Image GT Test** | `CUB-200-2011` official test split (`train_test_split.txt == 0`, deterministic stratified sample `n >= 400` birds, plus separate poultry/galliformes subset) | Same as above — research benchmark only | **NO — strictly held out** | Used for independent `PCK@0.10`, `PCK@0.05`, `NME`, and per-keypoint error |
| **Held-Out Real Chicken & Bird Videos (Eval Only)** | Wikimedia Commons rights-cleared videos (clean walking rooster, kanagawa chicken walk/wing-ruffle, Vietnam rooster, native hen & cock, flapping-before-flight X-ray, hawk hovering, soaring kite) | CC BY 4.0 / CC BY-SA 3.0 / 4.0 / 2.0 (per-clip SHA-256 recorded) | **NO — never seen during training** | Tests walking (folded wings), running/turning, wing flapping/ruffling, and gliding/flying across varied backgrounds and viewpoints |
| **Partner Acceptance Clip (Pending Upload)** | Mateen's private chicken recording | Partner-supplied | **NO** | **Not yet attached/uploaded as of 2026-12-22**; drop-in script `scripts/accept_chicken_video.py <clip.mp4>` ready to execute on receipt |

**Anti-Leakage Rule:** Zero video frames from any Wikimedia clip, `real_avian_kite.mp4`, or Mateen's chicken recording may enter training, hyperparameter tuning, or threshold fitting.

---

## 2. Independent Keypoint Schema (15 CUB-200 Avian Keypoints -> 24+ Joint Avian Rig)

Mapped into the unified Iris avian pose JSON schema (`frame_index`, `timestamp_sec`, `keypoints`):
- **Axial:** `bill` (`beak`), `crown`, `forehead`, `nape`, `throat`, `back`, `breast`, `belly`, `tail_tip` (`tail`)
- **Wings:** `left_wing_shoulder` (`left_wing`), `right_wing_shoulder` (`right_wing`) *(note: CUB-200 labels wing centers/shoulders without wingtips; wing mid/tip extension on flapping clips is explicitly compared against DeepLabCut SuperAnimal Bird baseline or flagged as `OCCLUDED_INFERRED_FROM_GAIT_AND_SYMMETRY` / `2D_TRACKED_DEPTH_INFERRED` when tucked or motion-blurred!)*
- **Legs:** `left_leg`, `right_leg`
- **Eyes:** `left_eye`, `right_eye` (head orientation & L/R disambiguation)

---

## 3. Quantitative Metrics & M1 Acceptance Thresholds (`>= 70%` Target)

Every report publishes **all 12 individual metrics** alongside any composite summary — the aggregate is **never** presented as accuracy unless measured directly against independent ground truth.

| # | Metric | Definition | M1 Target | Notes |
|---|---|---|---|---|
| 1 | **2D Keypoint Accuracy (`PCK@0.10`)** | % of visible held-out GT keypoints within `0.10 * max(bbox_w, bbox_h)` | **>= 70.0%** | Primary independent 2D metric on `CUB-200-2011` test split (`n >= 400`) + `PCK@0.05` & `NME` |
| 2 | **3D Joint Accuracy** | Multi-view triangulation reprojection error & 3D bone CV (when calibrated multi-view poultry data is available; *note `3D-POP` only covers 9 pigeon keypoints — no legs/wingtips*) | **N/A (Monocular M1)** | Explicitly flagged *monocular depth inferred* — no unverified 3D GT claims |
| 3 | **Joint-Angle Errors / Excursion** | Head/neck pitch, wing fold vs. flap angle range, alternating leg hip/knee/ankle flexion range | Non-static walking (`leg ROM >= 15°`), wings folded on ground (`<= 35°` abduc.), flapping (`>= 25°` sweep) | Prevents frozen-leg / airplane-wing regressions seen in commit `2da190d` |
| 4 | **Motion Similarity Over Time** | Pearson correlation between source-video vertical/horizontal motion energy (head/body/wing/leg bbox track) and driven 3D rig joint motion | **`r >= 0.50`** on non-static clips | Reported separately per clip |
| 5 | **Detection & Tracking Continuity** | % of video frames with valid YOLOX bird detection or tracked crop continuity | **>= 85.0%** (clear), reported honestly on occlusion/distant soaring | Gaps explicitly counted and reported |
| 6 | **Left / Right Limb Identification** | % of side/eye/leg swap consistency on held-out CUB test & real video L/R inversion check | **>= 80.0%** (GT L/R pair accuracy on CUB visible pairs) | Prevents inverted chicken wings/legs |
| 7 | **Foot Sliding & Ground Contact** | Mean horizontal stance-foot speed in ground-walking clips (cm/frame at normalized ~0.48 m chicken scale) | **<= 2.5 cm/frame** | Ground-contact locking applied during chicken walking stance |
| 8 | **Temporal Jitter** | Mean second-derivative acceleration of tracked 2D/3D joints | Reported per clip (lower is better; smoothed below raw detection noise) | Checked on both walking and flapping |
| 9 | **Bone-Length Consistency** | Max relative bone-length coefficient of variation across animated frames | **<= 0.5% CV** (rigid skeletal animation) | Verified in Python & Blender `.blend` |
| 10 | **Mesh Deformation Quality** | Watertight manifold check (`0` open boundary edges), `0` degenerate faces (`area < 1e-7`), Blender `EARLY/MIDDLE/LATE` edge-stretch & wing/leg shoulder collapse inspection | **0 open edges, 0 degen faces, max edge stretch < 3.0x** | Plus mandatory human visual review of side-by-side contact sheets |
| 11 | **Anatomy Accuracy Checklist** | Oblique horizontal torso (NOT upright 1.5 m dinosaur), comb + wattles + curved beak, plump teardrop keel breast, **folded wings flush against flanks during walking** (and unfolded airfoil spread in flight), feathered drumstick thighs + thin scaly tarsi + **3 forward toes + 1 rear hallux**, upturned fanned tail | **100% geometric pass** | Compared directly against `2da190d` |
| 12 | **Processing Speed** | End-to-end local CPU ONNX inference FPS (legacy Pentium B950 dev host noted) & GPU training throughput | Reported honestly (frames/sec + total wall time) | Zero-`--pose-json` automatic CLI run |

---

## 4. Export & Visual Deliverable Requirements for M1

Every evaluated bird clip produces:
- `reconstruction_*.blend` (working Blender 4.2 scene with skinned mesh, texture, and visible armature)
- `reconstruction_*.fbx` (baked animation with embedded texture)
- `reconstruction_*.gltf` (Khronos `glTF-Validator 2.0.0-dev.3.10`: `0 errors, 0 warnings`)
- **`reconstruction_*.glb`** (self-contained binary glTF 2.0 with embedded PNG diffuse texture, Khronos `0/0`)
- `side_by_side_preview.mp4` (**source video frame on left | rendered animated 3D bird + visible armature on right**)
- `contact_sheet_early_mid_late.png` (visual QA sheet inspected directly before commit)
- `motion_quality_report.json` & `confidence_and_limitations_report.json` & `studio_rig_manifest.json`

---

## 5. Commercial Licensing Separation Notice

`CUB-200-2011` and DeepLabCut `superanimal_bird` weights carry **non-commercial research-use terms** by default. M1 uses them strictly for **research benchmarking and prototype validation**. Before any commercial sale of shipped bird weights, the training pipeline must retrain from commercially clean starting weights (e.g., ImageNet/Apache-2.0 backbone) onto **200–300+ licensed chicken frames** annotated with all 19 avian joints (`bill, crown, neck base, back, tail, L/R hip, hock, foot, toe, shoulder, wrist, wingtip`). **Correction (2026-12-22):** Prior notes incorrectly proposed `3D-POP` as the full commercial replacement; `3D-POP` is **pigeon data with only 9 keypoints and NO legs, feet, or wingtips**, so it cannot train full chicken leg/toe/wingtip pose.
