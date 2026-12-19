# Milestone 4 — Creature Capability Matrix & Honest Supported Scope Report

**Last Updated:** 2026-12-19  
**Main Product Workflow Validation (8 Real Clips + 70% Quality Score + Studio Swaps):** [`docs/PRODUCT_WORKFLOW_VALIDATION_REPORT.md`](PRODUCT_WORKFLOW_VALIDATION_REPORT.md) (`outputs/product_workflow_validation/product_workflow_validation_report.json`)  
**Integrated One-Command ONNX Cow Verification:** [`outputs/integrated_cow_demo/integrated_cow_report.json`](../outputs/integrated_cow_demo/integrated_cow_report.json)  
**Held-Out Real Video Learned Pose Report:** [`docs/REAL_CREATURE_LEARNED_POSE_REPORT.md`](REAL_CREATURE_LEARNED_POSE_REPORT.md) (`outputs/real_creature_validation/real_creature_validation_report.json`)  
**Synthetic Development Studio Tests (Reported Separately):** [`docs/UNIVERSAL_CREATURE_REPORT.md`](UNIVERSAL_CREATURE_REPORT.md) (`outputs/universal_creatures/universal_creature_matrix_report.json`)  
**M4 Image+Retarget Matrix Report:** [`outputs/milestone4_creature_matrix/m4_creature_matrix_report.json`](../outputs/milestone4_creature_matrix/m4_creature_matrix_report.json)  
**Reproduction Commands:**
```bash
# 1. Full 8-clip held-out real-footage product workflow (incl. unfamiliar shore crab, octopus stress probe, & studio swaps)
python scripts/validate_product_workflow.py

# 2. Single-command customer workflow + studio replacement mesh swap
python main.py creature-workflow data/real_creatures/real_cow_front.mp4 --morphology quadruped --pose-backend local_onnx --swap-mesh preset:armored_ox --output-dir outputs/my_cow_studio

# 3. Unsupervised motion-driven discovery on any unfamiliar animal video (zero template)
python main.py creature-workflow data/real_creatures/real_unfamiliar_crab.mp4 --morphology discover --swap-mesh preset:stylized_studio --output-dir outputs/my_crab_studio

# 4. Synthetic development studio tests (separated from real-world claims)
python scripts/verify_all_creatures.py
```

---

## 1. Honest v1 Creature Support Levels (Gated by Held-Out Real Video & Independent GT)

Iris Energy v1 does **not** claim to support *"any creature in the world"*. Only body plans backed by supervised local ONNX pose models, independent human-annotated ground-truth benchmarks (`outputs/v1_ground_truth/v1_independent_gt_report.json`), and zero-`pose-json` real-footage validation (`outputs/v1_supported_validation/v1_supported_report.json`) are listed as v1 supported:

- **v1 Supported Body Plans (Local ONNX CPU, Zero Manual `--pose-json`; Live Unity/UE5 Workstation Checks Pending):**
  - **`Human`** (`19J / 18B`): Local ONNX `blazepose-mediapipe-onnx v2023mar` (`COCO 2017 Val` independent GT `PCK@0.10 = 75.81%`, visible `78.62%` / occluded `50.18%`); verified on 3 real CC BY clips (`1.37–2.22 cm/f` clean/dynamic foot slide; `7.46 cm/f` under fast occlusion stress), Blender `4.2.3 LTS` live verified, Khronos `0/0`.
  - **`Quadruped` (Cows)** (`24J / 23B`): Local ONNX `yolox-coco-detector-onnx` + `ap10k-cow-resnet50-onnx v1.0.0-int8` (`AP-10K` held-out test cow independent GT `PCK@0.10 = 79.02%`, `0` tracking failures); verified across 3 real cow clips (front, side grazing, fence occluded; `0.40–1.55 cm/f` hoof slide, zero `--pose-json`), plus real custom studio `.obj` replacement (`studio_highland_bull.obj`, `24/24` bones bound, `3e-6 deg` FK delta, Blender `4.2.3 LTS` live verified, Khronos `0/0`).
- **`PARTIAL` (Not v1 Production Supported — Requires Further Real-Footage Validation & Supervised Local Models):**
  - **`Avian`** (`22J / 21B`): DeepLabCut `superanimal_bird` (Kaggle GPU only, no local ONNX head yet); fast wingtips drop intermittently (`23.94%` 2D jitter).
  - **`Serpentine`** (`12J / 11B`), **`Aquatic`** (`14J / 13B`), **`Insect`** (`24J / 23B`): Mask/flow-derived `CLIPSeg + RAFT-Small` without supervised animal keypoint heads; rely on procedural wave/tripod priors and degrade over cluttered coral/blurry frames.
  - **`Shore Crab` (`--morphology discover`, `13J / 12B`):** Unsupervised silhouette + optical-flow limb discovery runs locally without a template, but lacks supervised anatomical keypoints and merges thin overlapping far-side legs.
- **`EXPERIMENTAL` / `UNSUPPORTED`:**
  - **`Camouflaged Octopus` (`--morphology discover`):** Self-occluding boneless arms on pebbled background collapse to 3 coarse lobes (`EXPERIMENTAL_OR_FAILED`).
  - **2D Concept Image-to-Rig & Arbitrary Novel Non-Humanoids:** Reliable only for clean front-view bipedal concept images (`01_stocky_biped`); arbitrary novel creature bone-graph discovery from a single image or arbitrary unfamiliar videos remains unsupported.

---

## 2. Five-Creature Test Matrix Summary

All five tests use **100% original Apache 2.0 `512×512` concept art** (`data/benchmarks/creatures/*.png`) and M1's real MP4-derived `clip2_dynamic_turns` motion (`75 frames @ 15 FPS`, CC BY 4.0). Every exported `.gltf` was audited with official Khronos `glTF-Validator 2.0.0-dev.3.10`, strict IBM math validation, `UnityRigProfile`, and headless Blender 4.2.3 LTS `.blend`/`.fbx` early/mid/late deformation checks.

| Creature Category | Input Concept | Overall Verdict | Track A: 2D Image-to-Rig | Track B: Template + Motion + Export | Rig Joints (Moving >1cm) | Max Joint Disp. | Khronos glTF (`err/warn`) | Unity Generic Profile | `.blend` & `.fbx` Audit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Stocky Biped** (`01_stocky_biped`) | `01_stocky_biped.png` | **PASS** | **PASS** (`1.45m`, stocky) | **PASS** | 19 (`18`) | `0.73 m` | **0 / 0** | **PASS** | **PASS** (0 cubes, 0 degen) |
| **2. Quadruped** (`02_quadruped`) | `02_quadruped.png` | **PARTIAL** | **FAIL** (emits human rig) | **PASS** | 24 (`23`) | `0.98 m` | **0 / 0** | **PASS** | **PASS** (0 cubes, 0 degen) |
| **3. Avian** (`03_avian`) | `03_avian.png` | **PARTIAL** | **FAIL** (emits human rig) | **PASS** | 22 (`21`) | `1.22 m` | **0 / 0** | **PASS** | **PASS** (0 cubes, 0 degen) |
| **4. Serpentine** (`04_serpentine`) | `04_serpentine.png` | **PARTIAL** | **FAIL** (emits human rig) | **PASS** | 12 (`11`) | `0.85 m` | **0 / 0** | **PASS** | **PASS** (0 cubes, 0 degen) |
| **5. Novel Non-Humanoid** (`05_novel_nonhumanoid`) | `05_novel_nonhumanoid.png` | **FAIL** | **FAIL** (no novel graph discovery) | **PASS** *(hardcoded template)* | 25 (`24`) | `1.04 m` | **0 / 0** | **PASS** | **PASS** (0 cubes, 0 degen) |

---

## 3. Visual Evidence Contact Sheets (Input Concept vs. Early / Middle / Late Cycles Renders)

### 3.1 Stocky Biped — **PASS**
![01 Stocky Biped Contact Sheet](../outputs/milestone4_creature_matrix/01_stocky_biped/deformation_contact_sheet.png)
- **What worked:** `CreatureImageAnalyzer` extracted the stocky width-to-height profile (`w/h = 0.84`, `1.45 m` dwarf height), generated a clean 19-bone armored stocky rig (after fixing an arm/hip width-clamp bug where outstretched arms inflated hip span), retargeted M1 motion cleanly, and exported 0-error glTF, `.blend`, and `.fbx`.
- **Known limitations:** Single frontal image scales X/Y proportions only (depth Z is procedural); requires clean foreground/background separation.

### 3.2 Quadruped — **PARTIAL**
![02 Quadruped Contact Sheet](../outputs/milestone4_creature_matrix/02_quadruped/deformation_contact_sheet.png)
- **What worked:** Explicit `QuadrupedMorphology` (24 joints / 23 bones) + corrected change-of-basis retargeting (`q_off * q_src * q_off^-1`) preserved horizontal quadruped stance while transferring limb and spine articulation cleanly with 0-error Khronos glTF and Blender/FBX deformation.
- **Known limitations:** Single-image analyzer cannot infer a 4-legged skeleton from concept art (explicit `--morphology quadruped` required); motion is human-to-quadruped transfer rather than native animal pose capture; `Tail_Base/Mid/Tip` are unmapped and paws lack quadruped gait-phase locking.

### 3.3 Avian (Winged Raptor / Biped) — **PARTIAL**
![03 Avian Contact Sheet](../outputs/milestone4_creature_matrix/03_avian/deformation_contact_sheet.png)
- **What worked:** Explicit `BipedMorphology(with_tail=True)` (22 joints / 21 bones) + fixed `ProxyMeshGenerator` routing (which previously dropped wings/tail by mistaking avian spines for humans) transferred arm motion to wing chains and leg motion to digitigrade thighs/knees with 0-error exports.
- **Known limitations:** No automatic wing/tail landmark inference from 2D art or bird videos; retargeted arm motions approximate expressive flapping rather than aerodynamic wing folding; `Tail_1..3` remain passive.

### 3.4 Serpentine (12-Vertebra Limbless Wyrm) — **PARTIAL**
![04 Serpentine Contact Sheet](../outputs/milestone4_creature_matrix/04_serpentine/deformation_contact_sheet.png)
- **What worked:** Explicit `SerpentineMorphology` (12 vertebrae / 11 bones) kept horizontal spine rest alignment under conjugation retargeting and flexed smoothly across early/mid/late frames with 0-error exports.
- **Known limitations:** No 2D centerline skeletonization from snake images or video; only 5 of 12 vertebrae (`0, 3, 6, 9, 11`) map directly from human spine joints while intermediate vertebrae remain passive without procedural travelling-wave interpolation.

### 3.5 Novel Non-Humanoid (6-Tentacle Radial Cephalopod) — **FAIL** *(Arbitrary Image-to-Rig)*
![05 Novel Non-Humanoid Contact Sheet](../outputs/milestone4_creature_matrix/05_novel_nonhumanoid/deformation_contact_sheet.png)
- **Why this is honestly marked FAIL for arbitrary image-to-rig:** While the hardcoded `TentacularMorphology(6, 4)` (25 joints) exports valid 0-error glTF/Blend/FBX and transfers human limb swings onto tentacles `0–5`, the engine **cannot** inspect an arbitrary novel creature design image and invent a custom bone topology, skinning hierarchy, or anatomically meaningful non-humanoid locomotion.

---

## 4. Engineering Fixes Discovered During M4 Testing
1. **Cross-morphology rest-pose conjugation (`iris/retargeting/retargeter.py`):** Replaced `q_off * q_src` (which twisted quadruped/serpentine/avian bones out of rest pose even at identity) with exact change-of-basis conjugation `q_off * q_src * q_off^-1`, and disabled rest-anchored limb IK by default so limbs animate instead of freezing at rest targets.
2. **Avian proxy mesh routing (`iris/rigging/proxy_mesh.py` & `iris/retargeting/mapping.py`):** Tightened humanoid detection to require `LeftArm/RightArm/LeftUpLeg/RightUpLeg` so `BipedMorphology` avian skeletons generate full winged+tailed meshes instead of human torsos.
3. **Biped image analyzer hip/shoulder clamping (`iris/mesh/creature_rig.py`):** Clamped `sh_span` and `hip_span` relative to `height_m` so outstretched arms in a 2D concept silhouette do not over-widen pelvis/hip joints.
