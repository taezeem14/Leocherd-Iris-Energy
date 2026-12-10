# Milestone 4 — Creature Capability Matrix & Honest Supported Scope Report

**Last Updated:** 2026-12-10  
**Latest Universal Video-to-Rig Suite Report:** [`docs/UNIVERSAL_CREATURE_REPORT.md`](UNIVERSAL_CREATURE_REPORT.md) (`outputs/universal_creatures/universal_creature_matrix_report.json`)  
**M4 Image+Retarget Matrix Report:** [`outputs/milestone4_creature_matrix/m4_creature_matrix_report.json`](../outputs/milestone4_creature_matrix/m4_creature_matrix_report.json)  
**Reproduction Commands:**
```bash
# Universal 7-morphology video-to-rig & adaptive skeleton suite (Human, Cow, Avian, Snake, Insect, Aquatic, Novel 5-arm + Unsupported blank check)
python scripts/verify_all_creatures.py

# Original M4 2D concept image + human motion transfer matrix
python scripts/benchmark_m4_creature_matrix.py --source-dir outputs/benchmark_m1/clip2_dynamic_turns --output-dir outputs/milestone4_creature_matrix
```

---

## 1. Clear Definition of Supported Creature Scope (Updated Post-Universal Creature Tracker)

Before describing Leocherd Iris Energy as working for *"any creature"*, this matrix defines both **native video-to-rig support** (`UniversalCreaturePoseEstimator` + `CreatureMeshDispatcher`) and **single-image concept rigging** (`CreatureImageAnalyzer`):

- **Supported Video-to-Rig Morphologies (`PASS` in `verify_all_creatures.py` across contrasting/green-screen studio video):**
  - **`Human`** (`19J / 18B`): Full end-to-end monocular MP4 pose extraction (ONNX BlazePose), `StudioHeroRig` retargeting, and verified real CC BY 2.0 video (`clip1_clear_walk.mp4`).
  - **`Quadruped`** (`24J / 23B`): Native `QuadrupedVideoPoseEstimator` + sculpted watertight `QuadrupedCowMeshBuilder` driving non-zero spine, head, neck, and 4-leg motion (`17` rotating joints `>1°`).
  - **`Avian`** (`22J / 21B`), **`Serpentine`** (`12J / 11B`), **`Insect`** (`24J / 23B`), **`Aquatic`** (`14J / 13B`): Native video silhouette & centerline/optical-flow trackers (`UniversalCreaturePoseEstimator`) + sculpted watertight anatomy meshes (`CreatureMeshDispatcher`) auto-selected via `--morphology auto`.
  - **Adaptive Radial Multi-Limbed (`tentacular`, `4–8` limbs detected dynamically)**: Dynamically adapts tentacle branch count from contour peaks (`21J / 20B` verified for a 5-arm novel input) without hardcoding 6 arms.
- **What Remains `PARTIAL` or `UNSUPPORTED`:**
  - **Cluttered Wild Videos & Far-Side Occlusion:** Silhouette segmentation degrades on noisy natural backgrounds or overlapping herds; monocular front/side views infer occluded far-side limbs/tails (`creature_tracking_report.json`). Real non-synthetic wild animal test clips beyond synthetic studio validations still need field benchmarking.
  - **2D Concept Image-to-Rig (`Track A` below):** Still reliable only for front-view bipedal characters (`01_stocky_biped`); single-image skeleton discovery for arbitrary non-humanoids from a single static drawing remains partial/unsupported without video motion cues.
  - **Truly Arbitrary Chimera/Exotic Topologies:** Creatures outside the 7 classes + radial multi-limbed family (e.g., 40-leg centipedes or 6-limbed winged dragons) cannot yet synthesize custom arbitrary bone graphs from scratch. Uniform/unsegmentable blank videos cleanly raise `PoseEstimationError`.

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
