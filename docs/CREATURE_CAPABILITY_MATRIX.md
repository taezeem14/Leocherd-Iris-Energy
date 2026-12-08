# Milestone 4 — Creature Capability Matrix & Honest Supported Scope Report

**Date:** 2026-12-07  
**Aggregate Machine Report:** [`outputs/milestone4_creature_matrix/m4_creature_matrix_report.json`](../outputs/milestone4_creature_matrix/m4_creature_matrix_report.json)  
**Reproduction Command:**
```bash
python scripts/benchmark_m4_creature_matrix.py --source-dir outputs/benchmark_m1/clip2_dynamic_turns --output-dir outputs/milestone4_creature_matrix
```

---

## 1. Clear Definition of Supported Creature Scope

Before describing Leocherd Iris Energy as working for *"any creature"*, this matrix defines exactly what is reliably supported today versus what is partial or unsupported:

- **Reliably Supported Today (`PASS`):** **Humanoid & Stocky Biped characters** — full end-to-end MP4 human pose extraction, 2D front-view bipedal silhouette proportion scaling (`CreatureImageAnalyzer`), replaceable canonical studio rig retargeting (`StudioHeroRig`), and verified `.gltf` / `.blend` / `.fbx` / `.bvh` export.
- **Partially Supported — Template & Motion Transfer / Quadruped Silhouette Tracking (`PARTIAL`):** **Quadruped**, **Avian (Winged Biped)**, and **Serpentine** creatures:
  - **`Quadruped` (`QuadrupedMorphology`, 24 joints / 23 bones)** now uses `QuadrupedCowMeshBuilder` (sculpted watertight cow-shaped low-poly mesh with horns, ears, muzzle, barrel ribcage, udder, 4 leg chains + hooves, and tail) plus `QuadrupedVideoPoseEstimator` (silhouette & optical-flow tracker replacing human BlazePose landmarks so `--morphology quadruped` drives non-zero pelvis/head/limb animation with explicit far-side occlusion tagging on front-facing clips — verified via `scripts/verify_quadruped_cow.py`). However, arbitrary wild backgrounds, occluded rear legs, and single-image topology discovery remain limited compared to full multi-view optical mocap.
  - **`Avian` (`BipedMorphology(with_tail=True)`)** & **`Serpentine` (`SerpentineMorphology`)** remain template-only kinematic retargeting (`--retarget-to`) without native animal video trackers or single-image bone discovery.
- **Not Supported for Arbitrary Image-to-Rig (`FAIL`):** **Novel / Arbitrary Non-Humanoid designs** (e.g., 6-tentacle radial cephalopods, multi-limbed alien creatures) — the system cannot invent custom arbitrary bone graphs or semantic locomotion from an arbitrary concept image. Only a hardcoded `TentacularMorphology` procedural template fallback exists.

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
