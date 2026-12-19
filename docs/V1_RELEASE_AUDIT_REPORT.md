# Leocherd Iris Energy v1 — Priority Roadmap Audit & Acceptance Report

**Date:** 2026-12-19  
**Customer Quick-Start:** [`docs/QUICKSTART.md`](QUICKSTART.md)  
**Machine-Readable Evidence:**
- Priority 1 Clean-Checkout Audit: [`outputs/v1_clean_audit/clean_checkout_audit_report.json`](../outputs/v1_clean_audit/clean_checkout_audit_report.json) & [`clean_checkout_run.log`](../outputs/v1_clean_audit/clean_checkout_run.log)
- Priority 2 Independent Ground-Truth Benchmarks: [`outputs/v1_ground_truth/v1_independent_gt_report.json`](../outputs/v1_ground_truth/v1_independent_gt_report.json) (`experiments/kaggle/v1_ground_truth_eval/`)
- Priority 3 v1 Supported Customer Workflows (Human ×3 + Cow ×3, Zero `--pose-json`): [`outputs/v1_supported_validation/v1_supported_report.json`](../outputs/v1_supported_validation/v1_supported_report.json)
- Priority 4 Real Custom Studio `.obj` Cow Swap: [`outputs/v1_custom_obj_cow_swap/studio_swap_report.json`](../outputs/v1_custom_obj_cow_swap/studio_swap_report.json)
- Priority 5 Engine Round-Trip Harness: [`engines/verify_human_and_creature_engines.ps1`](../engines/verify_human_and_creature_engines.ps1)

---

## 1. Priority-by-Priority Acceptance Summary

| Priority | Acceptance Target | Status | Measured Evidence & Known Limits | Next Concrete Step |
| :--- | :--- | :---: | :--- | :--- |
| **P1. Reproduce & Audit Current Results** | Clean `git clone` reproduces all 8 real-footage cases from commit `17f6d67`; complete logs, software/model versions, hashes; real vs. synthetic separated | **PASS** | `8 / 8` cases reproduced with **`+0.0000`** exact score delta & `8/8` identical verdicts from a fresh temp git clone (`239.85 s`). Synthetic studio tests (`outputs/universal_creatures/`) are strictly excluded from real-footage metrics. | Re-run `python scripts/audit_clean_checkout.py` before tagging `v1.0.0`. |
| **P2. Transparent Score & Independent Ground Truth** | Label aggregate as **Iris's internal composite score** (not accuracy); measure deployed ONNX models against independent human-annotated GT for **human & cow** with per-joint/frame error, occlusions, tracking failures, and foot/hoof sliding | **PASS** | Renamed to `internal_composite_score` with explicit `not_ground_truth_accuracy` disclaimer. Deployed `ap10k-cow-resnet50-onnx` on independent **AP-10K test cows (`n=64`)**: **`PCK@0.10 = 79.02%`**, median `17.32 px`, `0` tracking failures. Deployed `blazepose-mediapipe-onnx` on independent **COCO 2017 Val full-body humans (`n=250`)**: **`PCK@0.10 = 75.81%`** (visible **`78.62%`** vs. occluded **`50.18%`**), median `11.71 px`, `2.4%` tracking failures. 3D FK stance foot/hoof sliding measured on all 6 real v1 videos (`0.40–1.55 cm/f` cow; `1.37–2.22 cm/f` clean/dynamic human; `7.46 cm/f` human occlusion stress). | Add calibrated multi-view 3D human & cow video mocap (e.g. AIST++/HumanEva + multi-view bovine rig) to validate monocular 3D depth error directly. |
| **P3. Finish Supported v1 Workflow (Human & Cow)** | Raw MP4 → tracking → rig → skinned proxy → export works **without manual `--pose-json`** across angle, background, speed, & occlusion variations; observed vs. inferred explicitly shown | **PASS** *(with noted occlusion & grazing limits)* | All 6 real clips (`human` ×3, `cow` ×3) ran end-to-end with **zero `--pose-json`**, Khronos **`0/0`**, and `0` degenerate faces in Blender `4.2.3 LTS`. Limits honestly observed: `human_03_fast_occlusion` foot slide reaches `7.46 cm/f` (`11/60` low-conf frames); steep head-down cow grazing in `cow_02_side_grazing` / `cow_03_fence_occluded` can over-pitch the Neck/Head joint in monocular views. | Clamp monocular cow neck elevation angle against spine tangent during head-down grazing and improve human occlusion limb-swap filtering. |
| **P4. Real Custom Studio `.obj` Swap on Cow Rig** | External sculpted `.obj` imports, binds to intended cow bones, deforms through animation, preserves bone names/hierarchy/rest pose/animation, with before/after previews & manual cleanup notes | **PASS** | Standalone `data/studio_meshes/studio_highland_bull.obj` (`420 verts / 800 tris / 10 groups`, Apache-2.0) imported, bound to **`24 / 24`** cow bones (`198` limb, `161` head/neck/horns, `47` tail, `14` core verts), deformed (`0.143 m` max vertex disp., `0` degenerate faces), preserved exact bone hierarchy & FK (`3e-6 deg` max rot delta, `0.0 m` pos delta), Khronos `0/0`. Manual cleanup advisories documented below. | Add optional artist weight-paint smoothing pass & automatic facing-axis detection for non-`+Z` external OBJs. |
| **P5. Live Engine Checks (Blender, Unity, Unreal)** | Live imports of Human, Cow, and Custom-OBJ Swapped Cow FBXs in Blender, Unity 6, and UE5 with screenshots & logs (format profiles do NOT count as live imports) | **PARTIAL** | **Blender `4.2.3 LTS`: PASS** (live headless import, Early/Mid/Late renders, deformation & texture verified on all human, cow, and custom-OBJ cow FBXs). **Unity 6 & UE5: `PENDING_EXTERNAL_WORKSTATION`** (this dev machine is a 2-core Intel Pentium B950 without GPU/AVX and cannot run Unity or UE5 editors). Generalized blocking harness `engines/verify_human_and_creature_engines.ps1` now includes the custom-OBJ Highland Bull FBX. | Run `.\engines\verify_human_and_creature_engines.ps1 -RunUnity -RunUnreal -UE5ProjectPath <path>` on the engine workstation and commit the resulting JSON reports & editor captures. |
| **P6. Honest Creature Support Levels** | Keep only `human` and `quadruped` (cow) as v1 supported body plans (pending live Unity/UE5); keep `bird`, `snake`, `shark`, `insect`, `crab`, `octopus` marked `PARTIAL` or `EXPERIMENTAL`; remove "any creature" claims | **PASS** | `README.md`, `pyproject.toml`, `main.py`, `PROJECT_STATUS.md`, `CREATURE_CAPABILITY_MATRIX.md`, `QUICKSTART.md`, and `release_check.py` all enforce the strict v1 scope (`human` + `quadruped` cow only; all other morphologies `PARTIAL`/`EXPERIMENTAL`). | Collect dedicated supervised keypoint datasets + local ONNX heads for `avian` next before promoting any 3rd body plan. |
| **P7. Customer Usability & Packaging** | Clean `pip install -e .` (`iris` CLI), concise Quick-Start guide, clear SHA-256 model download/verify steps, friendly error messages, one command per supported workflow | **PASS** | Fixed `pyproject.toml` (`[tool.setuptools]` flat-layout discovery), verified `pip install -e .` + `iris --help`, authored [`docs/QUICKSTART.md`](QUICKSTART.md), upgraded `creature-workflow` to auto-bake `.blend`/`.fbx` and emit actionable `[ERROR]` recovery messages (covered by unit tests). | Publish a versioned wheel/sdist release artifact once Unity 6 & UE5 workstation reports are committed. |

---

## 2. Priority 1 — Clean-Checkout Reproducibility Audit (`17f6d67`)

Executed from a fresh `git clone --no-hardlinks` into a clean temp folder outside the workspace (`python scripts/audit_clean_checkout.py`), running `python main.py models verify` and `python scripts/validate_product_workflow.py` (`239.85 s` total; complete stdout/stderr saved in [`outputs/v1_clean_audit/clean_checkout_run.log`](../outputs/v1_clean_audit/clean_checkout_run.log)):

- **Environment:** Windows 10, Python `3.13.14`, NumPy `2.4.4`, OpenCV `4.13.0`, SciPy `1.17.1`, ONNX Runtime `1.20.1`, Blender `4.2.3 LTS`, Node `v24.13.0` (`glTF-Validator 2.0.0-dev.3.10`).
- **Pinned Models Verified Inside Clean Clone:**
  - `blazepose-mediapipe-onnx v2023mar` (`9d89c599...`) — `[OK]`
  - `yolox-coco-detector-onnx v2022nov` (`c5c2d13e...`) — `[OK]`
  - `ap10k-cow-resnet50-onnx v1.0.0-int8` (`64ef6477...`) — `[OK]`
- **Real vs. Synthetic Separation:** All 8 audited cases below use **held-out real Wikimedia Commons footage**. Synthetic studio tests (`outputs/universal_creatures/`) are excluded from real-footage claims and kept strictly as development regressions.

| Case ID (Real Held-Out Video) | Input SHA-256 (prefix) | `17f6d67` Internal Composite | Clean Clone Internal Composite | Delta | Verdict Match | Khronos `err/warn` |
| :--- | :--- | ---: | ---: | ---: | :---: | :---: |
| `01_human_walk` (`clip1_clear_walk.mp4`) | `642573f3...` | `81.45` | `81.45` | **`+0.0000`** | `SUPPORTED_INITIAL_RELEASE` (exact) | `0 / 0` |
| `02_quadruped_cow_onnx` (`real_cow_front.mp4`) | `cd41122c...` | `79.99` | `79.99` | **`+0.0000`** | `SUPPORTED_INITIAL_RELEASE` (exact) | `0 / 0` |
| `03_avian_kite` (`real_avian_kite.mp4`) | `b3b4e119...` | `72.52` | `72.52` | **`+0.0000`** | `PARTIAL` (exact) | `0 / 0` |
| `04_serpentine_garter` (`real_serpentine_garter.mp4`) | `f391b7f2...` | `61.69` | `61.69` | **`+0.0000`** | `PARTIAL` (exact) | `0 / 0` |
| `05_aquatic_shark` (`real_aquatic_shark.mp4`) | `55f7e348...` | `49.79` | `49.79` | **`+0.0000`** | `PARTIAL` (exact) | `0 / 0` |
| `06_insect_beetle` (`real_insect_beetle.mp4`) | `3658cfad...` | `85.34` | `85.34` | **`+0.0000`** | `PARTIAL` (exact) | `0 / 0` |
| `07_unfamiliar_crab_discovered` (`real_unfamiliar_crab.mp4`) | `aee7a01b...` | `89.35` | `89.35` | **`+0.0000`** | `PARTIAL` (exact) | `0 / 0` |
| `08_unfamiliar_octopus_stress` (`real_unfamiliar_octopus.mp4`) | `a4225670...` | `42.00` | `42.00` | **`+0.0000`** | `EXPERIMENTAL_OR_FAILED` (exact) | `0 / 0` |

> **Why Internal Composite ≠ Ground-Truth Accuracy:** Notice `06_insect_beetle` (`85.34`) and `07_unfamiliar_crab_discovered` (`89.35`) achieve high *internal pipeline health* scores because mask tracking and 2D centroid motion are smooth, yet both are strictly capped at `PARTIAL` because they lack supervised anatomical keypoint ground truth. That is why Priority 2 separates **Iris's internal composite score** from **independent ground-truth accuracy**.

---

## 3. Priority 2 — Independent Human-Annotated Ground-Truth Benchmarks

Reproducible Kaggle evaluation script: [`experiments/kaggle/v1_ground_truth_eval/eval_v1_ground_truth.py`](../experiments/kaggle/v1_ground_truth_eval/eval_v1_ground_truth.py) (`mtaezeemtariqmatta/leocherd-iris-v1-independent-ground-truth-eval`, `KernelWorkerStatus.COMPLETE`, `onnxruntime 1.24.4`).

### 3.1 Cow Independent Ground Truth — AP-10K Held-Out Test Split (`n = 64` cows, `655` human-annotated keypoints)
- **Evaluated Model:** Exact deployed `ap10k-cow-resnet50-onnx v1.0.0-int8` (`SHA-256 64ef6477...` matched).
- **Overall Independent GT Accuracy:**
  - **`PCK@0.10 = 79.02%`** (`78.78%` strict incl. missed), **`PCK@0.05 = 50.69%`**
  - **Median Error:** `17.32 px` (`NME = 0.0485`) | **Mean Error:** `33.26 px` (`NME = 0.0793`) | **p95 Error:** `110.97 px` (`NME = 0.2385`)
  - **Keypoint Recall:** `99.69%` (`653 / 655`) | **Tracking Failures:** `0 / 64` (`0.0%`)
- **Per-Joint Highlights (Strongest vs. Weakest):**
  - Strongest: `left_eye` (`93.6%`, `20.6 px`), `left_hip` (`91.7%`, `25.7 px`), `right_eye` (`90.2%`, `25.7 px`), `nose` (`90.2%`, `22.9 px`), `root_of_tail` (`88.2%`, `25.4 px`), `left_elbow` (`86.8%`, `23.2 px`), `left_front_paw` (`83.9%`, `22.6 px`).
  - Hardest: `right_back_paw` (`58.1%`, `42.7 px`, `NME 0.1265`), `neck` (`59.7%`, `68.8 px`, `NME 0.1340`), `right_front_paw` (`61.3%`, `46.1 px`, `NME 0.1105`).

### 3.2 Human Independent Ground Truth — COCO 2017 Val Full-Body Humans (`n = 250` people, `3,023` human-annotated keypoints)
- **Evaluated Model:** Exact deployed `blazepose-mediapipe-onnx v2023mar` (`SHA-256 9d89c599...` matched).
- **Overall Independent GT Accuracy:**
  - **`PCK@0.10 = 75.81%`** (`70.82%` strict incl. missed), **`PCK@0.05 = 53.97%`**, **`PCK@0.20_torso = 64.02%`**
  - **Median Error:** `11.71 px` (`NME = 0.0454`) | **Mean Error:** `20.89 px` (`NME = 0.0797`) | **p95 Error:** `66.18 px` (`NME = 0.2731`)
  - **Keypoint Recall:** `93.42%` (`2,824 / 3,023`) | **Tracking Failures:** `6 / 250` (`2.4%`)
- **Visible vs. Occluded Ground-Truth Split:**
  - **Visible GT Joints (`n = 2,545`):** **`PCK@0.10 = 78.62%`**
  - **Occluded GT Joints (`n = 279`):** **`PCK@0.10 = 50.18%`** (`-28.4 pp` accuracy drop under occlusion)
- **Per-Joint Highlights (Strongest vs. Weakest):**
  - Strongest: `nose` (`90.2%`, `11.8 px`), `left_shoulder` (`84.8%`, `16.8 px`), `right_shoulder` (`84.3%`, `14.9 px`), `right_elbow` (`81.4%`, `19.5 px`).
  - Hardest: `left_ankle` (`66.5%`, `27.3 px`, `51` occluded), `left_wrist` (`68.8%`, `25.4 px`, `18` occluded), `right_ankle` (`69.5%`, `26.6 px`, `61` occluded), `right_knee` (`69.9%`, `23.8 px`, `30` occluded).

---

## 4. Priority 3 — Supported v1 Customer Workflows (Human ×3 + Cow ×3, Zero Manual `--pose-json`)

Executed via `python scripts/validate_v1_supported_workflows.py` strictly from raw MP4 inputs with **no manual `--pose-json` files**:

![v1 Supported Workflows Collage](../outputs/v1_supported_validation/v1_supported_collage.png)

| Clip & Condition Tested | Manual Pose JSON? | Observed vs. Monocular Inferred | Stance Foot / Hoof Slide | Root XZ Path | Blender Max Vert Disp. (`Mid`) | Cross-Detector Agreement (Cow vs. DLC) | Khronos `err/warn` | Iris Internal Composite |
| :--- | :---: | :--- | ---: | ---: | ---: | :--- | :---: | ---: |
| `human_01_clear_walk` (steady outdoor walk) | **No** | 33 2D landmarks observed (`mean_conf 0.884`, `1/60` low-conf); 3D depth inferred | **`1.372 cm/f`** | `0.621 m` | `0.355 m` (`0` degen) | N/A | `0 / 0` | `81.45` (`SUPPORTED`) |
| `human_02_dynamic_turns` (angle & speed turns) | **No** | 33 2D landmarks observed (`mean_conf 0.782`, `3/60` low-conf); 3D depth & back-turn limbs inferred | **`2.217 cm/f`** | `0.972 m` | `0.492 m` (`0` degen) | N/A | `0 / 0` | `68.67` (`PARTIAL`) |
| `human_03_fast_occlusion` (fast motion & occlusion) | **No** | 33 2D landmarks (`mean_conf 0.668`, **`11/60` low-conf frames**); occluded limbs degraded | **`7.457 cm/f`** *(high)* | `0.930 m` | `0.962 m` (`0` degen) | N/A | `0 / 0` | `62.74` (`PARTIAL`) |
| `cow_01_front_oblique` (oblique-front pasture) | **No** | YOLOX `100%` hit, 17 AP-10K kpts; far-side hind legs & tail inferred (`0` gaps) | **`0.410 cm/f`** | `0.215 m` | `0.048 m` (`0` degen) | **`PCK@0.10 = 87.27%`** (`NME 0.0557`) | `0 / 0` | `78.15` (`SUPPORTED`) |
| `cow_02_side_grazing` (lateral side profile, slow grazing) | **No** | YOLOX `100%` hit, 17 AP-10K kpts; far-side legs & depth inferred (`0` gaps) | **`1.552 cm/f`** | `0.601 m` | `0.491 m` (`0` degen) | **`PCK@0.10 = 87.04%`** (`NME 0.0509`) | `0 / 0` | `76.99` (`SUPPORTED`) |
| `cow_03_fence_occluded` (fence-post partial occlusion) | **No** | YOLOX `100%` hit (`mean_conf 0.346` behind fence); occluded far-side legs & depth inferred | **`0.403 cm/f`** | `0.218 m` | `0.168 m` (`0` degen) | **`PCK@0.10 = 75.39%`** (`NME 0.0758`) | `0 / 0` | `71.99` (`SUPPORTED`) |

- **Observed Visual Limitations:**
  1. On `human_03_fast_occlusion.mp4`, rapid crossed-limb floor movement drops BlazePose confidence on `11/60` frames and raises stance foot sliding to `7.46 cm/f`.
  2. On `cow_02_side_grazing.mp4` and `cow_03_fence_occluded.mp4`, steep head-down grazing poses can cause the monocular 2D-to-3D neck pitch lifter to over-elevate `Neck/Head`; additionally, when the cow is nearly stationary behind the fence (`cow_03`), the 2D-to-3D velocity correlation is near zero (`r = 0.0037`) because net locomotion speed is negligible.

---

## 5. Priority 4 — Real Custom Studio `.obj` Replacement on the Cow Rig

- **Custom Studio Mesh:** [`data/studio_meshes/studio_highland_bull.obj`](../data/studio_meshes/studio_highland_bull.obj) (`SHA-256 60708e96...`, Apache-2.0, `420 verts / 800 tris / 10 named OBJ groups`: sculpted torso/dewlap, head/snout, sweeping highland horns, ears, 4 muscular legs with flared hooves, tufted tail).
- **Exact Customer Command:**
  ```bash
  python main.py swap-mesh outputs/integrated_cow_demo --mesh data/studio_meshes/studio_highland_bull.obj --output-dir outputs/v1_custom_obj_cow_swap
  ```
- **Verification Results (`outputs/v1_custom_obj_cow_swap/studio_swap_report.json`):**
  - **Bone Binding:** **`24 / 24`** cow skeleton joints bound to primary vertices (`198` limb verts, `161` head/neck/horns verts, `47` tail verts, `14` spine/pelvis verts; weight sums `[1.000000, 1.000000]`).
  - **Rig & Animation Preservation:** Identical bone names & parent-child hierarchy (`bone_order_identical: true`), rest pose delta `0.000000 m`, FK joint rotation delta **`0.000003 deg`** across all 24 joints × 63 frames.
  - **Blender `4.2.3 LTS` Deformation & Exports:** Middle frame max vertex disp. `0.1232 m`, Late frame `0.1429 m`, **`0` degenerate faces**, Khronos glTF **`0 errors / 0 warnings`**, self-contained `.fbx` (`344.5 KB`, embedded PNG texture, `0` stray cubes).

![Before vs After Custom Studio OBJ Swap on Cow Rig](../outputs/v1_custom_obj_cow_swap/custom_obj_swap_before_after.png)

- **Steps Still Requiring Manual Studio Cleanup (Honest Disclosure):**
  1. **Tight Crease Weight Painting:** Automatic bone-capsule skinning (`sigma = 0.095 m`) binds cleanly for look-dev/blocking, but artists should smooth-paint high-curvature creases (axilla, groin, neck-to-shoulder junction) before hero close-up renders.
  2. **Coordinate Orientation Convention:** External `.obj` meshes must use **right-handed `+Y` up, facing `+Z`** to match the Iris rest pose (otherwise pre-rotate in Blender/Maya prior to `swap-mesh`).
  3. **Custom Look-Dev UVs & PBR Maps:** `swap-mesh` preserves per-vertex UVs if present and attaches a neutral studio UV grid diffuse PNG; studios should relink their own production PBR materials/textures in Blender/Unity/UE5.
  4. **Secondary-Motion Appendages:** Rigid outlying features (long horns, large ears, accessories) automatically snap to their nearest joint (`Head`) and require manual artist rigging if independent wiggle/physics bones are desired.

---

## 6. Priority 5 — Engine Checks Status (Blender Live Verified; Unity 6 & UE5 Pending Workstation)

- **Blender `4.2.3 LTS` (Live Verified):** Passed on Human (`clip1`, `clip2`, `clip3`, `studio_athletic_runner`, `studio_armored_sentinel`), Cow (`integrated_cow.fbx`, `cow_01..03`), and Custom-OBJ Highland Bull (`studio_studio_highland_bull.fbx`).
- **Unity 6 & Unreal Engine 5 (`PENDING_EXTERNAL_WORKSTATION`):** Format-level checks (`UnityRigProfile`, Khronos glTF, FBX binary audit) are **NOT** counted as live engine imports. Because the development host is a legacy 2-core Intel Pentium B950 without GPU/AVX, live Unity 6 and UE5 runs must be executed on the engine workstation via:
  ```powershell
  .\engines\verify_human_and_creature_engines.ps1 -RunUnity
  .\engines\verify_human_and_creature_engines.ps1 -RunUnreal -UE5ProjectPath "C:\UEProjects\IrisVerify\IrisVerify.uproject"
  ```
  The harness now covers all representative v1 assets: `human_athletic_runner`, `human_armored_sentinel`, `quadruped_cow_integrated_onnx`, **`quadruped_custom_obj_highland_bull_swap`**, `quadruped_studio_armored_ox_swap`, and `unfamiliar_crab_discovered`.
