# Leocherd Iris Energy v1.0.0 — Final Acceptance Report & Next-Milestone Roadmap

**Date:** 2026-12-20  
**Package Version:** `leocherd-iris-energy 1.0.0` (wheel SHA-256 `14695ABA3D588A60D69BD5949B585C0F5DDA9B5203D8A0745080D193A6859650`; sdist SHA-256 `C04862AE2A52474B6714E9BB9E340A2678FE765D8172B08ABF15307A5DB6013B`)  
**Quick-Start:** [`docs/QUICKSTART.md`](QUICKSTART.md) | **Licensing & Platforms:** [`docs/ASSET_LICENSING.md`](ASSET_LICENSING.md) | **Unity/UE5 Workstation Kit:** [`engines/WORKSTATION_SETUP.md`](../engines/WORKSTATION_SETUP.md)

---

## 1. Honest Product Completion Estimates (vs. Original Goal)

| Track | Estimated Verified Completion | Basis |
| :--- | :---: | :--- |
| **Supported v1 Release (`human` + `quadruped` cow + studio mesh swap)** | **~82–85%** | Real MP4-to-rig pipelines (zero manual `--pose-json`), independent ground-truth benchmarks (`COCO val2017 n=450` + `AP-10K n=64`), cow grazing neck fix, improved human foot locking, 3 proportioned custom studio `.obj` swaps (`0.000%` cross-side bleed), Blender `4.2.3 LTS` live verified, clean `1.0.0` wheel verified. **Main remaining v1 blockers:** live Unity 6 & UE5 workstation runs + formal commercial IP agreement. |
| **Universal "Any Creature" Goal (arbitrary animal video → rig & skinned mesh)** | **~32–36%** | `human` and `quadruped` cow work reliably end-to-end; `avian` improved wingtip jitter `-72% to -80%` but still lacks a local ONNX checkpoint and relies on extrapolated wingtips; `serpentine`, `aquatic`, `insect`, and unsupervised `discover` (`crab`, `octopus`) remain `PARTIAL` or `EXPERIMENTAL`. |

---

## 2. Priority-by-Priority Acceptance Status

| Item | Status | Evidence & Metrics | Remaining Limitations | Next Action |
| :--- | :---: | :--- | :--- | :--- |
| **1. Reproduce Latest Release (Exact Release Commit Audit)** | **PASS** | Fresh `git clone --no-hardlinks` audited **exact release commit `2da190d6f9f8f1cad99710574110c7a32a0a7707` (`2da190d`)**, verified all 3 pinned ONNX SHA-256 hashes, ran `validate_product_workflow.py` (`452.03 s`), saved full stdout/stderr in [`outputs/v1_clean_audit/clean_checkout_run.log`](../outputs/v1_clean_audit/clean_checkout_run.log) & [`clean_checkout_audit_report.json`](../outputs/v1_clean_audit/clean_checkout_audit_report.json). **8/8 verdicts match `aa6817c` & 8/8 Khronos `0/0`.** Expected internal-score deltas from intentional motion-smoothing fixes: `01_human_walk` `-0.52` (foot slide improved `1.372 → 0.442 cm/f`), `02_quadruped_cow_onnx` `-1.42` (removed neck sky-spike), `03_avian_kite` `-2.87` (wingtip jitter cut `21.7%/16.5% → 4.3%/4.7%`), `05_aquatic_shark` `+0.03`, all other 4 cases **`+0.00`**. | Live wheel install verified on Windows 10 Python 3.13; macOS CI not yet run. | Keep clean-checkout audit wired into CI before every minor tag. |
| **2. Improve Actual Motion Quality** | **PASS** *(occlusion floor-roll limit noted)* | **Cow grazing neck/head root bug fixed** (`skeleton.py` forward-Z quadruped aiming + `learned_pose.py` cervical spline): `cow_02_side_grazing` changed from **`+48.7° / +43.0°` sky-locked** → **`-17.7°..-3.5°` / `-37.7°..-16.7°` natural grazing** ([`cow_grazing_before_after.png`](../outputs/v1_motion_before_after/cow_grazing_before_after.png)). **Human foot sliding reduced** (median stance anchor + occlusion gap closing + bilateral limb-swap repair): `clip1` **`1.372 → 0.442 cm/f` (`-67.8%`)**, `clip2` **`2.217 → 1.231 cm/f` (`-44.5%`)** ([`human_turns_before_after.png`](../outputs/v1_motion_before_after/human_turns_before_after.png)), `clip3` `7.457 → 7.424 cm/f`. **Independent GT (separate from internal score):** AP-10K cow `n=64` `PCK@0.10 = 79.02%`; COCO val2017 human slice A (`n=250`) `PCK@0.10 = 75.81%`, **unseen slice B (`n=200` new people)** `PCK@0.10 = 79.71%` + limb-hinge angle median errors (`L/R knee 12.4° / 9.3°`, `L/R elbow 13.1° / 15.0°`). | Rapid floor-roll/crossed-limb occlusion (`clip3`) still slides `7.42 cm/f` across its 4 floor-contact pairs. Single-camera depth (`Z`) remains inferred; AcinoSet calibrated 2-camera 3D triangulation provides reference geometry (`0.882 px` median reprojection error, `11.69%` bone CV). | Capture/source calibrated multi-view 3D human & bovine video mocap clip for direct monocular 3D MPJPE evaluation. |
| **3. Live Unity 6 & Unreal Engine 5 Validation** | **PARTIAL** *(Workstation Pending)* | **Blender `4.2.3 LTS`: PASS** on all human, cow, and 3 custom-OBJ FBXs. **Unity 6 & UE5:** `PENDING_EXTERNAL_WORKSTATION` — this Pentium B950 dev host lacks GPU/AVX and cannot run Unity or UE5 editors. Delivered full workstation setup kit [`engines/WORKSTATION_SETUP.md`](../engines/WORKSTATION_SETUP.md) + updated blocking runner [`engines/verify_human_and_creature_engines.ps1`](../engines/verify_human_and_creature_engines.ps1) covering Human ×2, Cow, Highland Bull, Broad Bison, Slender Calf, Armored Ox, and Crab FBXs. | Live Unity 6 & UE5 JSON reports + viewport screenshots are not yet committed in `outputs/milestone3_engine_roundtrips/`. | Run the documented PowerShell commands on a GPU Windows workstation and commit the resulting JSON reports & early/mid/late captures. |
| **4. Improve Studio Mesh Replacement** | **PASS** | Upgraded `iris/rigging/studio_swap.py` with region-aware capsule radii, bilateral L/R & fore/hind anti-bleed guards, **`1e-3` outlier nearest-joint snap guard** (fixing a Highland Bull horn-tip→`BackLeft_Hip` spike caught by visual inspection!), companion `.mtl` `map_Kd` texture preservation, and `--forward-axis` orientation alignment. Tested **3 proportioned external OBJs** on the same 24-bone cow rig ([`multi_obj_artist_review_sheet.png`](../outputs/v1_multi_studio_swap/multi_obj_artist_review_sheet.png)):<br>• `highland_bull` (`+Z`): `24/24` bones, bleed **`10 → 0v` (`0.0%`)**, `mid_disp 0.126 m`, `FK_rot 3e-6°`.<br>• `broad_bison` (`+Z`, `+38%` chest, `.mtl` tex): `24/24` bones, bleed **`0 → 0v`**, `tex_preserved=True`, `mid_disp 0.118 m`, `FK_rot 3e-6°`.<br>• `slender_calf` (`+X` auto-rotated, `-25%` torso, `.mtl` tex): `24/24` bones, bleed **`1 → 0v`**, `tex_preserved=True`, `mid_disp 0.103 m`, `FK_rot 3e-6°`. | Tight axilla/groin folds and heavy humps still benefit from artist smooth-painting for hero close-ups; outlying horns/ears bind rigidly to `Head` without secondary wiggle bones. | Add optional geodesic weight smoothing & automatic PBR metallic/roughness map forwarding. |
| **5. Expand Creature Support (Birds First)** | **PARTIAL** *(Honest Scope)* | Upgraded `_lift_avian` (`iris/pose/learned_pose.py`) with shoulder→elbow primary-feather wingtip extrapolation and explicit inferred-joint tagging on `real_avian_kite.mp4` (`CC BY-SA 2.0`): **raw 2D wingtip jitter `21.72% / 16.50%` → 3D FK jitter `4.32% / 4.69%` (`-72% to -80%`)**, Khronos `0/0`, clean Blender wing-beat sheet ([`avian_upgraded_contact_sheet.png`](../outputs/v1_creature_expansion/01_avian_kite_upgraded/avian_upgraded_contact_sheet.png)). Serpentine, aquatic, insect, and unfamiliar clips evaluated honestly in [`creature_expansion_report.json`](../outputs/v1_creature_expansion/creature_expansion_report.json). | **Not promoted to `SUPPORTED` yet:** `72/75` L & `70/75` R wingtips on `real_avian_kite.mp4` remain below `0.25` conf and are extrapolated; no local bird ONNX head exists yet. | Build & evaluate a local CUB-200/BirdPose ONNX head on 3+ real bird clips (perched, soaring, flapping) before promoting `avian`. |
| **6. Prepare Customer Release** | **PASS** | Built versioned **`leocherd-iris-energy-1.0.0-py3-none-any.whl`** (`301.8 KB`) and `.tar.gz` (`296.3 KB`). Verified clean install inside an isolated temp `venv` executing `iris.exe --help` and `iris.exe models list` from **outside** the repository (`%TEMP%`). Authored [`docs/QUICKSTART.md`](QUICKSTART.md) & [`docs/ASSET_LICENSING.md`](ASSET_LICENSING.md) (platforms, third-party licenses, AP-10K `CC-BY-SA-4.0` notice, excluded legacy fixtures). | Apache-2.0 public repo status noted; exclusive commercial rights require a separate signed written agreement. | Publish GitHub Release `v1.0.0` with wheel/sdist SHA-256 checksums after Unity/UE5 workstation sign-off. |
| **7. Final Acceptance Report** | **PASS** | This document + reproducible reports + before/after renders + roadmap effort estimates below. | None. | Review with Mateen to lock v1 sign-off and kick off Avian v1.1. |

---

## 3. Independent Ground-Truth Benchmarks (Strictly Separate from Internal Composite Score)

| Model & Benchmark (Independent Human Annotations) | Samples / Keypoints | `PCK@0.05` | `PCK@0.10` | Visible vs. Occluded `PCK@0.10` | Median / Mean Error | Keypoint Recall / Fail Count | Extra Geometric Metric |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: | :--- |
| **Cow:** `ap10k-cow-resnet50-onnx v1.0.0-int8` on **AP-10K Test** | `64` / `655` | `50.69%` | **`79.02%`** | `79.02%` / `n/a` | `17.32` / `33.26 px` (`NME 0.0485` med) | `99.69%` / `0` fail | Hardest: `right_back_paw` (`58.1%`), `neck` (`59.7%`) |
| **Human (Slice A):** `blazepose-mediapipe-onnx v2023mar` on **COCO val2017 (`0..249`)** | `250` / `3,023` | `53.97%` | **`75.81%`** | `78.62%` / `50.18%` | `11.71` / `20.89 px` (`NME 0.0454` med) | `93.42%` / `6` fail | `PCK@0.20_torso = 64.02%` |
| **Human (Slice B, NEW Unseen):** `blazepose-mediapipe-onnx v2023mar` on **COCO val2017 (`250..449`)** | `200` / `2,497` | `58.38%` | **`79.71%`** | `81.18%` / `48.62%` | `11.95` / `21.89 px` (`NME 0.0748` mean) | `96.52%` / `3` fail | Hinge angle median error: **L/R knee `12.4° / 9.3°`, L/R elbow `13.1° / 15.0°`** |
| **Multi-View 3D Reference:** `AcinoSet` calibrated 2-camera fisheye (`Ex1Cam3/Ex1Cam4`) | `200` f / `2,765` obs | — | — | — | **`0.882 px`** med reproj (`0.979 px` mean) | — | Mean 3D bone-length CV: `11.69%` (hind legs `3.4–6.6%`) |

*(Note: Iris's internal pipeline composite score — `internal_composite_score` — is reported separately inside `outputs/product_workflow_validation/` and `outputs/v1_supported_validation/` and is NEVER described as ground-truth accuracy.)*

---

## 4. Before & After Visual Previews

### 4.1 Cow Grazing Neck/Head Fix (`real_cow_side.mp4`)
![Cow Grazing Before vs After](../outputs/v1_motion_before_after/cow_grazing_before_after.png)

### 4.2 Human Foot-Slide & Occlusion Recovery (`clip2_dynamic_turns.mp4`)
![Human Foot Slide Before vs After](../outputs/v1_motion_before_after/human_turns_before_after.png)

### 4.3 Multi-Proportion External Studio `.obj` Replacement & Artist Weight Audit
![Multi-Proportion Studio OBJ Artist Review](../outputs/v1_multi_studio_swap/multi_obj_artist_review_sheet.png)

### 4.4 Priority Creature Upgrade — Avian Wingtip Extrapolation (`real_avian_kite.mp4`)
![Avian Upgraded Contact Sheet](../outputs/v1_creature_expansion/01_avian_kite_upgraded/avian_upgraded_contact_sheet.png)

---

## 5. Remaining Release Blockers (Before Commercial v1.0.0 Tag)

1. **Live Unity 6 & Unreal Engine 5 Workstation Verification:** Must run `engines/verify_human_and_creature_engines.ps1` on a GPU workstation and commit JSON reports + viewport captures (`engines/WORKSTATION_SETUP.md`).
2. **Human Fast Floor-Roll Occlusion Stress (`clip3`):** Stance slide `7.42 cm/f` exceeds `6.0 cm/f` on its 4 low-height floor-roll frame pairs; document floor-roll/heavy-occlusion gymnastics as outside guaranteed foot-lock spec or add learned contact prediction.
3. **Commercial Ownership & IP Clearance (M6):** Public Apache-2.0 repository & `ap10k-cow-resnet50-onnx` (`CC-BY-SA-4.0` training data) require written legal/IP sign-off prior to exclusive sale.

---

## 6. Updated Roadmap & Estimated Effort for Broader Creature Support

| Priority | Creature Category | Current Status | Key Technical Gap | Estimated Effort to `SUPPORTED` |
| :---: | :--- | :---: | :--- | :---: |
| **v1.1** | **Birds (`avian`)** | `PARTIAL` | Local bird ONNX head, wingtip detector accuracy (`>70%` currently inferred), 3+ real clips + GT eval | **3–4 weeks** |
| **v1.2** | **Serpentine (`serpentine`)** | `PARTIAL` | Supervised snake centerline keypoint ONNX model; coiled-length stabilization; remove vertical lift prior | **4–6 weeks** |
| **v1.3** | **Aquatic (`aquatic`)** | `PARTIAL` | Underwater glare/coral-robust detector + fish/shark keypoint dataset & refraction tracking | **5–8 weeks** |
| **v1.4** | **Insects (`insect`)** | `EXPERIMENTAL` | Macro high-res crop + SLEAP/DLC 6-leg keypoint models replacing tripod gait prior | **8–12 weeks** |
| **v2.0 R&D** | **Unfamiliar / Any Creature (`discover`)** | `PARTIAL` (crab) / `FAILED` (octopus) | 4D dynamic mesh reconstruction + foundation vision-3D priors + automatic semantic bone naming | **12–20+ weeks R&D** |
