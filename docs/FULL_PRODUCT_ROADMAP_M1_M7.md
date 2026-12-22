# Leocherd Iris Energy — Full Product Development Roadmap (`M1–M7`)

**Date:** 2026-12-22  
**Baseline Release Audited:** `2da190d` (`leocherd-iris-energy 1.0.0`, clean-checkout audit `ef111af`)  
**Long-Term Commercial Target:** ~$100,000 game/animation studio technology (ordinary MP4 -> anatomically accurate skeleton + skinned low-poly 3D mesh + engine-ready animation + studio mesh replacement, including novel/unfamiliar creatures).

---

## 1. Honest Current Baseline (Before M1 Avian Completion)

| Product Area | Status | Verified Capability | Known Gap |
|---|---|---|---|
| **Human (MP4 -> Rig/Mesh/Exports)** | **SUPPORTED (v1)** | BlazePose ONNX (`COCO val2017 Slice B n=200 PCK@0.10 = 79.71%`), foot sliding `0.442–1.231 cm/f` clear clips (`7.424 cm/f` heavy occlusion), Khronos `0/0` | Occlusion recovery & live UE5 round-trip pending |
| **Quadruped / Cow (MP4 -> Rig/Mesh/Exports)** | **SUPPORTED (v1)** | `ap10k-cow-resnet50-onnx` (`AP-10K test n=64 PCK@0.10 = 79.02%`), grazing neck fixed, 3 custom studio OBJs swapped (`0.0%` cross-side bleed) | Multi-species validation (horse/dog/cat) & live UE5 pending |
| **Avian / Chicken (M1 Active — M2 HELD)** | **IN PROGRESS (M1)** | Dedicated `AvianMorphology` chicken rig + sculpted mesh + UV plumage atlas + binary `.glb` export + **no-sine video-driven lifter & patch tracker** + ResNet-50 CUB-200 ONNX head (`v1.1.0-models`, research-only) | **Hold M2 until real chicken motion passes.** Commercial retrain needs 200–300+ licensed chicken frames (19 keypoints incl. legs/toes/wingtips) replacing CUB-200 weights (`3D-POP` only has 9 pigeon keypoints, no legs/wingtips). |
| **Serpentine & Aquatic (M2)** | **PARTIAL / EXPERIMENTAL** | Prototype centerline & hydrodynamic rigs on real garter snake & shark clips | Needs learned keypoint models & held-out GT benchmarks |
| **Insect & Multi-Limbed (M3)** | **PARTIAL / EXPERIMENTAL** | Prototype hexapod/crab/octopus rigs | Needs 6-leg/8-leg independent joint tracking & held-out benchmarks |
| **Unfamiliar / Fictional Creatures (M4)** | **RESEARCH / EARLY** | Unsupervised silhouette protrusion discovery (`--morphology discover`) | Cannot yet discover 4-legs+2-wings / dragons / asymmetric articulated 3D hierarchies from ordinary video |
| **Studio Mesh Replacement (M5)** | **PARTIAL** | Human & Cow (Highland Bull, Broad Bison, Slender Calf) custom OBJ swap verified | Needs Bird, Multi-Limbed, FBX/glTF import, skeleton mapping UI, manual correction controls |
| **Live Engine Verification (M6)** | **PARTIAL** | Blender `4.2.3 LTS` live; Unity 6 verified on **Human FBXs only** | Need Unity 6 live checks on Cow/Bird/Custom + UE5 workstation live checks + full `creature-workflow` UX |
| **Independent Benchmark `>= 70%` (M7)** | **PARTIAL** | Human (`79.71%`) & Cow (`79.02%`) independent 2D GT `PCK@0.10` done | Full 8-category held-out benchmark (incl. 3D multi-view GT where available) not yet completed |

---

## 2. Core AI Architecture Path (Section 1: Learned Creature-Motion Model)

To become genuinely valuable to game and animation studios, Iris Energy moves away from brittle silhouette heuristics toward a **modular multi-stage learned pipeline** runnable via a single customer command:

```text
Ordinary MP4
  -> 1. Video Tracking & Foreground Segmentation (YOLOX-s + SAM 2 / CoTracker3 point tracks)
  -> 2. Morphology Router & Unfamiliar-Body-Plan Classifier (known class vs. open-set discovery)
  -> 3. Learned 2D/3D Keypoint & Surface Estimator:
        * Human: MediaPipe BlazePose / commercial-clean RTMPose-3D
        * Quadruped (cow/horse/dog/cat): AP-10K / AnimalPose ResNet-50/HRNet + kinematic priors
        * Avian (chicken/eagle/pigeon): CUB-200 research head (v1.1.0-models, non-commercial) -> clean-room retrain on 200–300+ licensed chicken frames (19 kpts w/ legs, toes & wingtips; `3D-POP` optional only for head/body/shoulder auxiliary supervision)
        * Serpentine / Aquatic / Insect / Multi-limbed: specialist learned heatmap heads (Sleap/DeepLabCut architecture)
        * Unfamiliar / Fictional: 3D-Fauna / MagicPony semantic bank + motion-clustering kinematic tree discovery
  -> 4. Temporal Lifter & Occlusion Recovery (Kalman/OneEuro + bi-directional bone-length-constrained IK)
  -> 5. Anatomy-Adaptive Rig & Watertight Low-Poly Skinned Mesh + UV Atlas Generator
  -> 6. Studio Mesh Replacement & Cross-Proportion Retargeting (OBJ / FBX / glTF)
  -> 7. Multi-Engine Exporter (.blend, .fbx, .gltf, .glb, .bvh) + Quality & Confidence Reports
```

---

## 3. Commercial Licensing Matrix (Critical Before ~$100K Technology Sale)

Every external model, library, and dataset carries distinct commercial rights. **Never ship non-commercial weights in a paid commercial build without written licensing or clean-room retraining.**

| Asset / Model / Dataset | License | Commercial Product OK? | Action for Commercial Release |
|---|---|---|---|
| **Iris Energy codebase (`taezeem14/Leocherd-Iris-Energy`)** | Currently public **Apache-2.0** | Yes (non-exclusive unless relicensed via contributor assignment) | Resolve IP/CLA/private relicensing in writing with parent/guardian before exclusive sale |
| **OpenCV Zoo `yolox-coco-detector-onnx`** | **Apache-2.0** | **YES** | Keep (shipped commercially clean) |
| **MediaPipe `blazepose-mediapipe-onnx`** | **Apache-2.0** | **YES** | Keep (shipped commercially clean) |
| **DeepLabCut Python Library** | **LGPL-3.0** | **YES** (unmodified / dynamic link) | Do not vendor modified LGPL internals statically |
| **DeepLabCut SuperAnimal Weights (`quadruped`, `bird`)** | **Non-commercial research use only** | **NO** without license | Benchmark only; or obtain commercial license from Mathis Lab / EPFL TTO (`tto@epfl.ch`) |
| **CUB-200-2011 (`wenewone/cub2002011`)** | **Caltech non-commercial research/edu** | **NO** for commercial weights | **M1 research benchmark only**; replace starting weights & train on 200–300+ licensed chicken frames (legs/toes/wingtips) |
| **3D-POP (`alexhang212/Dataset-3DPOP`)** | **CC BY 4.0** (pigeon multi-view) | **YES** (with attribution) | **Correction (2026-12-22):** **ONLY 9 pigeon keypoints** (`beak, nose, L/R eye, L/R shoulder, top/bottom keel, tail`) — **NO legs, NO feet, NO wingtips**. Auxiliary multi-view head/body reference only; cannot cover chicken legs/wings. |
| **MoCapAnything V2 (`phongdaot/MocapAnything`)** | **MIT** code & V2 weights; **non-MIT third-party:** `RMBG-1.4` (BRIA AI non-commercial), Truebones Zoo training data | Core MIT; pipeline has **commercial blockers** | Evaluation benchmark only; replace RMBG-1.4 & verify Truebones terms before commercial use |
| **AP-10K (`AlexTheBad/AP-10K`)** | **CC BY 4.0** (Kaggle mirror notes `CC-BY-SA-4.0`) | Verify image provenance / ShareAlike obligations | Audit image sources or train clean-room commercial quadruped head on cleared captures |
| **Wikimedia Commons real validation clips** | `CC BY 4.0` / `CC BY-SA 3.0/4.0` / `Public Domain` | Evaluation / attribution (note `SA` for redistributed media) | Do **not** bundle `CC BY-SA` media inside closed-source customer demos without license notice |
| **3D-Fauna / MagicPony (`3Dmagicpony/3Dmagicpony`)** | Verify repo license before commercial bundling | Research / architecture reference | Re-implement clean-room or confirm MIT/Apache terms before shipping |
| **Animal Avatars (`facebookresearch/AnimalAvatar`)** | Research / license check required | Research reference | Evaluate in M4 for multi-view surface deformation |
| **ReWild4D (`SYL-322/ReWild4D`)** | Research reference (4D 3DGS) | Research reference | Evaluate in M4 for unfamiliar creatures |

---

## 4. Seven-Milestone Roadmap (`M1–M7`), Timeline & Resource Plan

Total estimated schedule to full commercial-grade `M1–M7` delivery (assuming **1 primary engineer + access to cloud GPU (Kaggle T4/P100 + rented A100/L40S for M4) + UE5/Unity workstation for M6**): **~18–22 weeks (~4.5–5.5 months)**.

| Milestone | Scope & Key Deliverables | Est. Duration | Compute / GPU Requirement | Primary Datasets | Exit Gate |
|---|---|---|---|---|---|
| **M1 — Avian & Chicken Acceptance** | Dedicated `AvianMorphology` chicken rig, sculpted plumage mesh, `.glb` export, no-sine video-driven lifter, patch-tracked boxes, MoCapAnything V2 side-by-side eval, ResNet-50 CUB-200 ONNX head (`v1.1.0-models`, research-only) | **Week 1–3** *(M2 HELD pending real chicken motion sign-off; commercial retrain: **Jan 2027** target)* | Kaggle T4/P100 (~15 GPU hrs) | `CUB-200-2011` (research eval only), **200–300+ licensed chicken frames** (19 kpts: bill/crown/neck/back/tail/legs/toes/wings), Wikimedia real bird clips | Still-frame=still, reversed=reversed, peck timing matches source, `r >= 0.50`, foot sliding `<= 2.5 cm/f`, `PCK@0.10 >= 70%` on `>= 30` hand-labelled frames |
| **M2 — Serpentine & Aquatic Motion** | Learned centerline/vertebral + fin/caudal pose heads for snakes, eels, fish, sharks; eliminate planar Z ambiguity via lateral-wave kinematics + underwater occlusion smoothing | **Week 3–5** (3 weeks) | Kaggle T4 / 1x L4 (~25 GPU hrs) | Public fish/snake tracking datasets (e.g., FishPose/DeepFish, AnimalKingdom, CC BY curated videos) | Real held-out snake & fish/shark side-by-side MP4s, `PCK@0.10 >= 70%` or centerline NME `<= 0.08`, bone-length CV `<= 0.5%` |
| **M3 — Insect & Multi-Limbed Anatomy** | Independent 6-leg tripod tracking (beetles, ants) & 8-limb/decapod tracking (crabs, spiders, octopuses) with per-limb confidence & occlusion recovery | **Week 6–8** (3 weeks) | Kaggle T4 / 1x A10G (~35 GPU hrs) | SLEAP/AnimalPose/Macaque/Insect pose sets, custom annotated 200-clip insect/crab split | Real held-out videos for beetle/weevil/crab/octopus, independent limb ROM & tripod gait check, honest failure report for soft tentacles |
| **M4 — Unfamiliar-Creature Discovery & Generalization** | Open-set structure discovery from video (no fixed template): estimate body core, limb count, joint hierarchy, and motion for **4 legs + 2 wings, 6/8 legs, multi-tail, dragon, asymmetric creatures**. Combine optical-flow motion segmentation + `3D-Fauna`/foundation-VLM priors + interactive rig-correction JSON/UI | **Week 9–13** (5 weeks) | **1x A100/L40S 40–48 GB** (~80–120 GPU hrs, ~$120–$250 cloud rental) | Rights-cleared Blender/synthetic ground-truth zoo of held-out novel morphologies (excluded from training!) + real unfamiliar clips | Limb-count accuracy `>= 80%`, tree topology edit-distance report, interactive correction loop demonstrated |
| **M5 — Mesh Quality, Skinning & Studio Replacement** | Upgrade auto-skinning (geodesic + volumetric heat diffusion with shoulder/wing/hip/tail bulge guard), multi-view optional input, FBX/OBJ/glTF studio import, skeleton auto-mapper + manual correction controls. Demonstrate on **Human, Cow, Bird, and 1 Multi-Limbed creature** | **Week 14–16** (3 weeks) | CPU + 1x L4 GPU (~15 GPU hrs) | Diverse external studio meshes (CC0 / custom commissioned OBJ/FBX/glTF) | Zero spike/collapse deformation checks at shoulders/hips/wings/tail, UVs/textures preserved across all 4 morphologies |
| **M6 — Full Engine Verification & Customer Packaging** | Live round-trips in **Blender 4.2, Unity 6, and Unreal Engine 5** across Human, Cow, Bird, Multi-limbed, and studio-swapped assets. Ship clean installable wheel + automatic model download + `creature-workflow` emitting `.blend/.fbx/.gltf/.glb`, preview MP4, motion/confidence reports, and manifest | **Week 17–19** (3 weeks) | **UE5/Unity Workstation** (Windows, RTX 3060+, 32 GB RAM) | All validated M1–M5 outputs | Signed-off editor logs, screenshots, early/mid/late frame captures for **Blender + Unity + UE5**, clean-machine install test |
| **M7 — Independent Final Benchmark & Release Acceptance** | Frozen unseen test suite across all 8 categories, full 12-metric table (2D, 3D where GT exists, joint angles, motion sim, tracking continuity, L/R ID, foot sliding, jitter, bone drift, mesh deformation, anatomy, FPS), commercial rights audit, pricing/IP handoff | **Week 20–22** (2–3 weeks) | Kaggle/Cloud GPU eval (~10 GPU hrs) | Frozen unseen real + synthetic GT holdout split (`0` training overlap) | **`>= 70%` independently measured benchmark** across core supported categories, honest experimental flags on remaining gaps, signed IP/license handoff |

---

## 5. Estimated Hardware & Budget Summary for Full Roadmap

- **Current Legacy Dev Host (Intel Pentium B950, 2-core, no AVX/CUDA, 8 GB RAM):** Sufficient for Python coding, unit tests, Blender 4.2 headless rigging/Workbench preview, and small CPU ONNX runs. **Cannot** run GPU training, Unity 6 live editor, or Unreal Engine 5.
- **Required Cloud / Workstation Resources:**
  - **M1–M3:** Free Kaggle GPU quota (`30 hrs/wk` T4/P100) covers most training & ONNX export (~$0).
  - **M4 (Unfamiliar 3D/4D Discovery):** Rented cloud GPU (`A100 40GB` or `L40S 48GB`, ~$1.10–$1.90/hr) -> **~$150–$280** estimated compute budget.
  - **M6 (Live Unity 6 + UE5 Verification):** Mateen's workstation or rented Windows GPU VM (~32 GB RAM, RTX 3060+, ~100 GB disk) -> **~$30–$60** if cloud VM, **$0** if run on partner workstation via `engines/WORKSTATION_SETUP.md`.
  - **Clean-Room Commercial Data (optional acceleration):** Commissioned/licensed annotated chicken, horse/dog, bird, and insect clips for commercial clearance (**$500–$2,500** depending on studio annotation scope).

---

## 6. Risk Register & Honest Mitigations

1. **Monocular Depth Ambiguity:** Single-camera video cannot directly observe hidden 3D depth or far-side occluded joints. *Mitigation:* Always output `confidence_and_limitations_report.json` tagging observed vs. inferred joints, and evaluate 3D accuracy strictly on calibrated multi-view datasets (`AcinoSet` for cheetahs; note `3D-POP` covers only 9 pigeon keypoints with no legs/wingtips).
2. **Non-Commercial Weight Contamination:** Using `CUB-200`, `SuperAnimal`, or `RMBG-1.4` weights in paid customer builds creates legal risk. *Mitigation:* Explicit `license_notice` field embedded in every JSON/report and clean-room commercial retrain gate (200–300+ licensed chicken frames on clean backbone, **target Jan 15, 2027**) before commercial distribution.
3. **Public Apache-2.0 Repo vs. Exclusive Sale:** The repo is currently public under Apache-2.0. *Mitigation:* Written ownership/licensing agreement involving parent/guardian required before exclusive commercial claims (M7 gate).
4. **Hardware Bottleneck for M6:** Live UE5 verification requires workstation hardware not available on the dev laptop. *Mitigation:* Reproducible harness scripts & documented workstation setup ready to execute.
