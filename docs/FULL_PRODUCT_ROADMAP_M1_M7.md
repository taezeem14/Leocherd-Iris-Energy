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
| **Avian / Chicken (M1 Active)** | **IN PROGRESS (M1)** | Upgraded from `2da190d` upright dinosaur to `AvianMorphology` chicken rig + sculpted comb/wattle/beak/folded-wing/4-toe/fan-tail mesh + UV plumage atlas + binary `.glb` export + ResNet-50 CUB-200 ONNX head | Commercial clean-room retrain on `3D-POP` (`CC BY 4.0`); awaiting Mateen's private chicken clip |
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
        * Avian (chicken/eagle/pigeon): CUB-200 research head -> CC BY 4.0 3D-POP + poultry retrain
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
| **CUB-200-2011 (`wenewone/cub2002011`)** | **Caltech non-commercial research/edu** | **NO** for commercial weights | **M1 research benchmark only**; retrain clean-room weights on `3D-POP` + licensed poultry data |
| **3D-POP (`alexhang212/Dataset-3DPOP`)** | **CC BY 4.0** (~300K multi-view 2D/3D bird frames) | **YES** (with attribution) | **Primary commercial-clean avian training dataset** |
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
| **M1 — Avian & Chicken Acceptance** | Dedicated `AvianMorphology` chicken rig, sculpted comb/wattle/beak/folded-wing/4-toe/fan-tail mesh + plumage UV atlas, binary `.glb` export, ResNet-50 CUB-200 ONNX head (research benchmark), side-by-side MP4s on 6 real bird clips + drop-in script for Mateen's chicken video | **Week 1–2** *(foundation shipped in this commit; clean-room `3D-POP` retrain + Mateen clip sign-off = +1 wk)* | Kaggle T4/P100 (~15 GPU hrs) | `CUB-200-2011` (research eval/proto), `3D-POP` (CC BY 4.0 commercial retrain), Wikimedia real bird clips, Mateen's chicken MP4 | `PCK@0.10 >= 70%` held-out test, non-static walking & flapping side-by-side MP4s approved, `.blend`/`.fbx`/`.glb` Khronos `0/0` |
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
  - **Clean-Room Commercial Data (optional acceleration):** Commissioned/licensed annotated chicken, horse/dog, bird, and insect clips if faster commercial clearance than `3D-POP` + public CC BY curation is desired (**$500–$2,500** depending on studio annotation scope).

---

## 6. Risk Register & Honest Mitigations

1. **Monocular Depth Ambiguity:** Single-camera video cannot directly observe hidden 3D depth or far-side occluded joints. *Mitigation:* Always output `confidence_and_limitations_report.json` tagging observed vs. inferred joints, and evaluate 3D accuracy strictly on calibrated multi-view datasets (`AcinoSet`, `3D-POP`).
2. **Non-Commercial Weight Contamination:** Using `CUB-200` or `SuperAnimal` weights in paid customer builds creates legal risk. *Mitigation:* Explicit `license_notice` field embedded in every JSON/report and clean-room `3D-POP` (`CC BY 4.0`) retraining gate before commercial distribution.
3. **Public Apache-2.0 Repo vs. Exclusive Sale:** The repo is currently public under Apache-2.0. *Mitigation:* Written ownership/licensing agreement involving parent/guardian required before exclusive commercial claims (M7 gate).
4. **Hardware Bottleneck for M6:** Live UE5 verification requires workstation hardware not available on the dev laptop. *Mitigation:* Reproducible harness scripts & documented workstation setup ready to execute.
