# Commercial Asset Licensing, Provenance & Supported Platforms (Iris Energy v1)

**Last Updated:** 2026-12-22

This document clearly separates **software code**, **neural model weights**, **validation media**, and **legacy non-commercial review fixtures** so buyers and legal reviewers know exactly what rights exist for Iris Energy v1.

> **Important Repository Notice:** This repository is currently **public under Apache License 2.0** (`LICENSE`). Any exclusive commercial rights transfer or sale requires a separate written ownership/licensing agreement covering contributors, patents/IP, and third-party model weights (with parent/guardian participation where applicable).

---

## 1. Software Source Code & Original Studio Meshes

| Asset | Path | License | Commercial Use? |
| :--- | :--- | :--- | :---: |
| Iris Energy Python codebase, CLI, WebGL viewer, Blender/Unity/UE5 scripts | `iris/`, `main.py`, `viewer/`, `blender/`, `engines/`, `scripts/`, `tests/` | **Apache-2.0** | Yes (per Apache-2.0 terms) |
| Studio Hero humanoid meshes (`athletic_runner`, `armored_sentinel`) | `iris/rigging/studio_rig.py` | **Apache-2.0** (original procedural) | Yes |
| Sculpted chicken/avian proxy mesh & plumage UV atlas (`AvianMorphology`, `avian_mesh.py`) | `iris/morphology/avian.py`, `iris/rigging/avian_mesh.py` | **Apache-2.0** (original procedural) | Yes |
| Custom external studio OBJs & painted hide textures (`highland_bull`, `broad_bison`, `slender_calf`) | `data/studio_meshes/` | **Apache-2.0** (original procedural) | Yes |
| Creature benchmark concept PNGs (`01..05`) | `data/benchmarks/creatures/*.png` | **Apache-2.0** (original procedural) | Yes |

---

## 2. Registered Neural Model Checkpoints

| Model Key | Version | Source & License | Commercial Notice |
| :--- | :--- | :--- | :--- |
| `blazepose-mediapipe-onnx` | `2023mar` | OpenCV Zoo / Google MediaPipe (**Apache-2.0**) | Commercial use permitted under Apache-2.0 attribution. |
| `yolox-coco-detector-onnx` | `2022nov` | OpenCV Zoo / Megvii YOLOX (**Apache-2.0**) | Commercial use permitted under Apache-2.0 attribution. |
| `ap10k-cow-resnet50-onnx` | `1.0.0-int8` | Iris fine-tuned ResNet-50 on **AP-10K** (`CC-BY-SA-4.0`) + PyTorch ImageNet backbone | **ShareAlike / attribution notice:** AP-10K dataset carries `CC-BY-SA-4.0` (verify dataset weight terms with legal counsel before proprietary closed-source redistribution). |
| `avian-bird-resnet50-onnx` *(M1 research prototype)* | `2.0.0-int8` | Iris fine-tuned ResNet-50 on **CUB-200-2011** (Caltech **non-commercial research/edu** by default; published as pre-release `v1.1.0-models`) | **RESEARCH_BENCHMARK_ONLY — NOT cleared for paid redistribution.** Clean-room commercial retrain requires **200–300+ licensed chicken frames** (covering `bill, crown, neck base, back, tail, L/R hip, hock, foot, toe, shoulder, wrist, wingtip`) on a clean backbone. *Note: `3D-POP` is pigeon data with only 9 keypoints and NO legs or wingtips, so it cannot replace chicken keypoint labeling.* |
| `MoCapAnything V2` *(evaluation benchmark only)* | `v2` (`video2pos2rot_epoch60.pt`) | `phongdaot/MocapAnything` code & V2 weights (**MIT**) + `facebook/dinov2-large` (**Apache-2.0**) + `facebook/sam2.1-hiera-small` (**Apache-2.0** mask replacement in v4) | **Core code/weights MIT + Apache-2.0 masking in v4 Iris stages (`06b/06e/07`, zero `briaai/RMBG-1.4` loaded).** Upstream unmodified `demo_zoo` still references `briaai/RMBG-1.4` (© BRIA AI, non-commercial without separate license), and V2's training motion data derives from **Truebones Zoo** (NOT MIT; restricts redistribution). Evaluation benchmark only until cleared/replaced. |
| `facebook/sam2.1-hiera-small` *(v4 commercial-friendly mask option)* | `2.1` | Meta AI **SAM 2.1** (**Apache-2.0**) | Replaces `briaai/RMBG-1.4` in `experiments/kaggle/mocapanything_v2_chicken_v4/run_v4.py`. Commercial use permitted under Apache-2.0 attribution; next iteration switches point prompting to tracked YOLOX `input_boxes` + `Sam2VideoModel` propagation. |
| `deeplabcut` / `superanimal_*` *(Kaggle research only)* | `3.0.3` | LGPL-3.0 library / **non-commercial** pretrained weights | Not bundled locally; commercial SuperAnimal weights require written license from Mathis Lab / EPFL TTO (`tto@epfl.ch`). |

---

## 3. Validation Video Clips (Testing & Benchmarking — NOT Bundled Inside PyPI Wheel)

- **Human Benchmark Clips (`data/benchmarks/PROVENANCE.md`):**
  - `clip1_clear_walk.mp4` — **CC BY 2.0** (Wikimedia Commons)
  - `clip2_dynamic_turns.mp4` — **CC BY 4.0** (Wikimedia Commons)
  - `clip3_fast_occlusion.mp4` — **CC BY 4.0** (Wikimedia Commons)
- **Real Creature Clips (`data/real_creatures/PROVENANCE.md`):**
  - `real_cow_front.mp4`, `real_cow_side.mp4`, `real_serpentine_garter.mp4` — **CC BY 2.0**
  - `real_cow_occluded.mp4`, `real_aquatic_shark.mp4` — **CC BY-SA 3.0** *(ShareAlike attribution required if redistributed)*
  - `real_avian_kite.mp4`, `real_insect_beetle.mp4` — **CC BY-SA 2.0** *(ShareAlike attribution required)*
  - `real_insect_weevil.mp4`, `real_unfamiliar_crab.mp4` — **CC0 Public Domain**
  - `real_unfamiliar_octopus.mp4` — **CC BY-SA 3.0 nl**
- **M1 Avian / Chicken Validation Clips (`data/real_creatures/avian_m1/PROVENANCE.md`):**
  - `real_rooster_clear.mp4`, `real_rooster_walking.mp4`, `real_hen_and_chicks.mp4`, `real_cock_and_hens_yard.mp4` — **CC BY-SA 4.0** (Wikimedia Commons)
  - `real_chicken_kanagawa_2025.mp4` — **CC BY 4.0** (Wikimedia Commons)
  - `real_bird_flapping_plos.mp4` — **CC BY 4.0** (PLOS ONE `pone.0153446.s002` via Wikimedia Commons)
  - `real_hawk_hovering.mp4` — **CC BY-SA 3.0** (Wikimedia Commons)
- **Excluded Legacy Review Fixtures (Do NOT Ship in Commercial Bundles):**
  - `data/samples/creature_reference.jpg`
  - `data/samples/dance_animation_sample.json`
  - `outputs/creature_dwarf/*`

---

## 4. Supported Customer Platforms (v1)

| Platform | Status | Notes |
| :--- | :---: | :--- |
| **Windows 10/11 (x86_64), Python 3.10–3.13** | **Tested & Supported** | Verified end-to-end (CPU ONNX Runtime + Blender `4.2.3 LTS` + Node 18+/24+). |
| **Linux (Ubuntu 22.04+, x86_64), Python 3.10–3.13** | **Supported (Kaggle Verified)** | Verified ONNX Runtime CPU & GPU pipelines on Linux Kaggle containers; `.blend`/`.fbx` bake works with headless Blender `4.2+`. |
| **macOS (ARM64 / x86_64), Python 3.10–3.13** | **Untested (Expected Compatible)** | Pure Python + ONNX Runtime + Blender `4.2+`; no macOS CI run yet. |
| **Unity 6 / Unreal Engine 5.3+** | **Import Harness Ready (Workstation Pending)** | Automated runners ready under `engines/`; live runs require GPU workstation (`engines/WORKSTATION_SETUP.md`). |
