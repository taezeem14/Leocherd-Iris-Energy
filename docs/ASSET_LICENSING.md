# Commercial Asset Licensing, Provenance & Supported Platforms (Iris Energy v1)

**Last Updated:** 2026-12-20

This document clearly separates **software code**, **neural model weights**, **validation media**, and **legacy non-commercial review fixtures** so buyers and legal reviewers know exactly what rights exist for Iris Energy v1.

> **Important Repository Notice:** This repository is currently **public under Apache License 2.0** (`LICENSE`). Any exclusive commercial rights transfer or sale requires a separate written ownership/licensing agreement covering contributors, patents/IP, and third-party model weights (with parent/guardian participation where applicable).

---

## 1. Software Source Code & Original Studio Meshes

| Asset | Path | License | Commercial Use? |
| :--- | :--- | :--- | :---: |
| Iris Energy Python codebase, CLI, WebGL viewer, Blender/Unity/UE5 scripts | `iris/`, `main.py`, `viewer/`, `blender/`, `engines/`, `scripts/`, `tests/` | **Apache-2.0** | Yes (per Apache-2.0 terms) |
| Studio Hero humanoid meshes (`athletic_runner`, `armored_sentinel`) | `iris/rigging/studio_rig.py` | **Apache-2.0** (original procedural) | Yes |
| Custom external studio OBJs & painted hide textures (`highland_bull`, `broad_bison`, `slender_calf`) | `data/studio_meshes/` | **Apache-2.0** (original procedural) | Yes |
| Creature benchmark concept PNGs (`01..05`) | `data/benchmarks/creatures/*.png` | **Apache-2.0** (original procedural) | Yes |

---

## 2. Registered Neural Model Checkpoints

| Model Key | Version | Source & License | Commercial Notice |
| :--- | :--- | :--- | :--- |
| `blazepose-mediapipe-onnx` | `2023mar` | OpenCV Zoo / Google MediaPipe (**Apache-2.0**) | Commercial use permitted under Apache-2.0 attribution. |
| `yolox-coco-detector-onnx` | `2022nov` | OpenCV Zoo / Megvii YOLOX (**Apache-2.0**) | Commercial use permitted under Apache-2.0 attribution. |
| `ap10k-cow-resnet50-onnx` | `1.0.0-int8` | Iris fine-tuned ResNet-50 on **AP-10K** (`CC-BY-SA-4.0`) + PyTorch ImageNet backbone | **ShareAlike / attribution notice:** AP-10K dataset carries `CC-BY-SA-4.0` (verify dataset weight terms with legal counsel before proprietary closed-source redistribution). |
| `deeplabcut` / `superanimal_*` *(Kaggle research only)* | `3.0.3` | LGPL-3.0 / pretrained research weights | Not bundled locally in v1 wheel; used in reproducible Kaggle research benchmarks only. |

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
