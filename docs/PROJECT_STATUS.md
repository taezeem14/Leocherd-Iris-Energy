# Leocherd Iris Energy — Project Status & Next Testable Milestones

**Last Updated:** 2026-12-19

## 1. Honest Current State Summary

We align with the independent technical assessment of the current prototype:

- **Demonstrated & Independently Verified Today:**
  - 19-bone humanoid skeletal hierarchy (including `LeftShoulder` and `RightShoulder`), 412-frame @ 30 FPS (13.7s) animation baking, and live bone deformation verified through the final keyframe in both `.blend` and `.fbx`.
  - **Main Creature-to-Rig & Studio-Replaceable Workflow (`PRODUCT_WORKFLOW_VALIDATION_REPORT.md`):** Unified `python main.py creature-workflow` + `python main.py swap-mesh` + `iris/pose/motion_discovery.py` (`MotionDrivenCreatureDiscoverer` + `AdaptiveDiscoveredMeshBuilder`) + `iris/rigging/studio_swap.py` (`studio_rig_manifest.json`) + transparent 70% held-out product quality scorer (`iris/evaluation/motion_quality.py`). Validated strictly on **8 held-out real Wikimedia clips** (`scripts/validate_product_workflow.py`): `Human` (`81.45%`) and `Quadruped Cow` (`79.99%`) clear the `>=70%` initial-release bar (`80.72%` mean); `Avian`, `Serpentine`, `Aquatic`, `Insect`, and unsupervised unfamiliar `Shore Crab` (`discovered_4limb`, `13J/12B`, zero template) are honestly graded `PARTIAL`; camouflaged close-up `Octopus` (`42.0%`, `discovered_3limb`) is honestly reported as `EXPERIMENTAL_OR_FAILED`. Live Studio Mesh Swaps (`cow -> armored_ox` and `discovered_crab -> stylized_studio`) passed Blender 4.2.3 LTS + Khronos `0/0` with `0.000003 deg` FK rotation delta.
  - **Integrated One-Command Learned MP4-to-Rig Workflow (`iris/models/adapters/onnx_creature_pose.py`):** Customers run `python main.py models download` + `python main.py reconstruct cow.mp4 --morphology quadruped` without manual `--pose-json` files. Uses verified local ONNX checkpoints (`yolox-coco-detector-onnx` v`2022nov`, SHA-256 `c5c2d13e...` + `ap10k-cow-resnet50-onnx` v`1.0.0-int8`, SHA-256 `64ef6477...`, `PCK@0.10 = 0.8009` on AP-10K held-out cow test, hosted on GitHub Release `v1.0.0-models`) or optional one-command cloud GPU dispatch (`--pose-backend kaggle_gpu`).
  - **Learned Creature Pose & Real-Video Validation (`REAL_CREATURE_LEARNED_POSE_REPORT.md`):** Reproducible Kaggle GPU benchmark (`mtaezeemtariqmatta/leocherd-iris-creature-pose-gpu`, Tesla T4, `KernelWorkerStatus.COMPLETE`) evaluating DeepLabCut `superanimal_quadruped` (`PCK@0.10 = 0.7247` zero-shot on AP-10K test cows) vs. AP-10K fine-tuned ResNet-50 (`PCK@0.10 = 0.8025` FP32 / `0.8009` INT8 ONNX), DeepLabCut `superanimal_bird`, contrastive `CLIPSeg + RAFT-Small` specialists across 8 held-out Wikimedia real videos, plus calibrated stereo 3D triangulation (`AcinoSet`, median `0.882 px` 2D reprojection error). Synthetic studio tests (`outputs/universal_creatures/`) are strictly separated from real-world claims.
  - **Khronos glTF-Validator `2.0.0-dev.3.10`**: `0 errors, 0 warnings, 0 infos, 0 hints` across benchmark, M2, M4, and universal creature exports.
  - Self-contained `.blend` (packed `512×512` diffuse texture) and self-contained `.fbx` (embedded `512×512` diffuse texture linked directly to `Principled BSDF.Base Color`, 0 stray cubes, synchronized `GlobalSettings.TimeSpanStop`).
  - Automated multi-format QA CLI (`python main.py verify-exports outputs/creature_dwarf`) emitting `verification_report.json` and `artifact_manifest.json`.
  - Interactive WebGL inspection viewer (`viewer/index.html`) and **424 passing unit/E2E tests** (`pytest tests/unit/ tests/e2e/`).

- **Not Yet Fully Demonstrated (Gaps to Close Ahead of Full Release):**
  - Independent optical motion-capture ground-truth benchmarking and reduced occlusion foot sliding (M1 metrics measure agreement with BlazePose detections, not independent ground truth).
  - **Live Unity & Unreal Editor Imports (Human + Creature FBXs):** Blender `4.2.3 LTS` imports & deformations are verified live on both human (`studio_athletic_runner.fbx`) and quadruped cow (`outputs/integrated_cow_demo/integrated_cow.fbx`). Unity 6 and Unreal Editor 5 harnesses (`engines/verify_human_and_creature_engines.ps1`, generalized `MinBones` + creature root names) are ready for workstation execution (this host CPU cannot run Unity/UE5 editors).
  - **Mateen's Specific Cow Clip:** Pending re-attachment of the private cow MP4; `scripts/verify_integrated_cow_video.py <video.mp4>` is ready to log its SHA-256 hash and emit full reports & renders in one command.
  - Real-video creature pose coverage beyond `human` and `quadruped`: `avian`, `serpentine`, and `aquatic` remain `PARTIAL` on held-out real footage (wingtip drop, coral segmentation noise, monocular depth prior), while `insect` fine leg articulation and arbitrary `tentacular` / novel creatures remain experimental/synthetic-only ([`docs/REAL_CREATURE_LEARNED_POSE_REPORT.md`](REAL_CREATURE_LEARNED_POSE_REPORT.md)).
  - Written commercial handoff/IP clearance and full M6 legal sign-off.

---

## 2. Proposed Testable Milestones (M1–M5)

Each milestone is gated by reproducible CLI commands, committed inputs/outputs, and objective pass/fail verification reports.

### Milestone 1 — End-to-End MP4-to-Rig & Motion Fidelity Benchmark ✅ DELIVERED (THRESHOLDS & OCCLUSION LIMITS QUANTIFIED)
- **Status:** **Delivered & Re-Verified** (`PARTIAL_OCCLUSION_FAILURE` — clean/dynamic clips `PASSED` strict thresholds; occlusion stress clip honestly `FAILED` strict occlusion limits) — full reproducible report in [`docs/MILESTONE1_BENCHMARK_REPORT.md`](MILESTONE1_BENCHMARK_REPORT.md), aggregate metrics in [`outputs/benchmark_m1/benchmark_summary.json`](../outputs/benchmark_m1/benchmark_summary.json), and input attribution in [`data/benchmarks/PROVENANCE.md`](../data/benchmarks/PROVENANCE.md). Note: metrics measure **agreement with BlazePose detections**, not independent optical mocap ground truth.
- **Command:** `python scripts/benchmark_motion_fidelity.py --fps 15 --output-dir outputs/benchmark_m1`
- **Results Across 3 Rights-Cleared Wikimedia Commons CC BY Clips (After Root-Travel Recovery & Leg IK Foot Locking):**
  - `clip1_clear_walk.mp4` (CC BY 2.0): **PASSED** — mean conf `0.875`, 2D pose RMSE `21.16 px` (`4.97%` H), MP4→rig $r = 0.9585$, FK bone drift `0.000%`, jerk `-64.0%`, foot slide **`1.38 cm/f`**, horiz root path `0.704 m`, Khronos `0/0/0/0`.
  - `clip2_dynamic_turns.mp4` (CC BY 4.0): **PASSED** — mean conf `0.825`, 2D pose RMSE `27.40 px` (`7.61%` H), MP4→rig $r = 0.8922$, FK bone drift `0.000%`, jerk `-64.9%`, foot slide **`2.91 cm/f`**, horiz root path **`1.327 m`** (`1.769 m` 3D), Khronos `0/0/0/0`.
  - `clip3_fast_occlusion.mp4` (CC BY 4.0): **FAILED Strict Gate** — mean conf `0.672 < 0.72` (`20/83` frames `<0.45`), 2D pose RMSE `26.71 px` (`7.42%` H, global `33.97 px`), MP4→rig $r = 0.8258$, jerk `-76.7%`, foot slide **`6.82 cm/f`** (`> 6.0 cm/f`), Khronos `0/0/0/0`.

### Milestone 2 — Finalized Replaceable Low-Poly Character Rig & Motion Transfer ✅ COMPLETED
- **Status:** **Completed & Verified (Non-Trivial Root Travel & Rig-Finalization Added)** — full reproducible report in [`docs/MILESTONE2_STUDIO_RIG_REPORT.md`](MILESTONE2_STUDIO_RIG_REPORT.md), aggregate metrics in [`outputs/milestone2_studio_rig/m2_studio_rig_report.json`](../outputs/milestone2_studio_rig/m2_studio_rig_report.json), customer Rig Finalizer in [`iris/rigging/finalizer.py`](../iris/rigging/finalizer.py), and tests in [`tests/unit/test_studio_rig.py`](../tests/unit/test_studio_rig.py) & [`tests/unit/test_rig_finalizer.py`](../tests/unit/test_rig_finalizer.py).
- **Command:** `python scripts/benchmark_m2_studio_rig.py --source-dir outputs/benchmark_m1/clip2_dynamic_turns --output-dir outputs/milestone2_studio_rig`
- **Results:**
  - Standalone canonical 19-bone `StudioHeroRig` (`1.86 m` T-pose, `1.0185×` spatial scale vs. M1 rig) retargeted from M1 `clip2_dynamic_turns` (`75 frames @ 15 FPS`, **`1.7692 m -> 1.8020 m`** real 3D root path length, `[219.9, 205.4, 0.2] mm` X/Y/Z excursion, `50.64°` root turn).
  - Two distinct watertight low-poly character meshes swapped onto the identical rig & animation: `studio_athletic_runner` (`452 verts / 868 tris`) and `studio_armored_sentinel` (`380 verts / 692 tris`).
  - Preservation & swap identity: Root RMSE `0.0000 mm`, local joint-angle error `0.0000°` (all 19 joints × 75 frames), cross-mesh FK delta `0.0000000 m` / `0.000000°`.
  - Exports & deformation: Khronos `glTF-Validator 2.0.0-dev.3.10` (`0/0/0/0`), `.blend` (packed `512×512` textures, DQS area ratio `0.9884–0.9977`, 0 degenerate faces, 0 cubes), clean-import `.fbx` (embedded `512×512` textures, 0 degenerate faces, 0 cubes), and Early/Middle/Late Cycles CPU visual contact sheets.

### Milestone 3 — Cross-Engine Round-Trip Verification (Blender, Unreal Engine 5, Unity) 🔄 BLENDER & EXTERNAL UNITY PASSED / UE5 LIVE PENDING
- **Status:** **Blender `4.2.3 LTS` Verified Live**; **Unity 6 Reported Passed Externally by Reviewer** (`19 bones`, `15 FPS`, `4.93s`, `512×512` textures, root curves, Early/Mid/Late deformation; blocking wait + report verification fixed in `engines/unity/verify_unity_roundtrip.ps1`, repo commit pending); **UE5 Live Verification `PENDING_EXTERNAL_EDITOR_HOST`** (blocking `Start-Process -Wait` + report check fixed in `engines/unreal/run_ue5_roundtrip.ps1`).
- **Report & Guide:** [`docs/ENGINE_IMPORT_GUIDE.md`](ENGINE_IMPORT_GUIDE.md) & [`outputs/milestone3_engine_roundtrips/m3_engine_roundtrip_report.json`](../outputs/milestone3_engine_roundtrips/m3_engine_roundtrip_report.json)

### Milestone 4 — Creature Workflow Evaluation & Capability Matrix ✅ MATRIX DELIVERED (EXPLICIT SCOPE ENFORCED)
- **Status:** **Matrix Delivered & Scope Explicitly Aligned** — humanoid MP4 -> `StudioHeroRig` and clean front-view bipedal concept images (`01_stocky_biped`) are **SUPPORTED**; `quadruped`, `avian`, `serpentine` (`02..04`) are **PARTIAL (template-only)**; arbitrary novel non-humanoid image-to-rig (`05_novel_nonhumanoid`) **FAILS / UNSUPPORTED** (documented in [`docs/CREATURE_CAPABILITY_MATRIX.md`](CREATURE_CAPABILITY_MATRIX.md)).

### Milestone 5 — Expanded Release Gate & Customer Rig Finalization 🔄 TECHNICAL SUB-GATE PASSED / FULL RELEASE PENDING UE5
- **Status:** **Expanded Release Gate Implemented** (`python scripts/release_check.py`) distinguishing `technical_subgate_status` vs. `full_product_release_ready`. Full product release readiness remains explicitly `False` while live UE5 checks, repo-committed Unity JSONs, and occlusion stress recovery remain pending. Includes two-stage customer Rig Finalizer CLI (`finalize-rig`, `studio-pipeline --finalize-only` / `--rig-json`), `POST /api/v1/rigs/finalize`, WebGL **Rig Finalizer** inspector in `viewer/index.html`, and commercial asset clearance.

---

## 3. Sidecar & Texture Relinking Reference (Current Exports)

| Export Format | Texture Packaging | Sidecar Files Required? | Relinking Notes |
| :--- | :--- | :--- | :--- |
| **`creature_rigged.blend`** | **Packed inside `.blend`** (`262,496` bytes, `512×512`) | No (self-contained) | Opens directly in Blender 4.2+/4.5+ with `Image Texture → Principled BSDF.Base Color` active. |
| **`creature_rigged.fbx`** | **Embedded inside `.fbx`** (`path_mode="COPY"`, `embed_textures=True`) | No (self-contained) | Import cleanly via `blender --python blender/import_fbx_clean.py -- outputs/creature_dwarf/creature_rigged.fbx`. In Unity: `Materials → Extract Textures`; in UE5: enable `Import Textures` in FBX Import Options. |
| **`creature_rigged.gltf`** | External URI (`creature_diffuse.png`) | Yes: `creature_diffuse.png` | Keep `creature_diffuse.png` in the same folder as `creature_rigged.gltf`. |
| **`creature_mesh.obj`** | External MTL (`creature_material.mtl`) | Yes: `creature_material.mtl` + `creature_diffuse.png` | Keep `.obj`, `.mtl`, and `.png` in the same folder. |
| **`creature_animation.bvh`** | Motion skeleton only (no mesh/texture) | No | Import into any BVH-compatible DCC/engine. |

---

## 4. Active Development Hardware Profile
- **Host CPU:** Intel Pentium B950 @ 2.10 GHz (2 cores, SSE4.2, no AVX/CUDA), 8 GB RAM, Windows.
- **Blender CLI:** Portable Blender 4.2.3 LTS headless (`--background`) for automated `.blend`/`.fbx` baking and verification.
- **GPU Inference (for heavy neural video pose estimation):** Offloaded to Kaggle GPU notebook (`experiments/kaggle/leocherd_iris_gpu_inference.ipynb`) or local CPU ONNX Runtime fallback.
