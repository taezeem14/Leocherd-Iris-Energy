# Leocherd Iris Energy — Project Status & Next Testable Milestones

**Last Updated:** 2026-12-19

## 1. Honest Current State Summary

We align with the independent technical assessment of the current prototype:

- **Demonstrated & Independently Verified Today (v1 Release Candidate — [`docs/V1_RELEASE_AUDIT_REPORT.md`](V1_RELEASE_AUDIT_REPORT.md)):**
  - **Priority 1 — Clean-Checkout Reproducibility (`PASS`):** Fresh `git clone --no-hardlinks` reproduced all **8 / 8** real-footage cases from commit `17f6d67` with **`+0.0000`** exact delta (`outputs/v1_clean_audit/clean_checkout_audit_report.json` + complete stdout/stderr log). Synthetic studio tests (`outputs/universal_creatures/`) are strictly separated from real-footage claims.
  - **Priority 2 — Transparent Score & Independent Ground-Truth Benchmarks (`PASS`):** Renamed aggregate in `iris/evaluation/motion_quality.py` to `internal_composite_score` (`iris_internal_weighted_composite_not_ground_truth_accuracy`). Deployed ONNX models evaluated on Kaggle against independent human-annotated ground truth (`outputs/v1_ground_truth/v1_independent_gt_report.json`):
    - **Cow (`ap10k-cow-resnet50-onnx v1.0.0-int8`, `SHA-256 64ef6477...`):** Independent **AP-10K held-out test cows (`n=64`)** → **`PCK@0.10 = 79.02%`** (`78.78%` strict), `PCK@0.05 = 50.69%`, median `17.32 px` (`NME 0.0485`), `0` tracking failures.
    - **Human (`blazepose-mediapipe-onnx v2023mar`, `SHA-256 9d89c599...`):** Independent **COCO 2017 Val full-body humans (`n=250`)** → **`PCK@0.10 = 75.81%`** (visible **`78.62%`** vs. occluded **`50.18%`**), `PCK@0.05 = 53.97%`, median `11.71 px` (`NME 0.0454`), `2.4%` tracking failures.
    - **3D FK Foot / Hoof Sliding (`iris/evaluation/ground_truth.py`):** Measured across all 6 real v1 videos (`0.40–1.55 cm/f` cow; `1.37–2.22 cm/f` clean/dynamic human; `7.46 cm/f` human occlusion stress).
  - **Priority 3 — Supported v1 MP4-to-Export Workflow without Manual Pose JSON (`PASS` with noted limits):** All 6 real clips (`human` ×3 + `cow` ×3 across angle, background, speed, and partial occlusion) ran end-to-end with **zero `--pose-json`**, Khronos `0/0`, and `0` degenerate Blender faces (`outputs/v1_supported_validation/v1_supported_report.json`). Observed limits: `human_03` occlusion sliding (`7.46 cm/f`) and steep head-down cow grazing neck pitch.
  - **Priority 4 — Real Custom Studio `.obj` Replacement on Cow Rig (`PASS`):** Standalone `data/studio_meshes/studio_highland_bull.obj` (`420 verts / 800 tris / 10 groups`, Apache-2.0) imported, bound to **`24 / 24`** cow bones, deformed cleanly in Blender `4.2.3 LTS` (`0.143 m` max vertex disp., `0` degenerate faces), preserved exact bone names/hierarchy/rest pose & FK (`3e-6 deg` delta), Khronos `0/0`, with before/after renders and manual studio cleanup advisories (`outputs/v1_custom_obj_cow_swap/`).
  - **Priority 6 & 7 — Honest Scope, Clean Packaging & Quick-Start (`PASS`):** Only `human` and `quadruped` (cow) are marked v1 supported (pending live Unity/UE5 workstation runs); `avian`, `serpentine`, `aquatic`, `insect`, `crab`, and `octopus` remain explicitly `PARTIAL` or `EXPERIMENTAL`. Clean `pip install -e .` (`pyproject.toml` fixed), [`docs/QUICKSTART.md`](QUICKSTART.md), SHA-256 model verification, and actionable CLI error messages verified.
  - **Khronos glTF-Validator `2.0.0-dev.3.10`**: `0 errors, 0 warnings, 0 infos, 0 hints` across all v1, M1–M4, and custom-OBJ exports.
  - Self-contained `.blend` (packed `512×512` diffuse texture) and self-contained `.fbx` (embedded `512×512` diffuse texture, 0 stray cubes, synchronized `GlobalSettings.TimeSpanStop`).
  - Interactive WebGL inspection viewer (`viewer/index.html`) and passing unit/E2E test suite (`pytest tests/unit/ tests/e2e/`).

- **Not Yet Complete / External Workstation & Post-v1 Items:**
  - **Priority 5 — Live Unity 6 & Unreal Engine 5 Editor Imports (`PARTIAL / PENDING_EXTERNAL_WORKSTATION`):** Blender `4.2.3 LTS` live imports & deformations passed on Human, Cow, and Custom-OBJ Highland Bull FBXs. Unity 6 & UE5 cannot run on this 2-core Intel Pentium B950 dev machine (format profiles are NOT counted as live engine imports). Generalized blocking harness `engines/verify_human_and_creature_engines.ps1` includes the new custom-OBJ bull FBX and is ready for workstation execution.
  - **Calibrated Multi-View 3D Video Mocap GT:** Monocular 2D independent GT (`AP-10K` + `COCO val2017`) and calibrated stereo `AcinoSet` triangulation (`0.882 px`) are delivered; calibrated multi-view 3D human/bovine video mocap evaluation remains a post-v1 upgrade.
  - **Non-v1 Morphologies (`PARTIAL` / `EXPERIMENTAL`):** `avian`, `serpentine`, `aquatic`, `insect`, `crab`, and `octopus` remain outside v1 production support until dedicated supervised keypoint models pass independent real-footage ground-truth validation.
  - **M6 Commercial Handoff & IP Sign-Off:** Written ownership/licensing agreement pending parent/guardian & partner review.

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
