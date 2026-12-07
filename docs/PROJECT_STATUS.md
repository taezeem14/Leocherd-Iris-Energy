# Leocherd Iris Energy — Project Status & Next Testable Milestones

**Last Updated:** 2026-12-07

## 1. Honest Current State Summary

We align with the independent technical assessment of the current prototype:

- **Demonstrated & Independently Verified Today:**
  - 19-bone humanoid skeletal hierarchy (including `LeftShoulder` and `RightShoulder`), 412-frame @ 30 FPS (13.7s) animation baking, and live bone deformation verified through the final keyframe in both `.blend` and `.fbx`.
  - **Khronos glTF-Validator `2.0.0-dev.3.10`**: `0 errors, 0 warnings, 0 infos, 0 hints` (`outputs/creature_dwarf/gltf_validation_report.json`).
  - Self-contained `.blend` (packed `512×512` diffuse texture) and self-contained `.fbx` (embedded `512×512` diffuse texture linked directly to `Principled BSDF.Base Color`, 0 stray cubes, synchronized `GlobalSettings.TimeSpanStop`).
  - Automated multi-format QA CLI (`python main.py verify-exports outputs/creature_dwarf`) emitting `verification_report.json` and `artifact_manifest.json`.
  - Interactive WebGL inspection viewer (`viewer/index.html`) and 384 passing unit/E2E tests.

- **Not Yet Fully Demonstrated (Gaps to Close in Upcoming Milestones):**
  - Independent optical motion-capture ground-truth benchmarking and reduced foot sliding (M1 metrics measure agreement with BlazePose detections, not independent ground truth).
  - Verified **Unreal Engine 5** and **Unity** engine-side round-trip imports (screenshots/logs of hierarchy, animation timing, materials, and deformation inside actual UE5 and Unity projects — Milestone 3).
  - Real-world multi-species **creature rigging validation** (documenting exact supported morphologies vs. concrete failure modes on quadrupeds, avians, and novel creatures — Milestone 4).
  - One-command consumer packaging, self-collision avoidance, and written commercial handoff/IP clearance (Milestones 5–6).

---

## 2. Proposed Testable Milestones (M1–M5)

Each milestone is gated by reproducible CLI commands, committed inputs/outputs, and objective pass/fail verification reports.

### Milestone 1 — End-to-End MP4-to-Rig & Motion Fidelity Benchmark ✅ COMPLETED
- **Status:** **Completed & Verified** — full reproducible report in [`docs/MILESTONE1_BENCHMARK_REPORT.md`](MILESTONE1_BENCHMARK_REPORT.md), aggregate metrics in [`outputs/benchmark_m1/benchmark_summary.json`](../outputs/benchmark_m1/benchmark_summary.json), and input attribution in [`data/benchmarks/PROVENANCE.md`](../data/benchmarks/PROVENANCE.md).
- **Command:** `python scripts/benchmark_motion_fidelity.py --fps 15 --output-dir outputs/benchmark_m1`
- **Results Across 3 Rights-Cleared Wikimedia Commons CC BY Clips:**
  - `clip1_clear_walk.mp4` (CC BY 2.0): mean conf `0.875`, 2D pose RMSE `19.95 px` (`4.68%` H), MP4→rig $r = 0.9637$, FK bone drift `0.000%` (raw `80.26%`), jerk `-65.9%`, foot slide `4.38 cm/f`, Khronos `0/0/0/0`.
  - `clip2_dynamic_turns.mp4` (CC BY 4.0): mean conf `0.825`, 2D pose RMSE `26.77 px` (`7.44%` H), MP4→rig $r = 0.8978$, FK bone drift `0.000%` (raw `166.27%`), jerk `-63.3%`, foot slide `5.05 cm/f`, Khronos `0/0/0/0`.
  - `clip3_fast_occlusion.mp4` (CC BY 4.0): mean conf `0.672`, 2D pose RMSE `26.13 px` (`7.26%` H, global `48.78 px` under camera pan), MP4→rig $r = 0.8378$, FK bone drift `0.000%` (raw `135.57%`), jerk `-75.5%`, foot slide `9.68 cm/f`, Khronos `0/0/0/0`.

### Milestone 2 — Finalized Replaceable Low-Poly Character Rig & Motion Transfer ✅ COMPLETED
- **Status:** **Completed & Verified (pending reviewer sign-off)** — full reproducible report in [`docs/MILESTONE2_STUDIO_RIG_REPORT.md`](MILESTONE2_STUDIO_RIG_REPORT.md), aggregate metrics in [`outputs/milestone2_studio_rig/m2_studio_rig_report.json`](../outputs/milestone2_studio_rig/m2_studio_rig_report.json), and unit tests in [`tests/unit/test_studio_rig.py`](../tests/unit/test_studio_rig.py).
- **Command:** `python scripts/benchmark_m2_studio_rig.py --source-dir outputs/benchmark_m1/clip2_dynamic_turns --output-dir outputs/milestone2_studio_rig`
- **Results:**
  - Standalone canonical 19-bone `StudioHeroRig` (`1.86 m` T-pose, `1.0185×` spatial scale vs. M1 rig) retargeted from M1 `clip2_dynamic_turns` (`75 frames @ 15 FPS`, `50.64°` root orientation excursion).
  - Two distinct watertight low-poly character meshes swapped onto the identical rig & animation: `studio_athletic_runner` (`452 verts / 868 tris`) and `studio_armored_sentinel` (`380 verts / 692 tris`).
  - Preservation & swap identity: Root RMSE `0.0000 mm`, local joint-angle error `0.0000°` (all 19 joints × 75 frames), cross-mesh FK delta `0.0000000 m` / `0.000000°`.
  - Exports & deformation: Khronos `glTF-Validator 2.0.0-dev.3.10` (`0/0/0/0`), `.blend` (packed `512×512` textures, DQS area ratio `0.9888–0.9974`, 0 degenerate faces, 0 cubes), clean-import `.fbx` (embedded `512×512` textures, 0 degenerate faces, 0 cubes), and Early/Middle/Late Cycles CPU visual contact sheets.

### Milestone 3 — Cross-Engine Round-Trip Verification (Blender, Unreal Engine 5, Unity) 🔄 BLENDER VERIFIED / UNITY & UE5 HARNESSES READY
- **Status:** **Blender 4.2.3 LTS Verified Live (`.blend` + clean `.fbx` + clean `.gltf`)**; **Unity & UE5 Pre-Flight Binary/Schema Audits PASSED**; live Unity Editor & UE5 Editor runs **`PENDING_EXTERNAL_EDITOR_HOST`** (neither Unity Editor nor UE5 is installed on this low-storage host).
- **Report & Guide:** [`docs/ENGINE_IMPORT_GUIDE.md`](ENGINE_IMPORT_GUIDE.md) & [`outputs/milestone3_engine_roundtrips/m3_engine_roundtrip_report.json`](../outputs/milestone3_engine_roundtrips/m3_engine_roundtrip_report.json)
- **Automated Engine Harnesses:**
  - Blender live audit: `python scripts/verify_engine_roundtrips.py`
  - Unity batchmode verifier: `engines/unity/Editor/IrisRoundTripVerifier.cs` + `engines/unity/verify_unity_roundtrip.ps1`
  - Unreal Engine 5 commandlet verifier: `engines/unreal/verify_ue5_roundtrip.py` + `engines/unreal/run_ue5_roundtrip.ps1`

### Milestone 4 — Creature Workflow Evaluation & Capability Matrix ✅ COMPLETED (HONEST CAPABILITY SCOPE DEFINED)
- **Status:** **Completed & Verified** — full 5-creature test matrix, visual Cycles CPU contact sheets, and honest PASS/PARTIAL/FAIL classification in [`docs/CREATURE_CAPABILITY_MATRIX.md`](CREATURE_CAPABILITY_MATRIX.md) and [`outputs/milestone4_creature_matrix/m4_creature_matrix_report.json`](../outputs/milestone4_creature_matrix/m4_creature_matrix_report.json).
- **Command:** `python scripts/benchmark_m4_creature_matrix.py --source-dir outputs/benchmark_m1/clip2_dynamic_turns --output-dir outputs/milestone4_creature_matrix`
- **Honest Capability Verdicts (all 5 exports pass Khronos `0/0` & Unity Generic Profile):**
  - `01_stocky_biped`: **PASS** (2D bipedal image proportion scaling + motion transfer + verified exports)
  - `02_quadruped`, `03_avian`, `04_serpentine`: **PARTIAL** (explicit template + human-motion conjugation retargeting + verified exports pass; no single-image topology discovery or native animal pose tracking)
  - `05_novel_nonhumanoid`: **FAIL** for arbitrary novel image-to-rig (only hardcoded 6-tentacle `TentacularMorphology` template fallback exists)

### Milestone 5 — Release Candidate State, Customer Workflow & Asset Clearance ✅ COMPLETED (TECHNICAL RELEASE GATE)
- **Status:** **Completed & Verified** — unified single-command customer CLI (`python main.py studio-pipeline`), customer guide & failure recovery ([`docs/USER_GUIDE_AND_RELEASE_CHECKS.md`](USER_GUIDE_AND_RELEASE_CHECKS.md)), repeatable release check (`python scripts/release_check.py` -> [`outputs/milestone5_release_check/release_check_report.json`](../outputs/milestone5_release_check/release_check_report.json)), and rights-cleared workflows excluding legacy demo fixtures.
- **Note on Milestone 6 (Commercial Handoff & Rights):** Written ownership, licensing, and commercial transfer terms remain a formal legal/stakeholder step outside code execution (see [`docs/LICENSING.md`](LICENSING.md)).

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
