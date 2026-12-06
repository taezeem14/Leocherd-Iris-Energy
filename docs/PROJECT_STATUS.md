# Leocherd Iris Energy — Project Status & Next Testable Milestones

**Last Updated:** 2026-12-05

## 1. Honest Current State Summary

We align with the independent technical assessment of the current prototype:

- **Demonstrated & Independently Verified Today:**
  - 19-bone humanoid skeletal hierarchy (including `LeftShoulder` and `RightShoulder`), 412-frame @ 30 FPS (13.7s) animation baking, and live bone deformation verified through the final keyframe in both `.blend` and `.fbx`.
  - **Khronos glTF-Validator `2.0.0-dev.3.10`**: `0 errors, 0 warnings, 0 infos, 0 hints` (`outputs/creature_dwarf/gltf_validation_report.json`).
  - Self-contained `.blend` (packed `512×512` diffuse texture) and self-contained `.fbx` (embedded `512×512` diffuse texture linked directly to `Principled BSDF.Base Color`, 0 stray cubes, synchronized `GlobalSettings.TimeSpanStop`).
  - Automated multi-format QA CLI (`python main.py verify-exports outputs/creature_dwarf`) emitting `verification_report.json` and `artifact_manifest.json`.
  - Interactive WebGL inspection viewer (`viewer/index.html`) and 384 passing unit/E2E tests.

- **Not Yet Fully Demonstrated (Gaps to Close in Upcoming Milestones):**
  - Multi-clip **real-world MP4 → animated rig** accuracy benchmarks measuring motion fidelity against source video under varied movement and occlusion/visibility conditions.
  - Motion transfer/retargeting onto a **separate finalized studio-style replaceable low-poly character rig** (beyond the procedural skeletal figure/proxy).
  - Verified **Unreal Engine 5** and **Unity** engine-side round-trip imports (screenshots/logs of hierarchy, animation timing, materials, and deformation inside actual UE5 and Unity projects).
  - Real-world multi-species **creature rigging validation** (documenting exact supported morphologies vs. concrete failure modes on quadrupeds, avians, and novel creatures).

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

### Milestone 2 — Finalized Replaceable Low-Poly Character Rig & Motion Transfer
- **Goal:** Demonstrate transferring video-derived motion cleanly onto a **separate finalized low-poly studio-style humanoid rig** (e.g., standard Mixamo/UE5-compatible bone naming and clean UV-mapped mesh, replaceable by any compatible character mesh).
- **Scope:**
  - Provide a clean, original/CC0 low-poly character mesh & rest-pose armature (`assets/studio_rig/`).
  - Implement and document retargeting (`video motion JSON → studio rig`) preserving root trajectory, limb angles, and ground contact without mesh collapse or rest-pose offset explosion.
  - Demonstrate swapping at least **two** distinct low-poly character meshes onto the same retargeted motion track.
- **Exit Criteria:** Side-by-side rest-pose & animated deformation checks across frames `1..N`, joint-angle preservation error report, and verified `.blend`, `.fbx`, and `.gltf` outputs.

### Milestone 3 — Cross-Engine Round-Trip Verification (Blender, Unreal Engine 5, Unity)
- **Goal:** Verify that exported `.fbx` / `.gltf` assets import cleanly into **Blender**, **Unity**, and **Unreal Engine 5** with no broken hierarchies, truncated timelines, missing textures, or inverted skinning.
- **Scope:**
  - Standardized engine test checklist covering: (1) bone hierarchy & naming, (2) frame rate & full animation playback duration, (3) embedded/sidecar material & texture relinking, and (4) live skinned mesh deformation at early/mid/late keyframes.
  - Include exact engine import settings (scale, axis conversion, `anim_offset`, texture extraction/relinking) and verification screenshots/logs from each engine.
- **Exit Criteria:** Signed verification table across all 3 engines + updated `docs/ENGINE_IMPORT_GUIDE.md`.

### Milestone 4 — Creature Workflow Evaluation & Capability Matrix
- **Goal:** Test the creature image-to-rig and multi-morphology pipeline independently and publish an honest capability & failure-mode report.
- **Scope:**
  - Run repeatable test cases across **humanoid/stocky biped**, **quadruped**, **avian**, **serpentine**, and **arbitrary/novel non-humanoid** inputs.
  - Clearly document: (a) what works reliably today (2D silhouette proportion scaling on bipedal creatures + procedural morphology templates), (b) where it degrades or fails (e.g., side-view occlusion, multi-limb arbitrary creatures without pose-detector training data), and (c) required architecture upgrades for general arbitrary creatures.
- **Exit Criteria:** Committed `docs/CREATURE_CAPABILITY_MATRIX.md` with reproducible test outputs per category.

### Milestone 5 — Release Candidate State, Artifact Manifest & IP/Licensing Alignment
- **Goal:** Package the verified milestone outputs with complete provenance and governance readiness.
- **Scope:**
  - Machine-readable `artifact_manifest.json` (SHA-256 hashes, file sizes, sidecar requirements) for every deliverable folder.
  - All test fixtures replaced with original / rights-cleared clips and artwork.
  - Licensing, copyright, and ownership terms documented in `docs/LICENSING.md` and formally reviewed with all stakeholders (including parent/guardian representation).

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
