# Leocherd Iris Energy — Main Creature-to-Rig & Studio-Replaceable Product Workflow Report

**Date:** 2026-12-19  
**Aggregate Machine-Readable Report:** [`outputs/product_workflow_validation/product_workflow_validation_report.json`](../outputs/product_workflow_validation/product_workflow_validation_report.json)  
**Visual Evidence Collage (All 8 Held-Out Real Clips):** [`outputs/product_workflow_validation/product_workflow_master_collage.png`](../outputs/product_workflow_validation/product_workflow_master_collage.png)  
**Held-Out Real Video Provenance:** [`data/real_creatures/PROVENANCE.md`](../data/real_creatures/PROVENANCE.md) & [`data/benchmarks/PROVENANCE.md`](../data/benchmarks/PROVENANCE.md)

---

## 1. Transparent Definition of the 70% Initial-Release Product Motion Quality Score

Product readiness is **NOT** reported using model training accuracy. Every held-out real clip is scored from `0–100%` by [`iris/evaluation/motion_quality.py`](../iris/evaluation/motion_quality.py) (`compute_heldout_motion_quality_score`) using five directly measured held-out runtime metrics:

| Component | Weight | Exact Measurement on Held-Out Footage |
| :--- | :---: | :--- |
| **1. Detection & Tracking Continuity** | `25 pts` | `1.0 - tracking_gap_rate` (fraction of frames maintaining valid subject lock) |
| **2. Observation Confidence / IoU** | `20 pts` | Fraction of visible keypoints `>= 0.20` (supervised pose) or temporal mask IoU (mask/discovery) |
| **3. 2D-to-3D Motion Similarity** | `25 pts` | Clamped Pearson $r \in [0, 1]$ between observed 2D video displacement speed and exported 3D glTF FK displacement speed |
| **4. Temporal Stability & Bone Integrity** | `15 pts` | Normalized 2D acceleration jitter (`10 pts`: `0%` = full, `>=25%` = `0`) + FK bone-length drift (`5 pts`: `0%` = full) |
| **5. Occlusion Honesty & Mesh Deformation** | `15 pts` | Explicit observed vs. inferred joint labeling (`5 pts`) + Blender `0`-degenerate-face deformation `>0.01 m` & Khronos `0/0` (`10 pts`) |

### Strict Verdict Rules (No Inflated Claims)
- **`SUPPORTED_INITIAL_RELEASE`:** Total score `>= 70.0%` **AND** `anatomy_supervised=True` **AND** `not relies_on_procedural_prior` **AND** `detection_rate >= 0.85` **AND** `temporal_jitter_pct <= 15.0%` **AND** clean Blender deformation + Khronos `0/0`.
- **`PARTIAL`:** Score `>= 45.0%`, `detection_rate >= 0.40`, clean mesh/export, **OR** capped from `SUPPORTED` when relying on procedural limb priors, unsupervised silhouette discovery, or high jitter (`> 15%`).
- **`EXPERIMENTAL_OR_FAILED`:** Score `< 45.0%`, `detection_rate < 0.40`, or incomplete anatomy discovery under camouflage/self-occlusion (`topology_complete_ok=False`).

---

## 2. Held-Out Real-Footage Validation Results Across All 8 Body Plans

> **Strict Separation:** Every clip below is **held-out real, rights-cleared Wikimedia footage** (`CC0` / `CC BY` / `CC BY-SA`). Synthetic studio regression tests (`scripts/verify_all_creatures.py`, `outputs/universal_creatures/`) are kept strictly separate as development tests and excluded from these scores.

- **Supported Initial-Release Mean Score (`Human` + `Quadruped`):** **`80.72%`** (clears `>= 70.0%` initial-release target)
- **All 8 Diverse Held-Out Clips Mean Score (incl. unfamiliar crab & camouflaged octopus):** **`70.27%`**

| # | Case & Body Plan | License & Input SHA-256 (prefix) | Skeleton Built | Held-Out Quality Score | Honest Verdict | Det / Obs / 2D-3D $r$ | Rotating Joints / Mid Disp. | Known Failures & Limitations |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | **`01_human_walk`** (Human) | CC BY 2.0 (`c14a54812997`) | `human` (`19J/18B`) | **`81.45%`** | **SUPPORTED** | `0.98 / 0.88 / 0.420` | `14` / `0.355 m` | Monocular depth inferred; M1 occlusion stress clip (`clip3`) still degrades under limb crossing |
| 2 | **`02_quadruped_cow_onnx`** (Cow, integrated local ONNX) | CC BY 2.0 (`ea239b76e343`) | `quadruped` (`24J/23B`) | **`79.99%`** | **SUPPORTED** | `1.00 / 0.95 / 0.254` | `18` / `0.118 m` | Far-side hind legs/tail depth inferred on front views; fence occlusion drops confidence in `real_cow_occluded.mp4` |
| 3 | **`03_avian_kite`** (Raptor) | CC BY-SA 2.0 (`5df91b4f4c80`) | `biped` (`22J/21B`) | `72.52%` | **PARTIAL** | `1.00 / 0.60 / 0.601` | `7` / `2.191 m` | **Stability gate cap:** fast-flapping wingtips have `23.94%` jitter (`>15%`); requires Kaggle GPU `superanimal_bird` |
| 4 | **`04_serpentine_garter`** (Snake) | CC BY 2.0 (`2283224ae115`) | `serpentine` (`12J/11B`) | `61.69%` | **PARTIAL** | `1.00 / 0.58 / 0.137` | `11` / `1.920 m` | Mask centerline (no supervised 2D snake keypoints); coiled axis CV `31.8%`; sinusoidal vertical wave prior |
| 5 | **`05_aquatic_shark`** (Reef Shark) | CC BY-SA 3.0 (`cc2d4e33cde1`) | `aquatic` (`14J/13B`) | `49.79%` | **PARTIAL** | `0.40 / 0.20 / 0.634` | `7` / `0.909 m` | Mottled coral & water caustics cause tracking gaps (`40%` det `>=0.2`, `0.20` IoU); procedural tail assist |
| 6 | **`06_insect_beetle`** (Stag Beetle) | CC BY-SA 2.0 (`0bfaceb1ea0c`) | `insect` (`24J/23B`) | `85.34%` *(carapace)* | **PARTIAL** | `1.00 / 0.85 / 0.612` | `13` / `0.203 m` | **Prior cap:** carapace tracks cleanly on bark (`0.85` IoU), but thin 6-leg tarsi use tripod gait prior; blurry weevil clip fails (`4%` det) |
| 7 | **`07_unfamiliar_crab_discovered`** (Shore Crab — **Unfamiliar Body Plan**) | CC0 (`aee7a01b70f1`) | **`discovered_4limb`** (`13J/12B`) | `89.35%` *(silhouette)* | **PARTIAL** | `1.00 / 0.76 / 0.771` | `9` / `0.412 m` | **Unsupervised discovery cap:** builds crab carapace + 4 limb chains from raw video with **zero template**, but thin overlapping legs merge into coarse branch count & depth is monocular |
| 8 | **`08_unfamiliar_octopus_stress`** (Camouflaged Octopus — **Stress Probe**) | CC BY-SA 3.0 nl (`a4225670e52f`) | **`discovered_3limb`** (`10J/9B`) | **`42.00%`** | **EXPERIMENTAL / FAILED** | `1.00 / 0.25* / 0.852` | `7` / `0.568 m` | **Honest Failure:** Grayscale close-up blends into pebbles and collapses 8 curling boneless arms into 3 coarse silhouette lobes |

![Held-Out Real-Footage Product Validation Master Collage](../outputs/product_workflow_validation/product_workflow_master_collage.png)

---

## 3. Studio-Replaceable Rig Manifest & Verified Mesh Swaps (`swap-mesh`)

Every run of `python main.py creature-workflow` emits `studio_rig_manifest.json` (`iris_studio_rig_manifest_v1`) preserving stable `bone_order`, `parent_map`/`children_map`, `rest_pose_world_m`, `bone_rest_lengths_m`, semantic `retarget_mapping`, and `skinning_contract` (`max_influences=4`, `DQS`). Studios replace the proxy mesh with any custom `.obj` file or built-in preset using:

```powershell
python main.py swap-mesh <rig_dir> --mesh <custom_studio.obj | preset:armored_ox | preset:stylized_studio> --output-dir <out_dir>
```

### Verified Live Studio Mesh Swaps (Blender 4.2.3 LTS + Khronos glTF `0/0`)
| Base Creature Asset | Swapped Studio Mesh | Bone Order Identical? | Max FK Position Delta | Max FK Rotation Delta | Khronos glTF | Visual Comparison |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`02_quadruped_cow_onnx`** (`24J/23B`) | `preset:armored_ox` (`222 verts / 412 tris`, broad horns & plated shoulders) | **YES** | **`0.000000 m`** | **`0.000003 deg`** | **0 err / 0 warn** | [`studio_swap_comparison.png`](../outputs/product_workflow_validation/02_quadruped_cow_onnx/studio_swap_comparison.png) |
| **`07_unfamiliar_crab_discovered`** (`13J/12B`, unsupervised) | `preset:stylized_studio` (distinct faceted studio creature hull) | **YES** | **`0.000000 m`** | **`0.000003 deg`** | **0 err / 0 warn** | [`studio_swap_comparison.png`](../outputs/product_workflow_validation/07_unfamiliar_crab_discovered/studio_swap_comparison.png) |

![Quadruped Cow Proxy vs Swapped Studio Armored Ox](../outputs/product_workflow_validation/02_quadruped_cow_onnx/studio_swap_comparison.png)
![Unfamiliar Discovered Crab Proxy vs Swapped Studio Mesh](../outputs/product_workflow_validation/07_unfamiliar_crab_discovered/studio_swap_comparison.png)

---

## 4. Exact Reproducible Commands & Engine Verification

```powershell
# 1. Download & SHA-256 verify all registered ONNX models (Apache-2.0)
python main.py models download
python main.py models verify

# 2. Run end-to-end customer workflow on a quadruped cow + swap to a studio mesh in one command
python main.py creature-workflow data/real_creatures/real_cow_front.mp4 --morphology quadruped --pose-backend local_onnx --swap-mesh preset:armored_ox --output-dir outputs/my_cow_studio

# 3. Run unsupervised motion-driven discovery on an unfamiliar animal (no template) + swap mesh
python main.py creature-workflow data/real_creatures/real_unfamiliar_crab.mp4 --morphology discover --swap-mesh preset:stylized_studio --output-dir outputs/my_crab_studio

# 4. Reproduce the entire 8-case held-out real-footage validation report & visual collages
python scripts/validate_product_workflow.py

# 5. Live Unity 6 & Unreal Engine 5 round-trip checks on Human + Cow + Swapped Ox + Discovered Crab (run on Unity/UE5 workstation)
.\engines\verify_human_and_creature_engines.ps1 -RunUnity -RunUnreal -UE5ProjectPath "<path\to\IrisVerify.uproject>"
```

### Engine Verification Status
- **Blender `4.2.3 LTS` (Live Verified):** Passed across all 8 real-footage proxy exports AND both studio mesh swap exports (`0` degenerate faces, Early/Middle/Late deformation verified, embedded PNG `.fbx` clean re-import verified).
- **Khronos `glTF-Validator 2.0.0-dev.3.10` & `UnityRigProfile`:** `0 errors, 0 warnings` across all 8 real clips and both studio swaps.
- **Unity 6 & Unreal Engine 5 Live Editor Imports:** Local development hardware (Intel Pentium B950) cannot run Unity Editor or UE5; Unity 6 previously passed externally on both 19-bone human studio FBXs, and `engines/verify_human_and_creature_engines.ps1` now covers human (`19B`), integrated cow (`24B`), swapped studio ox (`24B`), and discovered crab (`13B`) FBXs for workstation sign-off.
