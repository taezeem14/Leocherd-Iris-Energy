# Milestone 2 — Finalized, Replaceable Studio Rig & Mesh-Swap Verification Report

**Date:** 2026-12-08  
**Overall Milestone 2 Status:** **PASSED** (`outputs/milestone2_studio_rig/m2_studio_rig_report.json`)

---

## 1. Exact Reproduction Command & Environment

```bash
python scripts/benchmark_m2_studio_rig.py --source-dir outputs/benchmark_m1/clip2_dynamic_turns --output-dir outputs/milestone2_studio_rig
```

| Component | Version / Details |
| :--- | :--- |
| **OS / CPU** | Windows 10 (`10.0.19045`), CPU-only (no CUDA) |
| **Python** | `3.13.14` (`numpy 2.4.6`, `scipy 1.18.1`, `Pillow`) |
| **Blender Baking, Audit & Cycles CPU Render** | `Blender 4.2.3 LTS` (headless `--background`) |
| **glTF Validator** | Official Khronos `glTF-Validator 2.0.0-dev.3.10` (`tools/gltf-validator/validate.mjs`) |
| **Source M1 Motion Clip** | `outputs/benchmark_m1/clip2_dynamic_turns` (`clip2_dynamic_turns.mp4`, CC BY 4.0, 75 frames @ 15 FPS, 4.93s) |
| **Studio Rig & Mesh Implementation** | [`iris/rigging/studio_rig.py`](../iris/rigging/studio_rig.py), [`scripts/benchmark_m2_studio_rig.py`](../scripts/benchmark_m2_studio_rig.py), [`tests/unit/test_studio_rig.py`](../tests/unit/test_studio_rig.py) |

> **Why `clip2_dynamic_turns` was selected from M1 for visual deformation verification:**  
> During initial visual inspection of Cycles CPU renders on `clip1_clear_walk`, we discovered an important upstream limitation: because `clip1_clear_walk.mp4` crops off the treadmill walker's head above the top edge of the frame, BlazePose hallucinated the wrists near the upper border (`screen_y ≈ 0.03`) and placed the head near chest height on early frames. By contrast, M1's `clip2_dynamic_turns.mp4` keeps the entire subject in frame head-to-toe (`0.825` mean confidence, `96.0%` frames ≥ 0.45) and provides a strictly harder deformation test—combining full-body 3D turns (`50.64°` root orientation excursion), elevated arms, and high knee/hip flexion (passé).

---

## 2. Canonical Studio Rig (`StudioHeroRig`) & Two Replaceable Low-Poly Meshes

`StudioHumanoidRig` (`iris/rigging/studio_rig.py`) defines a standalone, video-independent canonical humanoid armature in clean studio T-pose:
- **Hierarchy:** 19 joints, 18 bones (`Hips`, `Spine`, `Chest`, `Neck`, `Head`, `LeftShoulder`/`LeftArm`/`LeftForeArm`/`LeftHand`, `RightShoulder`/`RightArm`/`RightForeArm`/`RightHand`, `LeftUpLeg`/`LeftLeg`/`LeftFoot`, `RightUpLeg`/`RightLeg`/`RightFoot`).
- **Proportions & Space:** `1.86 m` tall (`1.0185×` spatial scale vs. the M1 source rig), `+Y` up, `+Z` forward, feet grounded at `y = 0.0`, bilateral X symmetry, Mixamo / Blender / Unity / UE5 bone naming.
- **Original Assets (100% Apache 2.0 / Zero Third-Party Restrictions):** Both meshes and their procedural power-of-two `512×512` PBR diffuse textures are generated cleanly in code with watertight outward-wound topology (`0` non-manifold edges) and Khronos-conformant 4-influence skin weights.

| Character Variant | Mesh ID | Vertices | Triangles | Visual Silhouette & PBR Material |
| :--- | :--- | :---: | :---: | :--- |
| **Mesh A — Sleek Hero** | `studio_athletic_runner` | **452** | **868** | 12-sided sculpted athletic torso, rounded hip-dome sockets, visor head, navy/cyan-teal striped suit (`metallic=0.10, roughness=0.45`) |
| **Mesh B — Heavy Armor** | `studio_armored_sentinel` | **380** | **692** | 8-sided heavy cuirass, chestplate & belt, crested helmet, wide pauldrons, block gauntlets, knee guards & sabatons, dark gunmetal/gold (`metallic=0.55, roughness=0.35`) |

---

## 3. Root-Trajectory, Joint-Angle & Cross-Mesh Swap Preservation

All preservation metrics below are computed by **re-reading both the M1 source `.gltf` and each exported studio `.gltf` back from disk**, running exact Forward Kinematics across all 75 frames, and comparing using a numerically stable `float64` quaternion geodesic metric (`2 * arctan2(||q1 - s*q2||, ||q1 + s*q2||)`).

| Metric | `studio_athletic_runner` | `studio_armored_sentinel` |
| :--- | :---: | :---: |
| **Frames Compared (@ 15 FPS, 4.93s)** | 75 | 75 |
| **Spatial Scale Ratio (`StudioHeroRig / M1`)** | `1.0185×` | `1.0185×` |
| **Root Trajectory RMSE / Max Error** | **`0.0000 mm` / `0.0001 mm`** | **`0.0000 mm` / `0.0001 mm`** |
| **Root Travel Span (`[X, Y, Z]` mm)** | **`[219.9, 205.4, 0.2] mm`** | **`[219.9, 205.4, 0.2] mm`** |
| **Root 3D Path Length (`M1 -> Studio`)** | **`1.7692 m -> 1.8020 m`** | **`1.7692 m -> 1.8020 m`** |
| **Root Trajectory Per-Axis Pearson $r$ (X / Y / Z)** | `1.0000 / 1.0000 / 1.0000` | `1.0000 / 1.0000 / 1.0000` |
| **Root Orientation Excursion (`Hips` 3D Turn)** | `50.64°` | `50.64°` |
| **Local Joint-Angle Preservation (Mean / p95 / Max)** | **`0.0000°` / `0.0000°` / `0.0000°`** | **`0.0000°` / `0.0000°` / `0.0000°`** |
| **World Bone-Direction Mean / Max Diff (18 bones)** | `4.51°` / `26.57°` | `4.51°` / `26.57°` |

**Notes on Preservation Metrics:**
1. **Non-Trivial Root Travel Preservation (`1.802 m` path, `0.0000 mm` RMSE):** Using M1's upgraded monocular `X/Y` hip displacement recovery, the source clip carries **`1.7692 m`** of real 3D root path travel (`[219.9, 205.4, 0.2] mm` X/Y/Z excursion on `StudioHeroRig` at `1.0185×` spatial scale, **`1.8020 m`** studio path), preserved identically at `0.0000 mm` RMSE alongside the full `50.64°` 3D pelvis rotation. (Monocular Z-depth root travel remains unrecoverable from single-camera BlazePose world coordinates.)
2. **World bone-direction difference (`4.51°` mean):** All spine, upper-arm, forearm, and thigh bones match at **`0.000°`**. The non-zero differences are purely the deliberate rest-pose anatomical differences between the M1 proxy rig and `StudioHeroRig` (`Chest -> Left/RightShoulder` sloped clavicle `26.57°`, `Left/RightLeg -> Foot` ankle offset `7.13°`, `Left/RightShoulder -> Arm` `4.76°`, `Hips -> UpLeg` `2.12°`).
3. **Cross-Mesh Swap Identity Proof:** Re-reading `studio_athletic_runner.gltf` and `studio_armored_sentinel.gltf` independently from disk confirms:
   - **Identical 19-bone hierarchy:** `True`
   - **Distinct mesh topologies:** `True` (`452 verts / 868 tris` vs. `380 verts / 692 tris`)
   - **Max FK joint position delta across all 19 joints × 75 frames:** **`0.0000000 m`**
   - **Max joint rotation delta across all 19 joints × 75 frames:** **`0.000000°`**

---

## 4. Early, Middle & Late Deformation Audits + Visual Contact Sheets

Every exported `.blend` and clean-imported `.fbx` was evaluated in headless Blender 4.2.3 LTS at **Early (Frame 1)**, **Middle (Frame 38)**, and **Late (Frame 75)** frames, checking evaluated skinned-mesh topology, surface area retention, edge stretch, textures, and stray objects, and rendering 3-panel Cycles CPU contact sheets.

### Visual Deformation Contact Sheets (Headless Blender Cycles CPU)

#### Mesh A — Studio Athletic Runner (`studio_athletic_runner`)
![Studio Athletic Runner Early/Middle/Late Contact Sheet](../outputs/milestone2_studio_rig/studio_athletic_runner/deformation_contact_sheet.png)

#### Mesh B — Studio Armored Sentinel (`studio_armored_sentinel`)
![Studio Armored Sentinel Early/Middle/Late Contact Sheet](../outputs/milestone2_studio_rig/studio_armored_sentinel/deformation_contact_sheet.png)

### Quantitative Deformation & Export Audit Summary

| Check | `studio_athletic_runner` (`.blend` / `.fbx`) | `studio_armored_sentinel` (`.blend` / `.fbx`) |
| :--- | :---: | :---: |
| **Khronos `glTF-Validator 2.0.0-dev.3.10`** | **0 err / 0 warn / 0 info / 0 hint** | **0 err / 0 warn / 0 info / 0 hint** |
| **Strict glTF IBM Math Validator** | **PASS** (19 joints, 75 keyframes) | **PASS** (19 joints, 75 keyframes) |
| **Stray Cubes / Extra Objects** | **0** / **0** | **0** / **0** |
| **Bones & Active Action Range (`@ 15 FPS`)** | **19 bones**, `1.0..75.0` / `1.0..75.0` | **19 bones**, `1.0..75.0` / `1.0..75.0` |
| **Packed / Embedded `512×512` Diffuse Texture** | **Packed (`2,175 B`)** / **Embedded (`2,175 B`)** | **Packed (`2,941 B`)** / **Embedded (`2,941 B`)** |
| **Rest Non-Manifold Edges** | **0** / **0** | **0** / **0** |
| **Degenerate Faces (Early / Mid / Late)** | **0 / 0 / 0** (both `.blend` & `.fbx`) | **0 / 0 / 0** (both `.blend` & `.fbx`) |
| **NaN Vertices (Early / Mid / Late)** | **None** | **None** |
| **Surface Area Ratio — `.blend` (DQS ON)** | `0.9945` / `0.9884` / `0.9937` | `0.9973` / `0.9949` / `0.9977` |
| **Surface Area Ratio — `.fbx` (LBS default)** | `0.9251` / `0.9236` / `0.9170` | `0.9219` / `0.9042` / `0.8831` |
| **Edge Stretch p05–p95 (`.blend`, Late f=75)** | `0.882× – 1.235×` | `0.870× – 1.262×` |

### Visual Inspection Notes & Honest Limitations
- **What our visual QA caught and fixed:** On our first Cycles render pass, wide flat-topped thigh cylinders protruded slightly outside the pelvis rim during high hip flexion; adding rounded tapered hip-dome rings with blended `Hips`/`UpLeg` weights eliminated that artifact cleanly across all three frames.
- **Volume preservation (`.blend` vs `.fbx`):** `.blend` files enable Dual Quaternion Skinning (`use_deform_preserve_volume = True`) and preserve `98.9%–99.7%` of rest surface area. Blender's stock FBX importer defaults to Linear Blend Skinning (`dqs_preserve_volume_enabled = False`), which exhibits normal `7%–12.5%` LBS pinch at extreme bends (still `0` degenerate faces and `0` inversions).
- **Remaining limitation:** During tight cross-chest arm wraps (e.g., Middle f=38 and Late f=75), rigid low-poly forearms can slightly graze the torso/chestplate because mesh self-collision avoidance is not yet implemented.

---

## 5. Delivered Verified Artifacts

Both variant folders under `outputs/milestone2_studio_rig/` contain verified, SHA-256 checksummed assets:
- [`outputs/milestone2_studio_rig/m2_studio_rig_report.json`](../outputs/milestone2_studio_rig/m2_studio_rig_report.json) — aggregate Milestone 2 verification report
- [`outputs/milestone2_studio_rig/studio_athletic_runner/`](../outputs/milestone2_studio_rig/studio_athletic_runner/) — `.blend`, `.fbx`, `.gltf`, `.bvh`, `_diffuse.png`, `_rig_data.json`, `_anim_data.json`, `gltf_validation_report.json`, `verification_report.json`, `deformation_contact_sheet.png`
- [`outputs/milestone2_studio_rig/studio_armored_sentinel/`](../outputs/milestone2_studio_rig/studio_armored_sentinel/) — `.blend`, `.fbx`, `.gltf`, `.bvh`, `_diffuse.png`, `_rig_data.json`, `_anim_data.json`, `gltf_validation_report.json`, `verification_report.json`, `deformation_contact_sheet.png`

---

## 6. Proposed Updates to Product Progress Estimates

Using the same conservative evidence rubric established after Milestone 1:

| Product Area | Prior Estimate | Proposed Estimate | Updated Evidence |
| :--- | :---: | :---: | :--- |
| **Separate, replaceable studio rig** | `0%` | **`70–75%`** | Standalone 19-bone `StudioHeroRig` verified with two genuinely distinct low-poly meshes (`452/868` vs. `380/692`), `0.0000 mm` / `0.0000°` swap identity, `0/0/0/0` Khronos glTF, packed `.blend` & embedded `.fbx` textures, and visually audited Early/Mid/Late Cycles renders. Remaining gap to 100%: user-supplied arbitrary mesh auto-binding & self-collision avoidance. |
| **Human rig and animated exports** | `55%` | **`65%`** | Multi-mesh studio rig retargeting and DQS/LBS deformation checks verified on top of M1 exports. |
| **Blender and FBX checks** | `55%` | **`65%`** | Added automated Early/Mid/Late evaluated-mesh deformation audits and Cycles CPU visual contact sheets; M1 benchmark now fails strictly if Blender/audit/Khronos fails. |
| **Unity import and playback** | `0%` | **`0%`** | Unchanged — deferred to Milestone 3. |
| **Unreal Engine import and playback** | `0%` | **`0%`** | Unchanged — deferred to Milestone 3. |
| **Overall readiness (full product)** | `~35%` | **`~42%`** | M1 hardening and M2 replaceable studio rig verified; M3 (Unity/Unreal round trips), M4 (creature capability matrix), M5 (usability), and M6 (commercial rights) remain ahead. |
