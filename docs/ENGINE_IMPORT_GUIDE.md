# Milestone 3 — Cross-Engine Import Guide & Round-Trip Verification Report (Blender, Unity, Unreal Engine 5)

**Date:** 2026-12-08  
**Aggregate Machine Report:** [`outputs/milestone3_engine_roundtrips/m3_engine_roundtrip_report.json`](../outputs/milestone3_engine_roundtrips/m3_engine_roundtrip_report.json)  
**Reproduction Command:**
```bash
python scripts/verify_engine_roundtrips.py
```

---

## 1. Honest Verification Status Matrix Across All Three Engines

| Engine | Pre-Flight Binary / Profile Audit | Live Engine Editor Execution | Automated Verification Harness | Evidence & Honest Notes |
| :--- | :---: | :---: | :--- | :--- |
| **Blender `4.2.3 LTS`** | **PASSED** | **PASSED (Live Verified)** | `scripts/verify_engine_roundtrips.py` | Verified live across **native `.blend`**, **clean factory-empty `.fbx`**, and **clean factory-empty `.gltf`** on both Milestone 2 studio rig assets (`studio_athletic_runner` & `studio_armored_sentinel`). |
| **Unity (`2022.3 LTS` / `Unity 6`)** | **PASSED** (`UnityRigProfile` + FBX binary AST) | **EXTERNAL PASS REPORTED / PENDING REPO COMMIT** | [`engines/unity/Editor/IrisRoundTripVerifier.cs`](../engines/unity/Editor/IrisRoundTripVerifier.cs) + [`engines/unity/verify_unity_roundtrip.ps1`](../engines/unity/verify_unity_roundtrip.ps1) | Reviewer independently verified both Studio FBXs live on Unity 6 (`19 bones`, `15 FPS`, `4.93s`, `512×512` textures, root curves, E/M/L deformation) locally. **Harness wait fix:** `verify_unity_roundtrip.ps1` now uses `Start-Process` + `WaitForExit()` + JSON `status -eq "PASSED"` checks so Windows GUI batchmode no longer returns early with a blank exit code before the report writes. |
| **Unreal Engine 5 (`5.3+`)** | **PASSED** (FBX binary AST + embedded PNG + TimeSpan) | **PENDING** *(UE5 Workstation Required)* | [`engines/unreal/verify_ue5_roundtrip.py`](../engines/unreal/verify_ue5_roundtrip.py) + [`engines/unreal/run_ue5_roundtrip.ps1`](../engines/unreal/run_ue5_roundtrip.ps1) | Unreal Engine 5 is not installed on this development host. `run_ue5_roundtrip.ps1` has been upgraded with matching blocking `Start-Process -Wait -PassThru` + JSON `status -eq "PASSED"` validation and is ready to run across both FBXs on a UE5 workstation. |

> **Transparency Commitment:** Local Unity/UE5 repo sign-off remains marked pending in `release_check.py` until `unity_*report.json` and `ue5_*report.json` outputs are committed in `outputs/milestone3_engine_roundtrips/` after live workstation runs.

---

## 2. Blender 4.2.3 LTS — Live Verified Round-Trip Results

Tested cleanly on both replaceable studio characters (`studio_athletic_runner` and `studio_armored_sentinel`) across **all three import paths**:

| Import Mode | Exact Import Settings | Bone Hierarchy | FPS & Full Duration | Root Motion Curves | Materials & `512×512` Texture | Early / Mid / Late Skinned Deformation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Native `.blend`** | `bpy.ops.wm.open_mainfile` (`scene.render.fps = 15`) | **19 bones** (`Hips` root → 18 children), **0 cubes** | `15 FPS`, frames `1..75` (`4.9333s`) | `Hips.location` + `Hips.rotation_quaternion` | Packed `512×512` PNG linked to `Principled BSDF.Base Color` | `0` degen faces, `0` NaNs, max vertex disp `0.99–1.19 m`, DQS area ratio `0.9888–0.9974` |
| **Clean `.fbx` Import** | `read_factory_settings(use_empty=True)`, `fps=15`, `import_scene.fbx(anim_offset=0.0)` | **19 bones** (`Hips` root → 18 children), **0 cubes** | `15 FPS`, frames `1..75` (`4.9333s`) | `Hips.location` + `Hips.rotation_quaternion` | Embedded `512×512` PNG unpacked & bound automatically | `0` degen faces, `0` NaNs, live motion active across all 3 frames (LBS area ratio `0.875–0.930`) |
| **Clean `.gltf` Import** | `read_factory_settings(use_empty=True)`, `fps=15`, `import_scene.gltf()` | **19 bones** (`Hips` root → 18 children), **0 cubes** | `15 FPS`, frames `1..75` (`4.9333s`) | `Hips.location` + `Hips.rotation_quaternion` | Sidecar `512×512` PNG bound cleanly via `TEXCOORD_0` | `0` degen faces, `0` NaNs, live motion active across all 3 frames |

**Recommended One-Command Clean Blender FBX Import (GUI or Headless):**
```bash
blender --python blender/import_fbx_clean.py -- outputs/milestone2_studio_rig/studio_athletic_runner/studio_athletic_runner.fbx
```

---

## 3. Unity Import Settings, Pre-Flight Audit & Automated Batchmode Verifier

### Pre-Flight Verification Results (Passed on This Host)
- **FBX Binary AST Audit:** Valid Kaydara FBX Binary header, embedded `512×512` PNG payload verified inside binary (`\x89PNG`), `AnimationStack` & synchronized `GlobalSettings.TimeSpanStop`, `LimbNode` + `Hips`, `Deformer::Skin` + `Cluster`, **0** stray `Cube` markers.
- **Unity Generic Rig Profile (`iris/export/unity.py`):** **PASSED** on both `studio_athletic_runner.gltf` and `studio_armored_sentinel.gltf` (single root joint `Hips`, uniform `[1,1,1]` scale, 4-influence sorted normalized weights, zero-weight slots sanitized to index `0`, invertible non-singular bindposes).

### Exact Unity Import Settings
1. **Model Tab:** `Scale Factor = 1.0`, `Convert Units = True`, `Import BlendShapes = False`.
2. **Rig Tab:** `Animation Type = Generic` (universal for both studio humanoids and M4 creatures) or `Humanoid` (for 19-bone `StudioHeroRig`, mapping `Hips..Head`, `Left/RightShoulder..Hand`, `Left/RightUpLeg..Foot`).
3. **Animation Tab:** `Import Animation = True`, clip range uses exported full duration (`1..75 @ 15 FPS`, `4.93s`).
4. **Materials Tab:** `Material Creation Mode = Import via MaterialDescription`, `Location = Use External Materials (Legacy)` or click **`Extract Textures...`** to unpack the embedded `512×512` PNG directly from the `.fbx`.

### Run Automated Unity Round-Trip Verification on a Unity Workstation
```powershell
.\engines\unity\verify_unity_roundtrip.ps1 `
    -FbxPath outputs\milestone2_studio_rig\studio_athletic_runner\studio_athletic_runner.fbx `
    -ReportPath outputs\milestone3_engine_roundtrips\unity_roundtrip_report.json
```
This script clears any stale output JSON, creates a clean scratch Unity project, copies `engines/unity/Editor/IrisRoundTripVerifier.cs`, blocks cleanly via `Start-Process` (`WaitForExit`) until Unity exits, verifies zero exit code + JSON `status == "PASSED"` (bone hierarchy, clip FPS/duration, root curves, extracted textures, and `SkinnedMeshRenderer.BakeMesh()` displacement at early/middle/late timestamps), and fails non-zero on timeout or invalid reports.

---

## 4. Unreal Engine 5 Import Settings, Pre-Flight Audit & Automated Python Commandlet

### Exact Unreal Engine 5 (`5.3+`) FBX Import Settings
1. **Mesh:** Enable `Skeletal Mesh = True`, `Import Mesh = True`, `Skeleton = None` (create new 19-bone Skeleton).
2. **Animation:** Enable `Import Animations = True`, `Animation Length = FBXALIT_ExportedTime` (reads our synchronized `GlobalSettings.TimeSpanStop` for exact `4.93s` duration).
3. **Transform:** `Convert Scene = True`, `Force Front XAxis = False`, `Import Uniform Scale = 1.0`.
4. **Material:** `Material Import Method = Create New Materials`, enable `Import Textures = True` (automatically extracts the embedded `512×512` diffuse PNG as a `Texture2D` linked to the material).

### Run Automated UE5 Round-Trip Verification on a UE5 Workstation
```powershell
.\engines\unreal\run_ue5_roundtrip.ps1 `
    -ProjectPath "C:\UEProjects\IrisVerify\IrisVerify.uproject" `
    -FbxPath outputs\milestone2_studio_rig\studio_athletic_runner\studio_athletic_runner.fbx `
    -ReportPath outputs\milestone3_engine_roundtrips\ue5_roundtrip_report.json
```
Executes `engines/unreal/verify_ue5_roundtrip.py` via `UnrealEditor-Cmd.exe -run=pythonscript`, audits the imported `SkeletalMesh`, `Skeleton` bone tree, `AnimSequence` length/frame count, `MaterialInterface`, and embedded `Texture2D` dimensions, and emits `ue5_roundtrip_report.json`.
