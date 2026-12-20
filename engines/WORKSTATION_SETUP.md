# Unity 6 & Unreal Engine 5 — Workstation Validation Kit (Iris Energy v1)

Because the primary development host is a legacy **Intel Pentium B950 (2 cores, no GPU, no AVX, 8 GB RAM)**, live Unity 6 and Unreal Engine 5 Editor imports **cannot** execute locally. Format-level checks (`UnityRigProfile`, Khronos `glTF-Validator`, and Kaydara FBX binary audits) are **never** counted as live engine imports.

Use this guide and the included automated runners on any GPU-equipped Windows workstation to complete live engine verification for all Iris Energy v1 assets.

---

## 1. Minimum Workstation Requirements

| Component | Unity 6 Validation | Unreal Engine 5.3+ Validation |
| :--- | :--- | :--- |
| **OS** | Windows 10/11 (64-bit) | Windows 10/11 (64-bit) |
| **CPU** | 4+ cores with AVX2 (x64) | 6+ cores with AVX2 (x64) |
| **RAM** | 16 GB minimum | 32 GB recommended |
| **GPU** | DirectX 11/12 (4 GB+ VRAM) | DirectX 12 SM6 (8 GB+ VRAM) |
| **Disk Space** | 15 GB free | 50 GB+ free |
| **Software** | Unity `6000.0+ LTS` (Unity Hub) | Unreal Engine `5.3+` / `5.4+` / `5.5+` with **Python Editor Script Plugin** enabled |
| **PowerShell** | Windows PowerShell 5.1+ or PowerShell 7+ | Windows PowerShell 5.1+ or PowerShell 7+ |

---

## 2. One-Time Project Setup

### Unity 6 Project
1. Create a blank **3D (URP or Built-in)** project in Unity Hub (e.g. `C:\UnityProjects\IrisVerify`).
2. Copy `engines/unity/Editor/IrisRoundTripVerifier.cs` into `C:\UnityProjects\IrisVerify\Assets\Editor\IrisRoundTripVerifier.cs`.
3. Close the Unity Editor so batchmode can lock the project cleanly.

### Unreal Engine 5 Project
1. Create a blank **Games → Blank** project (e.g. `C:\UEProjects\IrisVerify\IrisVerify.uproject`).
2. Open **Edit → Plugins**, enable **Python Editor Script Plugin** and **Sequencer Scripting** (optional), and restart once.
3. Close Unreal Editor before running the headless verification runner.

---

## 3. Automated Batch Verification Commands

From the root of a clean checkout of `Leocherd-Iris-Energy`:

```powershell
# Unity 6 (verifies Human x2, Cow, Custom Highland Bull OBJ, Broad Bison OBJ, Slender Calf OBJ, Armored Ox, Crab)
.\engines\verify_human_and_creature_engines.ps1 -RunUnity -UnityExe "C:\Program Files\Unity\Hub\Editor\6000.0.23f1\Editor\Unity.exe"

# Unreal Engine 5
.\engines\verify_human_and_creature_engines.ps1 -RunUnreal `
    -UnrealEditorCmd "C:\Program Files\Epic Games\UE_5.4\Engine\Binaries\Win64\UnrealEditor-Cmd.exe" `
    -UE5ProjectPath "C:\UEProjects\IrisVerify\IrisVerify.uproject"
```

*(Both PowerShell harnesses now block cleanly until the editor exits, verify exit codes, confirm JSON report creation, and assert `status == "PASSED"`.)*

---

## 4. Exact Assets Verified & Expected Output Reports

| Asset ID | FBX Path | Min Bones | Unity Report Output | UE5 Report Output |
| :--- | :--- | ---: | :--- | :--- |
| `human_athletic_runner` | `outputs\milestone2_studio_rig\studio_athletic_runner\studio_athletic_runner.fbx` | 19 | `unity_roundtrip_report.json` | `ue5_roundtrip_report.json` |
| `human_armored_sentinel` | `outputs\milestone2_studio_rig\studio_armored_sentinel\studio_armored_sentinel.fbx` | 19 | `unity_armored_sentinel_report.json` | `ue5_armored_sentinel_report.json` |
| `quadruped_cow_integrated_onnx` | `outputs\integrated_cow_demo\integrated_cow.fbx` | 24 | `unity_quadruped_cow_report.json` | `ue5_quadruped_cow_report.json` |
| `quadruped_custom_obj_highland_bull_swap` | `outputs\v1_multi_studio_swap\highland_bull\studio_studio_highland_bull.fbx` | 24 | `unity_custom_obj_highland_bull_report.json` | `ue5_custom_obj_highland_bull_report.json` |
| `quadruped_custom_obj_broad_bison_swap` | `outputs\v1_multi_studio_swap\broad_bison\studio_studio_broad_bison.fbx` | 24 | `unity_custom_obj_broad_bison_report.json` | `ue5_custom_obj_broad_bison_report.json` |
| `quadruped_custom_obj_slender_calf_swap` | `outputs\v1_multi_studio_swap\slender_calf\studio_studio_slender_calf.fbx` | 24 | `unity_custom_obj_slender_calf_report.json` | `ue5_custom_obj_slender_calf_report.json` |

All generated JSON reports are saved under `outputs/milestone3_engine_roundtrips/`.

---

## 5. Manual Visual Capture Checklist (Early / Middle / Late Frames)

After automated batch checks pass, open each imported asset inside the editor viewport and capture 3 screenshots (frame 1, mid-clip, final frame) confirming:
1. **Skeleton Hierarchy:** Exact 19 bones (human) / 24 bones (cow & custom OBJs), root named `Hips` / `Pelvis`, uniform `[1, 1, 1]` scale.
2. **Animation Playback:** Correct FPS (`15 FPS`), duration matches source clip (`~3.9–5.0 s`), zero T-pose snapping.
3. **Materials & Textures:** Embedded `512×512` diffuse texture extracted and linked cleanly (Unity: `Materials → Extract Textures`; UE5: `Import Textures = True`).
4. **Root Motion & Grounding:** Smooth root translation with no sudden vertical drift or hoof penetration below floor plane.
5. **Skin Deformation:** Clean bends around shoulders, hips, knees, and cow neck/head grazing pose with zero mesh explosion or inverted normals.

Commit the generated JSON reports, editor log tails, and viewport screenshots under `outputs/milestone3_engine_roundtrips/` to close Priority 5 completely.
