# 🌌 Leocherd Iris Energy (v1 Release Candidate)
### Python-First AI Video-to-3D Rigging, Skinned Proxy Mesh & Studio-Replaceable Asset Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10--3.13-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![glTF 2.0 Valid](https://img.shields.io/badge/glTF%202.0-Khronos%200%2F0%20Valid-brightgreen.svg)](https://www.khronos.org/gltf/)
[![Blender Rig Ready](https://img.shields.io/badge/Blender-4.2.3%20LTS%20Live%20Verified-orange.svg)](https://www.blender.org/)
[![Kaggle GPU Acceleration](https://img.shields.io/badge/Kaggle-Reproducible%20GT%20%26%20GPU-blueviolet.svg)](experiments/kaggle/)

**Leocherd Iris Energy** turns a single-camera MP4 video into an anatomy-appropriate 3D skeleton, a watertight skinned low-poly proxy mesh, and engine-ready animations (`.gltf`, `.bvh`, `.blend`, `.fbx`) with a `studio_rig_manifest.json` so studios can replace the proxy mesh with their own custom `.obj` while keeping bone names, hierarchy, rest pose, and animation intact.

> **Start Here:**
> - **Customer Quick-Start (wheel/editable install, models, one-command workflows):** [`docs/QUICKSTART.md`](docs/QUICKSTART.md)
> - **v1.0.0 Final Acceptance Report & Next-Milestone Roadmap:** [`docs/V1_FINAL_ACCEPTANCE_REPORT.md`](docs/V1_FINAL_ACCEPTANCE_REPORT.md)
> - **Commercial Asset Licensing & Supported Platforms:** [`docs/ASSET_LICENSING.md`](docs/ASSET_LICENSING.md)
> - **Unity 6 & UE5 Workstation Setup Kit:** [`engines/WORKSTATION_SETUP.md`](engines/WORKSTATION_SETUP.md)
> - **Honest Creature Capability Matrix:** [`docs/CREATURE_CAPABILITY_MATRIX.md`](docs/CREATURE_CAPABILITY_MATRIX.md)
>
> **Honest v1 Scope:**
> - **v1 Supported Body Plans (Local ONNX CPU, zero manual `--pose-json`):** **`human`** (`19J/18B`, independent `COCO 2017 Val` `PCK@0.10 = 75.81%`, visible `78.62%` / occluded `50.18%`) and **`quadruped` cow** (`24J/23B`, independent `AP-10K` test `PCK@0.10 = 79.02%`), verified live in Blender `4.2.3 LTS` and Khronos `0/0`. Live Unity 6 & Unreal Engine 5 editor runs on the human + cow + custom `.obj` FBXs are queued via `engines/verify_human_and_creature_engines.ps1` (external engine workstation required; format profiles are NOT counted as live engine imports).
> - **Partial / Experimental (NOT v1 supported):** `avian`, `serpentine`, `aquatic`, `insect`, and unsupervised `discover` (`crab`, `octopus`). Iris does **not** claim to support arbitrary creatures out of the box.

---

## 📑 Table of Contents

- [Key Technical Capabilities](#-key-technical-capabilities)
- [System Architecture](#️-system-architecture)
- [Installation & Setup](#-installation--setup)
- [Interactive WebGL 3D Viewer & Rig Studio](#-interactive-webgl-3d-viewer--rig-studio)
- [2D Creature Image-to-3D Skinned Rig Pipeline](#-2d-creature-image-to-3d-skinned-rig-pipeline)
- [Full Step-by-Step Tutorial](#-full-step-by-step-tutorial)
  - [1. Inspect Video Metadata](#1-inspect-video-metadata)
  - [2. Local Video Reconstruction (CPU / ONNX)](#2-local-video-reconstruction-cpu--onnx)
  - [3. Cloud GPU Acceleration with Kaggle](#3-cloud-gpu-acceleration-with-kaggle)
  - [4. Universal Morphology Classification](#4-universal-morphology-classification)
  - [5. Unsupervised Skeleton Discovery (Template-Free)](#5-unsupervised-skeleton-discovery-template-free)
  - [6. Dual Quaternion Skinning (DQS) vs LBS](#6-dual-quaternion-skinning-dqs-vs-lbs)
  - [7. Inverse Kinematics (Two-Bone & FABRIK)](#7-inverse-kinematics-two-bone--fabrik)
  - [8. Cross-Morphology Motion Retargeting](#8-cross-morphology-motion-retargeting)
  - [9. Production 3D Export & Engine Usage (Blender, Unity, Unreal)](#9-production-3d-export--engine-usage-blender-unity-unreal)
  - [10. Running the FastAPI REST Microservice](#10-running-the-fastapi-rest-microservice)
- [CLI Reference](#-cli-reference)
- [Automated Testing & Verification](#-automated-testing--verification)
- [Production Bug Audit & Theoretical Engineering Solutions](#️-production-bug-audit--theoretical-engineering-solutions)
- [Project Directory Structure](#-project-directory-structure)
- [License](#-license)

---

## 🌟 Key Technical Capabilities

### 1. 🧬 v1 Supported MP4-to-Rig & Custom Studio `.obj` Replacement Workflow
- **End-to-End v1 Customer Workflow (`creature-workflow` & `swap-mesh`):** Pass a human or cow MP4 to `python main.py creature-workflow <video.mp4> --morphology human|quadruped` (zero manual `--pose-json`) to run local SHA-256-verified ONNX tracking, build an anatomy-appropriate rig and skinned low-poly proxy mesh, emit `studio_rig_manifest.json`, and export Khronos `0/0` `.gltf`, `.bvh`, `.blend`, and `.fbx`. Swap in a real custom studio `.obj` (`python main.py swap-mesh`, verified live with `data/studio_meshes/studio_highland_bull.obj` across all `24/24` cow bones with `3e-6°` FK rotation delta).
- **Independent Ground-Truth Benchmarks (Separate from Internal Composite Score):** Deployed ONNX weights are benchmarked against independent human-annotated datasets (`COCO 2017 Val` humans: `PCK@0.10 = 75.81%`, median `11.71 px`; `AP-10K` held-out cows: `PCK@0.10 = 79.02%`, median `17.32 px`) plus 3D FK stance foot/hoof-sliding metrics across 6 real held-out clips (`outputs/v1_ground_truth/`, `outputs/v1_supported_validation/`). Pipeline composite scores in [`docs/PRODUCT_WORKFLOW_VALIDATION_REPORT.md`](docs/PRODUCT_WORKFLOW_VALIDATION_REPORT.md) are explicitly labeled as **Iris's internal composite score**, not ground-truth accuracy.
- **Partial / Experimental Non-v1 Research Modes:** `avian`, `serpentine`, `aquatic`, `insect`, and unsupervised `discover` (`iris/pose/motion_discovery.py`) remain `PARTIAL` or `EXPERIMENTAL` until full real-footage ground-truth validation passes. Synthetic studio tests (`scripts/verify_all_creatures.py`) are strictly separated as development regressions.

### 2. 🛠️ Interactive Customer Rig Finalizer & WebGL Studio
Customers can inspect and adjust generated 3D rest rigs before baking final motion via `python main.py finalize-rig`, `python main.py studio-pipeline --finalize-only` / `--rig-json`, `POST /api/v1/rigs/finalize`, or the **🛠️ Rig Finalizer** inspector drawer inside [`viewer/index.html`](viewer/index.html) (proportion sliders, bilateral X symmetry snapping, target height, ground snapping, and `rig_adjustment_spec.json` export).

### 3. 🛡️ Dual Quaternion Skinning (Anti-Twist Deformation)
Eliminates the notorious "candy-wrapper" joint twisting collapse inherent in standard Linear Blend Skinning (LBS). Dual Quaternion Skinning (DQS) with Dual Linear Blending (DLB) maintains **99.65% volume retention** at extreme $175^\circ$ joint rotations (compared to $33.45\%$ volume collapse under standard LBS). Supports **Heat Diffusion**, **Geodesic**, and **Volumetric** skin weighting.

### 4. 🦾 Production Inverse Kinematics (IK)
- **TwoBoneIKSolver**: Analytical, closed-form 2-bone solver using the Law of Cosines with pole-vector orientation steering.
- **FABRIKSolver**: Iterative Forward And Backward Reaching Inverse Kinematics for arbitrary $N$-segment bone chains with per-joint angular constraint cones.

### 5. 🔄 Cross-Morphology Motion Retargeting & Stabilization
Retargets motion between disparate skeletal structures (e.g. Human to Quadruped or Avian) via proportional segment scaling and rest-pose offset alignment. Features **forward-backward zero-phase Quaternion Slerp filtering** (76.38% jitter reduction) and **velocity-gated foot-locking clamping** to eliminate ground sliding.

### 6. 📦 Multi-Format 3D Asset Export
- **glTF 2.0**: Watertight procedural anatomical proxy mesh, PBR material, dual-joint neck lofts, and machine-precision Inverse Bind Matrices (**100% Khronos validator clean, 0 errors, 0 warnings**).
- **Blender**: Native armature generation scripts, bone hierarchy setup, and automated NLA action binding.
- **Unity Generic Avatar**: Strict conformity with Unity Generic/Humanoid rig requirements (uniform bone scaling $[1,1,1]$, 4-influence normalized vertex weights, invertible bindposes).
- **BVH**: Biovision Hierarchy motion capture file with gimbal-lock-free Euler angles.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    Video["📹 Monocular Video (.mp4, .mov)"] --> Ingestion["1. Video Ingestion & FPS Normalization"]
    Ingestion --> Detection["2. Subject Detection & IoU Tracking"]
    
    subgraph ComputeProviders ["Compute Engine"]
        LocalCPU["Local CPU (BlazePose ONNX / XNNPACK)"]
        KaggleGPU["Cloud Kaggle GPU (MediaPipe Tasks / PyTorch)"]
    end
    
    Detection --> LocalCPU
    Detection -.-> KaggleGPU
    
    LocalCPU --> Poses["3D Pose Landmarks (PoseFrame Sequence)"]
    KaggleGPU -->|iris_kaggle_pose_data.json| Poses
    
    Poses --> Discovery{"Morphology Selection"}
    Discovery -->|Predefined| MorphKnown["Human / Quadruped / Avian Models"]
    Discovery -->|Automatic| AutoDiscovery["Unsupervised MST Skeleton Discovery\n• Distance Variance Minimization\n• SVD Bilateral Symmetry\n• Root Acceleration Invariance"]
    
    MorphKnown --> Smoothing["3. Temporal Savitzky-Golay & Forward-Backward Slerp"]
    AutoDiscovery --> Smoothing
    
    Smoothing --> Kinematics["4. Tri-Axial Orthonormal Joint Orientations"]
    Kinematics --> IK["5. Two-Bone & FABRIK Inverse Kinematics"]
    IK --> FootLock["6. Velocity-Gated Foot-Locking Ground Stabilization"]
    
    FootLock --> MeshGen["7. Watertight Anatomical Proxy Mesh Generator"]
    MeshGen --> Skinning["8. Dual Quaternion Skinning (DQS)\n• Heat Diffusion / Geodesic Weights\n• 99.65% Volume Retention"]
    
    Skinning --> ExportGLTF["glTF 2.0 (Skinned Mesh + PBR + Anim)"]
    Skinning --> ExportBVH["BVH Motion Capture"]
    Skinning --> ExportBlender["Blender Armature & NLA (.blend)"]
    Skinning --> ExportUnity["Unity Generic Rig Profile"]
```

---

## 💻 Installation & Setup

### System Requirements
- **OS**: Windows 10/11, macOS, or Ubuntu/Linux 20.04+
- **Python**: 3.10, 3.11, or 3.12 (Python 3.11 recommended)
- **GPU (Optional)**: NVIDIA CUDA GPU or free Kaggle cloud GPU

### 1. Clone the Repository
```bash
git clone https://github.com/taezeem14/Leocherd-Iris-Energy.git
cd Leocherd-Iris-Energy
```

### 2. Create Virtual Environment
```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Package & Dependencies
```bash
pip install --upgrade pip setuptools wheel
pip install -e .
```

### 4. Verify System Diagnostics
Verify that your CPU, memory, and acceleration libraries are recognized:
```bash
python main.py diagnostics
```

---

## 🖥️ Interactive WebGL 3D Viewer & Rig Studio

Iris Energy includes an interactive WebGL 3D viewer featuring full Three.js orbit controls, glowing cyan skeletal bone overlays (matching anatomical diamond armatures), timeline playback scrubbing, wireframe/mesh toggling, and instant 1-click engine export downloads.

### Launching the Viewer
Launch the local web server and automatically open the viewer in your default browser:
```bash
python main.py view
```
Or navigate directly to:
👉 **`http://127.0.0.1:8000/viewer`**

### Interface Specifications
The viewer includes the DOM elements for 3D model inspection:
```html
<input type="file" id="fileInput" accept=".glb,.gltf,.obj" />
<div id="viewer-container" style="width: 100vw; height: 80vh;"></div>
```

- **Drag-and-Drop & File Picker**: Load any `.gltf`, `.glb`, or `.obj` model directly.
- **Luminous Cyan Armature Overlay**: Visualizes the articulated skeletal hierarchy with faceted octahedral bones and spherical joint nodes (as seen in the reference HUD).
- **Timeline & Transport**: Scrub animations frame-by-frame, play/pause (with Spacebar shortcut), toggle loop mode, and control speed (0.25x to 2.0x).
- **1-Click Engine Export Dock**: Direct browser download buttons for Blender (`.blend`), Unity (`.gltf`), Unreal Engine (`.fbx`), and Biovision Hierarchy (`.bvh`).

---

## 🎨 2D Creature Image-to-3D Skinned Rig Pipeline

Turn any 2D concept art or creature illustration (such as a dwarven warrior, barbarian brute, fantasy beast, or human character) into a rigged, textured, and animated 3D character asset ready for production game engines.

### How it Works:
1. **Silhouette & Morphology Analysis**: `CreatureImageAnalyzer` computes vertical mass cross-sections, head-to-body ratios, shoulder/torso width, and limb thickness to automatically classify morphology (e.g. `Brute / Dwarf Heavy Biped` vs `Standard Humanoid`).
2. **Proportional Skeleton Generation**: `CreatureRigBuilder` constructs an articulated skeletal hierarchy whose rest pose and bone lengths conform to the 2D character's shape.
3. **Primary Skinned Mesh Generation**: `CreatureSkinnedMeshGenerator` constructs a watertight polygonal 3D mesh with cylindrical-planar UV coordinates and calculates 4-influence Dual Quaternion skin weights.
4. **Motion Retargeting**: Retargets any motion capture sequence (e.g. 400+ frames of dance, walking, or combat motion) onto the creature's bone hierarchy.
5. **Headless Blender 4.2.3 LTS Baking**: Runs portable Blender 4.2.3 LTS on Drive D (`D:\blender\blender-4.2.3-windows-x64\blender.exe`) to generate production `.blend` and `.fbx` assets.

### Run Creature Reconstruction via CLI:
```bash
python main.py creature-reconstruct data/samples/creature_reference.jpg \
  --animation outputs/dance_fixed/reconstruction_77bd452d_anim_data.json \
  --output-dir outputs/creature_dwarf \
  --formats gltf,blend,fbx,bvh
```

### Key Skinned Rig Capabilities:
- **3D Octahedral / Diamond Bones**: Articulated faceted diamond bones with specular highlights connecting each anatomical joint (spine, chest, clavicles, arms, forearms, pelvic arch, thighs, shins, feet).
- **Spherical Cyan Joint Beads**: Luminous spherical beads at all articulation nodes (head, neck, chest, spine, hips, shoulders, elbows, wrists, knees, ankles).
- **Anatomical Fist Knuckle Rays & Head Crest**: Faithfully reproduces the clenched-fist knuckle rays and mohawk head crest directly from reference concept art.
- **Strict Khronos glTF-Validator 2.0 Conformance**: Guaranteed 0 `ACCESSOR_JOINTS_INDEX_DUPLICATE` errors, strict partition-of-unity normalized weights ($\sum w_i = 1.0$), and descending influence sorting.
- **No Blender Installation Required for Preview**: Works on any laptop without dedicated graphics by dragging `.gltf` into [gltf-viewer.donmccurdy.com](https://gltf-viewer.donmccurdy.com/) or launching `python main.py view`.

### Generated Production Assets in `outputs/creature_dwarf/`:
| Asset File | Format | Target Engine | Purpose |
| :--- | :--- | :--- | :--- |
| `creature_rigged.blend` | `.blend` | **Blender 4.2+** | Full armature + automatic skin weights + baked NLA action |
| `creature_rigged.fbx` | `.fbx` | **Unreal Engine 5** | Skeletal mesh with standard bone names for UE5 Control Rig |
| `creature_rigged.gltf` | `.gltf` | **Unity / WebGL** | Humanoid/Generic Avatar compliant with PBR texture map |
| `creature_animation.bvh` | `.bvh` | **Maya / MotionBuilder** | Standard Biovision motion capture recording |
| `creature_mesh.obj` | `.obj` | **ZBrush / Substance** | Watertight base mesh with UV coordinates |
| `creature_diffuse.png` | `.png` | **Texture Map** | Diffuse texture extracted from 2D concept art |

---

---

## 📖 Full Step-by-Step Tutorial

### 1. Inspect Video Metadata
Before running 3D reconstruction, check whether your input video file is structurally valid:
```bash
python main.py inspect-video data/samples/online_walking_sample.mp4
```
**Example Output:**
```
=================================================================
 LEOCHERD IRIS ENERGY - VIDEO CONTAINER INSPECTION
=================================================================
 File Path              : data/samples/online_walking_sample.mp4
 File Size              : 1.84 MB
 Resolution             : 1280 x 720 (Aspect Ratio: 1.78)
 Frame Rate             : 30.00 FPS
 Total Frames           : 450
 Duration               : 15.00 seconds
 Codec / FourCC         : avc1
-----------------------------------------------------------------
 [OK] Video container is structurally valid and ready for 3D reconstruction.
=================================================================
```

---

### 2. Local Video Reconstruction (CPU / ONNX)
Run full end-to-end 3D reconstruction directly on your machine:
```bash
python main.py reconstruct data/samples/online_walking_sample.mp4 \
  --morphology human \
  --skinning-method heat_diffusion \
  --fps 15 \
  --formats gltf,bvh,blender \
  --output-dir outputs/my_walk_run
```

**Generated Assets in `outputs/my_walk_run/`:**
- `reconstruction_*.gltf`: Fully articulated, skinned 3D model with embedded animation.
- `reconstruction_*.bvh`: Motion capture file for standard rigging pipelines.
- `reconstruction_*_rig_data.json` & `_anim_data.json`: Blender-compatible data packages.

> [!TIP]
> **Live 3D Preview**: You can immediately view your `.gltf` asset by dragging and dropping it into the [Don McCurdy glTF Viewer](https://gltf-viewer.donmccurdy.com/) or the [Babylon Sandbox](https://sandbox.babylonjs.com/).

---

### 3. AI 3D Surface & Mesh Extraction (Depth Anything V2 / SfM)

Extract real 3D point clouds and textured surface polygon meshes directly from video using state-of-the-art monocular depth estimation (**Depth Anything V2** / **DPT**) or OpenCV **Structure-from-Motion (SfM)**:

```bash
# 1. Monocular AI Depth & Poisson Surface Mesh Extraction (Depth Anything V2 + Open3D)
python main.py mesh-reconstruct data/samples/online_walking_sample.mp4 \
  --method depth_anything \
  --frame-interval 10 \
  --max-frames 12 \
  --output-dir outputs/surface_reconstruction

# 2. Traditional Multi-View Structure-from-Motion (SIFT + Triangulation)
python main.py mesh-reconstruct data/samples/online_walking_sample.mp4 \
  --method sfm \
  --frame-interval 15 \
  --output-dir outputs/sfm_sparse
```

**Generated Surface Assets in `outputs/surface_reconstruction/`:**
- `surface_mesh.obj`: Standard textured Wavefront 3D mesh ready for Blender, Maya, or ZBrush.
- `surface_mesh.ply`: High-resolution polygon mesh with per-vertex RGB colors.
- `surface_pointcloud.ply`: Dense 3D point cloud with surface normals.

---

### 4. Cloud GPU Acceleration with Kaggle

For cloud GPU acceleration, use our all-in-one workstation notebook: [`experiments/kaggle/leocherd_iris_gpu_inference.ipynb`](experiments/kaggle/leocherd_iris_gpu_inference.ipynb).

1. Upload the notebook to [Kaggle](https://www.kaggle.com/) with **Accelerator: GPU T4 x2**.
2. Upload your video file (or run with the built-in auto-generated sample video).
3. Click **Run All**. The notebook will:
   - Run **Depth Anything V2** on CUDA to extract dense 3D surface meshes (`surface_mesh.obj`).
   - Run **MediaPipe Heavy GPU Pose Tracking** with **Aim + Pole-Vector** roll stabilization.
   - Smooth trajectories with Savitzky-Golay biomechanical filtering.
   - Compile Blender Armature definitions (`blender_rig_data.json`) and animation curves (`blender_anim_data.json`).
   - Automatically bundle all assets into `leocherd_iris_export.zip` ready for single-click download!
4. Download `leocherd_iris_export.zip` and import it locally:
```bash
python main.py import-kaggle path/to/iris_kaggle_pose_data.json \
  --morphology human \
  --formats gltf,bvh,blender \
  --output-dir outputs/kaggle_dance
```

---

### 4. Universal Morphology Classification
Iris Energy features an automatic morphology classifier that can identify the creature type without human intervention:

```python
from iris.morphology.classifier import MorphologyClassifier

classifier = MorphologyClassifier()
prediction = classifier.classify(pose_sequence)

print(f"Predicted Morphology: {prediction.predicted_type.value}")
print(f"Confidence: {prediction.confidence:.2%}")
print(f"Kinematic Metrics: {prediction.metrics}")
```

Supported morphologies:
- `human`: Bipedal vertical spine, 2 arms, 2 legs.
- `quadruped`: Horizontal spine, 4 ground contact points.
- `avian`: Forward-inclined spine, wing bone chain, digitigrade legs.
- `serpentine`: Multi-segment horizontal spine with traveling transverse waves.
- `tentacular`: Multi-branch radial chains with high flexibility indices.

---

### 5. Unsupervised Skeleton Discovery (Template-Free)
If you have motion capture points or tracking trajectories for an unknown alien or imaginary creature, you do not need a predefined bone template. Run automatic skeleton discovery:

```python
from iris.rigging.skeleton_discovery import AutomaticSkeletonDiscovery

# Discover skeleton hierarchy from raw trajectory landmarks
discovery = AutomaticSkeletonDiscovery(variance_threshold=0.05)
discovered_skeleton = discovery.discover(pose_sequence)

print(f"Root Joint: {discovered_skeleton.root_name}")
print(f"Total Bones Discovered: {len(discovered_skeleton.bones)}")
print(f"Symmetry Pairs: {discovered_skeleton.symmetry_pairs}")
```

**How It Works:**
1. **Rigid-Distance Variance**: Evaluates temporal variance $\sigma^2_{ij} = \text{Var}_t(\|P_i(t) - P_j(t)\|)$ between all joint pairs. Rigid bone candidates have $\sigma^2 \to 0$.
2. **Root Joint Selection**: Selects the joint closest to the kinematic center of mass with minimum acceleration variance across time.
3. **Kruskal Minimum Spanning Tree (MST)**: Constructs a connected, cycle-free kinematic hierarchy minimizing the edge weight $W_{ij} = \mu_{ij} + \lambda \sigma^2_{ij}$.
4. **SVD Bilateral Symmetry Detection**: Detects the creature's bilateral reflection plane $n \cdot x + d = 0$ and maps corresponding Left/Right symmetric joint pairs.

---

### 6. Dual Quaternion Skinning (DQS) vs LBS
Standard Linear Blend Skinning (LBS) suffers from the "candy-wrapper" artifact when a limb twists along its axis, collapsing the mesh to zero volume. Iris implements **Dual Quaternion Skinning (DQS)**:

```python
from iris.rigging.skinning import DualQuaternionSkinning, LinearBlendSkinning

# LBS vs DQS comparison
lbs = LinearBlendSkinning()
dqs = DualQuaternionSkinning()

# Deform mesh under a 175-degree joint twist
deformed_lbs = lbs.deform(vertices, bone_transforms, weights, joint_indices)
deformed_dqs = dqs.deform(vertices, bone_transforms, weights, joint_indices)
```

**Benchmark Results under $175^\circ$ Joint Twist:**
- **Standard LBS**: $0.0418\text{ m}^3$ (volume loss: **66.55%**) ❌
- **Iris DQS**: $0.1244\text{ m}^3$ (volume retention: **99.65%**) ✅

---

### 7. Inverse Kinematics (Two-Bone & FABRIK)
Iris includes both closed-form analytical solvers and iterative heuristic solvers:

```python
import numpy as np
from iris.rigging.ik import TwoBoneIKSolver, FABRIKSolver

# 1. Closed-form Two-Bone IK for arms and legs
solver = TwoBoneIKSolver()
result = solver.solve(
    p_root=np.array([0.0, 1.0, 0.0]),
    p_mid=np.array([0.0, 0.5, 0.0]),
    p_end=np.array([0.0, 0.0, 0.0]),
    p_target=np.array([0.2, 0.1, 0.3]),
    p_pole=np.array([0.0, 0.5, 1.0]),  # Knee / elbow bend direction
)

# 2. FABRIK Solver for multi-bone tentacles or spine chains
chain_points = [np.array([0.0, i * 0.2, 0.0]) for i in range(8)]
target = np.array([0.5, 0.8, 0.2])

solved_positions, converged = FABRIKSolver.solve(
    joint_positions=chain_points,
    target=target,
    max_iterations=15,
    tolerance=1e-4,
)
```

---

### 8. Cross-Morphology Motion Retargeting
Retarget motion captured from a human directly onto a quadruped or avian creature:

```bash
python main.py reconstruct data/samples/online_walking_sample.mp4 \
  --morphology human \
  --retarget-to quadruped \
  --output-dir outputs/human_to_quadruped
```

---

### 9. Production 3D Export & Engine Usage

#### Importing into Blender

##### Option A: 1-Click Automated Headless Blender Rigging (`bpy`)
Automatically import your generated 3D surface mesh (`.obj`/`.ply`), create the Blender Armature with exact bone heads and rolls, bind Automatic Skin Weights (`ARMATURE_AUTO`), bake animation keyframes, and save a production `.blend` and `.fbx` file:

```bash
blender --background --python blender/automate_rig.py -- \
  --mesh outputs/surface_reconstruction/surface_mesh.obj \
  --rig outputs/dance_demo/reconstruction_3dc1fc6d_rig_data.json \
  --anim outputs/dance_demo/reconstruction_3dc1fc6d_anim_data.json \
  --output outputs/dance_demo/character_production_rigged.blend \
  --export-fbx outputs/dance_demo/character_production_rigged.fbx
```

##### Option B: Standard glTF 2.0 Import in Blender GUI
1. Launch Blender.
2. Go to **File -> Import -> glTF 2.0 (.gltf/.glb)** and select your exported `.gltf` file.
3. The model loads with:
   - Form-fitted anatomical proxy mesh (or reconstructed surface mesh).
   - Skinned armature with bone hierarchy.
   - Embedded animation action track ready for playback in the Timeline or NLA editor.

To run automated headless Blender validation:
```bash
blender --background --python scripts/verify_blender_rig.py -- outputs/dance_demo/reconstruction_3dc1fc6d.gltf
```

#### Importing into Unity
1. Drag the exported `.gltf` or `.glb` file into your Unity `Assets/` folder.
2. In the Inspector, select the asset and go to the **Rig** tab.
3. Set **Animation Type** to **Generic** (or **Humanoid** if using the human morphology).
4. Drag the model into your scene and assign an **Animator Controller** to play back the reconstructed animation clips.

To verify Unity Generic Rig profile conformity locally:
```python
from iris.export.unity import UnityRigProfile

result = UnityRigProfile.validate("outputs/my_walk_run/reconstruction_skinned_walking.gltf")
print(result.summary())
```

#### Importing into Unreal Engine 5 (UE5)
1. In your UE5 Content Browser, click **Import** and select the exported `.fbx` (e.g. `outputs/creature_dwarf/creature_rigged.fbx`).
2. In the **FBX Import Options**:
   - Check **Import Mesh** and **Import Skeleton** (or select the UE5 Mannequin skeleton if retargeting).
   - Check **Import Animations** and ensure Animation Length is set to **Exported Time**.
   - Under Material, set Material Import Method to **Create New Materials** and assign the `creature_diffuse.png`.
3. Click **Import All**.
4. Double-click the generated **Skeletal Mesh** or **Animation Sequence** in Unreal Engine to preview your creature in motion with full physics and IK support.


---

### 10. Running the FastAPI REST Microservice
Iris includes an asynchronous REST microservice for backend integration:

```bash
python main.py run-server --host 127.0.0.1 --port 8000 --reload
```

- **Interactive API Documentation (Swagger UI)**: `http://127.0.0.1:8000/docs`
- **Alternative ReDoc Docs**: `http://127.0.0.1:8000/redoc`

#### Key API Endpoints:
- `GET /health`: Health and hardware status.
- `POST /api/v1/reconstruction/jobs`: Submit asynchronous video reconstruction job.
- `GET /api/v1/reconstruction/jobs/{job_id}`: Poll job status, progress percentage, and logs.
- `GET /api/v1/reconstruction/jobs/{job_id}/download/{format}`: Download generated 3D assets (`gltf`, `bvh`, `blender`).

---

## 🛠️ CLI Reference

```
usage: iris [-h] {inspect-video,reconstruct,creature-reconstruct,import-kaggle,view,run-server,diagnostics} ...

Commands:
  inspect-video          Inspect video metadata, resolution, FPS, and container health.
  reconstruct            Run end-to-end 3D rigging and reconstruction from video.
  creature-reconstruct   Reconstruct 3D skinned mesh and rig from 2D creature concept image.
  import-kaggle          Generate 3D rigs and animation from Kaggle GPU exported JSON.
  view                   Launch WebGL 3D viewer and open in browser.
  run-server             Launch the FastAPI REST service.
  diagnostics            Run system hardware and environment diagnostics.
```

### Options for `creature-reconstruct`:
| Flag | Default | Description |
| :--- | :--- | :--- |
| `image_path` | *(required)* | Path to 2D creature image (`.png`, `.jpg`, `.webp`). |
| `--animation` | `None` | Path to motion capture animation JSON file to retarget. |
| `--output-dir` | `outputs/creature` | Output directory for all 3D assets. |
| `--formats` | `gltf,blend,fbx,bvh` | Comma-separated list of formats to export. |

### Options for `view`:
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host` | `127.0.0.1` | Host address to bind the web server. |
| `--port` | `8000` | Port number to bind the web server. |
| `--no-browser` | `False` | Launch server without automatically opening the browser. |

### Options for `reconstruct`:
| Flag | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `--morphology` | `-m` | `human` | Creature morphology: `human`, `quadruped`, `avian`, `serpentine`, `insect`, `aquatic`, `tentacular`, `auto`, `discover`. |
| `--skinning-method` | | `heat_diffusion` | Skinning algorithm: `heat_diffusion`, `volumetric`, `geodesic`, `lbs`. |
| `--retarget-to` | | `None` | Cross-morphology target: `human`, `quadruped`, `avian`, `serpentine`, `tentacular`. |
| `--fps` | | `15` | Target processing frame rate. |
| `--max-frames` | | `None` | Max number of frames to extract (useful for testing quick clips). |
| `--formats` | | `gltf,bvh,blender` | Comma-separated list of export formats. |
| `--output-dir` | `-o` | `outputs` | Destination directory for exported 3D files. |

---

## 🧪 Automated Testing & Verification

Iris Energy maintains a 100% green, strict automated testing suite with **411 passing tests** across unit and multi-tier E2E suites (including `tests/unit/test_quadruped_pipeline.py` and `tests/unit/test_universal_creatures.py`):
- **149 Unit Tests**: Mathematical correctness of quaternions, dual quaternions, kinematics, morphology classifiers, studio rigs, FastAPI security/CORS, and skinning algorithms.
- **247 Multi-Tier E2E Tests**:
  - *Tier 1*: 110 Feature tests (IK convergence, DQS volume retention, Khronos matrix normalization).
  - *Tier 2*: 110 Boundary tests (extreme joint angles, degenerate meshes, zero-length bones).
  - *Tier 3*: 22 Pairwise integration tests (Video-to-Pose, Pose-to-Rig, Rig-to-Export).
  - *Tier 4*: 5 Full creature scenario simulations (Human, Quadruped, Avian, Serpentine, Tentacular).

### Running the Test & Verification Suite
```bash
# Run all 411 unit and E2E tests
pytest tests/unit/ tests/e2e/ -v

# Run 7-morphology universal creature video-to-rig verification suite
python scripts/verify_all_creatures.py

# Run complete multi-format QA verification (Khronos glTF-Validator + Blender .blend + FBX + OBJ/MTL + BVH)
python main.py verify-exports outputs/creature_dwarf

# Run official Khronos glTF-Validator CLI directly
node tools/gltf-validator/validate.mjs outputs/creature_dwarf/creature_rigged.gltf --report outputs/creature_dwarf/gltf_validation_report.json

# Import FBX cleanly in Blender (clears default 2m startup Cube and syncs timeline to full 1..412 range)
blender --python blender/import_fbx_clean.py -- outputs/creature_dwarf/creature_rigged.fbx

# Run the DQS volume preservation benchmark
pytest tests/unit/test_skinning_dqs.py -k test_dqs_volume_preservation -v
```

---

## 🛠️ Production Bug Audit & Theoretical Engineering Solutions

| # | Bug Classification | Affected Component | Theoretical Root Cause & Mathematical Solution |
|---|-------------------|-------------------|------------------------------------------------|
| **1** | **Unsanitized Skinning in Default Mesh Export** | [`iris/export/gltf.py`](iris/export/gltf.py) | **Cause**: Skin weight sanitization was conditionally restricted to `if custom_mesh:`. Default mannequin exports bypassed partition-of-unity and influence sorting.<br>**Solution**: $\sum_{k=0}^{M-1} w_{v, k} = 1.0, \quad w_{v, 0} \ge w_{v, 1} \ge \dots \ge w_{v, 3}$. Decoupled `GltfExporter.sanitize_skin_influences()` to run unconditionally across all exported meshes before binary serialization. |
| **2** | **Khronos Skinning Compliance (`ACCESSOR_JOINTS_USED_ZERO_WEIGHT` & `INDEX_DUPLICATE`)** | [`iris/export/gltf.py`](iris/export/gltf.py), [`iris/mesh/creature_rig.py`](iris/mesh/creature_rig.py) & [`scripts/validate_gltf_strict.py`](scripts/validate_gltf_strict.py) | **Cause**: Populating zero-weight `JOINTS_0` slots with non-zero indices triggered 5,187 `ACCESSOR_JOINTS_USED_ZERO_WEIGHT` warnings in Khronos glTF-Validator; conversely, duplicate active joints triggered `ACCESSOR_JOINTS_INDEX_DUPLICATE`.<br>**Solution**: Merge duplicate active joints, normalize weights with float32 residual absorption, and enforce joint index `0` for every zero-weight slot. Verified via official Khronos glTF-Validator 2.0.0-dev.3.10: **0 errors, 0 warnings, 0 infos, 0 hints**. |
| **3** | **Non-Manifold Geometry in Procedural Creature Figure** | [`iris/mesh/creature_rig.py`](iris/mesh/creature_rig.py) | **Cause**: Disconnected open-ended capsule cylinders produced floating segments and non-manifold edges.<br>**Solution**: Continuous octahedral diamond bone lattice with dual-joint linear blending ($w_p = 1 - t, w_c = t$) and spherical joint beads (0 non-manifold edges, 0 degenerate faces). |
| **4** | **Missing Dual Quaternion Skinning (DQS) in Blender** | [`blender/automate_rig.py`](blender/automate_rig.py) | **Cause**: Default `ARMATURE_AUTO` uses standard LBS without volume preservation (`use_deform_preserve_volume = False`), leading to candy-wrapper limb pinching.<br>**Solution**: Post-parenting modifier pass enforcing `mod.use_deform_preserve_volume = True` on all armature modifiers. |
| **5** | **Duplicate Armatures on glTF Re-Import** | [`blender/automate_rig.py`](blender/automate_rig.py) | **Cause**: Importing rigged glTFs created scene armatures, followed by redundant secondary armature generation.<br>**Solution**: Inspect scene objects post-import, reuse the imported armature, and bypass redundant secondary armature construction and parenting. |
| **6** | **Cross-Convention Animation Key Retargeting** | [`iris/mesh/creature_rig.py`](iris/mesh/creature_rig.py) | **Cause**: Bone name mismatch between Kaggle joint-style rotations (`Spine`) and creature rig bone names (`Bone_Spine_Chest`).<br>**Solution**: Dual-key fallback alias resolution mapping both bone identifiers and parent/child joint keys. |
| **7** | **Stray Importer Icosphere in FBX & Blend Exports** | [`blender/automate_rig.py`](blender/automate_rig.py) | **Cause**: Blender's glTF importer generates a default helper `Icosphere` for bone visualization. Exporting with `use_selection=False` baked this giant stray sphere under the model into `.fbx` and `.blend`.<br>**Solution**: Explicitly purge all `Icosphere` meshes post-import, filter export selection strictly to `{'ARMATURE', 'MESH'}`, and enable `use_selection=True` on FBX export. |
| **8** | **Blender F-Curve Retiming (24 FPS Import vs. 30 FPS Scene)** | [`blender/automate_rig.py`](blender/automate_rig.py) | **Cause**: Importing glTF before setting `scene.render.fps = 30` caused Blender's glTF importer to sample 13.71s of keyframes at 24 FPS (frames 0–329.13), leaving frames 330–412 frozen.<br>**Solution**: Pre-configure `scene.render.fps = 30` prior to import and linearly retime all F-curves onto exact frames `1.0..412.0`. Verified live bone deformation across the entire 13.7s timeline in both `.blend` and `.fbx`. |
| **9** | **Missing Clavicle / Shoulder Joints in Armature** | [`iris/mesh/creature_rig.py`](iris/mesh/creature_rig.py) | **Cause**: Armature connected `Chest -> LeftArm` directly without intermediate shoulder joints, causing `LeftShoulder` and `RightShoulder` animation tracks to be omitted.<br>**Solution**: Upgraded skeleton to 19 articulated joints and 18 bones with `LeftShoulder` and `RightShoulder` clavicles, fully mapping rotational motion tracks from mocap. |
| **10** | **Packed `.blend` Image, Power-of-Two Texture & MTL Packaging** | [`iris/export/gltf.py`](iris/export/gltf.py), [`iris/mesh/creature_rig.py`](iris/mesh/creature_rig.py) & [`blender/automate_rig.py`](blender/automate_rig.py) | **Cause**: OBJ lacked `creature_material.mtl`, glTF lacked `TEXCOORD_0`/texture samplers and had NPOT texture dimensions, and `.blend` referenced an unpacked external absolute path.<br>**Solution**: Resized `creature_diffuse.png` to power-of-two `512×512`, packaged `creature_material.mtl`, bound glTF `baseColorTexture` + `TEXCOORD_0`, embedded texture in FBX, and packed `creature_diffuse.png` (262 KB) directly inside `.blend` via `img.pack()` + `pack_all()`. |
| **11** | **FBX `GlobalSettings.TimeSpanStop` & Clean Blender FBX Import** | [`blender/automate_rig.py`](blender/automate_rig.py) & [`blender/import_fbx_clean.py`](blender/import_fbx_clean.py) | **Cause**: Blender's FBX exporter hardcodes `GlobalSettings.TimeSpanStop = 1.0s`; additionally, importing an FBX into Blender's default startup scene retains Blender's default 2m `Cube` and 1–250 timeline.<br>**Solution**: Synchronized `GlobalSettings.TimeSpanStart`/`TimeSpanStop` (13.733s) in-place with `AnimationStack`/`Takes`, verified 0 Cubes in raw FBX binary AST (`parse_fbx`), and provided `blender/import_fbx_clean.py` for 1-command clean Blender import. |
| **12** | **FBX Texture Stripped by Intermediate glTF `Mix` Shader Node** | [`blender/automate_rig.py`](blender/automate_rig.py) & [`scripts/verify_production_bundle.py`](scripts/verify_production_bundle.py) | **Cause**: Importing glTF with both `baseColorTexture` and non-white `baseColorFactor` inserts `Image Texture -> Mix -> Principled BSDF.Base Color`. Blender's FBX exporter (`PrincipledBSDFWrapper`) does not traverse `Mix` nodes and silently omits the texture.<br>**Solution**: Link `ShaderNodeTexImage.Color` directly to `Principled BSDF.Base Color` before saving `.blend` and exporting `.fbx`, and enforce an automated FBX embedded-texture assertion (`512×512`, `262,496` bytes packed on clean re-import) plus SHA-256 `artifact_manifest.json`. |
| **13** | **FastAPI `LocalCPUProvider` Missing Export & Retargeting Stages** | [`iris/compute/local_cpu.py`](iris/compute/local_cpu.py) | **Cause**: `_run_job_worker` stopped after `AnimationGenerationStage` without running `RetargetingStage` or `AssetExportStage`, leaving `output_assets={}` and returning HTTP 404 on downloads.<br>**Solution**: Wired `RetargetingStage()` and `AssetExportStage(formats=export_formats)` into `LocalCPUProvider`. |
| **14** | **FastAPI Asset Path Traversal & Nested Milestone Download Blindness** | [`iris/api/routes/assets.py`](iris/api/routes/assets.py) | **Cause**: Unchecked `job_id`/`rig_id` joining allowed `..` traversal and wildcard extensions, while single-level `glob()` missed nested studio/creature folders.<br>**Solution**: Added `Path.resolve().is_relative_to(outputs_root)` containment checks, format whitelisting, and recursive `rglob()` lookup. |
| **15** | **Unreal Engine 5 Python Verifier `FBoneNode` Property Crash & CLI Quoting** | [`engines/unreal/verify_ue5_roundtrip.py`](engines/unreal/verify_ue5_roundtrip.py) & [`engines/unreal/run_ue5_roundtrip.ps1`](engines/unreal/run_ue5_roundtrip.ps1) | **Cause**: `USkeleton.bone_tree` (`FBoneNode`) has no `name` property in UE5 Python, and nested CLI quotes break on Windows paths with spaces.<br>**Solution**: Query bone names via `unreal.SkeletalMeshComponent.get_num_bones()` / `get_bone_name(i)` and pass paths safely via environment variables + `-ExecutePythonScript`. |
| **16** | **Unity Batchmode Verifier Relative File I/O & `ExtractTextures` Sequencing** | [`engines/unity/Editor/IrisRoundTripVerifier.cs`](engines/unity/Editor/IrisRoundTripVerifier.cs) | **Cause**: `File.Copy` to relative `"Assets/..."` depends on OS CWD in `-batchmode`, and `ExtractTextures` requires explicit settings write + forced reimport.<br>**Solution**: Anchored disk I/O to `Application.dataPath` and invoked `AssetDatabase.WriteImportSettingsIfDirty` + `ImportAsset(..., ForceUpdate)`. |
| **17** | **`GltfExporter` $SE(3)$ Bind-Pose Parent-Frame Translation Desynchronization** | [`iris/export/gltf.py`](iris/export/gltf.py) | **Cause**: When any parent joint had non-identity `world_rotation`, `GltfExporter` wrote unrotated world `p_j - p_parent` into `node.translation` instead of rotating into the parent's local frame $R_{\text{parent}}^T (p_j - p_{\text{parent}})$, violating $G_j \cdot \text{IBM}_j = I_4$.<br>**Solution**: Compute exact $SE(3)$ local bind transforms $L_j = M_{\text{parent}}^{-1} M_j$ ($t_{\text{local}} = R_{\text{parent}}^T (p_j - p_{\text{parent}})$, $q_{\text{local}} = q_{\text{parent}}^{-1} q_j$) so $G_j \cdot \text{IBM}_j = I_4$ holds identically for all joint rotations. |
| **18** | **`BVHExporter` Hardcoded `+Y` Upward `End Site` Offsets** | [`iris/export/bvh.py`](iris/export/bvh.py) | **Cause**: Every leaf bone (`LeftHand`, `RightHand`, `LeftFoot`, `Tail_Tip`) received `OFFSET 0.0 0.1 0.0`, pointing hands and feet straight up in DCC BVH importers.<br>**Solution**: Compute leaf `End Site` offsets dynamically along $0.5 \cdot (p_{\text{leaf}} - p_{\text{parent}})$. |
| **19** | **WebGL Viewer Missing Texture `basePath`, Paused Scrub Freeze & Loop Wrap** | [`viewer/index.html`](viewer/index.html) | **Cause**: `GLTFLoader.parse(buffer, '')` resolved external `*_diffuse.png` against `/viewer/` (404), slider `input` skipped `mixer.update(0)`, and `% animDuration` wrapped `LoopOnce` back to `0.00s`.<br>**Solution**: Pass folder `basePath` to `GLTFLoader.parse`, call `mixer.update(0)` on scrub/reset, clamp `LoopOnce`, and default to rights-cleared M2 `StudioHeroRig` with preset switcher. |
| **20** | **W3C CORS Wildcard Origin + Credentials Spec Violation & Empty Upload Filename** | [`iris/api/main.py`](iris/api/main.py) & [`iris/api/routes/uploads.py`](iris/api/routes/uploads.py) | **Cause**: `allow_origins=["*"]` with `allow_credentials=True` violates W3C Fetch CORS rules; empty upload filename raised `TypeError` (HTTP 500).<br>**Solution**: Set `allow_credentials=False` on wildcard CORS and return HTTP 400 on missing/blank upload filenames. |

---

## 📋 Governance, Roadmap & Artifact Provenance

- **Milestone 5 Two-Stage Rig Finalizer, Customer CLI & Release Gate:** [`docs/USER_GUIDE_AND_RELEASE_CHECKS.md`](docs/USER_GUIDE_AND_RELEASE_CHECKS.md) (`python main.py finalize-rig`, `python main.py studio-pipeline --finalize-only`, and `python scripts/release_check.py`)
- **Milestone 4 Five-Creature Capability Matrix:** [`docs/CREATURE_CAPABILITY_MATRIX.md`](docs/CREATURE_CAPABILITY_MATRIX.md) (`python scripts/benchmark_m4_creature_matrix.py`)
- **Milestone 3 Cross-Engine Import Guide & Harnesses (Blender / Unity / UE5):** [`docs/ENGINE_IMPORT_GUIDE.md`](docs/ENGINE_IMPORT_GUIDE.md) (`python scripts/verify_engine_roundtrips.py`, `engines/unity/`, `engines/unreal/`)
- **Milestone 2 Finalized Replaceable Studio Rig Report:** [`docs/MILESTONE2_STUDIO_RIG_REPORT.md`](docs/MILESTONE2_STUDIO_RIG_REPORT.md) (`python scripts/benchmark_m2_studio_rig.py --source-dir outputs/benchmark_m1/clip2_dynamic_turns --output-dir outputs/milestone2_studio_rig`)
- **Milestone 2 Aggregate Verification & Contact Sheets:** [`outputs/milestone2_studio_rig/m2_studio_rig_report.json`](outputs/milestone2_studio_rig/m2_studio_rig_report.json) (`studio_athletic_runner` & `studio_armored_sentinel` on `StudioHeroRig`)
- **Milestone 1 MP4-to-Rig Motion Fidelity Report:** [`docs/MILESTONE1_BENCHMARK_REPORT.md`](docs/MILESTONE1_BENCHMARK_REPORT.md) (`python scripts/benchmark_motion_fidelity.py --fps 15 --output-dir outputs/benchmark_m1`)
- **Benchmark Input Provenance (CC BY 2.0 / CC BY 4.0):** [`data/benchmarks/PROVENANCE.md`](data/benchmarks/PROVENANCE.md) & [`outputs/benchmark_m1/benchmark_summary.json`](outputs/benchmark_m1/benchmark_summary.json)
- **Milestones & Honest Project State:** [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) (Milestones M1–M5, sidecar/texture relinking table)
- **Licensing, Source & Ownership Status:** [`docs/LICENSING.md`](docs/LICENSING.md) (Apache 2.0 public status, code vs. sample-fixture provenance, third-party dependencies)
- **Deliverable Checksums & Sidecars:** [`outputs/creature_dwarf/artifact_manifest.json`](outputs/creature_dwarf/artifact_manifest.json)
- **Khronos glTF-Validator Report:** [`outputs/creature_dwarf/gltf_validation_report.json`](outputs/creature_dwarf/gltf_validation_report.json)
- **Multi-Format QA Verification Report:** [`outputs/creature_dwarf/verification_report.json`](outputs/creature_dwarf/verification_report.json)

---

---

## 📂 Project Directory Structure

```
Leocherd-Project/
├── main.py                          # Primary CLI entrypoint (reconstruct, import-kaggle, etc.)
├── iris/                            # Core engine package
│   ├── api/                         # FastAPI REST microservice & endpoints
│   ├── compute/                     # Local CPU, GPU, and Kaggle compute abstractions
│   ├── core/                        # Pipeline context, configuration, logging, exceptions
│   ├── export/                      # glTF 2.0, BVH, Blender, and Unity exporters
│   ├── models/                      # Kinematic trackers, ONNX BlazePose, Kaggle adapters
│   ├── morphology/                  # Morphology classifier (Human, Quadruped, Avian, etc.)
│   ├── motion/                      # Savitzky-Golay filtering, Slerp, foot-locking
│   ├── pose/                        # 3D PoseFrame data structures & confidence estimators
│   ├── retargeting/                 # Cross-morphology motion retargeting & curve generation
│   ├── rigging/                     # Skeleton DAG, DQS Skinning, IK Solvers, Proxy Mesh
│   ├── video/                       # Ingestion, validation, frame sampling, metadata
│   └── vision/                      # YOLO object detection & tracking
├── experiments/
│   └── kaggle/                      # Production Kaggle GPU inference notebook (.ipynb)
├── scripts/                         # Strict glTF & Blender verification scripts
├── tests/
│   ├── fixtures/                    # Procedural skeletons, synthetic meshes, trajectories
│   ├── unit/                        # 130 Unit test modules
│   └── e2e/                         # 247 Multi-tier end-to-end integration tests
├── pyproject.toml                   # Project metadata and build requirements
└── requirements.txt                 # Pinned dependencies
```

---

## 📄 License

This project is licensed under the **Apache License 2.0** - see the [LICENSE](LICENSE) and [docs/LICENSING.md](docs/LICENSING.md) files for details.
All rights reserved by **Team Leocherd**.