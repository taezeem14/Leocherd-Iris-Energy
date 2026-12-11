# Real-Video Learned Creature Pose & Multi-View 3D Validation Report

**Date:** 2026-12-11  
**Kaggle GPU Kernel:** [`mtaezeemtariqmatta/leocherd-iris-creature-pose-gpu`](https://www.kaggle.com/code/mtaezeemtariqmatta/leocherd-iris-creature-pose-gpu) (v3, `KernelWorkerStatus.COMPLETE`)  
**Consolidated Kaggle Metrics:** [`outputs/kaggle_learned_pose/artifacts/kaggle_experiment_metrics.json`](../outputs/kaggle_learned_pose/artifacts/kaggle_experiment_metrics.json)  
**End-to-End Blender/glTF/FBX Report:** [`outputs/real_creature_validation/real_creature_validation_report.json`](../outputs/real_creature_validation/real_creature_validation_report.json)  
**Real Video Provenance:** [`data/real_creatures/PROVENANCE.md`](../data/real_creatures/PROVENANCE.md)

---

## 1. Honest Morphology Support Summary (Real-Video Gated)

Following the requirement that each body plan is marked `SUPPORTED` **only after passing held-out real-video validation**, current real-footage support is classified below:

| Morphology | Real-Video Validation Verdict | Learned Model / Specialist Used | What Actually Passed | Remaining Gaps / Synthetic & Prior Dependencies |
| :--- | :---: | :--- | :--- | :--- |
| **Human** (`19J / 18B`) | **SUPPORTED** | BlazePose ONNX + `StudioHeroRig` | M1/M2/M3 real CC BY clips, Blender/Unity/glTF `0/0` | Independent optical mocap ground truth & high-occlusion stress recovery |
| **Quadruped (Cow)** (`24J / 23B`) | **SUPPORTED** | DeepLabCut `superanimal_quadruped` (`hrnet_w32`) + AP-10K ResNet-50 fine-tune | Held-out AP-10K (`PCK@0.10 = 0.8025` fine-tuned / `0.7247` DLC zero-shot), real front/side/occluded cows, Blender cow mesh+rig deformation (`0/0` glTF) | Front-facing far-side hind legs & tail remain monocularly occluded/inferred; dense herd/fence occlusion drops tracking at `f74` |
| **Avian** (`22J / 21B`) | **PARTIAL** | DeepLabCut `superanimal_bird` (`resnet_50`) | Real soaring raptor (`real_avian_kite.mp4`) tracked head/neck/spine (`mean_conf = 0.6034`, `100%` det rate) + Blender wing flap | Fast-flapping outstretched wingtips intermittently collapse (`temporal_jitter = 23.94%`), single real raptor clip only |
| **Serpentine** (`12J / 11B`) | **PARTIAL** | Contrastive `CLIPSeg` (`"snake"` vs `"rock and stone"`) + `RAFT-Small` flow | Clean spine segmentation on rock (`mean_peak_prob = 0.8218`, temporal IoU `0.5849`, `100%` det rate), `11/12` vertebrae articulate in Blender | Lacks supervised 2D snake landmark detector; mask length fluctuates (`CV = 31.8%`) when coiled; vertical wave height uses sinusoidal prior |
| **Aquatic** (`14J / 13B`) | **PARTIAL (Experimental)** | Contrastive `CLIPSeg` (`"shark"` vs `"coral reef water surface"`) + `RAFT-Small` flow | Initial frames lock shark body (`mean_peak_prob = 0.7032`), swimming rig exports clean in Blender | Drops confidence over mottled coral (`40%` det rate `>=0.2`, `0.1626` mean conf, temporal IoU `0.1963`); tail oscillation refined procedurally |
| **Insect (Hexapod)** (`24J / 23B`) | **EXPERIMENTAL / UNSUPPORTED for fine legs** | Contrastive `CLIPSeg` + `RAFT-Small` | Stag beetle thorax tracks cleanly on bark (`0.9174` peak prob, IoU `0.8547`, axis CV `6.7%`) | Blurry weevil fails raw tracking (`4%` det rate, `0.0672` mean conf); 6 articulated leg joints still driven by tripod gait prior rather than true tarsus keypoints |
| **Radial / Tentacular** | **SYNTHETIC-ONLY** | Morphological contour peak tracker | Verified on synthetic 5-arm footage (`verify_all_creatures.py`) | No held-out real octopus/jellyfish benchmark run yet |

---

## 2. Reproducible Kaggle GPU Environment & Provenance

- **Environment (`env_versions.json`):** Tesla T4 (`14.56 GB` VRAM), Driver `580.178.04`, CUDA `13.0`, Python `3.13.16`, PyTorch `2.11.0+cu130`, TorchVision `0.26.0+cu130`, `deeplabcut==3.0.3`, `dlclibrary==0.0.12`, `transformers==5.20.2`, `opencv-python-headless==4.14.0`, `scipy==1.16.3`.
- **Datasets Attached (Strict Disjoint Splits):**
  1. `mtaezeemtariqmatta/iris-real-creature-validation-videos` (CC-BY-SA-4.0 bundle of 8 trimmed 15 FPS `.mp4` Wikimedia CC0/CC BY/CC BY-SA clips in `data/real_creatures/`).
  2. `imllti/ap-10k` (`CC-BY-SA-4.0`): `9,122` train / `1,272` val / `2,634` test total annotations (`228` cow train, `31` cow val, `64` cow test, plus `208` buffalo and `268` bison train annotations). Verified zero image-ID overlap across train/val/test.
  3. `African-Robotics-Unit/AcinoSet`: Calibrated multi-camera scene (`4_cam_scene_static_sba.json`) + synchronized DeepLabCut detections (`Ex1Cam3EncSyncDLC...csv` & `Ex1Cam4EncSyncDLC...csv`).
- **Fine-Tuned Checkpoint Artifact:** `artifacts/checkpoints/ap10k_cow_resnet50_best.pt` (`130.01 MB`, excluded from git via `.gitignore` due to GitHub 100 MB limit; SHA-256 `378a8bb88614c4400bc3f6d8325d7e5fd1884fc84b144070a86e66d718a6bce6`, reproducible via Kaggle kernel push or `kaggle kernels output`).

### Reproduction Commands
```powershell
# Re-generate & execute Kaggle GPU experiment (requires Kaggle API token in ~/.kaggle/access_token)
python experiments/kaggle/learned_creature_pose/build_notebook.py
Push-Location experiments/kaggle/learned_creature_pose; kaggle kernels push -p .; Pop-Location
kaggle kernels output mtaezeemtariqmatta/leocherd-iris-creature-pose-gpu -p outputs/kaggle_learned_pose

# Run held-out real-creature Blender/glTF/FBX validation locally using Kaggle learned poses
python scripts/validate_real_creatures.py --kaggle-artifacts outputs/kaggle_learned_pose/artifacts --output-dir outputs/real_creature_validation

# Standalone single-clip CLI using any exported learned pose JSON
python main.py reconstruct data/real_creatures/real_cow_front.mp4 --morphology quadruped --pose-json outputs/kaggle_learned_pose/artifacts/learned_poses/dlc_superanimal_real_cow_front.json
```

---

## 3. Quadruped (Cow) Results: Pretrained SuperAnimal vs. AP-10K Fine-Tuning

### 3.1 Held-Out AP-10K Cow Test Set (`n = 63` test cows, zero training/val overlap)

| Model | Scope Evaluated | Detector Recall | `PCK@0.05` | `PCK@0.10` | Notable Per-Keypoint Performance (`@0.10`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **ResNet-50 Untrained Head** | 17 AP-10K keypoints | GT boxes | `0.0123` | `0.0536` | Random baseline (`left_eye 0.15`, `paws 0.00`) |
| **Stage 1: All AP-10K Mammals** (6 epochs) | 17 AP-10K keypoints | GT boxes | `0.0750` | `0.1761` | Face anchors converge fast (`left_eye 0.70`, `nose 0.60`), paws lag (`0.03`) |
| **DLC `superanimal_quadruped`** (`hrnet_w32`) | 15 shared DLC↔AP-10K keypoints (`574` obs) | `0.9841` | **`0.6254`** | `0.7247` | Strong knees/hips (`left_hip 0.9167`, `left_knee 0.9062`), weak `neck` (`0.2931`) from anatomical offset |
| **Stage 2: Fine-Tuned Bovid/Cow ResNet-50** (18 epochs) | **17 AP-10K keypoints** / 15 shared | GT boxes | `0.5161` / `0.5157` | **`0.8025` / `0.7962`** | `left_eye 0.9348`, `left_hip 0.9167`, `nose 0.8871`, `root_of_tail 0.8824`, `neck` rises to `0.5517` |

**Takeaway:** Fine-tuning strictly on AP-10K `train` bovids raised overall `PCK@0.10` on the shared 15 keypoints by **+7.15 percentage points** over zero-shot DeepLabCut (`0.7962` vs. `0.7247`), largely by resolving dataset-specific neck/paw schema definitions, whereas pretrained DeepLabCut HRNet-W32 retains stronger tight pixel localization at `PCK@0.05` (`0.6254` vs. `0.5157`).

### 3.2 Held-Out Real Cow Videos (Front, Side, and Fence-Post Occlusion)

| Real Clip | View / Condition | Model | Det Rate | Mean Conf | `>=0.2` / `>=0.5` | Jitter (`% bbox`) | Manual Check & Occlusion Findings |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `real_cow_front.mp4` (`63f`, CC BY 2.0) | Oblique-front approach, right turn | **DLC SuperAnimal** | `1.00` | `0.5882` | `87.8% / 62.2%` | `2.55%` | Front legs, knees, eyes, muzzle accurately tracked (`nose 0.91`); **`tail_end` drops (`0.354`, `11.1% >= 0.5`)** |
| `real_cow_front.mp4` (`63f`) | Same clip | **AP-10K Fine-Tune** | `1.00` | `0.4459` | `96.1% / 32.6%` | `2.16%` | Locks facial triangle, forelegs & visible side hind legs; crossed far-side hind limb partially occluded |
| `real_cow_side.mp4` (`75f`, CC BY 2.0) | Full lateral grazing | **DLC SuperAnimal** | `1.00` | **`0.6264`** | `91.5% / 69.2%` | `3.29%` | Cleanest side skeleton (`back_right_paw 0.947`); brief tail/hind cross swap at `f74` |
| `real_cow_side.mp4` (`75f`) | Same clip | **AP-10K Fine-Tune** | `1.00` | `0.4569` | `94.0% / 37.9%` | `2.02%` | Tracks legs & grazing head cleanly; shoulders occasionally dip in dark coat patch |
| `real_cow_occluded.mp4` (`75f`, CC BY-SA 3.0) | Grazing past dark fence post + background herd | **DLC SuperAnimal** | `1.00` | `0.5914` | `87.6% / 67.4%` | `2.85%` | Tracks `f0–f37` (`35–36/39` visible) while ignoring background cows; **drops to `18/39` (`conf=0.31`) at `f74` behind post** (`tail_end 0.131`) |
| `real_cow_occluded.mp4` (`75f`) | Same clip | **AP-10K Fine-Tune** | `1.00` | `0.3256` | `77.3% / 12.6%` | `2.68%` | Degrades to `10–11/17` confident points by `f37–f74` when shoulder/hind legs overlap fence post |

**Front-Facing Far-Side Joint Inference Rule (`LearnedCreaturePoseLifter`):**  
Because monocular oblique/front views hide or compress the far hindquarters behind the ribcage, Iris explicitly tags `Pelvis`, `BackLeft_*`, `BackRight_*`, and `Tail_*` as `OCCLUDED_INFERRED_FROM_GAIT_AND_SYMMETRY` in `creature_tracking_report.json` whenever spine pixel span collapses and far-side confidence drops, driving hidden hind legs with anti-phase diagonal gait coupling while driving observable front legs, neck, and head directly from learned 2D keypoints.

---

## 4. Non-Quadruped Learned Specialist Evaluation (Real Videos)

| Real Clip | Body Plan | Specialist Pipeline | Det Rate | Mean Conf | Mask Peak Prob / Temporal IoU | Axis Length CV | Honest Tracking Failure / Limitation |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `real_avian_kite.mp4` (`75f`, CC BY-SA 2.0) | Avian | **DLC `superanimal_bird` (`resnet_50`)** | `1.00` | `0.6034` | N/A | `23.94%` jitter | Accurately pins head/beak/body/tail across clip; wide flapping wingtips drop or collapse on `f0` & `f74` |
| `real_serpentine_garter.mp4` (`75f`, CC BY 2.0) | Serpentine | **CLIPSeg** (`"snake"` − `"rock"`) + **RAFT** | `1.00` | `0.5033` | `0.8218` / `0.5849` | `31.80%` | Initial naive prompt segmented the rock; contrastive prompting cleanly locked onto the garter snake (`f0/f37/f74`) |
| `real_insect_beetle.mp4` (`75f`, CC BY-SA 2.0) | Insect | **CLIPSeg** (`"stag beetle"` − `"bark"`) + **RAFT** | `1.00` | `0.4814` | `0.9174` / `0.8547` | `6.70%` | Carapace & mandibles lock cleanly on noisy bark; thin 6 leg tarsi fall below segmentation resolution (`tripod prior` used in Blender) |
| `real_insect_weevil.mp4` (`75f`, CC0) | Insect | **CLIPSeg** (`"beetle"` − `"floor"`) + **RAFT** | **`0.04`** | **`0.0672`** | `0.1844` / `0.2199` | `37.85%` | **Tracking Failure:** Small blurred dark weevil vs. specular dotted mat yields weak CLIPSeg confidence; flags `background_spill_warning` |
| `real_aquatic_shark.mp4` (`75f`, CC BY-SA 3.0) | Aquatic | **CLIPSeg** (`"shark"` − `"coral"`) + **RAFT** | **`0.40`** | **`0.1626`** | `0.7032` / `0.1963` | `42.71%` | **Intermittent Failure:** `f0` segments full shark (`14/14`), but mottled coral & surface glare cause low IoU at `f37/f74` (`24.3 px` optical flow camera shake) |

---

## 5. Monocular 2D vs. Calibrated Multi-View 3D Separation (`AcinoSet`)

1. **Monocular Video Claims (Strict 2D Separation):** Every `.json` file under `artifacts/learned_poses/` records `"coordinate_space": "2D image pixels (depth NOT directly observed unless multi-view calibrated)"`, and `LearnedCreaturePoseLifter` sets `coordinate_separation.depth_ground_truth_verified = False`, `multi_view_required_for_metric_3d = True`. Depth (`Z`) in Blender reconstructions for monocular clips is **projected/inferred** from bounding-box scale changes and anatomical thickness priors.
2. **Calibrated Multi-View 3D Validation (`artifacts/multiview_3d/acinoset_multiview_3d.json`):**
   - Triangulated synchronized DeepLabCut 2D detections (`likelihood >= 0.85`) across 2 calibrated cameras (`4_cam_scene_static_sba.json`, `fisheye` model, `1920×1080`) over `200` frames (`2,765` joint observations).
   - **Mean 2D reprojection error:** **`0.979 px`** (**median `0.882 px`**).
   - **3D rigid bone-length consistency (CV):** `knee2->ankle2` `3.44%`, `hip2->knee2` `4.20%`, `hip1->knee1` `6.57%`, `forehead->chin` `7.48%`, `knee1->ankle1` `9.18%`, `shoulder2->elbow2` `8.87%` (mean across 9 limb segments `11.69%`, higher variance on rapid wrist swing `24.7–25.4%`).

![AcinoSet Multi-View 3D Summary](../outputs/kaggle_learned_pose/artifacts/labeled_previews/acinoset_multiview_3d_summary.png)

---

## 6. Visual Inspection Evidence (Kaggle Labeled Frames & Blender 4.2.3 Renders)

### Kaggle Labeled Pose Previews (Direct 2D Predictions)
- **Cow Front (`DLC SuperAnimal` vs `AP-10K`):** [`dlc_superanimal_quadruped_real_cow_front_contact.png`](../outputs/kaggle_learned_pose/artifacts/labeled_previews/dlc_superanimal_quadruped_real_cow_front_contact.png) | [`ap10k_finetuned_real_cow_front_contact.png`](../outputs/kaggle_learned_pose/artifacts/labeled_previews/ap10k_finetuned_real_cow_front_contact.png)
- **Cow Side & Occlusion Stress:** [`dlc_superanimal_quadruped_real_cow_side_contact.png`](../outputs/kaggle_learned_pose/artifacts/labeled_previews/dlc_superanimal_quadruped_real_cow_side_contact.png) | [`dlc_superanimal_quadruped_real_cow_occluded_contact.png`](../outputs/kaggle_learned_pose/artifacts/labeled_previews/dlc_superanimal_quadruped_real_cow_occluded_contact.png)
- **Avian, Serpentine, Insect, Aquatic Specialists:** [`dlc_superanimal_bird_real_avian_kite_contact.png`](../outputs/kaggle_learned_pose/artifacts/labeled_previews/dlc_superanimal_bird_real_avian_kite_contact.png) | [`specialist_real_serpentine_garter_contact.png`](../outputs/kaggle_learned_pose/artifacts/labeled_previews/specialist_real_serpentine_garter_contact.png) | [`specialist_real_insect_beetle_contact.png`](../outputs/kaggle_learned_pose/artifacts/labeled_previews/specialist_real_insect_beetle_contact.png) | [`specialist_real_insect_weevil_contact.png`](../outputs/kaggle_learned_pose/artifacts/labeled_previews/specialist_real_insect_weevil_contact.png) | [`specialist_real_aquatic_shark_contact.png`](../outputs/kaggle_learned_pose/artifacts/labeled_previews/specialist_real_aquatic_shark_contact.png)

### End-to-End Blender 4.2.3 Skinned Mesh & Armature Validations (All 9 Passed Khronos `0/0` & FBX Audits)
![Real Creature Master Collage](../outputs/real_creature_validation/real_creature_master_collage.png)

| Case ID | Morphology | Rotating Joints (`>1°`) | Middle / Late Vertex Disp. | Khronos glTF (`err/warn`) | FBX / Blender Audit |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `01_cow_front_dlc` | `quadruped` (`24J/23B`) | `15` | `0.0718 m` / `0.1080 m` | `0 / 0` | **PASS** |
| `02_cow_front_ap10k` | `quadruped` (`24J/23B`) | `18` | `0.0781 m` / `0.5362 m` | `0 / 0` | **PASS** |
| `03_cow_side_dlc` | `quadruped` (`24J/23B`) | `17` | `0.1590 m` / `0.2500 m` | `0 / 0` | **PASS** |
| `04_cow_occluded_dlc` | `quadruped` (`24J/23B`) | `16` | `0.1546 m` / `0.4877 m` | `0 / 0` | **PASS** |
| `05_avian_kite_dlc` | `avian` (`22J/21B`) | `7` | `2.1915 m` / `0.7700 m` | `0 / 0` | **PASS** |
| `06_serpentine_garter` | `serpentine` (`12J/11B`) | `11` | `1.9203 m` / `2.0530 m` | `0 / 0` | **PASS** |
| `07_insect_weevil` | `insect` (`24J/23B`) | `15` | `0.0123 m` / `0.0196 m` | `0 / 0` | **PASS** *(prior fallback; raw track failed)* |
| `08_insect_beetle_clutter` | `insect` (`24J/23B`) | `13` | `0.2030 m` / `0.2231 m` | `0 / 0` | **PASS** *(thorax tracked; tripod leg prior)* |
| `09_aquatic_shark` | `aquatic` (`14J/13B`) | `7` | `0.9093 m` / `0.8178 m` | `0 / 0` | **PASS** *(intermittent mid/late track)* |
