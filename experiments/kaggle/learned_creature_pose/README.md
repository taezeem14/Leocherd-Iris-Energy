# Kaggle GPU Experiment: Learned Creature Pose & Real-Video Validation

Reproducible GPU workflow evaluating learned creature pose estimation models on held-out AP-10K cow test data, held-out Wikimedia real creature videos, and calibrated multi-view 3D stereo validation (`AcinoSet`).

## Datasets Attached to Kernel
1. `mtaezeemtariqmatta/iris-real-creature-validation-videos` (CC-BY-SA-4.0 / CC0 / CC BY 2.0 real clips curated in `data/real_creatures/`)
2. `imllti/ap-10k` (CC-BY-SA-4.0 AP-10K Mammal Pose Benchmark)

## Exact Reproduction Commands
```powershell
# 1. Authenticate Kaggle CLI via ~/.kaggle/access_token or KAGGLE_API_TOKEN (never commit tokens)
kaggle datasets status mtaezeemtariqmatta/iris-real-creature-validation-videos

# 2. Build notebook from Python generator (optional if unmodified)
python experiments/kaggle/learned_creature_pose/build_notebook.py

# 3. Push & execute on Kaggle GPU
Push-Location experiments/kaggle/learned_creature_pose
kaggle kernels push -p .
Pop-Location

# 4. Poll status & pull artifacts once complete
kaggle kernels status mtaezeemtariqmatta/leocherd-iris-creature-pose-gpu
kaggle kernels output mtaezeemtariqmatta/leocherd-iris-creature-pose-gpu -p outputs/kaggle_learned_pose
```

## Outputs Saved Under `/kaggle/working/artifacts/`
- `kaggle_experiment_metrics.json`: Full quantitative benchmark results (AP-10K PCK@0.05/0.10, per-clip tracking metrics, AcinoSet stereo 3D validation)
- `checkpoints/ap10k_cow_resnet50_best.pt`: Fine-tuned AP-10K ResNet-50 17-keypoint cow pose checkpoint
- `learned_poses/*.json`: Per-frame 2D learned keypoints, confidences, and bounding boxes wired into Iris Energy (`--pose-json`)
- `labeled_previews/*.png`, `*.mp4`: Visual keypoint overlay previews & Early/Middle/Late contact sheets
- `multiview_3d/acinoset_multiview_3d.json`: Calibrated 2-view 3D triangulation report
- `logs/env_versions.json`: Recorded GPU hardware, CUDA, Python, PyTorch, and DeepLabCut package versions
