"""
Model registry declaring supported neural checkpoints, versions, licenses, and SHA-256 checksums.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class ModelMetadata:
    name: str
    version: str
    source_url: str
    license: str
    size_mb: float
    sha256: Optional[str]
    input_shape: List[int]  # e.g. [1, 3, 256, 256]
    output_type: str        # e.g. "33_landmarks_3d"
    supported_morphologies: List[str]
    hardware_recommendation: str
    description: str


MODEL_REGISTRY: Dict[str, ModelMetadata] = {
    "blazepose-mediapipe-onnx": ModelMetadata(
        name="blazepose-mediapipe-onnx",
        version="2023mar",
        source_url="https://huggingface.co/opencv/pose_estimation_mediapipe/resolve/main/pose_estimation_mediapipe_2023mar.onnx",
        license="Apache-2.0",
        size_mb=5.3,
        sha256="9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f",
        input_shape=[1, 3, 256, 256],
        output_type="33_landmarks_3d",
        supported_morphologies=["human", "biped"],
        hardware_recommendation="CPU_LIGHTWEIGHT or CUDA_GPU",
        description="Official OpenCV Zoo MediaPipe BlazePose 3D full-body pose landmark detector.",
    ),
    "yolox-coco-detector-onnx": ModelMetadata(
        name="yolox-coco-detector-onnx",
        version="2022nov",
        source_url="https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx",
        license="Apache-2.0",
        size_mb=34.2,
        sha256="c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
        input_shape=[1, 3, 640, 640],
        output_type="coco80_bboxes",
        supported_morphologies=["quadruped", "avian", "human"],
        hardware_recommendation="CPU_LIGHTWEIGHT or CUDA_GPU",
        description="Official OpenCV Zoo YOLOX-s COCO-80 object detector (cow, horse, sheep, dog, cat, bird, person).",
    ),
    "ap10k-cow-resnet50-onnx": ModelMetadata(
        name="ap10k-cow-resnet50-onnx",
        version="1.0.0-int8",
        source_url="https://github.com/taezeem14/Leocherd-Iris-Energy/releases/download/v1.0.0-models/ap10k_cow_resnet50_v1_int8.onnx",
        license="Apache-2.0 (fine-tuned on CC-BY-SA-4.0 AP-10K)",
        size_mb=62.6,
        sha256="64ef6477221b0cef5b0c4a1072260b51074b46da72a975291fda35e9dc540668",
        input_shape=[1, 3, 256, 256],
        output_type="17_ap10k_heatmaps_2d",
        supported_morphologies=["quadruped"],
        hardware_recommendation="CPU_LIGHTWEIGHT or CUDA_GPU (ONNX Runtime)",
        description=(
            "AP-10K fine-tuned ResNet-50 17-keypoint quadruped/cow pose estimator "
            "(INT8 ONNX; AP-10K held-out cow test PCK@0.10 = 0.8009, PCK@0.05 = 0.5222)."
        ),
    ),
    "avian-bird-resnet50-onnx": ModelMetadata(
        name="avian-bird-resnet50-onnx",
        version="2.0.0-int8",
        source_url="https://github.com/taezeem14/Leocherd-Iris-Energy/releases/download/v1.1.0-models/avian_bird_resnet50_v1_int8.onnx",
        license="RESEARCH_BENCHMARK_ONLY (CUB-200-2011 non-commercial; commercial retrain requires 200-300+ licensed chicken frames w/ legs & wingtips)",
        size_mb=62.6,
        sha256="4a7c6d28b39f4e77fcd89dac948e195172643d39ef9df5e566e39775d2fb9940",
        input_shape=[1, 3, 256, 256],
        output_type="15_cub200_heatmaps_2d",
        supported_morphologies=["avian"],
        hardware_recommendation="CPU_LIGHTWEIGHT or CUDA_GPU (ONNX Runtime)",
        description=(
            "CUB-200-2011 fine-tuned ResNet-50 15-keypoint avian pose estimator (INT8 ONNX v2; "
            "held-out test n=400 PCK@0.10 = 0.9789, PCK@0.05 = 0.8976, NME = 0.0285, LR ID = 0.9225; "
            "RESEARCH_BENCHMARK_ONLY — no wingtips/toes in CUB-200)."
        ),
    ),
    "geometric-kinematic-tracker": ModelMetadata(
        name="geometric-kinematic-tracker",
        version="1.0",
        source_url="builtin",
        license="Apache-2.0",
        size_mb=0.0,
        sha256=None,
        input_shape=[1, 3, 256, 256],
        output_type="kinematic_3d_landmarks",
        supported_morphologies=["human", "biped", "quadruped", "serpentine", "tentacular", "custom"],
        hardware_recommendation="CPU_LIGHTWEIGHT (offline fallback, zero downloads)",
        description="Offline biological kinematic model enforcing physiological bone length and joint angle constraints.",
    ),
}
