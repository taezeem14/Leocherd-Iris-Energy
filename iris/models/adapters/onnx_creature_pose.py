"""
Integrated Local ONNX Runtime Creature Pose Estimator (`iris.models.adapters.onnx_creature_pose`).

Allows customers to pass a raw MP4 directly into `python main.py reconstruct video.mp4 --morphology quadruped`
without manually running Kaggle notebooks or supplying `--pose-json`.

Pipeline (runs locally on CPU via `onnxruntime`, or CUDA if available):
  1. `ONNXYoloXDetector` (`opencv/object_detection_yolox`, Apache-2.0): detects animal
     bounding boxes (COCO classes: cow, horse, sheep, dog, cat, elephant, bear, zebra, giraffe, bird)
     with temporal IoU/EMA smoothing to bridge brief occlusions.
  2. `ONNXQuadrupedPoseEstimator` (`ap10k-cow-resnet50-onnx`, fine-tuned AP-10K ResNet-50 17-kpt):
     extracts 256x256 affine animal crops, runs 17-keypoint heatmap inference in ONNX Runtime,
     decodes sub-pixel 2D coordinates & confidences, and lifts directly onto the 24-joint
     `QuadrupedMorphology` skeleton via `LearnedCreaturePoseLifter` with explicit 2D vs. 3D
     and far-side occlusion tagging.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from iris.core.exceptions import ModelLoadError
from iris.core.logging import get_logger
from iris.models.downloads import ModelDownloader
from iris.models.registry import MODEL_REGISTRY
from iris.pose.base import PoseFrame
from iris.pose.learned_pose import LearnedCreaturePoseLifter
from iris.rigging.skeleton import Skeleton

logger = get_logger("iris.models.adapters.onnx_creature_pose")

COCO80_CLASSES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)

QUADRUPED_COCO_IDS = {15, 16, 17, 18, 19, 20, 21, 22, 23}
AVIAN_COCO_IDS = {14}

AP10K_KEYPOINT_NAMES: List[str] = [
    "left_eye", "right_eye", "nose", "neck", "root_of_tail",
    "left_shoulder", "left_elbow", "left_front_paw",
    "right_shoulder", "right_elbow", "right_front_paw",
    "left_hip", "left_knee", "left_back_paw",
    "right_hip", "right_knee", "right_back_paw",
]

AP10K_SKELETON_EDGES: List[List[int]] = [
    [0, 1], [0, 2], [1, 2], [2, 3], [3, 4],
    [3, 5], [5, 6], [6, 7],
    [3, 8], [8, 9], [9, 10],
    [4, 11], [11, 12], [12, 13],
    [4, 14], [14, 15], [15, 16],
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _select_ort_providers() -> List[str]:
    import onnxruntime as ort

    available = ort.get_available_providers()
    providers: List[str] = []
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


class ONNXYoloXDetector:
    """Apache-2.0 OpenCV Zoo YOLOX-s ONNX Runtime detector for COCO animals."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        conf_threshold: float = 0.35,
        nms_threshold: float = 0.50,
    ) -> None:
        import onnxruntime as ort

        if model_path is None:
            downloader = ModelDownloader()
            model_path = downloader.ensure_model("yolox-coco-detector-onnx")
        if model_path == Path("builtin") or not Path(model_path).exists():
            raise ModelLoadError("YOLOX ONNX detector unavailable; run `python main.py models download`.")

        self.model_path = Path(model_path)
        self.conf_threshold = float(conf_threshold)
        self.nms_threshold = float(nms_threshold)
        self.input_size = (640, 640)
        self.strides = (8, 16, 32)
        self.providers = _select_ort_providers()
        self.session = ort.InferenceSession(str(self.model_path), providers=self.providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self._grids, self._expanded_strides = self._build_anchors()
        logger.info(f"Loaded YOLOX ONNX detector from {self.model_path} (providers={self.providers})")

    def _build_anchors(self) -> Tuple[np.ndarray, np.ndarray]:
        grids = []
        exp_strides = []
        for stride in self.strides:
            hsize = self.input_size[0] // stride
            wsize = self.input_size[1] // stride
            xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
            grid = np.stack((xv, yv), axis=2).reshape(1, -1, 2).astype(np.float32)
            grids.append(grid)
            exp_strides.append(np.full((1, grid.shape[1], 1), float(stride), dtype=np.float32))
        return np.concatenate(grids, axis=1), np.concatenate(exp_strides, axis=1)

    def _letterbox(self, rgb_frame: np.ndarray) -> Tuple[np.ndarray, float]:
        th, tw = self.input_size
        h, w = rgb_frame.shape[:2]
        ratio = min(th / max(h, 1), tw / max(w, 1))
        nh, nw = int(h * ratio), int(w * ratio)
        resized = cv2.resize(rgb_frame, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        padded = np.full((th, tw, 3), 114.0, dtype=np.float32)
        padded[:nh, :nw] = resized
        blob = np.transpose(padded, (2, 0, 1))[np.newaxis, :, :, :]
        return blob, float(ratio)

    def detect(
        self,
        rgb_frame: np.ndarray,
        allowed_class_ids: Optional[set[int]] = None,
    ) -> List[Dict[str, Any]]:
        """Runs YOLOX on an RGB image and returns sorted detections `[x1, y1, x2, y2, score, class_id, label]`."""
        h, w = rgb_frame.shape[:2]
        blob, ratio = self._letterbox(rgb_frame)
        raw = self.session.run([self.output_name], {self.input_name: blob})[0]
        dets = raw[0].copy()

        dets[:, :2] = (dets[:, :2] + self._grids[0]) * self._expanded_strides[0]
        dets[:, 2:4] = np.exp(dets[:, 2:4]) * self._expanded_strides[0]

        boxes_xyxy = np.empty_like(dets[:, :4])
        boxes_xyxy[:, 0] = dets[:, 0] - dets[:, 2] * 0.5
        boxes_xyxy[:, 1] = dets[:, 1] - dets[:, 3] * 0.5
        boxes_xyxy[:, 2] = dets[:, 0] + dets[:, 2] * 0.5
        boxes_xyxy[:, 3] = dets[:, 1] + dets[:, 3] * 0.5

        scores = dets[:, 4:5] * dets[:, 5:]
        max_scores = np.amax(scores, axis=1)
        class_ids = np.argmax(scores, axis=1)

        mask = max_scores >= self.conf_threshold
        if allowed_class_ids is not None:
            cls_mask = np.isin(class_ids, list(allowed_class_ids))
            mask = mask & cls_mask
        if not np.any(mask):
            return []

        cand_boxes = boxes_xyxy[mask]
        cand_scores = max_scores[mask]
        cand_classes = class_ids[mask]

        # cv2.dnn.NMSBoxesBatched expects [x, y, w, h] or xyxy; convert to xywh cleanly
        xywh = np.stack([
            cand_boxes[:, 0],
            cand_boxes[:, 1],
            np.maximum(1.0, cand_boxes[:, 2] - cand_boxes[:, 0]),
            np.maximum(1.0, cand_boxes[:, 3] - cand_boxes[:, 1]),
        ], axis=1)
        keep = cv2.dnn.NMSBoxesBatched(
            xywh.tolist(),
            cand_scores.tolist(),
            cand_classes.tolist(),
            self.conf_threshold,
            self.nms_threshold,
        )
        if len(keep) == 0:
            return []

        results: List[Dict[str, Any]] = []
        for idx in np.asarray(keep).reshape(-1):
            b = cand_boxes[idx] / ratio
            x1 = float(np.clip(b[0], 0.0, w - 1))
            y1 = float(np.clip(b[1], 0.0, h - 1))
            x2 = float(np.clip(b[2], x1 + 1.0, w))
            y2 = float(np.clip(b[3], y1 + 1.0, h))
            cid = int(cand_classes[idx])
            results.append({
                "bbox_xyxy": [x1, y1, x2, y2],
                "score": float(cand_scores[idx]),
                "class_id": cid,
                "label": COCO80_CLASSES[cid] if 0 <= cid < len(COCO80_CLASSES) else str(cid),
            })
        results.sort(key=lambda d: (d["score"] * max(1.0, (d["bbox_xyxy"][2] - d["bbox_xyxy"][0]) * (d["bbox_xyxy"][3] - d["bbox_xyxy"][1]))), reverse=True)
        return results


def _affine_crop_matrix(center: np.ndarray, side: float, output_size: int = 256) -> np.ndarray:
    src = np.array([
        center,
        center + np.array([0.5 * side, 0.0], dtype=np.float32),
        center + np.array([0.0, 0.5 * side], dtype=np.float32),
    ], dtype=np.float32)
    dst_c = np.array([0.5 * output_size, 0.5 * output_size], dtype=np.float32)
    dst = np.array([
        dst_c,
        dst_c + np.array([0.5 * output_size, 0.0], dtype=np.float32),
        dst_c + np.array([0.0, 0.5 * output_size], dtype=np.float32),
    ], dtype=np.float32)
    return cv2.getAffineTransform(src, dst)


def _decode_heatmaps(hms: np.ndarray, inv_m: np.ndarray, input_size: int = 256) -> np.ndarray:
    k_cnt, h_hm, w_hm = hms.shape
    stride = float(input_size) / float(w_hm)
    out = np.zeros((k_cnt, 3), dtype=np.float32)
    for k in range(k_cnt):
        hm = hms[k]
        flat = int(np.argmax(hm))
        py, px = divmod(flat, w_hm)
        conf = float(np.clip(hm[py, px], 0.0, 1.0))
        dx = 0.25 * float(np.sign(hm[py, px + 1] - hm[py, px - 1])) if 1 <= px < w_hm - 1 else 0.0
        dy = 0.25 * float(np.sign(hm[py + 1, px] - hm[py - 1, px])) if 1 <= py < h_hm - 1 else 0.0
        x_in = (px + dx + 0.5) * stride
        y_in = (py + dy + 0.5) * stride
        orig = inv_m @ np.array([x_in, y_in, 1.0], dtype=np.float32)
        out[k] = [orig[0], orig[1], conf]
    return out


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / max(area_a + area_b - inter, 1e-6))


class ONNXQuadrupedPoseEstimator:
    """
    Integrated local ONNX quadruped pose estimator combining:
      - OpenCV Zoo YOLOX-s COCO animal detector (`yolox-coco-detector-onnx`)
      - AP-10K fine-tuned ResNet-50 17-keypoint pose model (`ap10k-cow-resnet50-onnx`)
      - `LearnedCreaturePoseLifter` for 24-joint quadruped skeleton lifting & occlusion tags.
    """

    def __init__(
        self,
        pose_model_path: Optional[Path] = None,
        detector_model_path: Optional[Path] = None,
    ) -> None:
        import onnxruntime as ort

        downloader = ModelDownloader()
        if pose_model_path is None:
            pose_model_path = downloader.ensure_model("ap10k-cow-resnet50-onnx")
        if pose_model_path == Path("builtin") or not Path(pose_model_path).exists():
            raise ModelLoadError(
                "AP-10K quadruped ONNX checkpoint unavailable. Run `python main.py models download` "
                "or verify network access to release weights."
            )

        self.pose_model_path = Path(pose_model_path)
        self.providers = _select_ort_providers()
        self.pose_session = ort.InferenceSession(str(self.pose_model_path), providers=self.providers)
        self.pose_in = self.pose_session.get_inputs()[0].name
        self.pose_out = self.pose_session.get_outputs()[0].name
        self.input_size = 256
        self.detector = ONNXYoloXDetector(model_path=detector_model_path, conf_threshold=0.30)
        self.lifter = LearnedCreaturePoseLifter()
        self.pose_meta = MODEL_REGISTRY.get("ap10k-cow-resnet50-onnx")
        self.det_meta = MODEL_REGISTRY.get("yolox-coco-detector-onnx")
        logger.info(
            f"Initialized ONNXQuadrupedPoseEstimator ({self.pose_model_path.name}, providers={self.providers})"
        )

    def estimate_video(
        self,
        frames: List[Tuple[np.ndarray, int, float]],
        clip_name: str = "input.mp4",
        fps: float = 15.0,
        save_pose_json: Optional[Path] = None,
    ) -> Tuple[List[PoseFrame], Skeleton, Dict[str, Any]]:
        """
        Runs end-to-end local ONNX detection + 17-kpt quadruped pose estimation
        across a video sequence `(rgb_image, frame_index, timestamp_sec)` and lifts
        directly to 3D `PoseFrame`s + `Skeleton` + honest tracking diagnostics.
        """
        if not frames:
            raise ValueError("Empty frame batch supplied to ONNXQuadrupedPoseEstimator.")

        h, w = frames[0][0].shape[:2]
        prev_box: Optional[List[float]] = None
        det_hits = 0
        detected_labels: Dict[str, int] = {}
        frames_payload: List[Dict[str, Any]] = []
        kpts_all = np.zeros((len(frames), len(AP10K_KEYPOINT_NAMES), 3), dtype=np.float32)

        for t, (rgb, f_idx, ts) in enumerate(frames):
            dets = self.detector.detect(rgb, allowed_class_ids=QUADRUPED_COCO_IDS)
            chosen_box: Optional[List[float]] = None
            chosen_label = "fallback"

            if dets:
                if prev_box is not None:
                    # Prefer detection consistent with tracked primary subject (avoids herd switching)
                    best_det = max(
                        dets,
                        key=lambda d: (0.65 * _bbox_iou(prev_box, d["bbox_xyxy"]) + 0.35 * d["score"]),
                    )
                else:
                    best_det = dets[0]
                chosen_box = best_det["bbox_xyxy"]
                chosen_label = best_det["label"]
                det_hits += 1
                detected_labels[chosen_label] = detected_labels.get(chosen_label, 0) + 1
                if prev_box is not None:
                    # Gentle EMA smoothing reduces crop jitter
                    chosen_box = [0.75 * c + 0.25 * p for c, p in zip(chosen_box, prev_box)]
                prev_box = chosen_box
            elif prev_box is not None:
                chosen_box = prev_box
            else:
                chosen_box = [0.10 * w, 0.10 * h, 0.90 * w, 0.90 * h]

            x1, y1, x2, y2 = chosen_box
            bw, bh = max(24.0, x2 - x1), max(24.0, y2 - y1)
            center = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float32)
            side = max(bw, bh) * 1.25
            mat = _affine_crop_matrix(center, side, self.input_size)
            patch = cv2.warpAffine(rgb, mat, (self.input_size, self.input_size), flags=cv2.INTER_LINEAR)
            x_in = ((patch.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
            hms = self.pose_session.run([self.pose_out], {self.pose_in: x_in})[0][0]
            kpts = _decode_heatmaps(hms, cv2.invertAffineTransform(mat), self.input_size)
            kpts_all[t] = kpts

            kp_dict: Dict[str, Dict[str, float]] = {}
            for k_i, k_name in enumerate(AP10K_KEYPOINT_NAMES):
                kx, ky, kc = float(kpts[k_i, 0]), float(kpts[k_i, 1]), float(kpts[k_i, 2])
                kp_dict[k_name] = {
                    "x_px": round(kx, 2),
                    "y_px": round(ky, 2),
                    "x_norm": round(kx / max(w, 1), 5),
                    "y_norm": round(ky / max(h, 1), 5),
                    "confidence": round(max(0.0, min(1.0, kc)), 4),
                }

            frames_payload.append({
                "frame_index": int(f_idx),
                "timestamp_sec": round(float(ts), 4),
                "bbox_xyxy": [round(float(v), 2) for v in chosen_box],
                "detector_label": chosen_label,
                "keypoints_2d": kp_dict,
            })

        # Compute 2D confidence, tracking gaps, and normalized temporal jitter
        confs = kpts_all[:, :, 2]
        valid = confs >= 0.20
        diag_ref = float(math.hypot(w, h))
        jitter_vals = []
        if len(frames) >= 3:
            accel = kpts_all[2:, :, :2] - 2.0 * kpts_all[1:-1, :, :2] + kpts_all[:-2, :, :2]
            v_tri = valid[2:] & valid[1:-1] & valid[:-2]
            if np.any(v_tri):
                jitter_vals = (np.linalg.norm(accel, axis=2) / max(diag_ref, 1.0))[v_tri].tolist()

        pose_doc: Dict[str, Any] = {
            "schema": "iris_learned_pose_2d_v1",
            "clip": clip_name,
            "model": f"local_onnx:{self.pose_model_path.name}",
            "model_version": self.pose_meta.version if self.pose_meta else "1.0.0",
            "model_sha256": self.pose_meta.sha256 if self.pose_meta else None,
            "detector_model": self.detector.model_path.name,
            "detector_sha256": self.det_meta.sha256 if self.det_meta else None,
            "morphology": "quadruped",
            "width": int(w),
            "height": int(h),
            "fps": float(fps),
            "frame_count": int(len(frames_payload)),
            "keypoint_names": AP10K_KEYPOINT_NAMES,
            "skeleton_edges": AP10K_SKELETON_EDGES,
            "coordinate_space": "2D image pixels (depth NOT directly observed unless multi-view calibrated)",
            "notes": {
                "inference_mode": "integrated_local_onnx_cpu_or_cuda",
                "detector_hit_rate": round(det_hits / max(len(frames), 1), 4),
                "detected_classes": detected_labels,
            },
            "frames": frames_payload,
        }

        if save_pose_json is not None:
            save_pose_json.parent.mkdir(parents=True, exist_ok=True)
            save_pose_json.write_text(json.dumps(pose_doc, indent=2), encoding="utf-8")

        pose_seq, skel, diag = self.lifter.lift_from_dict(pose_doc, morphology_override="quadruped")
        diag["inference_backend"] = "local_onnx"
        diag["pose_model_file"] = self.pose_model_path.name
        diag["pose_model_sha256"] = self.pose_meta.sha256 if self.pose_meta else None
        diag["detector_model_file"] = self.detector.model_path.name
        diag["detector_model_sha256"] = self.det_meta.sha256 if self.det_meta else None
        diag["detector_hit_rate"] = round(det_hits / max(len(frames), 1), 4)
        diag["tracking_gap_frames"] = int(len(frames) - det_hits)
        diag["mean_2d_keypoint_confidence"] = round(float(np.mean(confs)), 4)
        diag["fraction_2d_keypoints_ge_0_2"] = round(float(np.mean(valid)), 4)
        diag["temporal_2d_jitter_pct_frame"] = round(float(np.mean(jitter_vals) * 100.0), 4) if jitter_vals else None
        if save_pose_json is not None:
            diag["saved_learned_pose_json"] = str(save_pose_json)

        return pose_seq, skel, diag


CUB_AVIAN_KEYPOINT_NAMES: List[str] = [
    "back",
    "bill",
    "belly",
    "breast",
    "crown",
    "forehead",
    "left_eye",
    "left_leg",
    "left_wing_shoulder",
    "nape",
    "right_eye",
    "right_leg",
    "right_wing_shoulder",
    "tail_tip",
    "throat",
]

CUB_AVIAN_SKELETON_EDGES: List[List[int]] = [
    [1, 5], [5, 4], [4, 9], [9, 0], [0, 13],
    [1, 14], [14, 3], [3, 2], [2, 13],
    [0, 8], [0, 12], [2, 7], [2, 11],
]


class ONNXAvianPoseEstimator:
    """
    Integrated local ONNX bird/chicken pose estimator combining:
      - OpenCV Zoo YOLOX-s COCO bird detector (`yolox-coco-detector-onnx`, class_id=14)
      - CUB-200-2011 fine-tuned ResNet-50 15-keypoint avian pose model (`avian-bird-resnet50-onnx`)
      - `LearnedCreaturePoseLifter` with folded-wing ground-walk vs. airborne-flap routing.

    Note: The CUB-200-2011 checkpoint is marked RESEARCH_BENCHMARK_ONLY (non-commercial
    dataset license by default); commercial clean-room retraining uses CC BY 4.0 3D-POP.
    """

    def __init__(
        self,
        pose_model_path: Optional[Path] = None,
        detector_model_path: Optional[Path] = None,
    ) -> None:
        import onnxruntime as ort

        downloader = ModelDownloader()
        if pose_model_path is None:
            pose_model_path = downloader.ensure_model("avian-bird-resnet50-onnx")
        if pose_model_path == Path("builtin") or not Path(pose_model_path).exists():
            raise ModelLoadError(
                "Avian ResNet-50 ONNX checkpoint unavailable. Place `avian_bird_resnet50_v1_int8.onnx` "
                "in `data/models/` or run `python main.py models download`."
            )

        self.pose_model_path = Path(pose_model_path)
        self.providers = _select_ort_providers()
        self.pose_session = ort.InferenceSession(str(self.pose_model_path), providers=self.providers)
        self.pose_in = self.pose_session.get_inputs()[0].name
        self.pose_out = self.pose_session.get_outputs()[0].name
        self.input_size = 256
        self.detector = ONNXYoloXDetector(model_path=detector_model_path, conf_threshold=0.28)
        self.lifter = LearnedCreaturePoseLifter()
        self.pose_meta = MODEL_REGISTRY.get("avian-bird-resnet50-onnx")
        self.det_meta = MODEL_REGISTRY.get("yolox-coco-detector-onnx")
        logger.info(
            f"Initialized ONNXAvianPoseEstimator ({self.pose_model_path.name}, providers={self.providers})"
        )

    def _infer_posture_mode(self, clip_name: str, kpts_all: np.ndarray, bboxes: List[List[float]], img_h: int, img_w: int) -> str:
        low = clip_name.lower()
        if any(tok in low for tok in ("hawk", "kite", "eagle", "hover", "soar", "flap", "flight", "fly")):
            return "flight"
        if any(tok in low for tok in ("chicken", "rooster", "hen", "cock", "poultry", "chick", "walk")):
            return "walking"
        # Geometry heuristic: airborne birds tend to have wide aspect ratio and low leg confidence near bottom
        aspects = [(b[2] - b[0]) / max(b[3] - b[1], 1.0) for b in bboxes]
        med_aspect = float(np.median(aspects)) if aspects else 1.0
        leg_conf = 0.5 * float(np.mean(kpts_all[:, 7, 2]) + np.mean(kpts_all[:, 11, 2]))
        if med_aspect >= 1.55 and leg_conf < 0.35:
            return "flight"
        return "walking"

    def _track_patch_box(
        self,
        prev_gray: np.ndarray,
        cur_gray: np.ndarray,
        prev_box: List[float],
    ) -> List[float]:
        """Tracks the last good bounding box across a missed YOLOX frame using normalized template matching."""
        h, w = cur_gray.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in prev_box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, max(x1 + 12, x2)), min(h, max(y1 + 12, y2))
        tpl = prev_gray[y1:y2, x1:x2]
        if tpl.size < 100:
            return list(prev_box)
        bw, bh = x2 - x1, y2 - y1
        pad_x, pad_y = max(36, int(bw * 0.75)), max(36, int(bh * 0.75))
        sx1, sy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        sx2, sy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        search = cur_gray[sy1:sy2, sx1:sx2]
        if search.shape[0] <= tpl.shape[0] or search.shape[1] <= tpl.shape[1]:
            return list(prev_box)
        res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        if max_val < 0.35:
            return list(prev_box)  # Hold last good box cleanly instead of jumping to central crop
        nx1 = float(sx1 + max_loc[0])
        ny1 = float(sy1 + max_loc[1])
        return [nx1, ny1, min(float(w), nx1 + bw), min(float(h), ny1 + bh)]

    def estimate_video(
        self,
        frames: List[Tuple[np.ndarray, int, float]],
        clip_name: str = "bird.mp4",
        fps: float = 15.0,
        save_pose_json: Optional[Path] = None,
        posture_mode: Optional[str] = None,
        initial_box: Optional[Sequence[float]] = None,
    ) -> Tuple[List[PoseFrame], Skeleton, Dict[str, Any]]:
        if not frames:
            raise ValueError("Empty frame batch supplied to ONNXAvianPoseEstimator.")

        h, w = frames[0][0].shape[:2]
        grays = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb, _, _ in frames]
        # Pass 1: run YOLOX bird detector on every frame & filter degenerate flat strips
        raw_dets: List[List[Dict[str, Any]]] = []
        det_hits = 0
        detected_labels: Dict[str, int] = {}
        box_sources: Dict[str, int] = {}
        for t, (rgb, _, _) in enumerate(frames):
            dets = self.detector.detect(rgb, allowed_class_ids=AVIAN_COCO_IDS)
            valid_dets = [
                d for d in dets
                if (d["bbox_xyxy"][2] - d["bbox_xyxy"][0]) >= 0.08 * w
                and (d["bbox_xyxy"][3] - d["bbox_xyxy"][1]) >= 0.12 * h
            ]
            if valid_dets:
                det_hits += 1
            raw_dets.append(valid_dets)

        # Seed initial box from user override OR earliest valid non-degenerate detection
        first_det_idx = next((i for i, ds in enumerate(raw_dets) if ds), None)
        if initial_box is not None and len(initial_box) == 4:
            seed_box: Optional[List[float]] = [float(v) for v in initial_box]
        elif first_det_idx is not None:
            seed_box = list(raw_dets[first_det_idx][0]["bbox_xyxy"])
        else:
            seed_box = None

        bboxes_used: List[List[float]] = []
        bbox_srcs: List[str] = []
        prev_box: Optional[List[float]] = seed_box
        prev_gray: Optional[np.ndarray] = grays[0] if seed_box is not None else None

        # Single-bird association gate: once locked onto a target bird, refuse jumping to a
        # distant/differently-sized background bird (fixes multi-bird ID switches in kanagawa/yard!).
        for t in range(len(frames)):
            dets = list(raw_dets[t])
            if prev_box is not None and dets:
                pw = max(12.0, prev_box[2] - prev_box[0])
                ph = max(12.0, prev_box[3] - prev_box[1])
                pcx, pcy = 0.5 * (prev_box[0] + prev_box[2]), 0.5 * (prev_box[1] + prev_box[3])
                p_area = pw * ph
                p_diag = math.hypot(pw, ph)
                matched = []
                for d in dets:
                    bx = d["bbox_xyxy"]
                    bw, bh = max(1.0, bx[2] - bx[0]), max(1.0, bx[3] - bx[1])
                    cx, cy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
                    iou = _bbox_iou(prev_box, bx)
                    cdist = math.hypot(cx - pcx, cy - pcy) / max(p_diag, 1.0)
                    area_ratio = (bw * bh) / max(p_area, 1.0)
                    if (iou >= 0.15 or cdist <= 0.35) and (0.42 <= area_ratio <= 2.40):
                        matched.append((iou, d))
                dets = [d for _, d in matched]
            if dets:
                if prev_box is not None:
                    best_det = max(
                        dets,
                        key=lambda d: (0.75 * _bbox_iou(prev_box, d["bbox_xyxy"]) + 0.25 * d["score"]),
                    )
                else:
                    best_det = dets[0]
                chosen_box = list(best_det["bbox_xyxy"])
                chosen_label = best_det["label"]
                detected_labels[chosen_label] = detected_labels.get(chosen_label, 0) + 1
                if prev_box is not None:
                    chosen_box = [0.75 * c + 0.25 * p for c, p in zip(chosen_box, prev_box)]
                src_tag = "yolox_detected"
            elif prev_box is not None and prev_gray is not None:
                if t == 0 and initial_box is not None:
                    chosen_box = list(prev_box)
                    src_tag = "user_initial_box"
                elif first_det_idx is not None and t < first_det_idx and initial_box is None:
                    chosen_box = list(prev_box)
                    src_tag = "first_det_backheld"
                else:
                    chosen_box = self._track_patch_box(prev_gray, grays[t], prev_box)
                    src_tag = "tracked_from_last_good"
            else:
                chosen_box = [0.12 * w, 0.12 * h, 0.88 * w, 0.88 * h]
                src_tag = "central_fallback_no_detection"

            prev_box = chosen_box
            prev_gray = grays[t]
            bboxes_used.append(chosen_box)
            bbox_srcs.append(src_tag)
            box_sources[src_tag] = box_sources.get(src_tag, 0) + 1

        frames_payload: List[Dict[str, Any]] = []
        kpts_all = np.zeros((len(frames), len(CUB_AVIAN_KEYPOINT_NAMES), 3), dtype=np.float32)
        crop_writer = None
        crop_mp4_path = (save_pose_json.parent / "single_bird_crop.mp4") if save_pose_json is not None else None
        if crop_mp4_path is not None:
            crop_mp4_path.parent.mkdir(parents=True, exist_ok=True)
            crop_writer = cv2.VideoWriter(str(crop_mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (self.input_size, self.input_size))

        for t, (rgb, f_idx, ts) in enumerate(frames):
            chosen_box = bboxes_used[t]
            chosen_label = bbox_srcs[t]
            x1, y1, x2, y2 = chosen_box
            bw, bh = max(24.0, x2 - x1), max(24.0, y2 - y1)
            center = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float32)
            side = max(bw, bh) * 1.25
            mat = _affine_crop_matrix(center, side, self.input_size)
            patch = cv2.warpAffine(rgb, mat, (self.input_size, self.input_size), flags=cv2.INTER_LINEAR)
            if crop_writer is not None:
                crop_bgr = cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
                cv2.putText(crop_bgr, f"f{f_idx} {chosen_label[:12]}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
                crop_writer.write(crop_bgr)
            x_in = ((patch.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
            hms = self.pose_session.run([self.pose_out], {self.pose_in: x_in})[0][0]
            kpts = _decode_heatmaps(hms, cv2.invertAffineTransform(mat), self.input_size)
            kpts_all[t] = kpts

            kp_dict: Dict[str, Dict[str, float]] = {}
            for k_i, k_name in enumerate(CUB_AVIAN_KEYPOINT_NAMES):
                kx, ky, kc = float(kpts[k_i, 0]), float(kpts[k_i, 1]), float(kpts[k_i, 2])
                kp_dict[k_name] = {
                    "x_px": round(kx, 2),
                    "y_px": round(ky, 2),
                    "x_norm": round(kx / max(w, 1), 5),
                    "y_norm": round(ky / max(h, 1), 5),
                    "confidence": round(max(0.0, min(1.0, kc)), 4),
                }

            frames_payload.append({
                "frame_index": int(f_idx),
                "timestamp_sec": round(float(ts), 4),
                "bbox_xyxy": [round(float(v), 2) for v in chosen_box],
                "detector_label": chosen_label,
                "keypoints_2d": kp_dict,
            })

        if crop_writer is not None:
            crop_writer.release()

        inferred_mode = posture_mode or self._infer_posture_mode(clip_name, kpts_all, bboxes_used, h, w)
        confs = kpts_all[:, :, 2]
        valid = confs >= 0.20
        diag_ref = float(math.hypot(w, h))
        jitter_vals = []
        if len(frames) >= 3:
            accel = kpts_all[2:, :, :2] - 2.0 * kpts_all[1:-1, :, :2] + kpts_all[:-2, :, :2]
            v_tri = valid[2:] & valid[1:-1] & valid[:-2]
            if np.any(v_tri):
                jitter_vals = (np.linalg.norm(accel, axis=2) / max(diag_ref, 1.0))[v_tri].tolist()

        pose_doc: Dict[str, Any] = {
            "schema": "iris_learned_pose_2d_v1",
            "clip": clip_name,
            "model": f"local_onnx:{self.pose_model_path.name}",
            "model_version": self.pose_meta.version if self.pose_meta else "2.0.0-int8",
            "model_sha256": self.pose_meta.sha256 if self.pose_meta else None,
            "detector_model": self.detector.model_path.name,
            "detector_sha256": self.det_meta.sha256 if self.det_meta else None,
            "morphology": "avian",
            "posture_mode": inferred_mode,
            "width": int(w),
            "height": int(h),
            "fps": float(fps),
            "frame_count": int(len(frames_payload)),
            "keypoint_names": CUB_AVIAN_KEYPOINT_NAMES,
            "skeleton_edges": CUB_AVIAN_SKELETON_EDGES,
            "coordinate_space": "2D image pixels (depth NOT directly observed unless multi-view calibrated)",
            "notes": {
                "inference_mode": "integrated_local_onnx_cpu_or_cuda",
                "license_notice": "RESEARCH_BENCHMARK_ONLY (CUB-200-2011; commercial retrain requires licensed chicken dataset + clean backbone)",
                "detector_hit_rate": round(det_hits / max(len(frames), 1), 4),
                "bbox_sources": box_sources,
                "detected_classes": detected_labels,
            },
            "frames": frames_payload,
        }

        if save_pose_json is not None:
            save_pose_json.parent.mkdir(parents=True, exist_ok=True)
            save_pose_json.write_text(json.dumps(pose_doc, indent=2), encoding="utf-8")

        pose_seq, skel, diag = self.lifter.lift_from_dict(pose_doc, morphology_override="avian")
        diag["inference_backend"] = "local_onnx"
        diag["pose_model_file"] = self.pose_model_path.name
        diag["pose_model_sha256"] = self.pose_meta.sha256 if self.pose_meta else None
        diag["detector_model_file"] = self.detector.model_path.name
        diag["detector_model_sha256"] = self.det_meta.sha256 if self.det_meta else None
        diag["detector_hit_rate"] = round(det_hits / max(len(frames), 1), 4)
        diag["bbox_sources"] = box_sources
        diag["tracking_gap_frames"] = int(len(frames) - det_hits)
        diag["mean_2d_keypoint_confidence"] = round(float(np.mean(confs)), 4)
        diag["median_bill_confidence"] = round(float(np.median(kpts_all[:, 1, 2])), 4)
        diag["fraction_2d_keypoints_ge_0_2"] = round(float(np.mean(valid)), 4)
        diag["temporal_2d_jitter_pct_frame"] = round(float(np.mean(jitter_vals) * 100.0), 4) if jitter_vals else None
        diag["license_notice"] = pose_doc["notes"]["license_notice"]
        if save_pose_json is not None:
            diag["saved_learned_pose_json"] = str(save_pose_json)

        return pose_seq, skel, diag
