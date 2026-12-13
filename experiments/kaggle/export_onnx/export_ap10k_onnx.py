"""
Exports the AP-10K fine-tuned ResNet-50 cow 17-keypoint pose checkpoint
(`ap10k_cow_resnet50_best.pt`) to verified ONNX (FP32 and INT8 dynamic-quantized)
and benchmarks exact held-out AP-10K cow test PCK@0.05 / PCK@0.10 under ONNX Runtime.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxscript", "onnxruntime"],
    check=True,
)

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn
from torchvision.models import resnet50

WORK = Path("/kaggle/working")
OUT_DIR = WORK / "onnx_export"
OUT_DIR.mkdir(parents=True, exist_ok=True)
INPUT_ROOT = Path("/kaggle/input")

ckpt_hits = list(INPUT_ROOT.rglob("ap10k_cow_resnet50_best.pt"))
assert ckpt_hits, f"Checkpoint ap10k_cow_resnet50_best.pt not found under {INPUT_ROOT}"
CKPT_PATH = ckpt_hits[0]
print("Found checkpoint:", CKPT_PATH)

test_hits = list(INPUT_ROOT.rglob("ap10k-test-split1.json"))
assert test_hits, "ap10k-test-split1.json not found!"
AP10K_TEST_JSON = test_hits[0]
AP10K_IMG_DIR = next(INPUT_ROOT.rglob("000000000001.jpg")).parent

INPUT_SIZE = 256
HEATMAP_SIZE = 64
NUM_KPTS = 17
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class SimpleResNetPoseHead(nn.Module):
    def __init__(self, num_keypoints: int = 17) -> None:
        super().__init__()
        backbone = resnet50(weights=None)
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4,
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(2048, 256, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 256, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.final_layer = nn.Conv2d(256, num_keypoints, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.final_layer(self.deconv(self.stem(x)))


ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
model = SimpleResNetPoseHead(NUM_KPTS).eval()
model.load_state_dict(ckpt["model_state_dict"])

# Export FP32 ONNX (opset 17, single self-contained file)
fp32_path = OUT_DIR / "ap10k_cow_resnet50_v1_fp32.onnx"
dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
torch.onnx.export(
    model,
    dummy,
    str(fp32_path),
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["image"],
    output_names=["heatmaps"],
    dynamic_axes={"image": {0: "batch"}, "heatmaps": {0: "batch"}},
    dynamo=False,
)
onnx.checker.check_model(str(fp32_path))

# Dynamic INT8 quantization for compact customer delivery & fast CPU execution
int8_path = OUT_DIR / "ap10k_cow_resnet50_v1_int8.onnx"
quantize_dynamic(
    model_input=str(fp32_path),
    model_output=str(int8_path),
    weight_type=QuantType.QUInt8,
)
onnx.checker.check_model(str(int8_path))

# Numerical parity check on dummy input
with torch.no_grad():
    pt_out = model(dummy).numpy()

sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
ort_fp32_out = sess_fp32.run(["heatmaps"], {"image": dummy.numpy()})[0]
ort_int8_out = sess_int8.run(["heatmaps"], {"image": dummy.numpy()})[0]
max_diff_fp32 = float(np.max(np.abs(pt_out - ort_fp32_out)))
max_diff_int8 = float(np.max(np.abs(pt_out - ort_int8_out)))


def get_affine_transform(center, scale_wh, output_wh):
    w_s, h_s = scale_wh
    w_o, h_o = output_wh
    src = np.array([
        center,
        center + np.array([0.5 * w_s, 0.0], dtype=np.float32),
        center + np.array([0.0, 0.5 * h_s], dtype=np.float32),
    ], dtype=np.float32)
    dst_c = np.array([0.5 * w_o, 0.5 * h_o], dtype=np.float32)
    dst = np.array([
        dst_c,
        dst_c + np.array([0.5 * w_o, 0.0], dtype=np.float32),
        dst_c + np.array([0.0, 0.5 * h_o], dtype=np.float32),
    ], dtype=np.float32)
    return cv2.getAffineTransform(src, dst)


def decode_heatmaps(hms_np: np.ndarray, inv_M: np.ndarray) -> np.ndarray:
    K, H, W = hms_np.shape
    stride = INPUT_SIZE / W
    out = np.zeros((K, 3), dtype=np.float32)
    for k in range(K):
        hm = hms_np[k]
        flat = int(np.argmax(hm))
        py, px = divmod(flat, W)
        conf = float(np.clip(hm[py, px], 0.0, 1.0))
        dx = 0.25 * np.sign(hm[py, px + 1] - hm[py, px - 1]) if 1 <= px < W - 1 else 0.0
        dy = 0.25 * np.sign(hm[py + 1, px] - hm[py - 1, px]) if 1 <= py < H - 1 else 0.0
        orig = inv_M @ np.array([(px + dx + 0.5) * stride, (py + dy + 0.5) * stride, 1.0], dtype=np.float32)
        out[k] = [orig[0], orig[1], conf]
    return out


# Evaluate held-out AP-10K cow test split across FP32 ONNX vs INT8 ONNX
ap_test = json.loads(AP10K_TEST_JSON.read_text())
cat_name_to_id = {c["name"]: c["id"] for c in ap_test["categories"]}
cow_id = cat_name_to_id["cow"]
img_map = {im["id"]: im for im in ap_test["images"]}
cow_anns = [a for a in ap_test["annotations"] if a["category_id"] == cow_id and sum(1 for v in a["keypoints"][2::3] if v > 0) >= 3]


def eval_ort(sess):
    h05, h10, tot = 0, 0, 0
    for ann in cow_anns:
        im_info = img_map[ann["image_id"]]
        img = cv2.cvtColor(cv2.imread(str(AP10K_IMG_DIR / im_info["file_name"])), cv2.COLOR_BGR2RGB)
        bx, by, bw, bh = ann["bbox"]
        center = np.array([bx + 0.5 * bw, by + 0.5 * bh], dtype=np.float32)
        side = max(bw, bh, 32.0) * 1.25
        M = get_affine_transform(center, (side, side), (INPUT_SIZE, INPUT_SIZE))
        patch = cv2.warpAffine(img, M, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR)
        x = ((patch.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
        hm = sess.run(["heatmaps"], {"image": x})[0][0]
        preds = decode_heatmaps(hm, cv2.invertAffineTransform(M))
        kpts_gt = np.array(ann["keypoints"], dtype=np.float32).reshape(NUM_KPTS, 3)
        norm_s = max(float(bw), float(bh), 1.0)
        for k in range(NUM_KPTS):
            if kpts_gt[k, 2] <= 0:
                continue
            err = math.hypot(preds[k, 0] - kpts_gt[k, 0], preds[k, 1] - kpts_gt[k, 1]) / norm_s
            tot += 1
            if err <= 0.05:
                h05 += 1
            if err <= 0.10:
                h10 += 1
    return {
        "n_test_cows": len(cow_anns),
        "pck_at_0_05": round(h05 / max(tot, 1), 4),
        "pck_at_0_10": round(h10 / max(tot, 1), 4),
    }


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


fp32_eval = eval_ort(sess_fp32)
int8_eval = eval_ort(sess_int8)

# Keep only the verified INT8 ONNX in final output (plus verification metadata) if PCK drop < 0.02,
# otherwise retain FP32 ONNX as well.
report = {
    "source_checkpoint": str(CKPT_PATH.name),
    "source_checkpoint_sha256": sha256_file(CKPT_PATH),
    "keypoints": ckpt.get("keypoints", []),
    "input_size": INPUT_SIZE,
    "heatmap_size": HEATMAP_SIZE,
    "fp32_onnx": {
        "filename": fp32_path.name,
        "size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(fp32_path),
        "max_abs_diff_vs_pytorch": round(max_diff_fp32, 6),
        "ap10k_cow_test_eval": fp32_eval,
    },
    "int8_onnx": {
        "filename": int8_path.name,
        "size_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(int8_path),
        "max_abs_diff_vs_pytorch": round(max_diff_int8, 6),
        "ap10k_cow_test_eval": int8_eval,
    },
}

# Remove FP32 ONNX from working dir if INT8 maintains PCK@0.10 within 0.02 of FP32 so downloads stay fast
if abs(fp32_eval["pck_at_0_10"] - int8_eval["pck_at_0_10"]) <= 0.02:
    fp32_path.unlink(missing_ok=True)
    report["recommended_deployment_artifact"] = int8_path.name
else:
    report["recommended_deployment_artifact"] = fp32_path.name

(OUT_DIR / "export_verification.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
