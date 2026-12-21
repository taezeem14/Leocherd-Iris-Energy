"""
Kaggle GPU Experiment: M1 Learned Avian 15-Keypoint Pose Model + ONNX INT8 Export.

Trains a SimpleBaseline ResNet-50 2D heatmap pose estimator strictly on the official
CUB-200-2011 training split (`train_test_split.txt == 1`), evaluates independently on
a held-out official test split (`train_test_split.txt == 0`, reporting PCK@0.05,
PCK@0.10, NME, per-keypoint error, and L/R pair identification accuracy), runs
inference sanity checks on held-out real chicken action clips (if attached), and
exports a verified dynamic-INT8 ONNX checkpoint (`avian_bird_resnet50_v1_int8.onnx`).

COMMERCIAL LICENSING NOTICE:
  CUB-200-2011 is Caltech non-commercial research/educational use only by default.
  This checkpoint is an M1 research benchmark & prototype model. For clean-room
  commercial redistribution, retrain this identical architecture on CC BY 4.0
  3D-POP (`https://doi.org/10.17617/3.HPBBC7`) + proprietary chicken annotations.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

WORK = Path("/kaggle/working")
OUT_DIR = WORK / "m1_avian_artifacts"
CKPT_DIR = OUT_DIR / "checkpoints"
PREV_DIR = OUT_DIR / "labeled_previews"
for d in (OUT_DIR, CKPT_DIR, PREV_DIR):
    d.mkdir(parents=True, exist_ok=True)

INPUT_ROOT = Path("/kaggle/input")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE} | CUDA: {torch.cuda.is_available()} | Torch: {torch.__version__}")

# Record environment versions
env_info = {
    "python": sys.version,
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "onnx": onnx.__version__,
    "onnxruntime": ort.__version__,
    "opencv": cv2.__version__,
    "seed": SEED,
}
(OUT_DIR / "env_versions.json").write_text(json.dumps(env_info, indent=2))

# Locate CUB-200-2011 files dynamically
part_hits = list(INPUT_ROOT.rglob("part_locs.txt"))
assert part_hits, f"CUB-200-2011 part_locs.txt not found under {INPUT_ROOT}"
CUB_ROOT = part_hits[0].parent.parent
print("Located CUB_ROOT:", CUB_ROOT)

INPUT_SIZE = 256
HEATMAP_SIZE = 64
SIGMA = 2.5
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Canonical 15 CUB-200-2011 part names mapped into Iris avian keypoint order (1..15)
CUB_KEYPOINT_NAMES = [
    "back",          # 1
    "beak",          # 2 -> bill
    "belly",         # 3
    "breast",        # 4
    "crown",         # 5
    "forehead",      # 6
    "left_eye",      # 7
    "left_leg",      # 8
    "left_wing",     # 9 -> left_wing_shoulder
    "nape",          # 10
    "right_eye",     # 11
    "right_leg",     # 12
    "right_wing",    # 13 -> right_wing_shoulder
    "tail",          # 14 -> tail_tip
    "throat",        # 15
]
IRIS_KEYPOINT_NAMES = [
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
NUM_KPTS = len(CUB_KEYPOINT_NAMES)
FLIP_PAIRS = [(6, 10), (7, 11), (8, 12)]  # (left_eye, right_eye), (left_leg, right_leg), (left_wing, right_wing)
LR_CHECK_PAIRS = [("left_eye", "right_eye", 6, 10), ("left_leg", "right_leg", 7, 11), ("left_wing", "right_wing", 8, 12)]


def parse_cub_annotations(cub_root: Path):
    images = {}
    for line in (cub_root / "images.txt").read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            images[int(parts[0])] = parts[1]

    bboxes = {}
    for line in (cub_root / "bounding_boxes.txt").read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 5:
            bboxes[int(parts[0])] = [float(v) for v in parts[1:]]

    splits = {}
    for line in (cub_root / "train_test_split.txt").read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            splits[int(parts[0])] = int(parts[1])

    classes = {}
    for line in (cub_root / "classes.txt").read_text().splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            classes[int(parts[0])] = parts[1]

    img_cls = {}
    for line in (cub_root / "image_class_labels.txt").read_text().splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            img_cls[int(parts[0])] = int(parts[1])

    kpts_map: Dict[int, np.ndarray] = {}
    for line in (cub_root / "parts" / "part_locs.txt").read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        iid = int(parts[0])
        pid = int(parts[1]) - 1
        x, y, vis = float(parts[2]), float(parts[3]), int(parts[4])
        if iid not in kpts_map:
            kpts_map[iid] = np.zeros((NUM_KPTS, 3), dtype=np.float32)
        if 0 <= pid < NUM_KPTS:
            kpts_map[iid][pid] = [x, y, float(vis)]

    img_dir = cub_root / "images"
    train_items, test_items = [], []
    for iid, rel in images.items():
        kp = kpts_map.get(iid)
        bb = bboxes.get(iid)
        if kp is None or bb is None or int(np.sum(kp[:, 2] > 0)) < 4:
            continue
        entry = {
            "image_id": iid,
            "path": str(img_dir / rel),
            "rel_path": rel,
            "class_name": classes.get(img_cls.get(iid, -1), "unknown"),
            "bbox": bb,  # x, y, w, h
            "keypoints": kp,
        }
        if splits.get(iid, 1) == 1:
            train_items.append(entry)
        else:
            test_items.append(entry)
    return train_items, test_items


train_items, full_test_items = parse_cub_annotations(CUB_ROOT)
print(f"CUB-200-2011 parsed: train={len(train_items)}, official_test={len(full_test_items)}")

# Deterministic validation split from train (5%) for checkpoint selection ONLY (never touch official_test!)
rng = random.Random(SEED)
train_shuffled = list(train_items)
rng.shuffle(train_shuffled)
n_val = max(250, int(0.05 * len(train_shuffled)))
val_items = train_shuffled[:n_val]
fit_items = train_shuffled[n_val:]

# Held-out official test subset (deterministic 1000 images across all 200 species + ground/poultry-like classes)
test_shuffled = list(full_test_items)
rng.shuffle(test_shuffled)
test_eval_items = test_shuffled[:1000]
print(f"Splits: fit={len(fit_items)}, val={len(val_items)}, held_out_test_eval={len(test_eval_items)}")


def get_affine_transform(center: np.ndarray, side: float, out_size: int, rot_deg: float = 0.0) -> np.ndarray:
    rad = math.radians(rot_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    src = np.array([
        center,
        center + np.array([0.5 * side * ca, 0.5 * side * sa], dtype=np.float32),
        center + np.array([-0.5 * side * sa, 0.5 * side * ca], dtype=np.float32),
    ], dtype=np.float32)
    dst_c = np.array([0.5 * out_size, 0.5 * out_size], dtype=np.float32)
    dst = np.array([
        dst_c,
        dst_c + np.array([0.5 * out_size, 0.0], dtype=np.float32),
        dst_c + np.array([0.0, 0.5 * out_size], dtype=np.float32),
    ], dtype=np.float32)
    return cv2.getAffineTransform(src, dst)


def generate_heatmaps(kpts_hm: np.ndarray, vis: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    hms = np.zeros((NUM_KPTS, HEATMAP_SIZE, HEATMAP_SIZE), dtype=np.float32)
    weights = np.zeros((NUM_KPTS, 1, 1), dtype=np.float32)
    yy, xx = np.mgrid[0:HEATMAP_SIZE, 0:HEATMAP_SIZE].astype(np.float32)
    for k in range(NUM_KPTS):
        if vis[k] <= 0:
            continue
        mu_x, mu_y = kpts_hm[k, 0], kpts_hm[k, 1]
        if mu_x < -4 or mu_y < -4 or mu_x >= HEATMAP_SIZE + 4 or mu_y >= HEATMAP_SIZE + 4:
            continue
        hms[k] = np.exp(-((xx - mu_x) ** 2 + (yy - mu_y) ** 2) / (2.0 * SIGMA * SIGMA))
        weights[k, 0, 0] = 1.0
    return hms, weights


class CubBirdPoseDataset(Dataset):
    def __init__(self, items: List[Dict], augment: bool = False) -> None:
        self.items = items
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        bgr = cv2.imread(it["path"])
        if bgr is None:
            rgb = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bx, by, bw, bh = it["bbox"]
        center = np.array([bx + 0.5 * bw, by + 0.5 * bh], dtype=np.float32)
        side = max(bw, bh, 32.0) * 1.25
        kpts = it["keypoints"].copy()
        rot = 0.0

        if self.augment:
            side *= random.uniform(0.80, 1.25)
            center[0] += random.uniform(-0.08, 0.08) * bw
            center[1] += random.uniform(-0.08, 0.08) * bh
            rot = random.uniform(-25.0, 25.0)
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                W = rgb.shape[1]
                center[0] = (W - 1) - center[0]
                kpts[:, 0] = (W - 1) - kpts[:, 0]
                for a, b in FLIP_PAIRS:
                    kpts[[a, b]] = kpts[[b, a]]

        mat = get_affine_transform(center, side, INPUT_SIZE, rot_deg=rot)
        patch = cv2.warpAffine(rgb, mat, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR)

        if self.augment:
            # Gentle color jitter for lighting/poultry barn robustness
            alpha = random.uniform(0.82, 1.18)
            beta = random.uniform(-18.0, 18.0)
            patch = np.clip(patch.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        x = ((patch.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)

        vis = (kpts[:, 2] > 0).astype(np.float32)
        ones = np.ones((NUM_KPTS, 1), dtype=np.float32)
        pts_in = (mat @ np.hstack([kpts[:, :2], ones]).T).T
        pts_hm = pts_in * (HEATMAP_SIZE / float(INPUT_SIZE))
        hms, weights = generate_heatmaps(pts_hm, vis)

        return torch.from_numpy(x), torch.from_numpy(hms), torch.from_numpy(weights)


class SimpleResNetPoseHead(nn.Module):
    def __init__(self, num_keypoints: int = NUM_KPTS, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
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


def decode_heatmaps(hms_np: np.ndarray, inv_m: np.ndarray) -> np.ndarray:
    k_cnt, h_hm, w_hm = hms_np.shape
    stride = float(INPUT_SIZE) / float(w_hm)
    out = np.zeros((k_cnt, 3), dtype=np.float32)
    for k in range(k_cnt):
        hm = hms_np[k]
        flat = int(np.argmax(hm))
        py, px = divmod(flat, w_hm)
        conf = float(np.clip(hm[py, px], 0.0, 1.0))
        dx = 0.25 * float(np.sign(hm[py, px + 1] - hm[py, px - 1])) if 1 <= px < w_hm - 1 else 0.0
        dy = 0.25 * float(np.sign(hm[py + 1, px] - hm[py - 1, px])) if 1 <= py < h_hm - 1 else 0.0
        orig = inv_m @ np.array([(px + dx + 0.5) * stride, (py + dy + 0.5) * stride, 1.0], dtype=np.float32)
        out[k] = [orig[0], orig[1], conf]
    return out


def eval_items_metrics(predict_fn, items: List[Dict]) -> Dict:
    hits05, hits10, nme_sum, total = 0, 0, 0.0, 0
    per_kp_hits10 = np.zeros(NUM_KPTS, dtype=np.int64)
    per_kp_tot = np.zeros(NUM_KPTS, dtype=np.int64)
    per_kp_nme = np.zeros(NUM_KPTS, dtype=np.float64)
    lr_ok, lr_tot = 0, 0

    for it in items:
        bgr = cv2.imread(it["path"])
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bx, by, bw, bh = it["bbox"]
        center = np.array([bx + 0.5 * bw, by + 0.5 * bh], dtype=np.float32)
        side = max(bw, bh, 32.0) * 1.25
        mat = get_affine_transform(center, side, INPUT_SIZE)
        patch = cv2.warpAffine(rgb, mat, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR)
        x = ((patch.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
        hm = predict_fn(x)
        preds = decode_heatmaps(hm, cv2.invertAffineTransform(mat))
        gt = it["keypoints"]
        norm_s = max(float(bw), float(bh), 1.0)
        for k in range(NUM_KPTS):
            if gt[k, 2] <= 0:
                continue
            err = math.hypot(preds[k, 0] - gt[k, 0], preds[k, 1] - gt[k, 1]) / norm_s
            total += 1
            nme_sum += err
            per_kp_tot[k] += 1
            per_kp_nme[k] += err
            if err <= 0.05:
                hits05 += 1
            if err <= 0.10:
                hits10 += 1
                per_kp_hits10[k] += 1

        # L/R identification accuracy when both left & right GT parts are visible and separated
        for _, _, idx_l, idx_r in LR_CHECK_PAIRS:
            if gt[idx_l, 2] > 0 and gt[idx_r, 2] > 0:
                d_gt_x = gt[idx_l, 0] - gt[idx_r, 0]
                if abs(d_gt_x) > 0.05 * norm_s:
                    lr_tot += 1
                    d_pr_x = preds[idx_l, 0] - preds[idx_r, 0]
                    if d_gt_x * d_pr_x > 0:
                        lr_ok += 1

    per_kp = {}
    for k, name in enumerate(CUB_KEYPOINT_NAMES):
        cnt = int(per_kp_tot[k])
        per_kp[name] = {
            "count": cnt,
            "pck_at_0_10": round(float(per_kp_hits10[k] / max(cnt, 1)), 4),
            "nme": round(float(per_kp_nme[k] / max(cnt, 1)), 4),
        }

    return {
        "n_images": len(items),
        "n_visible_keypoints": total,
        "pck_at_0_05": round(float(hits05 / max(total, 1)), 4),
        "pck_at_0_10": round(float(hits10 / max(total, 1)), 4),
        "nme": round(float(nme_sum / max(total, 1)), 4),
        "lr_pair_id_accuracy": round(float(lr_ok / max(lr_tot, 1)), 4),
        "lr_pairs_evaluated": lr_tot,
        "per_keypoint": per_kp,
    }


train_ds = CubBirdPoseDataset(fit_items, augment=True)
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)

model = SimpleResNetPoseHead(NUM_KPTS, pretrained=True).to(DEVICE)
EPOCHS = 32
optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=1.5e-3, epochs=EPOCHS, steps_per_epoch=len(train_loader), pct_start=0.15
)
scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

best_val_pck = -1.0
best_ckpt_path = CKPT_DIR / "avian_bird_resnet50_best.pt"
history = []
t0_train = time.time()

for epoch in range(1, EPOCHS + 1):
    model.train()
    loss_sum = 0.0
    n_batches = 0
    for x_b, hm_b, w_b in train_loader:
        x_b = x_b.to(DEVICE, non_blocking=True)
        hm_b = hm_b.to(DEVICE, non_blocking=True)
        w_b = w_b.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            pred = model(x_b)
            # Positive-weighted MSE prevents sparse tail/leg/wing Gaussians (0.4% of heatmap pixels)
            # from collapsing to zero while high-contrast head/eye landmarks dominate gradients.
            pos_w = 1.0 + 12.0 * hm_b
            loss = (((pred - hm_b) ** 2) * pos_w * w_b).sum() / (w_b.sum() * HEATMAP_SIZE * HEATMAP_SIZE + 1e-6)
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        loss_sum += float(loss.item())
        n_batches += 1
    avg_loss = loss_sum / max(n_batches, 1)

    if epoch in (1, 6, 12, 18, 24, 28, 32) or epoch == EPOCHS:
        model.eval()
        def _pt_pred(x_np):
            with torch.no_grad():
                t_in = torch.from_numpy(x_np).to(DEVICE)
                return model(t_in)[0].cpu().numpy()
        val_m = eval_items_metrics(_pt_pred, val_items)
        pk = val_m["per_keypoint"]
        print(
            f"[Epoch {epoch:02d}/{EPOCHS}] loss={avg_loss:.5f} | val_PCK@0.10={val_m['pck_at_0_10']:.4f} "
            f"| val_PCK@0.05={val_m['pck_at_0_05']:.4f} | LR={val_m['lr_pair_id_accuracy']:.4f} "
            f"| tail={pk['tail']['pck_at_0_10']:.2f} lleg={pk['left_leg']['pck_at_0_10']:.2f} lwing={pk['left_wing']['pck_at_0_10']:.2f}"
        )
        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 6),
            "val_pck_0_10": val_m["pck_at_0_10"],
            "val_pck_0_05": val_m["pck_at_0_05"],
            "val_lr_acc": val_m["lr_pair_id_accuracy"],
            "val_tail_pck10": pk["tail"]["pck_at_0_10"],
            "val_lleg_pck10": pk["left_leg"]["pck_at_0_10"],
            "val_lwing_pck10": pk["left_wing"]["pck_at_0_10"],
        })
        if val_m["pck_at_0_10"] > best_val_pck:
            best_val_pck = val_m["pck_at_0_10"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "cub_keypoints": CUB_KEYPOINT_NAMES,
                "iris_keypoints": IRIS_KEYPOINT_NAMES,
                "input_size": INPUT_SIZE,
                "heatmap_size": HEATMAP_SIZE,
                "epoch": epoch,
                "val_pck_0_10": best_val_pck,
            }, best_ckpt_path)
    else:
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 6)})
        print(f"[Epoch {epoch:02d}/{EPOCHS}] loss={avg_loss:.5f}")

train_sec = round(time.time() - t0_train, 2)
print(f"Training completed in {train_sec}s; best val PCK@0.10={best_val_pck:.4f}")

# Reload best checkpoint on CPU for clean ONNX export & parity check
ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
cpu_model = SimpleResNetPoseHead(NUM_KPTS, pretrained=False).eval()
cpu_model.load_state_dict(ckpt["model_state_dict"])

fp32_path = OUT_DIR / "avian_bird_resnet50_v1_fp32.onnx"
dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
torch.onnx.export(
    cpu_model,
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

int8_path = OUT_DIR / "avian_bird_resnet50_v1_int8.onnx"
quantize_dynamic(
    model_input=str(fp32_path),
    model_output=str(int8_path),
    weight_type=QuantType.QUInt8,
)
onnx.checker.check_model(str(int8_path))

with torch.no_grad():
    pt_out = cpu_model(dummy).numpy()
sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
diff_fp32 = float(np.max(np.abs(pt_out - sess_fp32.run(["heatmaps"], {"image": dummy.numpy()})[0])))
diff_int8 = float(np.max(np.abs(pt_out - sess_int8.run(["heatmaps"], {"image": dummy.numpy()})[0])))

# Evaluate strictly held-out official test split on BOTH PyTorch GPU (fast sanity), FP32 ONNX, and INT8 ONNX
t0_eval = time.time()
gpu_eval_model = cpu_model.to(DEVICE).eval()
pt_test = eval_items_metrics(lambda x: gpu_eval_model(torch.from_numpy(x).to(DEVICE))[0].detach().cpu().numpy(), test_eval_items)
# Evaluate FP32 & INT8 ONNX on 400-image deterministic subset (CPU ONNXRuntime speed inside Kaggle)
onnx_subset = test_eval_items[:400]
fp32_test = eval_items_metrics(lambda x: sess_fp32.run(["heatmaps"], {"image": x})[0][0], onnx_subset)
int8_test = eval_items_metrics(lambda x: sess_int8.run(["heatmaps"], {"image": x})[0][0], onnx_subset)
eval_sec = round(time.time() - t0_eval, 2)

# Save labeled test preview montage (8 held-out CUB birds: green = GT, cyan = INT8 ONNX pred)
montage_tiles = []
for it in test_eval_items[:8]:
    bgr = cv2.imread(it["path"])
    if bgr is None:
        continue
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    bx, by, bw, bh = it["bbox"]
    center = np.array([bx + 0.5 * bw, by + 0.5 * bh], dtype=np.float32)
    side = max(bw, bh, 32.0) * 1.25
    mat = get_affine_transform(center, side, INPUT_SIZE)
    patch = cv2.warpAffine(rgb, mat, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR)
    x = ((patch.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
    preds = decode_heatmaps(sess_int8.run(["heatmaps"], {"image": x})[0][0], cv2.invertAffineTransform(mat))
    vis = bgr.copy()
    for k in range(NUM_KPTS):
        if it["keypoints"][k, 2] > 0:
            gx, gy = int(it["keypoints"][k, 0]), int(it["keypoints"][k, 1])
            cv2.circle(vis, (gx, gy), 4, (0, 220, 0), -1)
        px_i, py_i = int(preds[k, 0]), int(preds[k, 1])
        cv2.circle(vis, (px_i, py_i), 3, (255, 220, 0), -1)
    tile = cv2.resize(vis, (320, 240))
    cv2.putText(tile, it["class_name"][:22], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    montage_tiles.append(tile)
if len(montage_tiles) >= 8:
    row1 = np.hstack(montage_tiles[:4])
    row2 = np.hstack(montage_tiles[4:8])
    cv2.imwrite(str(PREV_DIR / "cub_heldout_test_int8_preview.png"), np.vstack([row1, row2]))

# Zero-shot sanity check on real chickenact clips (if attached under /kaggle/input)
chicken_mp4s = sorted(INPUT_ROOT.rglob("*.mp4"))[:4]
chicken_sanity = []
for mp4 in chicken_mp4s:
    cap = cv2.VideoCapture(str(mp4))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        continue
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    center = np.array([0.5 * w, 0.5 * h], dtype=np.float32)
    side = max(w, h) * 1.0
    mat = get_affine_transform(center, side, INPUT_SIZE)
    patch = cv2.warpAffine(rgb, mat, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR)
    x = ((patch.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
    preds = decode_heatmaps(sess_int8.run(["heatmaps"], {"image": x})[0][0], cv2.invertAffineTransform(mat))
    vis = frame.copy()
    for k in range(NUM_KPTS):
        if preds[k, 2] >= 0.20:
            cv2.circle(vis, (int(preds[k, 0]), int(preds[k, 1])), 4, (255, 220, 0), -1)
    cv2.imwrite(str(PREV_DIR / f"chickenact_{mp4.stem}.png"), vis)
    chicken_sanity.append({
        "clip": str(mp4.name),
        "mean_conf": round(float(np.mean(preds[:, 2])), 4),
        "kpts_above_0_25": int(np.sum(preds[:, 2] >= 0.25)),
    })


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


fp32_size_mb = round(fp32_path.stat().st_size / (1024 * 1024), 2)
int8_size_mb = round(int8_path.stat().st_size / (1024 * 1024), 2)
fp32_sha = sha256_file(fp32_path)
int8_sha = sha256_file(int8_path)

report = {
    "model_name": "avian-bird-resnet50-onnx",
    "version": "2.0.0-int8",
    "license_notice": "RESEARCH_BENCHMARK_ONLY (trained on CUB-200-2011; commercial clean-room retrain path uses CC BY 4.0 3D-POP + proprietary chicken captures)",
    "training_dataset": "wenewone/cub2002011 (official train split ONLY minus 5% val)",
    "evaluation_dataset": "wenewone/cub2002011 (official held-out test split)",
    "cub_keypoints": CUB_KEYPOINT_NAMES,
    "iris_keypoints": IRIS_KEYPOINT_NAMES,
    "fit_count": len(fit_items),
    "val_count": len(val_items),
    "epochs": EPOCHS,
    "training_seconds": train_sec,
    "eval_seconds": eval_sec,
    "history": history,
    "pytorch_heldout_test_1000": pt_test,
    "fp32_onnx": {
        "filename": fp32_path.name,
        "size_mb": fp32_size_mb,
        "sha256": fp32_sha,
        "max_abs_diff_vs_pytorch": round(diff_fp32, 6),
        "heldout_test_400": fp32_test,
    },
    "int8_onnx": {
        "filename": int8_path.name,
        "size_mb": int8_size_mb,
        "sha256": int8_sha,
        "max_abs_diff_vs_pytorch": round(diff_int8, 6),
        "heldout_test_400": int8_test,
    },
    "chickenact_zero_shot_sanity": chicken_sanity,
}

# Remove large FP32 ONNX if INT8 preserves PCK@0.10 within 0.025
if abs(fp32_test["pck_at_0_10"] - int8_test["pck_at_0_10"]) <= 0.025:
    fp32_path.unlink(missing_ok=True)
    report["recommended_deployment_artifact"] = int8_path.name
else:
    report["recommended_deployment_artifact"] = fp32_path.name

# Remove raw .pt to keep output download fast (ONNX is the deployable artifact)
best_ckpt_path.unlink(missing_ok=True)

(OUT_DIR / "m1_avian_metrics.json").write_text(json.dumps(report, indent=2))
print(json.dumps({
    "pt_test_1000_pck10": pt_test["pck_at_0_10"],
    "pt_test_1000_lr_acc": pt_test["lr_pair_id_accuracy"],
    "int8_test_400_pck10": int8_test["pck_at_0_10"],
    "int8_test_400_lr_acc": int8_test["lr_pair_id_accuracy"],
    "recommended": report["recommended_deployment_artifact"],
    "int8_size_mb": int8_size_mb,
    "int8_sha256": int8_sha,
}, indent=2))
