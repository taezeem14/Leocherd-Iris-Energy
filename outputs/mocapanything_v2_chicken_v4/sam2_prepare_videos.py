
import sys, cv2
import numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, "/kaggle/working/MocapAnything")
from sam2_commercial_mask import sam2_mask_pil

vid_dir = Path("/kaggle/working/MocapAnything/videos")
# Clean single-bird seed boxes for the 3 public clips (x1, y1, x2, y2 at native resolution)
SEEDS = {
    "IrisChicken#real_rooster_clear.mp4": None,  # Single dominant rooster filling frame
    "IrisChicken#real_chicken_kanagawa_2025.mp4": [110, 50, 410, 355],  # Lock foreground silkie chicken
    "IrisChicken#real_hen_and_chicks.mp4": [125, 25, 315, 210],  # Lock white hen (exclude chicks/title text)
}
out_root = Path("/kaggle/working/v4_audit_out/sam2_masked_previews")
out_root.mkdir(parents=True, exist_ok=True)
for fname, box in SEEDS.items():
    vp = vid_dir / fname
    if not vp.exists():
        continue
    cap = cv2.VideoCapture(str(vp))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok: break
        frames.append(fr)
    cap.release()
    h, w = frames[0].shape[:2]
    tmp_out = vp.with_suffix(".sam2.mp4")
    vw = cv2.VideoWriter(str(tmp_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    sample_row = []
    for i, bgr in enumerate(frames):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgba = np.asarray(sam2_mask_pil(Image.fromarray(rgb), box_xyxy=box, device="cuda"), dtype=np.float32)
        alpha = rgba[:, :, 3:4] / 255.0
        comp = (rgba[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
        vw.write(cv2.cvtColor(comp, cv2.COLOR_RGB2BGR))
        if i in (0, len(frames) // 2, len(frames) - 1):
            sample_row.append(cv2.cvtColor(comp, cv2.COLOR_RGB2BGR))
    vw.release()
    # Overwrite input clip fed to V2 inference with SAM 2 Apache-2.0 clean white-bg foreground!
    tmp_out.replace(vp)
    if sample_row:
        cv2.imwrite(str(out_root / (fname.replace("#", "__").replace(".mp4", "_sam2_sheet.png"))), np.hstack(sample_row))
    print(f"[SAM2] Masked {fname}: {len(frames)} frames @ {fps:.1f} FPS", flush=True)
