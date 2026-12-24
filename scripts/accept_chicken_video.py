#!/usr/bin/env python3
"""
Drop-in M1 Single-Clip Chicken Acceptance Runner (`scripts/accept_chicken_video.py`).

Usage (keep private clips outside the public repo!):
    python scripts/accept_chicken_video.py path/to/private_chicken.mp4 \\
        [--initial-box x1,y1,x2,y2] \\
        [--labels path/to/human_labels.json] \\
        [--output-dir outputs/private_chicken_acceptance] \\
        [--max-frames 0]

Runs the latest NO-SINE, single-bird-locked, zoom-invariant avian pipeline and produces:
  - ONE continuous side-by-side video: `three_panel_source_2d_3d.mp4` (source | 2D keypoints + bbox | 3D mesh)
  - `single_bird_crop.mp4`
  - `.blend`, `.fbx` (native FPS), `.gltf`, `.glb`, Khronos + Blender audits
  - `PCK@0.05` and `PCK@0.10` with the exact pixel distance each threshold allows (when `--labels` is supplied)
  - Causal still-frame (`0.0 deg / 0.0 m`) and time-reversal (`r = 1.0`) checks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.eval_avian_causal_and_metrics import run_clip


def _count_frames(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n <= 0:
        n = 0
        while cap.read()[0]:
            n += 1
    cap.release()
    return max(1, n)


def main() -> None:
    p = argparse.ArgumentParser(description="Run single-clip M1 chicken acceptance workflow (NO-SINE, single-bird lock).")
    p.add_argument("video_path", help="Path to chicken MP4 recording (keep private clips outside git repo)")
    p.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "mateen_chicken_acceptance"))
    p.add_argument("--max-frames", type=int, default=0, help="0 = process full clip (up to 900 frames @ 15 FPS)")
    p.add_argument("--initial-box", default=None, help="Optional single-bird seed box: x1,y1,x2,y2 in pixels")
    p.add_argument("--labels", default=None, help="Optional human-checked labels JSON (reports PCK@0.05, PCK@0.10 & allowed px)")
    args = p.parse_args()

    vp = Path(args.video_path).resolve()
    if not vp.exists():
        print(f"[ERROR] Video not found: {vp}")
        sys.exit(1)

    max_f = args.max_frames if args.max_frames > 0 else min(900, _count_frames(vp))
    labels_p = Path(args.labels).resolve() if args.labels else None
    out_root = Path(args.output_dir).resolve()
    res = run_clip(
        vp,
        out_root,
        vp.stem,
        max_frames=max_f,
        license_str="Partner-supplied private acceptance clip (do not commit)",
        source_str=str(vp.name),
        initial_box=args.initial_box,
        labels_path=labels_p,
    )
    rep = out_root / f"{vp.stem}_acceptance_report.json"
    rep.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"\n[DONE] Acceptance report saved to {rep}")


if __name__ == "__main__":
    main()
