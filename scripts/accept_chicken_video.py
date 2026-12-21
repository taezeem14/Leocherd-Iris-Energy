#!/usr/bin/env python3
"""
Drop-in M1 Chicken Acceptance Script for Partner-Supplied Recording (`scripts/accept_chicken_video.py`).

Usage:
    python scripts/accept_chicken_video.py path/to/mateen_chicken.mp4 [--output-dir outputs/mateen_chicken_acceptance]

Runs the full zero-manual-pose-JSON avian pipeline, emits `.blend`, `.fbx`, `.gltf`, `.glb`,
`.bvh`, `motion_quality_report.json`, `confidence_and_limitations_report.json`,
`studio_rig_manifest.json`, and renders a **side-by-side source-vs-animation MP4** + contact sheet.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.verify_m1_avian import _evaluate_clip


def main() -> None:
    p = argparse.ArgumentParser(description="Run M1 chicken acceptance workflow on any supplied MP4.")
    p.add_argument("video_path", help="Path to chicken/bird MP4 recording")
    p.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "mateen_chicken_acceptance"))
    p.add_argument("--max-frames", type=int, default=90)
    args = p.parse_args()

    vp = Path(args.video_path).resolve()
    if not vp.exists():
        print(f"[ERROR] Video not found: {vp}")
        sys.exit(1)

    out_root = Path(args.output_dir).resolve()
    res = _evaluate_clip(
        vp,
        out_root,
        vp.stem,
        max_frames=args.max_frames,
        license_str="Partner-supplied private acceptance clip",
        source_str=str(vp.name),
    )
    rep = out_root / f"{vp.stem}_acceptance_report.json"
    rep.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"\n[DONE] Acceptance report saved to {rep}")


if __name__ == "__main__":
    main()
