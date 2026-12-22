#!/usr/bin/env python3
"""
Stitches a 3-panel comparison video & contact sheet:
    SOURCE VIDEO | IRIS AVIAN RIG (NO SINE) | MOCAPANYTHING V2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import cv2
import numpy as np


def _read_frames(path: Path, max_frames: int = 120) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    out: List[np.ndarray] = []
    while len(out) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def build_three_way(
    src_mp4: Path,
    iris_panel_mp4: Path,
    v2_mp4: Path,
    out_mp4: Path,
    out_sheet: Path,
    label: str,
    tw: int = 426,
    th: int = 320,
) -> dict:
    src = _read_frames(src_mp4)
    iris_all = _read_frames(iris_panel_mp4)
    v2 = _read_frames(v2_mp4)
    n = min(len(src), len(iris_all), len(v2)) if (src and iris_all and v2) else 0
    if n == 0:
        raise RuntimeError(f"Empty video input: src={len(src)} iris={len(iris_all)} v2={len(v2)}")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (tw * 3, th))
    rows: List[np.ndarray] = []
    for i in range(n):
        p_s = cv2.resize(src[i], (tw, th))
        # Rightmost third of our 3-panel iris MP4 is the 3D rig view
        ir = iris_all[i]
        iw = ir.shape[1]
        p_i = cv2.resize(ir[:, (2 * iw) // 3 :], (tw, th))
        p_v = cv2.resize(v2[i], (tw, th))
        # Paint clean header strip so overlaid panel labels never collide with baked sub-panel titles
        cv2.rectangle(p_s, (0, 0), (tw, 28), (18, 22, 28), -1)
        cv2.rectangle(p_i, (0, 0), (tw, 28), (18, 22, 28), -1)
        cv2.rectangle(p_v, (0, 0), (tw, 28), (18, 22, 28), -1)
        cv2.putText(p_s, f"SOURCE: {label} f{i + 1}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p_i, f"IRIS AVIAN (NO SINE) f{i + 1}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 255, 180), 1, cv2.LINE_AA)
        cv2.putText(p_v, f"MOCAPANYTHING V2 f{i + 1}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 190, 120), 1, cv2.LINE_AA)
        row = np.hstack([p_s, p_i, p_v])
        vw.write(row)
        rows.append(row)
    vw.release()

    idxs = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
    cv2.imwrite(str(out_sheet), np.vstack([rows[k] for k in idxs]))
    return {"ok": True, "frames": n, "mp4": str(out_mp4), "sheet": str(out_sheet)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--iris", required=True)
    ap.add_argument("--v2", required=True)
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--out-sheet", required=True)
    ap.add_argument("--label", default="chicken")
    args = ap.parse_args()
    print(json.dumps(build_three_way(Path(args.src), Path(args.iris), Path(args.v2), Path(args.out_mp4), Path(args.out_sheet), args.label), indent=2))
