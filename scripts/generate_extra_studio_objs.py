"""
Generates two additional distinctly proportioned, Apache-2.0 custom studio Wavefront `.obj`
quadruped meshes with companion `.mtl` + painted UV textures to verify studio mesh
replacement across varied proportions, orientation alignment, and texture preservation:

  1. `data/studio_meshes/studio_broad_bison.obj` (+ `.mtl` + `studio_broad_bison_tex.png`)
     - Stocky, heavy-shouldered bison (+38% wider thorax, huge shoulder hump, short stout legs)
  2. `data/studio_meshes/studio_slender_calf.obj` (+ `.mtl` + `studio_slender_calf_tex.png`)
     - Slender, taller juvenile/deer-like proportions (-25% narrower torso, taller legs, longer neck)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_custom_studio_cow_obj import _build_tube_part


def _paint_hide_texture(out_png: Path, base_rgb: Tuple[int, int, int], patch_rgb: Tuple[int, int, int]) -> Path:
    img = Image.new("RGB", (512, 512), base_rgb)
    draw = ImageDraw.Draw(img)
    # Clean organic UV striping & coat patches so texture preservation & UV seams are unmistakably visible
    for y in range(0, 512, 64):
        draw.rectangle([0, y, 512, y + 18], fill=patch_rgb)
    for x in range(32, 480, 96):
        draw.ellipse([x - 22, 110, x + 22, 220], fill=patch_rgb)
        draw.ellipse([x - 18, 300, x + 18, 410], fill=patch_rgb)
    draw.rectangle([8, 8, 504, 504], outline=(235, 225, 200), width=4)
    img.save(out_png)
    return out_png


def _write_obj_with_mtl(
    obj_path: Path,
    obj_name: str,
    parts: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    tex_png: Path,
    rotate_y_deg: float = 0.0,
) -> Path:
    mtl_path = obj_path.with_suffix(".mtl")
    mtl_path.write_text(
        f"# Apache-2.0 Studio Material\nnewmtl StudioHide\nKd 1.0 1.0 1.0\nmap_Kd {tex_png.name}\n",
        encoding="utf-8",
    )
    rad = math.radians(rotate_y_deg)
    c_r, s_r = math.cos(rad), math.sin(rad)
    rot_m = np.array([[c_r, 0.0, s_r], [0.0, 1.0, 0.0], [-s_r, 0.0, c_r]], dtype=np.float32)

    lines = [
        f"# Leocherd Iris Energy - Custom Studio OBJ: {obj_name} (Apache-2.0)",
        f"# Authored Y-up; forward_yaw_deg={rotate_y_deg}",
        f"mtllib {mtl_path.name}",
        f"o {obj_name}",
        "usemtl StudioHide",
    ]
    v_off = 1
    total_v, total_f = 0, 0
    for gname, verts, uvs, faces in parts:
        vr = (verts @ rot_m.T).astype(np.float32)
        norms = np.zeros_like(vr, dtype=np.float32)
        v0, v1, v2 = vr[faces[:, 0]], vr[faces[:, 1]], vr[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        for c in range(3):
            np.add.at(norms, faces[:, c], fn)
        lens = np.linalg.norm(norms, axis=1, keepdims=True)
        norms = np.where(lens > 1e-8, norms / np.maximum(lens, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))
        lines.append(f"g {gname}")
        for x, y, z in vr:
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
        for u, vt in uvs:
            lines.append(f"vt {u:.6f} {vt:.6f}")
        for nx, ny, nz in norms:
            lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")
        for a, b, cc in faces:
            ia, ib, ic = a + v_off, b + v_off, cc + v_off
            lines.append(f"f {ia}/{ia}/{ia} {ib}/{ib}/{ib} {ic}/{ic}/{ic}")
        v_off += len(vr)
        total_v += len(vr)
        total_f += len(faces)
    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] {obj_path.name}: {total_v} verts, {total_f} tris, texture={tex_png.name}")
    return obj_path


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data" / "studio_meshes"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Broad Stocky Bison (+38% wider chest, towering hump, thick short legs)
    bison_parts = [
        _build_tube_part("Torso_Hump_Head", [
            (np.array([0.0, 0.64, -0.52], dtype=np.float32), 0.16, 0.14, 0.14),
            (np.array([0.0, 0.69, -0.36], dtype=np.float32), 0.24, 0.20, 0.22),
            (np.array([0.0, 0.72, -0.14], dtype=np.float32), 0.29, 0.25, 0.26),
            (np.array([0.0, 0.80, 0.10], dtype=np.float32), 0.34, 0.34, 0.31),
            (np.array([0.0, 0.84, 0.28], dtype=np.float32), 0.26, 0.26, 0.28),
            (np.array([0.0, 0.86, 0.44], dtype=np.float32), 0.20, 0.20, 0.21),
            (np.array([0.0, 0.84, 0.59], dtype=np.float32), 0.17, 0.16, 0.18),
            (np.array([0.0, 0.76, 0.72], dtype=np.float32), 0.11, 0.08, 0.09),
        ], slices=12, cap_start=0.04, cap_end=0.04),
    ]
    for side, sgn in (("Left", -1.0), ("Right", 1.0)):
        bison_parts.append(_build_tube_part(f"Horn_{side}", [
            (np.array([sgn * 0.14, 0.94, 0.52], dtype=np.float32), 0.036, 0.036, 0.036),
            (np.array([sgn * 0.26, 1.00, 0.54], dtype=np.float32), 0.028, 0.028, 0.028),
            (np.array([sgn * 0.24, 1.11, 0.58], dtype=np.float32), 0.012, 0.012, 0.012),
        ], slices=6, cap_start=0.01, cap_end=0.02))
        bison_parts.append(_build_tube_part(f"Front{side}_Leg", [
            (np.array([sgn * 0.18, 0.70, 0.11], dtype=np.float32), 0.115, 0.115, 0.115),
            (np.array([sgn * 0.17, 0.44, 0.11], dtype=np.float32), 0.085, 0.085, 0.085),
            (np.array([sgn * 0.16, 0.19, 0.11], dtype=np.float32), 0.062, 0.062, 0.062),
            (np.array([sgn * 0.16, 0.02, 0.14], dtype=np.float32), 0.075, 0.075, 0.075),
        ], slices=8, cap_start=0.02, cap_end=0.02))
        bison_parts.append(_build_tube_part(f"Back{side}_Leg", [
            (np.array([sgn * 0.17, 0.66, -0.37], dtype=np.float32), 0.115, 0.115, 0.115),
            (np.array([sgn * 0.16, 0.42, -0.43], dtype=np.float32), 0.082, 0.082, 0.082),
            (np.array([sgn * 0.155, 0.21, -0.39], dtype=np.float32), 0.060, 0.060, 0.060),
            (np.array([sgn * 0.155, 0.02, -0.35], dtype=np.float32), 0.072, 0.072, 0.072),
        ], slices=8, cap_start=0.02, cap_end=0.02))
    bison_parts.append(_build_tube_part("Tail", [
        (np.array([0.0, 0.66, -0.52], dtype=np.float32), 0.045, 0.045, 0.045),
        (np.array([0.0, 0.50, -0.72], dtype=np.float32), 0.028, 0.028, 0.028),
        (np.array([0.0, 0.36, -0.84], dtype=np.float32), 0.052, 0.052, 0.052),
    ], slices=6, cap_start=0.01, cap_end=0.02))
    bison_tex = _paint_hide_texture(out_dir / "studio_broad_bison_tex.png", (92, 62, 42), (146, 102, 68))
    _write_obj_with_mtl(out_dir / "studio_broad_bison.obj", "StudioBroadBison", bison_parts, bison_tex, rotate_y_deg=0.0)

    # 2. Slender Tall Calf / Cervid (-25% narrower torso, longer slim legs, authored facing +X to test auto-rotation!)
    calf_parts = [
        _build_tube_part("Torso_SlimNeck_Head", [
            (np.array([0.0, 0.68, -0.52], dtype=np.float32), 0.095, 0.095, 0.085),
            (np.array([0.0, 0.71, -0.34], dtype=np.float32), 0.145, 0.125, 0.145),
            (np.array([0.0, 0.73, -0.14], dtype=np.float32), 0.160, 0.135, 0.165),
            (np.array([0.0, 0.76, 0.08], dtype=np.float32), 0.165, 0.165, 0.175),
            (np.array([0.0, 0.87, 0.28], dtype=np.float32), 0.100, 0.115, 0.105),
            (np.array([0.0, 0.99, 0.44], dtype=np.float32), 0.090, 0.095, 0.095),
            (np.array([0.0, 1.01, 0.56], dtype=np.float32), 0.095, 0.090, 0.085),
            (np.array([0.0, 0.96, 0.70], dtype=np.float32), 0.058, 0.048, 0.052),
        ], slices=10, cap_start=0.03, cap_end=0.03),
    ]
    for side, sgn in (("Left", -1.0), ("Right", 1.0)):
        calf_parts.append(_build_tube_part(f"Ear_{side}", [
            (np.array([sgn * 0.08, 1.06, 0.50], dtype=np.float32), 0.022, 0.022, 0.022),
            (np.array([sgn * 0.17, 1.14, 0.46], dtype=np.float32), 0.030, 0.018, 0.018),
            (np.array([sgn * 0.22, 1.20, 0.43], dtype=np.float32), 0.010, 0.010, 0.010),
        ], slices=6, cap_start=0.01, cap_end=0.015))
        calf_parts.append(_build_tube_part(f"Front{side}_Leg", [
            (np.array([sgn * 0.13, 0.72, 0.10], dtype=np.float32), 0.056, 0.056, 0.056),
            (np.array([sgn * 0.13, 0.45, 0.10], dtype=np.float32), 0.038, 0.038, 0.038),
            (np.array([sgn * 0.13, 0.20, 0.10], dtype=np.float32), 0.028, 0.028, 0.028),
            (np.array([sgn * 0.13, 0.02, 0.14], dtype=np.float32), 0.040, 0.040, 0.040),
        ], slices=8, cap_start=0.015, cap_end=0.015))
        calf_parts.append(_build_tube_part(f"Back{side}_Leg", [
            (np.array([sgn * 0.13, 0.69, -0.37], dtype=np.float32), 0.068, 0.068, 0.068),
            (np.array([sgn * 0.13, 0.43, -0.44], dtype=np.float32), 0.044, 0.044, 0.044),
            (np.array([sgn * 0.13, 0.22, -0.39], dtype=np.float32), 0.030, 0.030, 0.030),
            (np.array([sgn * 0.13, 0.02, -0.35], dtype=np.float32), 0.040, 0.040, 0.040),
        ], slices=8, cap_start=0.015, cap_end=0.015))
    calf_parts.append(_build_tube_part("Tail", [
        (np.array([0.0, 0.69, -0.52], dtype=np.float32), 0.032, 0.032, 0.032),
        (np.array([0.0, 0.54, -0.74], dtype=np.float32), 0.022, 0.022, 0.022),
        (np.array([0.0, 0.41, -0.88], dtype=np.float32), 0.030, 0.030, 0.030),
    ], slices=6, cap_start=0.01, cap_end=0.02))
    calf_tex = _paint_hide_texture(out_dir / "studio_slender_calf_tex.png", (196, 152, 108), (242, 226, 202))
    # Rotate +90 deg so the slender calf is authored facing +X (verifying --forward-axis +X orientation alignment!)
    _write_obj_with_mtl(out_dir / "studio_slender_calf.obj", "StudioSlenderCalf", calf_parts, calf_tex, rotate_y_deg=90.0)


if __name__ == "__main__":
    main()
