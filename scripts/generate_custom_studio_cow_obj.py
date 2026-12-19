"""
Generates an original, Apache-2.0 licensed, multi-part sculpted low-poly studio
Highland Bull Wavefront `.obj` mesh (`data/studio_meshes/studio_highland_bull.obj`)
for verifying real external custom `.obj` studio mesh replacement on Iris Energy's
24-joint quadruped cow rig.

Coordinate convention: Right-handed Y-up meters, facing +Z, hooves resting on Y = 0.0.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np


def _build_tube_part(
    name: str,
    stations: List[Tuple[np.ndarray, float, float, float]],
    slices: int = 10,
    cap_start: float = 0.03,
    cap_end: float = 0.03,
) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds a closed watertight sculpted loft from stations:
      (center_xyz, rx_half_width, ry_top, ry_bot)
    Returns (group_name, verts, uvs, faces).
    """
    n_st = len(stations)
    rings: List[np.ndarray] = []
    uvs: List[List[float]] = []

    for i, (c, rx, ry_top, ry_bot) in enumerate(stations):
        if i == 0:
            tang = stations[1][0] - c
        elif i == n_st - 1:
            tang = c - stations[i - 1][0]
        else:
            tang = stations[i + 1][0] - stations[i - 1][0]
        tn = float(np.linalg.norm(tang))
        t_hat = tang / tn if tn > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)

        ref_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(t_hat, ref_up))) > 0.92:
            ref_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = np.cross(ref_up, t_hat)
        right /= max(float(np.linalg.norm(right)), 1e-6)
        up = np.cross(t_hat, right)
        up /= max(float(np.linalg.norm(up)), 1e-6)

        ring = []
        v_coord = i / max(1, n_st - 1)
        for s in range(slices):
            ang = 2.0 * math.pi * s / slices
            ca, sa = math.cos(ang), math.sin(ang)
            ry = ry_top if sa >= 0.0 else ry_bot
            pt = c + right * (ca * rx) + up * (sa * ry)
            ring.append(pt)
            uvs.append([s / float(slices), v_coord])
        rings.append(np.array(ring, dtype=np.float32))

    verts_list = [r for r in rings]
    # Start cap apex
    t0 = stations[1][0] - stations[0][0]
    t0 /= max(float(np.linalg.norm(t0)), 1e-6)
    p_start = stations[0][0] - t0 * cap_start
    # End cap apex
    t1 = stations[-1][0] - stations[-2][0]
    t1 /= max(float(np.linalg.norm(t1)), 1e-6)
    p_end = stations[-1][0] + t1 * cap_end

    verts = np.vstack(verts_list + [p_start[None, :], p_end[None, :]]).astype(np.float32)
    uvs.append([0.5, 0.0])
    uvs.append([0.5, 1.0])
    uv_arr = np.array(uvs, dtype=np.float32)

    idx_start_cap = n_st * slices
    idx_end_cap = n_st * slices + 1

    faces: List[List[int]] = []
    for i in range(n_st - 1):
        b0 = i * slices
        b1 = (i + 1) * slices
        for s in range(slices):
            sn = (s + 1) % slices
            faces.append([b0 + s, b1 + s, b1 + sn])
            faces.append([b0 + s, b1 + sn, b0 + sn])

    # Cap start
    for s in range(slices):
        sn = (s + 1) % slices
        faces.append([idx_start_cap, sn, s])
    # Cap end
    b_last = (n_st - 1) * slices
    for s in range(slices):
        sn = (s + 1) % slices
        faces.append([idx_end_cap, b_last + s, b_last + sn])

    return name, verts, uv_arr, np.array(faces, dtype=np.int32)


def generate_studio_highland_bull_obj(out_path: Path) -> Path:
    parts = []

    # 1. Sculpted Torso Barrel + Heavy Shoulder Hump + Dewlap + Neck + Head + Broad Snout
    torso_stations = [
        (np.array([0.0, 0.66, -0.56], dtype=np.float32), 0.14, 0.13, 0.12),   # Rump
        (np.array([0.0, 0.69, -0.40], dtype=np.float32), 0.21, 0.16, 0.20),   # Pelvis
        (np.array([0.0, 0.71, -0.18], dtype=np.float32), 0.24, 0.18, 0.24),   # Lumbar barrel
        (np.array([0.0, 0.76, 0.06], dtype=np.float32), 0.26, 0.25, 0.27),    # Thoracic shoulder hump & brisket
        (np.array([0.0, 0.80, 0.22], dtype=np.float32), 0.20, 0.22, 0.24),    # Deep bull dewlap
        (np.array([0.0, 0.86, 0.36], dtype=np.float32), 0.15, 0.17, 0.18),    # Neck crest
        (np.array([0.0, 0.94, 0.52], dtype=np.float32), 0.14, 0.14, 0.13),    # Cranium
        (np.array([0.0, 0.89, 0.68], dtype=np.float32), 0.10, 0.08, 0.09),    # Bridge of nose
        (np.array([0.0, 0.83, 0.77], dtype=np.float32), 0.085, 0.065, 0.07),  # Broad bovine muzzle
    ]
    parts.append(_build_tube_part("Torso_Head_Snout", torso_stations, slices=12, cap_start=0.05, cap_end=0.04))

    # 2. Sweeping Highland Longhorns (Left & Right)
    for side, sgn in (("Left", -1.0), ("Right", 1.0)):
        horn_st = [
            (np.array([sgn * 0.10, 1.03, 0.52], dtype=np.float32), 0.036, 0.036, 0.036),
            (np.array([sgn * 0.24, 1.04, 0.56], dtype=np.float32), 0.030, 0.030, 0.030),
            (np.array([sgn * 0.37, 1.11, 0.62], dtype=np.float32), 0.022, 0.022, 0.022),
            (np.array([sgn * 0.42, 1.24, 0.66], dtype=np.float32), 0.010, 0.010, 0.010),
        ]
        parts.append(_build_tube_part(f"Horn_{side}", horn_st, slices=8, cap_start=0.01, cap_end=0.025))

        ear_st = [
            (np.array([sgn * 0.12, 0.96, 0.47], dtype=np.float32), 0.025, 0.025, 0.025),
            (np.array([sgn * 0.22, 0.95, 0.44], dtype=np.float32), 0.032, 0.022, 0.022),
            (np.array([sgn * 0.28, 0.92, 0.42], dtype=np.float32), 0.014, 0.012, 0.012),
        ]
        parts.append(_build_tube_part(f"Ear_{side}", ear_st, slices=6, cap_start=0.01, cap_end=0.015))

    # 3. Four Sculpted Muscular Legs with Flared Hooves resting at Y=0.0
    for side, sgn in (("Left", -1.0), ("Right", 1.0)):
        front_st = [
            (np.array([sgn * 0.16, 0.72, 0.10], dtype=np.float32), 0.088, 0.088, 0.088),  # Scapula/upper arm
            (np.array([sgn * 0.155, 0.46, 0.10], dtype=np.float32), 0.062, 0.062, 0.062), # Foreknee
            (np.array([sgn * 0.15, 0.21, 0.10], dtype=np.float32), 0.044, 0.044, 0.044),  # Cannon/ankle
            (np.array([sgn * 0.15, 0.08, 0.13], dtype=np.float32), 0.048, 0.048, 0.048),  # Fetlock
            (np.array([sgn * 0.15, 0.02, 0.15], dtype=np.float32), 0.062, 0.062, 0.062),  # Flared hoof
        ]
        parts.append(_build_tube_part(f"Front{side}_Leg", front_st, slices=8, cap_start=0.02, cap_end=0.02))

        back_st = [
            (np.array([sgn * 0.165, 0.68, -0.38], dtype=np.float32), 0.102, 0.102, 0.102), # Muscular thigh/hip
            (np.array([sgn * 0.155, 0.43, -0.44], dtype=np.float32), 0.070, 0.070, 0.070), # Stifle/knee
            (np.array([sgn * 0.15, 0.22, -0.40], dtype=np.float32), 0.046, 0.046, 0.046),  # Hock
            (np.array([sgn * 0.15, 0.08, -0.37], dtype=np.float32), 0.048, 0.048, 0.048),  # Fetlock
            (np.array([sgn * 0.15, 0.02, -0.35], dtype=np.float32), 0.062, 0.062, 0.062),  # Flared hoof
        ]
        parts.append(_build_tube_part(f"Back{side}_Leg", back_st, slices=8, cap_start=0.02, cap_end=0.02))

    # 4. Sculpted Tail with Tufted Switch
    tail_st = [
        (np.array([0.0, 0.68, -0.55], dtype=np.float32), 0.045, 0.045, 0.045),
        (np.array([0.0, 0.56, -0.74], dtype=np.float32), 0.030, 0.030, 0.030),
        (np.array([0.0, 0.44, -0.87], dtype=np.float32), 0.022, 0.022, 0.022),
        (np.array([0.0, 0.37, -0.94], dtype=np.float32), 0.044, 0.044, 0.044),  # Tuft
    ]
    parts.append(_build_tube_part("Tail_Tuft", tail_st, slices=8, cap_start=0.015, cap_end=0.03))

    # Compute smooth per-vertex normals across each part and write standard Wavefront OBJ
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# Leocherd Iris Energy - Original Custom Studio Highland Bull OBJ (Apache-2.0)",
        "# Coordinate System: Right-handed Y-up meters, facing +Z, hooves at Y=0.0",
        "o StudioHighlandBull",
    ]
    v_offset = 1
    total_v = 0
    total_f = 0
    for gname, verts, uvs, faces in parts:
        # Compute per-vertex normals
        norms = np.zeros_like(verts, dtype=np.float32)
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        for c in range(3):
            np.add.at(norms, faces[:, c], fn)
        lens = np.linalg.norm(norms, axis=1, keepdims=True)
        norms = np.where(lens > 1e-8, norms / np.maximum(lens, 1e-8), np.array([0.0, 1.0, 0.0], dtype=np.float32))

        lines.append(f"g {gname}")
        for x, y, z in verts:
            lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
        for u, v_t in uvs:
            lines.append(f"vt {u:.6f} {v_t:.6f}")
        for nx, ny, nz in norms:
            lines.append(f"vn {nx:.6f} {ny:.6f} {nz:.6f}")
        for a, b, c in faces:
            ia, ib, ic = a + v_offset, b + v_offset, c + v_offset
            lines.append(f"f {ia}/{ia}/{ia} {ib}/{ib}/{ib} {ic}/{ic}/{ic}")
        v_offset += len(verts)
        total_v += len(verts)
        total_f += len(faces)

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Generated custom studio OBJ: {out_path} ({total_v} verts, {total_f} tris, {len(parts)} groups)")
    return out_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    generate_studio_highland_bull_obj(root / "data" / "studio_meshes" / "studio_highland_bull.obj")
