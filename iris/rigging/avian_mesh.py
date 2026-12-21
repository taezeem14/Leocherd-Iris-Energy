"""
Sculpted Low-Poly Chicken / Avian Mesh & Plumage UV Atlas Generator (`iris.rigging.avian_mesh`).

Generates an oriented, closed, watertight 2-manifold (`0` open boundary edges)
bird mesh adapted to BOTH:
  - Folded-wing ground birds / chickens (`AvianMorphology`, ~0.52 m tall):
    teardrop keel torso, S-neck, rounded head, crimson serrated comb & wattles,
    glossy eyes, curved golden beak, tucked layered flank wings, feathered drumstick
    thighs, slender scaly yellow tarsi, 3 splayed forward toes + 1 rear hallux toe,
    and a 5-blade upturned fanned chicken tail.
  - Outstretched flying birds (`BipedMorphology` legacy fixtures):
    streamlined keel body, broad horizontal airfoil wings, splayed toes, fan tail.

Uses a single 512x512 glTF-standard UV atlas (`generate_avian_chicken_texture`) so
comb/wattles, beak/legs/toes, cream-buff plumage, barred russet wings, glossy slate
tail, and obsidian eyes render faithfully in Blender, FBX, glTF, GLB, Unity, and UE5
with a single draw call and zero extra material slots.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from iris.export.gltf import GltfExporter
from iris.rigging.quadruped_mesh import build_closed_faceted_loft
from iris.rigging.skeleton import Skeleton


# Atlas UV regions (glTF 2.0 spec: u=0 left, v=0 top of PNG image)
UV_BODY = (0.04, 0.46, 0.04, 0.46)      # Cream-white & warm buff plumage
UV_WING = (0.54, 0.96, 0.04, 0.46)      # Barred russet-chestnut wing coverts
UV_TAIL = (0.04, 0.46, 0.54, 0.96)      # Glossy slate-bronze tail fan
UV_COMB = (0.54, 0.71, 0.54, 0.71)      # Crimson-red comb & wattles
UV_BEAK_LEG = (0.79, 0.96, 0.54, 0.71)  # Golden-ochre beak & scaly yellow legs/toes
UV_EYE = (0.54, 0.96, 0.79, 0.96)       # Dark glossy obsidian eye


def _remap_uv(uv: np.ndarray, region: Tuple[float, float, float, float]) -> np.ndarray:
    u0, u1, v0, v1 = region
    out = np.empty_like(uv, dtype=np.float32)
    u_src = np.mod(uv[:, 0], 1.0)
    v_src = np.mod(uv[:, 1], 1.0)
    out[:, 0] = u0 + u_src * (u1 - u0)
    out[:, 1] = v0 + v_src * (v1 - v0)
    return out


def _part_with_uv(
    part: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    region: Tuple[float, float, float, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v, n, uv, f, ji, jw = part
    return v, n, _remap_uv(uv, region), f, ji, jw


def generate_avian_chicken_texture(size: int = 512) -> np.ndarray:
    """
    Generates a crisp 512x512 RGB uint8 chicken plumage atlas texture matching
    `UV_BODY`, `UV_WING`, `UV_TAIL`, `UV_COMB`, `UV_BEAK_LEG`, and `UV_EYE`.
    """
    img = np.zeros((size, size, 3), dtype=np.uint8)
    half = size // 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(max(1, size - 1))
    v = yy / float(max(1, size - 1))

    # 1. Top-Left: Warm cream-buff chicken body plumage with soft scalloped feather barbs
    scallop = 0.5 + 0.5 * np.sin(u * 42.0 * math.pi + np.sin(v * 20.0 * math.pi) * 0.9)
    row_shade = 0.5 + 0.5 * np.sin(v * 32.0 * math.pi + (np.floor(u * 18.0) % 2) * math.pi)
    pat = 0.6 * scallop + 0.4 * row_shade
    body_r = np.clip(226.0 - 28.0 * pat, 175, 244)
    body_g = np.clip(208.0 - 38.0 * pat, 148, 228)
    body_b = np.clip(176.0 - 46.0 * pat, 112, 200)
    # Warm russet saddle/breast tint toward lower half of quadrant
    tint = np.clip((v - 0.12) * 2.2, 0.0, 1.0)
    body_r = np.clip(body_r + 8.0 * tint, 0, 255)
    body_g = np.clip(body_g - 18.0 * tint, 0, 255)
    body_b = np.clip(body_b - 28.0 * tint, 0, 255)
    img[:half, :half, 0] = body_r[:half, :half].astype(np.uint8)
    img[:half, :half, 1] = body_g[:half, :half].astype(np.uint8)
    img[:half, :half, 2] = body_b[:half, :half].astype(np.uint8)

    # 2. Top-Right: Barred chestnut-russet & dark umber wing feathers
    bar = 0.5 + 0.5 * np.sin(v * 28.0 * math.pi + 0.6 * np.sin(u * 16.0 * math.pi))
    rib = 0.5 + 0.5 * np.cos(u * 52.0 * math.pi)
    w_r = np.clip(142.0 + 48.0 * bar - 22.0 * rib, 68, 205)
    w_g = np.clip(80.0 + 34.0 * bar - 16.0 * rib, 38, 138)
    w_b = np.clip(46.0 + 18.0 * bar - 10.0 * rib, 22, 85)
    img[:half, half:, 0] = w_r[:half, half:].astype(np.uint8)
    img[:half, half:, 1] = w_g[:half, half:].astype(np.uint8)
    img[:half, half:, 2] = w_b[:half, half:].astype(np.uint8)

    # 3. Bottom-Left: Glossy dark slate-bronze tail fan with subtle teal sheen
    shaft = 0.5 + 0.5 * np.sin(u * 38.0 * math.pi)
    sheen = 0.5 + 0.5 * np.cos((v - 0.5) * 14.0 * math.pi)
    t_r = np.clip(38.0 + 22.0 * shaft + 12.0 * sheen, 22, 84)
    t_g = np.clip(48.0 + 28.0 * shaft + 22.0 * sheen, 28, 108)
    t_b = np.clip(46.0 + 22.0 * shaft + 18.0 * sheen, 28, 96)
    img[half:, :half, 0] = t_r[half:, :half].astype(np.uint8)
    img[half:, :half, 1] = t_g[half:, :half].astype(np.uint8)
    img[half:, :half, 2] = t_b[half:, :half].astype(np.uint8)

    # 4. Mid-Right Left Box: Crimson-red comb & wattles
    q3 = int(size * 0.75)
    pebble = 0.5 + 0.5 * np.sin(u * 60.0 * math.pi) * np.sin(v * 60.0 * math.pi)
    img[half:q3, half:q3, 0] = np.clip(198.0 + 26.0 * pebble[half:q3, half:q3], 0, 255).astype(np.uint8)
    img[half:q3, half:q3, 1] = np.clip(34.0 + 16.0 * pebble[half:q3, half:q3], 0, 255).astype(np.uint8)
    img[half:q3, half:q3, 2] = np.clip(30.0 + 12.0 * pebble[half:q3, half:q3], 0, 255).astype(np.uint8)

    # 5. Mid-Right Right Box: Golden-ochre beak & scaly yellow legs/toes
    scales = 0.5 + 0.5 * np.sin(v * 70.0 * math.pi)
    img[half:q3, q3:, 0] = np.clip(222.0 + 20.0 * scales[half:q3, q3:], 0, 255).astype(np.uint8)
    img[half:q3, q3:, 1] = np.clip(162.0 + 26.0 * scales[half:q3, q3:], 0, 255).astype(np.uint8)
    img[half:q3, q3:, 2] = np.clip(52.0 + 16.0 * scales[half:q3, q3:], 0, 255).astype(np.uint8)

    # 6. Bottom-Right Box: Dark obsidian eye with faint amber iris rim
    img[q3:, half:, 0] = 24
    img[q3:, half:, 1] = 20
    img[q3:, half:, 2] = 18
    return img


def _merge_parts(
    parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    all_v, all_n, all_uv, all_f, all_ji, all_jw = [], [], [], [], [], []
    off = 0
    for v, n, uv, f, ji, jw in parts:
        if len(v) == 0:
            continue
        all_v.append(v)
        all_n.append(n)
        all_uv.append(uv)
        all_f.append(f + off)
        all_ji.append(ji)
        all_jw.append(jw)
        off += len(v)
    verts = np.vstack(all_v).astype(np.float32)
    norms = np.vstack(all_n).astype(np.float32)
    uvs = np.vstack(all_uv).astype(np.float32)
    faces = np.vstack(all_f).astype(np.uint32)
    ji, jw = GltfExporter.sanitize_skin_influences(np.vstack(all_ji), np.vstack(all_jw))
    return verts, norms, uvs, faces, ji, jw


def _make_simple_tube(
    pts: List[np.ndarray],
    jidxs: List[int],
    radii: List[Tuple[float, float]],
    slices: int = 8,
    cap_start: float = 0.004,
    cap_end: float = 0.004,
    up_hint: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    stations = []
    n_pts = len(pts)
    for k in range(n_pts):
        if k == 0:
            tang = pts[1] - pts[0]
            w = [(jidxs[0], 0.85), (jidxs[min(1, n_pts - 1)], 0.15)]
        elif k == n_pts - 1:
            tang = pts[-1] - pts[-2]
            w = [(jidxs[-1], 0.90), (jidxs[max(0, n_pts - 2)], 0.10)]
        else:
            tang = pts[k + 1] - pts[k - 1]
            w = [(jidxs[k], 0.72), (jidxs[k - 1], 0.14), (jidxs[k + 1], 0.14)]
        rx, ry = radii[k]
        st = {
            "center": pts[k],
            "tangent": tang,
            "rx": rx,
            "ry_top": ry,
            "ry_bot": ry,
            "weights": w,
        }
        if up_hint is not None:
            st["up_hint"] = up_hint
        stations.append(st)
    return build_closed_faceted_loft(stations, slices=slices, cap_offset_start=cap_start, cap_offset_end=cap_end)


def build_sculpted_avian_mesh(
    skeleton: Skeleton,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds a watertight sculpted chicken / bird mesh bound to `skeleton`."""
    j_map = {n: i for i, n in enumerate(skeleton.joints.keys())}

    def jpos(name: str) -> np.ndarray:
        return skeleton.joints[name].rest_world_pos.astype(np.float32)

    def jidx(name: str) -> int:
        return j_map[name]

    p_hips = jpos("Hips")
    p_sp = jpos("Spine")
    p_ch = jpos("Chest")
    p_nk = jpos("Neck")
    p_hd = jpos("Head")
    p_lwb = jpos("LeftWing_Base")
    p_lwt = jpos("LeftWing_Tip")

    body_len = max(0.08, float(np.linalg.norm(p_ch - p_hips)))
    s = body_len / 0.163  # 1.0 on default AvianMorphology chicken (~0.52 m tall)
    wing_spread = float(abs(p_lwt[0] - p_lwb[0]))
    is_folded_ground_bird = wing_spread < (1.4 * body_len)

    parts = []

    # 1. Plump Teardrop Keel Torso -> Graceful S-Neck -> Cranium (cream-buff plumage UV)
    has_beak = "Beak" in skeleton.joints
    beak_end = jpos("Beak") if has_beak else (p_hd + np.array([0.0, -0.011, 0.062], dtype=np.float32) * s)
    head_idx = jidx("Head")
    beak_idx = jidx("Beak") if has_beak else head_idx
    fwd_head = beak_end - p_hd
    fwd_head_len = max(1e-4, float(np.linalg.norm(fwd_head)))
    fwd_head_u = fwd_head / fwd_head_len

    # Slimmer sleek fuselage radii for airborne hawks/kites vs plump ground chickens
    if is_folded_ground_bird:
        torso_st = [
            {"center": p_hips + np.array([0.0, 0.008, -0.062], dtype=np.float32) * s, "tangent": p_sp - p_hips, "rx": 0.048 * s, "ry_top": 0.040 * s, "ry_bot": 0.052 * s, "weights": [(jidx("Hips"), 1.0)]},
            {"center": p_hips + np.array([0.0, -0.004, -0.008], dtype=np.float32) * s, "tangent": p_sp - p_hips, "rx": 0.086 * s, "ry_top": 0.056 * s, "ry_bot": 0.092 * s, "weights": [(jidx("Hips"), 0.78), (jidx("Spine"), 0.22)]},
            {"center": p_sp + np.array([0.0, -0.010, 0.0], dtype=np.float32) * s, "tangent": p_ch - p_hips, "rx": 0.106 * s, "ry_top": 0.068 * s, "ry_bot": 0.122 * s, "pinch_bot_x": 0.78, "weights": [(jidx("Spine"), 0.65), (jidx("Chest"), 0.25), (jidx("Hips"), 0.10)]},
            {"center": p_ch + np.array([0.0, -0.010, 0.018], dtype=np.float32) * s, "tangent": p_nk - p_sp, "rx": 0.098 * s, "ry_top": 0.062 * s, "ry_bot": 0.112 * s, "pinch_bot_x": 0.74, "weights": [(jidx("Chest"), 0.80), (jidx("Neck"), 0.20)]},
            {"center": 0.55 * p_ch + 0.45 * p_nk + np.array([0.0, 0.004, 0.012], dtype=np.float32) * s, "tangent": p_nk - p_ch, "rx": 0.062 * s, "ry_top": 0.056 * s, "ry_bot": 0.068 * s, "weights": [(jidx("Chest"), 0.35), (jidx("Neck"), 0.65)]},
            {"center": p_nk, "tangent": p_hd - p_ch, "rx": 0.048 * s, "ry_top": 0.046 * s, "ry_bot": 0.052 * s, "weights": [(jidx("Neck"), 0.78), (head_idx, 0.22)]},
            {"center": p_hd + np.array([0.0, 0.004, 0.002], dtype=np.float32) * s, "tangent": fwd_head_u, "rx": 0.043 * s, "ry_top": 0.042 * s, "ry_bot": 0.040 * s, "weights": [(head_idx, 0.94), (jidx("Neck"), 0.06)]},
            {"center": p_hd + fwd_head_u * (0.026 * s), "tangent": fwd_head_u, "rx": 0.022 * s, "ry_top": 0.022 * s, "ry_bot": 0.020 * s, "weights": [(head_idx, 1.0)]},
        ]
    else:
        torso_st = [
            {"center": p_hips + np.array([0.0, 0.0, -0.048], dtype=np.float32) * s, "tangent": p_sp - p_hips, "rx": 0.036 * s, "ry_top": 0.026 * s, "ry_bot": 0.028 * s, "weights": [(jidx("Hips"), 1.0)]},
            {"center": p_hips, "tangent": p_sp - p_hips, "rx": 0.056 * s, "ry_top": 0.038 * s, "ry_bot": 0.044 * s, "weights": [(jidx("Hips"), 0.78), (jidx("Spine"), 0.22)]},
            {"center": p_sp, "tangent": p_ch - p_hips, "rx": 0.068 * s, "ry_top": 0.042 * s, "ry_bot": 0.056 * s, "weights": [(jidx("Spine"), 0.65), (jidx("Chest"), 0.25), (jidx("Hips"), 0.10)]},
            {"center": p_ch, "tangent": p_nk - p_sp, "rx": 0.064 * s, "ry_top": 0.040 * s, "ry_bot": 0.052 * s, "weights": [(jidx("Chest"), 0.80), (jidx("Neck"), 0.20)]},
            {"center": p_nk, "tangent": p_hd - p_ch, "rx": 0.038 * s, "ry_top": 0.032 * s, "ry_bot": 0.036 * s, "weights": [(jidx("Neck"), 0.78), (head_idx, 0.22)]},
            {"center": p_hd, "tangent": fwd_head_u, "rx": 0.036 * s, "ry_top": 0.032 * s, "ry_bot": 0.030 * s, "weights": [(head_idx, 0.94), (jidx("Neck"), 0.06)]},
            {"center": p_hd + fwd_head_u * (0.024 * s), "tangent": fwd_head_u, "rx": 0.020 * s, "ry_top": 0.019 * s, "ry_bot": 0.018 * s, "weights": [(head_idx, 1.0)]},
        ]
    parts.append(_part_with_uv(
        build_closed_faceted_loft(torso_st, slices=10, cap_offset_start=0.016 * s, cap_offset_end=0.006 * s),
        UV_BODY,
    ))

    # 2. Separate Curved Golden-Ochre Beak (cleanly colored via UV_BEAK_LEG!)
    beak_base = p_hd + fwd_head_u * (0.020 * s) + np.array([0.0, -0.004, 0.0], dtype=np.float32) * s
    beak_mid = 0.45 * beak_base + 0.55 * beak_end + np.array([0.0, 0.002, 0.0], dtype=np.float32) * s
    beak_tip = beak_end + np.array([0.0, -0.004, 0.004], dtype=np.float32) * s
    beak_st = [
        {"center": beak_base, "tangent": beak_end - beak_base, "rx": 0.015 * s, "ry_top": 0.014 * s, "ry_bot": 0.011 * s, "weights": [(head_idx, 0.70), (beak_idx, 0.30)]},
        {"center": beak_mid, "tangent": beak_tip - beak_base, "rx": 0.009 * s, "ry_top": 0.009 * s, "ry_bot": 0.006 * s, "weights": [(beak_idx, 0.85), (head_idx, 0.15)]},
        {"center": beak_tip, "tangent": beak_tip - beak_mid, "rx": 0.003 * s, "ry_top": 0.003 * s, "ry_bot": 0.002 * s, "weights": [(beak_idx, 1.0)]},
    ]
    parts.append(_part_with_uv(
        build_closed_faceted_loft(beak_st, slices=6, cap_offset_start=0.004 * s, cap_offset_end=0.005 * s),
        UV_BEAK_LEG,
    ))

    # 3. Chicken Comb, Wattles, and Glossy Obsidian Eyes
    if is_folded_ground_bird:
        # Serrated 3-lobe crimson comb crest along crown midline
        comb_base_z = p_hd[2] - 0.012 * s
        comb_pts = [
            np.array([0.0, p_hd[1] + 0.032 * s, comb_base_z + 0.038 * s], dtype=np.float32),
            np.array([0.0, p_hd[1] + 0.062 * s, comb_base_z + 0.024 * s], dtype=np.float32),
            np.array([0.0, p_hd[1] + 0.048 * s, comb_base_z + 0.012 * s], dtype=np.float32),
            np.array([0.0, p_hd[1] + 0.072 * s, comb_base_z - 0.002 * s], dtype=np.float32),
            np.array([0.0, p_hd[1] + 0.046 * s, comb_base_z - 0.014 * s], dtype=np.float32),
            np.array([0.0, p_hd[1] + 0.060 * s, comb_base_z - 0.028 * s], dtype=np.float32),
            np.array([0.0, p_hd[1] + 0.026 * s, comb_base_z - 0.036 * s], dtype=np.float32),
        ]
        comb_st = []
        for k, cp in enumerate(comb_pts):
            if k == 0:
                tang = comb_pts[1] - comb_pts[0]
            elif k == len(comb_pts) - 1:
                tang = comb_pts[-1] - comb_pts[-2]
            else:
                tang = comb_pts[k + 1] - comb_pts[k - 1]
            # Tall, thin fleshy crest lobe
            ry_val = (0.016 if k in (1, 3, 5) else 0.010) * s
            comb_st.append({
                "center": cp,
                "tangent": tang,
                "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32),
                "rx": 0.0065 * s,
                "ry_top": ry_val,
                "ry_bot": 0.016 * s,
                "weights": [(head_idx, 1.0)],
            })
        parts.append(_part_with_uv(
            build_closed_faceted_loft(comb_st, slices=6, cap_offset_start=0.005 * s, cap_offset_end=0.006 * s),
            UV_COMB,
        ))

        # Twin drooping crimson wattles under chin / beak root
        for side_s in (-1.0, 1.0):
            w_top = p_hd + np.array([side_s * 0.009, -0.018, 0.026], dtype=np.float32) * s
            w_mid = p_hd + np.array([side_s * 0.011, -0.036, 0.028], dtype=np.float32) * s
            w_bot = p_hd + np.array([side_s * 0.010, -0.052, 0.026], dtype=np.float32) * s
            parts.append(_part_with_uv(
                _make_simple_tube(
                    [w_top, w_mid, w_bot],
                    [head_idx, head_idx, head_idx],
                    [(0.005 * s, 0.007 * s), (0.006 * s, 0.010 * s), (0.004 * s, 0.006 * s)],
                    slices=6, cap_start=0.003 * s, cap_end=0.004 * s,
                ),
                UV_COMB,
            ))

    # Glossy obsidian eyes on both sides of head (set cleanly outside wider cranium cheeks)
    for side_s in (-1.0, 1.0):
        e_in = p_hd + np.array([side_s * 0.030, 0.009, 0.018], dtype=np.float32) * s
        e_out = p_hd + np.array([side_s * 0.040, 0.009, 0.019], dtype=np.float32) * s
        parts.append(_part_with_uv(
            _make_simple_tube(
                [e_in, e_out],
                [head_idx, head_idx],
                [(0.0075 * s, 0.0075 * s), (0.0055 * s, 0.0055 * s)],
                slices=6, cap_start=0.002 * s, cap_end=0.003 * s,
            ),
            UV_EYE,
        ))

    # 4. Wings: Tucked Feathered Flank Paddles (ground bird) OR Broad Airfoil Blades (flying bird)
    for side in ("Left", "Right"):
        sgn = -1.0 if side == "Left" else 1.0
        pb = jpos(f"{side}Wing_Base")
        pm = jpos(f"{side}Wing_Mid")
        pt = jpos(f"{side}Wing_Tip")
        ib = jidx(f"{side}Wing_Base")
        im = jidx(f"{side}Wing_Mid")
        it = jidx(f"{side}Wing_Tip")
        chest_i = jidx("Chest")

        if is_folded_ground_bird:
            # Feathered wing shell curves flush against the lateral ribcage (thin in X, deep in Y!)
            up_lateral = np.array([sgn * 1.0, 0.0, 0.0], dtype=np.float32)
            wing_st = [
                {
                    "center": pb + np.array([sgn * 0.004, 0.0, 0.018], dtype=np.float32) * s,
                    "tangent": pm - pb,
                    "up_hint": up_lateral,
                    "rx": 0.034 * s, "ry_top": 0.024 * s, "ry_bot": 0.012 * s,
                    "weights": [(ib, 0.72), (chest_i, 0.28)],
                },
                {
                    "center": 0.48 * pb + 0.52 * pm + np.array([sgn * 0.008, -0.004, 0.0], dtype=np.float32) * s,
                    "tangent": pm - pb,
                    "up_hint": up_lateral,
                    "rx": 0.056 * s, "ry_top": 0.026 * s, "ry_bot": 0.012 * s,
                    "weights": [(ib, 0.42), (im, 0.58)],
                },
                {
                    "center": pm + np.array([sgn * 0.006, -0.006, 0.0], dtype=np.float32) * s,
                    "tangent": pt - pb,
                    "up_hint": up_lateral,
                    "rx": 0.062 * s, "ry_top": 0.022 * s, "ry_bot": 0.010 * s,
                    "weights": [(im, 0.76), (it, 0.24)],
                },
                {
                    "center": 0.45 * pm + 0.55 * pt + np.array([sgn * 0.003, -0.004, 0.0], dtype=np.float32) * s,
                    "tangent": pt - pm,
                    "up_hint": up_lateral,
                    "rx": 0.048 * s, "ry_top": 0.016 * s, "ry_bot": 0.008 * s,
                    "weights": [(im, 0.30), (it, 0.70)],
                },
                {
                    "center": pt + np.array([0.0, 0.006, -0.014], dtype=np.float32) * s,
                    "tangent": pt - pm,
                    "up_hint": up_lateral,
                    "rx": 0.022 * s, "ry_top": 0.010 * s, "ry_bot": 0.006 * s,
                    "weights": [(it, 1.0)],
                },
            ]
            parts.append(_part_with_uv(
                build_closed_faceted_loft(wing_st, slices=8, cap_offset_start=0.010 * s, cap_offset_end=0.018 * s),
                UV_WING,
            ))
        else:
            # Horizontal airfoil wings for outstretched / soaring birds (broad hawk/eagle chord!)
            up_y = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            wing_st = [
                {"center": pb, "tangent": pm - pb, "up_hint": up_y, "rx": 0.115 * s, "ry_top": 0.022 * s, "ry_bot": 0.016 * s, "weights": [(ib, 0.72), (chest_i, 0.28)]},
                {"center": 0.5 * (pb + pm), "tangent": pm - pb, "up_hint": up_y, "rx": 0.130 * s, "ry_top": 0.016 * s, "ry_bot": 0.012 * s, "weights": [(ib, 0.45), (im, 0.55)]},
                {"center": pm, "tangent": pt - pb, "up_hint": up_y, "rx": 0.122 * s, "ry_top": 0.012 * s, "ry_bot": 0.009 * s, "weights": [(im, 0.78), (it, 0.22)]},
                {"center": 0.4 * pm + 0.6 * pt, "tangent": pt - pm, "up_hint": up_y, "rx": 0.092 * s, "ry_top": 0.009 * s, "ry_bot": 0.007 * s, "weights": [(im, 0.30), (it, 0.70)]},
                {"center": pt, "tangent": pt - pm, "up_hint": up_y, "rx": 0.036 * s, "ry_top": 0.006 * s, "ry_bot": 0.005 * s, "weights": [(it, 1.0)]},
            ]
            parts.append(_part_with_uv(
                build_closed_faceted_loft(wing_st, slices=8, cap_offset_start=0.008 * s, cap_offset_end=0.015 * s),
                UV_WING,
            ))

    # 5. Feathered Drumstick Thighs (UV_BODY) + Scaly Yellow Tarsi & 4-Toe Feet (UV_BEAK_LEG)
    for side in ("Left", "Right"):
        p_th = jpos(f"{side}Thigh")
        p_kn = jpos(f"{side}Knee")
        p_ak = jpos(f"{side}Ankle")
        p_ft = jpos(f"{side}Foot")
        i_th = jidx(f"{side}Thigh")
        i_kn = jidx(f"{side}Knee")
        i_ak = jidx(f"{side}Ankle")
        i_ft = jidx(f"{side}Foot")
        has_toes = f"{side}Toes" in skeleton.joints
        i_toes = jidx(f"{side}Toes") if has_toes else i_ft

        # Puffy feathered drumstick covering Thigh -> Knee -> upper Hock
        drum_mid = 0.50 * p_th + 0.50 * p_kn
        drum_end = 0.72 * p_kn + 0.28 * p_ak
        drum_pts = [p_th + np.array([0.0, 0.016, 0.0], dtype=np.float32) * s, drum_mid, p_kn, drum_end]
        drum_idxs = [i_th, i_th, i_kn, i_kn]
        drum_rads = [
            (0.052 * s, 0.058 * s),
            (0.048 * s, 0.052 * s),
            (0.033 * s, 0.035 * s),
            (0.018 * s, 0.019 * s),
        ]
        parts.append(_part_with_uv(_make_simple_tube(drum_pts, drum_idxs, drum_rads, slices=8, cap_start=0.008 * s, cap_end=0.005 * s), UV_BODY))

        # Thin scaly yellow tarsometatarsus shank (drum_end -> Hock -> Foot ankle pad)
        shank_pts = [drum_end, p_ak, 0.5 * (p_ak + p_ft), p_ft]
        shank_idxs = [i_kn, i_ak, i_ak, i_ft]
        shank_rads = [
            (0.012 * s, 0.013 * s),
            (0.011 * s, 0.012 * s),
            (0.0085 * s, 0.009 * s),
            (0.010 * s, 0.009 * s),
        ]
        parts.append(_part_with_uv(_make_simple_tube(shank_pts, shank_idxs, shank_rads, slices=6, cap_start=0.004 * s, cap_end=0.003 * s), UV_BEAK_LEG))

        # 3 Splayed Forward Toes (inner -30 deg, center 0 deg, outer +30 deg) + 1 Rear Hallux Toe
        if is_folded_ground_bird:
            toe_base = np.array([p_ft[0], max(0.008 * s, p_ft[1] - 0.006 * s), p_ft[2]], dtype=np.float32)
            toe_specs = [
                (-0.52, 0.068 * s, i_toes),  # inner forward toe
                (0.00, 0.082 * s, i_toes),   # middle forward toe (longest)
                (0.52, 0.066 * s, i_toes),   # outer forward toe
                (math.pi, 0.044 * s, i_ft),  # rear hallux toe
            ]
            for ang, t_len, t_idx in toe_specs:
                dir_v = np.array([math.sin(ang), 0.0, math.cos(ang)], dtype=np.float32)
                t_mid = toe_base + dir_v * (0.55 * t_len)
                t_tip = toe_base + dir_v * t_len
                t_tip[1] = max(0.004 * s, toe_base[1] - 0.003 * s)
                parts.append(_part_with_uv(
                    _make_simple_tube(
                        [toe_base, t_mid, t_tip],
                        [i_ft, t_idx, t_idx],
                        [(0.0065 * s, 0.0055 * s), (0.0055 * s, 0.0045 * s), (0.0030 * s, 0.0028 * s)],
                        slices=5, cap_start=0.002 * s, cap_end=0.004 * s,
                    ),
                    UV_BEAK_LEG,
                ))
        else:
            # Tucked aerodynamic raptor talons behind belly in flight mode
            p_toes = jpos("LeftToes" if side == "Left" else "RightToes") if has_toes else (p_ft + np.array([0.0, -0.005, -0.035], dtype=np.float32) * s)
            parts.append(_part_with_uv(
                _make_simple_tube([p_ft, p_toes], [i_ft, i_toes], [(0.011 * s, 0.009 * s), (0.006 * s, 0.005 * s)], slices=5, cap_start=0.003 * s, cap_end=0.004 * s),
                UV_BEAK_LEG,
            ))

    # 6. Upturned Fanned Chicken Tail (central base + 5 splayed sickle/rectrice blades)
    if {"Tail_1", "Tail_2", "Tail_3"}.issubset(set(skeleton.joints.keys())):
        t1, t2, t3 = jpos("Tail_1"), jpos("Tail_2"), jpos("Tail_3")
        it1, it2, it3 = jidx("Tail_1"), jidx("Tail_2"), jidx("Tail_3")
        hips_i = jidx("Hips")
        # Tail cushion root (cream-buff plumage blend)
        cushion_st = [
            {"center": t1, "tangent": t2 - t1, "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.048 * s, "ry_top": 0.030 * s, "ry_bot": 0.028 * s, "weights": [(it1, 0.72), (hips_i, 0.28)]},
            {"center": 0.5 * (t1 + t2), "tangent": t2 - t1, "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.042 * s, "ry_top": 0.022 * s, "ry_bot": 0.020 * s, "weights": [(it1, 0.45), (it2, 0.55)]},
        ]
        parts.append(_part_with_uv(
            build_closed_faceted_loft(cushion_st, slices=8, cap_offset_start=0.008 * s, cap_offset_end=0.006 * s),
            UV_BODY,
        ))

        # 5 distinct fanned dark slate-bronze tail feather blades
        blade_angles = (-0.48, -0.24, 0.0, 0.24, 0.48) if is_folded_ground_bird else (-0.36, -0.18, 0.0, 0.18, 0.36)
        tail_axis = t3 - t1
        tail_len = max(0.05, float(np.linalg.norm(tail_axis)))
        for ang in blade_angles:
            fan_x = math.sin(ang)
            drop_y = -0.12 * abs(ang)
            len_mul = 1.0 - 0.16 * abs(ang)
            b1 = t1 + np.array([fan_x * 0.025 * s, 0.0, 0.0], dtype=np.float32)
            b2 = t1 + (t2 - t1) * len_mul + np.array([fan_x * tail_len * 0.24, drop_y * 0.06 * s, 0.0], dtype=np.float32)
            b3 = t1 + (t3 - t1) * (len_mul * 1.06) + np.array([fan_x * tail_len * 0.52, drop_y * 0.11 * s, 0.0], dtype=np.float32)
            # Thin blade profile rotated flat vertically (chicken tail crest) or horizontally (flying raptor fan)
            up_v = np.array([1.0, 0.0, 0.0], dtype=np.float32) if is_folded_ground_bird else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            blade_st = [
                {"center": b1, "tangent": b2 - b1, "up_hint": up_v, "rx": 0.028 * s, "ry_top": 0.007 * s, "ry_bot": 0.006 * s, "weights": [(it1, 0.78), (hips_i, 0.22)]},
                {"center": b2, "tangent": b3 - b1, "up_hint": up_v, "rx": 0.040 * s, "ry_top": 0.006 * s, "ry_bot": 0.005 * s, "weights": [(it2, 0.80), (it1, 0.20)]},
                {"center": b3, "tangent": b3 - b2, "up_hint": up_v, "rx": 0.022 * s, "ry_top": 0.004 * s, "ry_bot": 0.004 * s, "weights": [(it3, 1.0)]},
            ]
            parts.append(_part_with_uv(
                build_closed_faceted_loft(blade_st, slices=6, cap_offset_start=0.004 * s, cap_offset_end=0.010 * s),
                UV_TAIL,
            ))

    return _merge_parts(parts)
