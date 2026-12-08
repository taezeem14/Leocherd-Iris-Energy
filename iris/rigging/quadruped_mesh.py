"""
Sculpted low-poly anatomical cow / quadruped mesh builder (`iris.rigging.quadruped_mesh`).

Constructs a watertight, UV-mapped, cleanly skinned 3D bovine mesh directly around
`QuadrupedMorphology`'s 24-joint (23-bone) hierarchy (`Pelvis`, `Spine_Lumbar`,
`Spine_Thoracic`, `Neck`, `Head`, 4 leg chains with hooves, and `Tail_Base..Tip`),
with sculpted barrel torso, brisket, udder, horned/eared head with muzzle, four
tapering leg chains with cloven-style hooves, and tail tuft.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from iris.export.gltf import GltfExporter
from iris.rigging.skeleton import Skeleton


def _orthonormal_frame(tangent: np.ndarray, up_hint: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Builds stable `(right_u, up_v)` orthogonal axes perpendicular to `tangent`."""
    t = np.asarray(tangent, dtype=np.float32)
    n = float(np.linalg.norm(t))
    if n < 1e-6:
        t = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        t = t / n

    if up_hint is None:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(float(t[1])) < 0.92 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        up = np.asarray(up_hint, dtype=np.float32)

    u = np.cross(up, t)
    if float(np.linalg.norm(u)) < 1e-5:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u = np.cross(fallback, t)
    u = u / max(1e-6, float(np.linalg.norm(u)))
    v = np.cross(t, u)
    v = v / max(1e-6, float(np.linalg.norm(v)))
    return u.astype(np.float32), v.astype(np.float32)


def build_closed_faceted_loft(
    stations: Sequence[Dict[str, object]],
    slices: int = 10,
    cap_offset_start: float = 0.02,
    cap_offset_end: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs a closed, outward-wound, watertight 2-manifold faceted lofted shell
    across multiple anatomical cross-section stations.

    Each station dict contains:
      - `center`: 3D ring origin
      - `tangent`: approximate forward axis along loft
      - `u_axis` / `v_axis`: optional explicit local cross-section axes
      - `rx`: lateral radius (symmetric +-U)
      - `ry_top`: dorsal radius (+V)
      - `ry_bot`: ventral radius (-V)
      - `weights`: list of `(joint_idx, weight)` tuples
      - `phase_offset`: optional angle offset in radians
      - `pinch_bot_x`: optional multiplier squeezing bottom half (e.g. narrow chest/snout)
    """
    R = len(stations)
    assert R >= 2, "Need at least 2 cross-section stations for a closed loft."

    verts: List[List[float]] = []
    uvs: List[List[float]] = []
    ji_list: List[List[int]] = []
    jw_list: List[List[float]] = []
    faces: List[List[int]] = []

    def _pack_weights(wpairs: Sequence[Tuple[int, float]]) -> Tuple[List[int], List[float]]:
        ji = [0, 0, 0, 0]
        jw = [0.0, 0.0, 0.0, 0.0]
        for idx, (j_i, w_val) in enumerate(wpairs[:4]):
            ji[idx] = int(j_i)
            jw[idx] = float(w_val)
        return ji, jw

    # Determine end cap directions from first & last tangents
    c0 = np.asarray(stations[0]["center"], dtype=np.float32)
    c1 = np.asarray(stations[1]["center"], dtype=np.float32)
    t0 = np.asarray(stations[0].get("tangent", c1 - c0), dtype=np.float32)
    t0 /= max(1e-6, float(np.linalg.norm(t0)))

    cl0 = np.asarray(stations[-2]["center"], dtype=np.float32)
    cl1 = np.asarray(stations[-1]["center"], dtype=np.float32)
    t_last = np.asarray(stations[-1].get("tangent", cl1 - cl0), dtype=np.float32)
    t_last /= max(1e-6, float(np.linalg.norm(t_last)))

    # South pole (idx 0)
    south_pt = c0 - t0 * float(cap_offset_start)
    ji0, jw0 = _pack_weights(stations[0]["weights"])  # type: ignore[arg-type]
    verts.append([float(south_pt[0]), float(south_pt[1]), float(south_pt[2])])
    uvs.append([0.5, 0.0])
    ji_list.append(ji0)
    jw_list.append(jw0)

    # Intermediate rings
    for r_i, st in enumerate(stations):
        c = np.asarray(st["center"], dtype=np.float32)
        if "u_axis" in st and "v_axis" in st:
            u = np.asarray(st["u_axis"], dtype=np.float32)
            v = np.asarray(st["v_axis"], dtype=np.float32)
            t_vec = np.cross(u, v)
        else:
            t_vec = np.asarray(st.get("tangent", t0 if r_i == 0 else t_last), dtype=np.float32)
            u, v = _orthonormal_frame(t_vec, st.get("up_hint"))  # type: ignore[arg-type]
            # Verify right-handedness so (v x u) aligns with +tangent: cross(u, v) = +t -> cross(ring_fwd) gives outward normals
            if float(np.dot(np.cross(u, v), t_vec)) < 0.0:
                u = -u

        rx = float(st["rx"])
        ry_top = float(st["ry_top"])
        ry_bot = float(st["ry_bot"])
        pinch_bot = float(st.get("pinch_bot_x", 1.0))
        phase = float(st.get("phase_offset", 0.0))
        ji_r, jw_r = _pack_weights(st["weights"])  # type: ignore[arg-type]
        v_coord = r_i / max(1, R - 1)

        for s in range(slices):
            th = phase + (2.0 * math.pi * s) / float(slices)
            ct = math.cos(th)
            st_sin = math.sin(th)
            ry = ry_top if st_sin >= 0.0 else ry_bot
            rx_eff = rx if st_sin >= 0.0 else rx * (1.0 - (1.0 - pinch_bot) * abs(st_sin))
            pt = c + (rx_eff * ct) * u + (ry * st_sin) * v
            verts.append([float(pt[0]), float(pt[1]), float(pt[2])])
            uvs.append([float(s) / float(slices), float(v_coord)])
            ji_list.append(ji_r)
            jw_list.append(jw_r)

    # North pole
    north_idx = len(verts)
    north_pt = cl1 + t_last * float(cap_offset_end)
    jil, jwl = _pack_weights(stations[-1]["weights"])  # type: ignore[arg-type]
    verts.append([float(north_pt[0]), float(north_pt[1]), float(north_pt[2])])
    uvs.append([0.5, 1.0])
    ji_list.append(jil)
    jw_list.append(jwl)

    # Connect South pole -> ring 0 with consistent outward winding
    for s in range(slices):
        s_next = (s + 1) % slices
        faces.append([0, 1 + s, 1 + s_next])

    # Connect rings r -> r+1
    for r in range(R - 1):
        b0 = 1 + r * slices
        b1 = 1 + (r + 1) * slices
        for s in range(slices):
            s_next = (s + 1) % slices
            v00 = b0 + s
            v01 = b0 + s_next
            v10 = b1 + s
            v11 = b1 + s_next
            faces.append([v00, v11, v01])
            faces.append([v00, v10, v11])

    # Connect ring R-1 -> North pole
    b_last = 1 + (R - 1) * slices
    for s in range(slices):
        s_next = (s + 1) % slices
        faces.append([b_last + s, north_idx, b_last + s_next])

    v_arr = np.array(verts, dtype=np.float32)
    f_arr = np.array(faces, dtype=np.uint32)

    # Auto-orient outward if cap winding ended up inverted due to local frame handedness
    centroid = np.mean(v_arr, axis=0)
    signed_vol = 0.0
    for tri in f_arr:
        a = v_arr[tri[0]] - centroid
        b = v_arr[tri[1]] - centroid
        c = v_arr[tri[2]] - centroid
        signed_vol += float(np.dot(a, np.cross(b, c)))
    if signed_vol < 0.0:
        f_arr = f_arr[:, [0, 2, 1]].copy()

    # Smooth vertex normals computed directly from triangle fans
    n_arr = np.zeros_like(v_arr, dtype=np.float32)
    v0 = v_arr[f_arr[:, 0]]
    v1 = v_arr[f_arr[:, 1]]
    v2 = v_arr[f_arr[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(n_arr, f_arr[:, k], fn)
    lens = np.linalg.norm(n_arr, axis=1, keepdims=True)
    lens[lens < 1e-8] = 1.0
    n_arr = (n_arr / lens).astype(np.float32)

    return (
        v_arr,
        n_arr,
        np.array(uvs, dtype=np.float32),
        f_arr,
        np.array(ji_list, dtype=np.uint16),
        np.array(jw_list, dtype=np.float32),
    )


def generate_cow_studio_texture(size: int = 512) -> np.ndarray:
    """
    Generates a clean 512x512 cool matte-slate studio texture with subtle panel
    ambient shading (matching the clean sculptural cow aesthetic of target reference `b.png`).
    """
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    u = x / float(size)
    v = y / float(size)
    # Subtle studio light-to-shadow vertical ramp so faceted cow polygons pop cleanly
    base = 128.0 + 22.0 * (1.0 - v) + 6.0 * np.sin(u * math.pi * 2.0)
    r = np.clip(base - 3.0, 0, 255).astype(np.uint8)
    g = np.clip(base, 0, 255).astype(np.uint8)
    b = np.clip(base + 5.0, 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


class QuadrupedCowMeshBuilder:
    """
    Builds a recognizable, watertight low-poly cow mesh cleanly skinned to
    `QuadrupedMorphology` (24 joints, 23 bones).
    """

    @staticmethod
    def is_quadruped_skeleton(skeleton: Skeleton) -> bool:
        """Returns True if `skeleton` uses the quadruped anatomical joint layout."""
        required = {
            "Pelvis",
            "Spine_Lumbar",
            "Spine_Thoracic",
            "Neck",
            "Head",
            "FrontLeft_Scapula",
            "FrontRight_Scapula",
            "BackLeft_Hip",
            "BackRight_Hip",
        }
        return required.issubset(set(skeleton.joints.keys()))

    @classmethod
    def build_cow_mesh(
        cls,
        skeleton: Skeleton,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Generates `(vertices, normals, uvs, faces, joint_indices, joint_weights)`
        for a sculpted low-poly cow matching `skeleton` rest joint positions.
        """
        j_map = {n: i for i, n in enumerate(skeleton.joints.keys())}

        def jpos(name: str) -> np.ndarray:
            return skeleton.joints[name].rest_world_pos.astype(np.float32)

        def jidx(name: str) -> int:
            return j_map[name]

        parts: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        # Measure overall quadruped body length to keep proportions cleanly scaled
        p_tailb = jpos("Tail_Base")
        p_pelvis = jpos("Pelvis")
        p_lumbar = jpos("Spine_Lumbar")
        p_thor = jpos("Spine_Thoracic")
        p_neck = jpos("Neck")
        p_head = jpos("Head")
        body_len = max(0.4, float(np.linalg.norm(p_thor - p_pelvis)))
        s_scale = body_len / 0.45  # 1.0 on default QuadrupedMorphology (0.45m pelvis->thoracic)

        # ------------------------------------------------------------------
        # 1. Continuous Torso + Brisket + Neck + Sculpted Cow Skull & Muzzle
        # ------------------------------------------------------------------
        torso_stations = [
            # Rump behind Tail_Base
            {
                "center": p_tailb + np.array([0.0, -0.02, -0.02], dtype=np.float32) * s_scale,
                "tangent": np.array([0.0, 0.04, 1.0], dtype=np.float32),
                "rx": 0.145 * s_scale, "ry_top": 0.065 * s_scale, "ry_bot": 0.175 * s_scale,
                "pinch_bot_x": 0.72,
                "weights": [(jidx("Pelvis"), 0.80), (jidx("Tail_Base"), 0.20)],
            },
            # Pelvis / Hindquarter Barrel
            {
                "center": p_pelvis,
                "tangent": p_lumbar - p_tailb,
                "rx": 0.190 * s_scale, "ry_top": 0.068 * s_scale, "ry_bot": 0.245 * s_scale,
                "pinch_bot_x": 0.68,
                "weights": [(jidx("Pelvis"), 0.78), (jidx("Spine_Lumbar"), 0.22)],
            },
            # Mid-Abdomen / Belly Barrel (wide, deep ribcage swell)
            {
                "center": p_lumbar,
                "tangent": p_thor - p_pelvis,
                "rx": 0.225 * s_scale, "ry_top": 0.072 * s_scale, "ry_bot": 0.295 * s_scale,
                "pinch_bot_x": 0.65,
                "weights": [(jidx("Spine_Lumbar"), 0.75), (jidx("Pelvis"), 0.13), (jidx("Spine_Thoracic"), 0.12)],
            },
            # Anterior Ribcage & Brisket
            {
                "center": 0.5 * (p_lumbar + p_thor),
                "tangent": p_thor - p_lumbar,
                "rx": 0.215 * s_scale, "ry_top": 0.078 * s_scale, "ry_bot": 0.305 * s_scale,
                "pinch_bot_x": 0.62,
                "weights": [(jidx("Spine_Thoracic"), 0.65), (jidx("Spine_Lumbar"), 0.35)],
            },
            # Withers / Deep Brisket Dewlap (over Front Scapulae)
            {
                "center": p_thor + np.array([0.0, -0.01, 0.05], dtype=np.float32) * s_scale,
                "tangent": p_neck - p_lumbar,
                "rx": 0.175 * s_scale, "ry_top": 0.095 * s_scale, "ry_bot": 0.275 * s_scale,
                "pinch_bot_x": 0.58,
                "weights": [(jidx("Spine_Thoracic"), 0.78), (jidx("Neck"), 0.22)],
            },
            # Pectoral Chest Taper into Neck Base
            {
                "center": p_thor + 0.58 * (p_neck - p_thor) + np.array([0.0, -0.04, 0.0], dtype=np.float32) * s_scale,
                "tangent": p_neck - p_thor,
                "rx": 0.122 * s_scale, "ry_top": 0.088 * s_scale, "ry_bot": 0.185 * s_scale,
                "pinch_bot_x": 0.58,
                "weights": [(jidx("Neck"), 0.68), (jidx("Spine_Thoracic"), 0.32)],
            },
            # Mid-Neck
            {
                "center": p_neck + np.array([0.0, -0.01, 0.0], dtype=np.float32) * s_scale,
                "tangent": p_head - p_thor,
                "rx": 0.105 * s_scale, "ry_top": 0.085 * s_scale, "ry_bot": 0.125 * s_scale,
                "pinch_bot_x": 0.70,
                "weights": [(jidx("Neck"), 0.70), (jidx("Head"), 0.30)],
            },
            # Occiput / Poll (Wide Forehead Base)
            {
                "center": p_head + np.array([0.0, -0.02, -0.02], dtype=np.float32) * s_scale,
                "tangent": np.array([0.0, -0.22, 1.0], dtype=np.float32),
                "rx": 0.118 * s_scale, "ry_top": 0.092 * s_scale, "ry_bot": 0.105 * s_scale,
                "pinch_bot_x": 0.72,
                "weights": [(jidx("Head"), 0.90), (jidx("Neck"), 0.10)],
            },
            # Cheekbones / Eyes Bridge
            {
                "center": p_head + np.array([0.0, -0.045, 0.075], dtype=np.float32) * s_scale,
                "tangent": np.array([0.0, -0.35, 1.0], dtype=np.float32),
                "rx": 0.095 * s_scale, "ry_top": 0.068 * s_scale, "ry_bot": 0.078 * s_scale,
                "pinch_bot_x": 0.78,
                "weights": [(jidx("Head"), 1.0)],
            },
            # Snout / Broad Bovine Muzzle
            {
                "center": p_head + np.array([0.0, -0.085, 0.175], dtype=np.float32) * s_scale,
                "tangent": np.array([0.0, -0.35, 1.0], dtype=np.float32),
                "rx": 0.068 * s_scale, "ry_top": 0.048 * s_scale, "ry_bot": 0.046 * s_scale,
                "pinch_bot_x": 0.90,
                "weights": [(jidx("Head"), 1.0)],
            },
        ]
        parts.append(build_closed_faceted_loft(torso_stations, slices=10, cap_offset_start=0.04 * s_scale, cap_offset_end=0.025 * s_scale))

        # ------------------------------------------------------------------
        # 2. Cow Ears & Horns (distinctive front & profile bovine head cues)
        # ------------------------------------------------------------------
        head_i = jidx("Head")
        for sign in (-1.0, 1.0):
            # Flared outward cow ear
            e0 = p_head + np.array([sign * 0.095, 0.025, -0.015], dtype=np.float32) * s_scale
            e1 = p_head + np.array([sign * 0.175, 0.015, -0.020], dtype=np.float32) * s_scale
            e2 = p_head + np.array([sign * 0.235, -0.010, -0.025], dtype=np.float32) * s_scale
            ear_st = [
                {"center": e0, "tangent": e1 - e0, "rx": 0.018 * s_scale, "ry_top": 0.028 * s_scale, "ry_bot": 0.024 * s_scale, "weights": [(head_i, 1.0)]},
                {"center": e1, "tangent": e2 - e0, "rx": 0.022 * s_scale, "ry_top": 0.036 * s_scale, "ry_bot": 0.032 * s_scale, "weights": [(head_i, 1.0)]},
                {"center": e2, "tangent": e2 - e1, "rx": 0.012 * s_scale, "ry_top": 0.018 * s_scale, "ry_bot": 0.016 * s_scale, "weights": [(head_i, 1.0)]},
            ]
            parts.append(build_closed_faceted_loft(ear_st, slices=6, cap_offset_start=0.01 * s_scale, cap_offset_end=0.018 * s_scale))

            # Swept bovine horn
            h0 = p_head + np.array([sign * 0.065, 0.068, 0.010], dtype=np.float32) * s_scale
            h1 = p_head + np.array([sign * 0.115, 0.108, 0.025], dtype=np.float32) * s_scale
            h2 = p_head + np.array([sign * 0.135, 0.145, 0.065], dtype=np.float32) * s_scale
            horn_st = [
                {"center": h0, "tangent": h1 - h0, "rx": 0.020 * s_scale, "ry_top": 0.020 * s_scale, "ry_bot": 0.020 * s_scale, "weights": [(head_i, 1.0)]},
                {"center": h1, "tangent": h2 - h0, "rx": 0.014 * s_scale, "ry_top": 0.014 * s_scale, "ry_bot": 0.014 * s_scale, "weights": [(head_i, 1.0)]},
                {"center": h2, "tangent": h2 - h1, "rx": 0.007 * s_scale, "ry_top": 0.007 * s_scale, "ry_bot": 0.007 * s_scale, "weights": [(head_i, 1.0)]},
            ]
            parts.append(build_closed_faceted_loft(horn_st, slices=6, cap_offset_start=0.008 * s_scale, cap_offset_end=0.016 * s_scale))

        # ------------------------------------------------------------------
        # 3. Ventral Udder (anatomical bovine silhouette cue ahead of hindlegs)
        # ------------------------------------------------------------------
        udder_top = 0.55 * p_pelvis + 0.45 * p_lumbar + np.array([0.0, -0.23, 0.0], dtype=np.float32) * s_scale
        udder_bot = udder_top + np.array([0.0, -0.075, 0.0], dtype=np.float32) * s_scale
        udder_st = [
            {"center": udder_top, "tangent": udder_bot - udder_top, "rx": 0.085 * s_scale, "ry_top": 0.095 * s_scale, "ry_bot": 0.095 * s_scale, "weights": [(jidx("Pelvis"), 0.65), (jidx("Spine_Lumbar"), 0.35)]},
            {"center": udder_bot, "tangent": udder_bot - udder_top, "rx": 0.055 * s_scale, "ry_top": 0.062 * s_scale, "ry_bot": 0.062 * s_scale, "weights": [(jidx("Pelvis"), 0.65), (jidx("Spine_Lumbar"), 0.35)]},
        ]
        parts.append(build_closed_faceted_loft(udder_st, slices=8, cap_offset_start=0.01 * s_scale, cap_offset_end=0.015 * s_scale))

        # ------------------------------------------------------------------
        # 4. Four Articulated Leg Chains + Cloven Splayed Hooves
        # ------------------------------------------------------------------
        leg_specs = [
            # Forelimbs
            ("Spine_Thoracic", "FrontLeft_Scapula", "FrontLeft_Knee", "FrontLeft_Ankle", "FrontLeft_Paw", True),
            ("Spine_Thoracic", "FrontRight_Scapula", "FrontRight_Knee", "FrontRight_Ankle", "FrontRight_Paw", True),
            # Hindlimbs
            ("Pelvis", "BackLeft_Hip", "BackLeft_Knee", "BackLeft_Hock", "BackLeft_Paw", False),
            ("Pelvis", "BackRight_Hip", "BackRight_Knee", "BackRight_Hock", "BackRight_Paw", False),
        ]
        for body_j, j1, j2, j3, j4, is_front in leg_specs:
            p1, p2, p3, p4 = jpos(j1), jpos(j2), jpos(j3), jpos(j4)
            i_b, i1, i2, i3, i4 = jidx(body_j), jidx(j1), jidx(j2), jidx(j3), jidx(j4)

            upper_rx = (0.068 if is_front else 0.082) * s_scale
            upper_rz = (0.082 if is_front else 0.105) * s_scale
            p_socket = np.array([p1[0] * 0.78, p1[1] + 0.02 * s_scale, p1[2]], dtype=np.float32)
            leg_st = [
                # Upper shoulder/thigh socket tucked medially into torso/rump
                {"center": p_socket, "tangent": p2 - p_socket, "rx": upper_rx * 0.90, "ry_top": upper_rz * 0.90, "ry_bot": upper_rz * 0.90, "weights": [(i_b, 0.70), (i1, 0.30)]},
                # Upper shoulder/thigh joint cuff
                {"center": p1, "tangent": p2 - p1, "rx": upper_rx, "ry_top": upper_rz, "ry_bot": upper_rz, "weights": [(i_b, 0.45), (i1, 0.55)]},
                # Mid upper limb bulge
                {"center": 0.5 * (p1 + p2), "tangent": p2 - p1, "rx": upper_rx * 0.74, "ry_top": upper_rz * 0.78, "ry_bot": upper_rz * 0.78, "weights": [(i1, 0.65), (i2, 0.25), (i_b, 0.10)]},
                # Knee / Stifle
                {"center": p2, "tangent": p3 - p1, "rx": 0.044 * s_scale, "ry_top": 0.052 * s_scale, "ry_bot": 0.052 * s_scale, "weights": [(i2, 0.80), (i1, 0.12), (i3, 0.08)]},
                # Mid lower limb
                {"center": 0.5 * (p2 + p3), "tangent": p3 - p2, "rx": 0.036 * s_scale, "ry_top": 0.040 * s_scale, "ry_bot": 0.040 * s_scale, "weights": [(i2, 0.45), (i3, 0.55)]},
                # Ankle / Hock joint
                {"center": p3, "tangent": p4 - p2, "rx": 0.034 * s_scale, "ry_top": 0.042 * s_scale, "ry_bot": 0.038 * s_scale, "weights": [(i3, 0.82), (i4, 0.18)]},
                # Fetlock above hoof
                {"center": 0.35 * p3 + 0.65 * p4, "tangent": p4 - p3, "rx": 0.030 * s_scale, "ry_top": 0.032 * s_scale, "ry_bot": 0.032 * s_scale, "weights": [(i4, 0.75), (i3, 0.25)]},
                # Hoof Crown & Wide Flat Sole reaching floor y ~= 0.0
                {"center": p4, "tangent": np.array([0.0, -1.0, 0.0], dtype=np.float32), "rx": 0.042 * s_scale, "ry_top": 0.055 * s_scale, "ry_bot": 0.045 * s_scale, "weights": [(i4, 0.96), (i3, 0.04)]},
                {"center": np.array([p4[0], 0.008, p4[2] + 0.012 * s_scale], dtype=np.float32), "tangent": np.array([0.0, -1.0, 0.0], dtype=np.float32), "rx": 0.048 * s_scale, "ry_top": 0.062 * s_scale, "ry_bot": 0.048 * s_scale, "weights": [(i4, 1.0)]},
            ]
            parts.append(build_closed_faceted_loft(leg_st, slices=8, cap_offset_start=0.02 * s_scale, cap_offset_end=0.008))

        # ------------------------------------------------------------------
        # 5. Hanging Tail Chain & Diamond Tuft
        # ------------------------------------------------------------------
        pt0, pt1, pt2 = jpos("Tail_Base"), jpos("Tail_Mid"), jpos("Tail_Tip")
        it0, it1, it2 = jidx("Tail_Base"), jidx("Tail_Mid"), jidx("Tail_Tip")
        tail_st = [
            {"center": pt0, "tangent": pt1 - pt0, "rx": 0.036 * s_scale, "ry_top": 0.036 * s_scale, "ry_bot": 0.036 * s_scale, "weights": [(it0, 0.80), (jidx("Pelvis"), 0.20)]},
            {"center": 0.5 * (pt0 + pt1), "tangent": pt1 - pt0, "rx": 0.025 * s_scale, "ry_top": 0.025 * s_scale, "ry_bot": 0.025 * s_scale, "weights": [(it0, 0.50), (it1, 0.50)]},
            {"center": pt1, "tangent": pt2 - pt0, "rx": 0.020 * s_scale, "ry_top": 0.020 * s_scale, "ry_bot": 0.020 * s_scale, "weights": [(it1, 0.85), (it0, 0.15)]},
            {"center": 0.25 * pt1 + 0.75 * pt2, "tangent": pt2 - pt1, "rx": 0.014 * s_scale, "ry_top": 0.014 * s_scale, "ry_bot": 0.014 * s_scale, "weights": [(it1, 0.35), (it2, 0.65)]},
            # Flared switch tuft at Tail_Tip
            {"center": pt2, "tangent": pt2 - pt1, "rx": 0.032 * s_scale, "ry_top": 0.032 * s_scale, "ry_bot": 0.032 * s_scale, "weights": [(it2, 1.0)]},
        ]
        parts.append(build_closed_faceted_loft(tail_st, slices=6, cap_offset_start=0.015 * s_scale, cap_offset_end=0.045 * s_scale))

        # Merge & sanitize influences
        all_v, all_n, all_uv, all_f, all_ji, all_jw = [], [], [], [], [], []
        off = 0
        for v, n, uv, f, ji, jw in parts:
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
