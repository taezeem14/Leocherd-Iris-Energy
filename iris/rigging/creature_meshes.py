"""
Sculpted Low-Poly Anatomical Meshes for Diverse Creature Morphologies (`iris.rigging.creature_meshes`).

Reuses `build_closed_faceted_loft` from `iris.rigging.quadruped_mesh` so every
generated creature mesh is an oriented, closed, watertight 2-manifold (`0` open
boundary edges) cleanly bound to its skeleton hierarchy with glTF-sanitized weights:
  - Avian / Bird (`AvianMeshBuilder`)
  - Serpentine / Snake / Eel (`SerpentineMeshBuilder`)
  - Insect / Hexapod (`InsectMeshBuilder`)
  - Aquatic / Fish / Cetacean (`AquaticMeshBuilder`)
  - Multi-Limbed / Tentacular / Novel (`TentacularMeshBuilder`)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from iris.export.gltf import GltfExporter
from iris.rigging.quadruped_mesh import QuadrupedCowMeshBuilder, build_closed_faceted_loft
from iris.rigging.skeleton import Skeleton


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


def _jhelpers(skeleton: Skeleton):
    j_map = {n: i for i, n in enumerate(skeleton.joints.keys())}

    def jpos(name: str) -> np.ndarray:
        return skeleton.joints[name].rest_world_pos.astype(np.float32)

    def jidx(name: str) -> int:
        return j_map[name]

    return jpos, jidx


def _make_limb_loft(
    pts: List[np.ndarray],
    jidxs: List[int],
    radii: List[Tuple[float, float]],
    slices: int = 8,
    cap_start: float = 0.015,
    cap_end: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    stations = []
    N = len(pts)
    for k in range(N):
        if k == 0:
            tang = pts[1] - pts[0]
            w = [(jidxs[0], 0.85), (jidxs[min(1, N - 1)], 0.15)]
        elif k == N - 1:
            tang = pts[-1] - pts[-2]
            w = [(jidxs[-1], 0.90), (jidxs[max(0, N - 2)], 0.10)]
        else:
            tang = pts[k + 1] - pts[k - 1]
            w = [(jidxs[k], 0.72), (jidxs[k - 1], 0.14), (jidxs[k + 1], 0.14)]
        rx, ry = radii[k]
        stations.append({
            "center": pts[k],
            "tangent": tang,
            "rx": rx,
            "ry_top": ry,
            "ry_bot": ry,
            "weights": w,
        })
    return build_closed_faceted_loft(stations, slices=slices, cap_offset_start=cap_start, cap_offset_end=cap_end)


class AvianMeshBuilder:
    """Sculpted low-poly bird mesh with keel breast, pointed beak, airfoil wings, talons, and fan tail."""

    @staticmethod
    def matches(skeleton: Skeleton) -> bool:
        return {"Hips", "Chest", "Neck", "Head", "LeftWing_Base", "LeftWing_Tip", "RightWing_Tip"}.issubset(
            set(skeleton.joints.keys())
        )

    @classmethod
    def build(cls, skeleton: Skeleton):
        jpos, jidx = _jhelpers(skeleton)
        parts = []

        p_hips, p_sp, p_ch, p_nk, p_hd = jpos("Hips"), jpos("Spine"), jpos("Chest"), jpos("Neck"), jpos("Head")
        # 1. Fusiform keel torso -> Neck -> Head -> Pointed Beak
        beak_base = p_hd + np.array([0.0, -0.01, 0.09], dtype=np.float32)
        beak_tip = p_hd + np.array([0.0, -0.03, 0.24], dtype=np.float32)
        body_st = [
            {"center": p_hips + np.array([0.0, 0.0, -0.08], dtype=np.float32), "tangent": p_sp - p_hips, "rx": 0.09, "ry_top": 0.08, "ry_bot": 0.11, "weights": [(jidx("Hips"), 1.0)]},
            {"center": p_hips, "tangent": p_sp - p_hips, "rx": 0.13, "ry_top": 0.10, "ry_bot": 0.14, "weights": [(jidx("Hips"), 0.75), (jidx("Spine"), 0.25)]},
            {"center": p_sp, "tangent": p_ch - p_hips, "rx": 0.16, "ry_top": 0.11, "ry_bot": 0.18, "pinch_bot_x": 0.65, "weights": [(jidx("Spine"), 0.68), (jidx("Chest"), 0.32)]},
            {"center": p_ch, "tangent": p_nk - p_sp, "rx": 0.15, "ry_top": 0.10, "ry_bot": 0.16, "pinch_bot_x": 0.62, "weights": [(jidx("Chest"), 0.78), (jidx("Neck"), 0.22)]},
            {"center": p_nk, "tangent": p_hd - p_ch, "rx": 0.068, "ry_top": 0.065, "ry_bot": 0.075, "weights": [(jidx("Neck"), 0.72), (jidx("Head"), 0.28)]},
            {"center": p_hd, "tangent": beak_base - p_nk, "rx": 0.082, "ry_top": 0.075, "ry_bot": 0.072, "weights": [(jidx("Head"), 0.92), (jidx("Neck"), 0.08)]},
            {"center": beak_base, "tangent": beak_tip - p_hd, "rx": 0.042, "ry_top": 0.036, "ry_bot": 0.028, "weights": [(jidx("Head"), 1.0)]},
            {"center": beak_tip, "tangent": beak_tip - beak_base, "rx": 0.012, "ry_top": 0.010, "ry_bot": 0.010, "weights": [(jidx("Head"), 1.0)]},
        ]
        parts.append(build_closed_faceted_loft(body_st, slices=10, cap_offset_start=0.04, cap_offset_end=0.025))

        # 2. Broad Airfoil Wing Blades (Base -> Mid -> Tip)
        for side in ("Left", "Right"):
            pb, pm, pt = jpos(f"{side}Wing_Base"), jpos(f"{side}Wing_Mid"), jpos(f"{side}Wing_Tip")
            ib, im, it = jidx(f"{side}Wing_Base"), jidx(f"{side}Wing_Mid"), jidx(f"{side}Wing_Tip")
            wing_st = [
                {"center": pb, "tangent": pm - pb, "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.14, "ry_top": 0.045, "ry_bot": 0.035, "weights": [(ib, 0.72), (jidx("Chest"), 0.28)]},
                {"center": 0.5 * (pb + pm), "tangent": pm - pb, "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.16, "ry_top": 0.032, "ry_bot": 0.024, "weights": [(ib, 0.45), (im, 0.55)]},
                {"center": pm, "tangent": pt - pb, "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.15, "ry_top": 0.025, "ry_bot": 0.018, "weights": [(im, 0.78), (it, 0.22)]},
                {"center": 0.4 * pm + 0.6 * pt, "tangent": pt - pm, "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.11, "ry_top": 0.018, "ry_bot": 0.014, "weights": [(im, 0.30), (it, 0.70)]},
                {"center": pt, "tangent": pt - pm, "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.045, "ry_top": 0.012, "ry_bot": 0.010, "weights": [(it, 1.0)]},
            ]
            parts.append(build_closed_faceted_loft(wing_st, slices=8, cap_offset_start=0.02, cap_offset_end=0.04))

        # 3. Digitigrade Bird Legs + Talons
        for side in ("Left", "Right"):
            p1, p2, p3, p4 = jpos(f"{side}Thigh"), jpos(f"{side}Knee"), jpos(f"{side}Ankle"), jpos(f"{side}Foot")
            i1, i2, i3, i4 = jidx(f"{side}Thigh"), jidx(f"{side}Knee"), jidx(f"{side}Ankle"), jidx(f"{side}Foot")
            pts = [p1, 0.5 * (p1 + p2), p2, p3, p4, p4 + np.array([0.0, -0.02, 0.06], dtype=np.float32)]
            idxs = [i1, i1, i2, i3, i4, i4]
            rads = [(0.075, 0.085), (0.055, 0.065), (0.036, 0.038), (0.026, 0.028), (0.032, 0.022), (0.052, 0.016)]
            parts.append(_make_limb_loft(pts, idxs, rads, slices=8))

        # 4. Flared Avian Fan Tail
        if {"Tail_1", "Tail_2", "Tail_3"}.issubset(set(skeleton.joints.keys())):
            t1, t2, t3 = jpos("Tail_1"), jpos("Tail_2"), jpos("Tail_3")
            it1, it2, it3 = jidx("Tail_1"), jidx("Tail_2"), jidx("Tail_3")
            tail_st = [
                {"center": t1, "tangent": t2 - t1, "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.085, "ry_top": 0.035, "ry_bot": 0.032, "weights": [(it1, 0.78), (jidx("Hips"), 0.22)]},
                {"center": t2, "tangent": t3 - t1, "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.145, "ry_top": 0.022, "ry_bot": 0.020, "weights": [(it2, 0.80), (it1, 0.20)]},
                {"center": t3, "tangent": t3 - t2, "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.210, "ry_top": 0.014, "ry_bot": 0.014, "weights": [(it3, 1.0)]},
            ]
            parts.append(build_closed_faceted_loft(tail_st, slices=8, cap_offset_start=0.02, cap_offset_end=0.03))

        return _merge_parts(parts)


class SerpentineMeshBuilder:
    """Sculpted serpent / snake / eel mesh with angular viper head & tapering undulating body."""

    @staticmethod
    def matches(skeleton: Skeleton) -> bool:
        return "Vertebra_0" in skeleton.joints and "Vertebra_3" in skeleton.joints

    @classmethod
    def build(cls, skeleton: Skeleton):
        verts_names = sorted(
            [k for k in skeleton.joints.keys() if k.startswith("Vertebra_")],
            key=lambda s: int(s.split("_")[1]),
        )
        jpos, jidx = _jhelpers(skeleton)
        N = len(verts_names)
        p0 = jpos(verts_names[0])
        p1 = jpos(verts_names[1])
        fwd = p0 - p1
        fwd /= max(1e-6, float(np.linalg.norm(fwd)))

        stations = [
            # Tapered snake snout extending ahead of Vertebra_0
            {"center": p0 + fwd * 0.14, "tangent": -fwd, "rx": 0.045, "ry_top": 0.030, "ry_bot": 0.024, "weights": [(jidx(verts_names[0]), 1.0)]},
            # Wide flared jaw/cranium at Vertebra_0
            {"center": p0 + fwd * 0.02, "tangent": -fwd, "rx": 0.095, "ry_top": 0.052, "ry_bot": 0.044, "weights": [(jidx(verts_names[0]), 0.90), (jidx(verts_names[1]), 0.10)]},
        ]
        for k, vname in enumerate(verts_names):
            frac = k / max(1, N - 1)
            # Muscular neck pinch behind head, thick mid-body, sleek whip tail taper
            if k == 0:
                rx, ry = 0.068, 0.050
            else:
                envelope = math.sin(math.pi * min(0.95, 0.15 + 0.80 * frac))
                rx = float(np.clip(0.088 * envelope + 0.015 * (1.0 - frac), 0.012, 0.095))
                ry = rx * 0.85
            if k == 0:
                tang = p1 - p0
                w = [(jidx(verts_names[0]), 0.80), (jidx(verts_names[1]), 0.20)]
            elif k == N - 1:
                tang = jpos(verts_names[k]) - jpos(verts_names[k - 1])
                w = [(jidx(vname), 0.90), (jidx(verts_names[k - 1]), 0.10)]
            else:
                tang = jpos(verts_names[k + 1]) - jpos(verts_names[k - 1])
                w = [(jidx(vname), 0.72), (jidx(verts_names[k - 1]), 0.14), (jidx(verts_names[k + 1]), 0.14)]
            stations.append({"center": jpos(vname), "tangent": tang, "rx": rx, "ry_top": ry, "ry_bot": ry, "weights": w})

        body = build_closed_faceted_loft(stations, slices=10, cap_offset_start=0.025, cap_offset_end=0.04)
        return _merge_parts([body])


class InsectMeshBuilder:
    """Sculpted hexapod insect mesh: faceted head+antennae, thorax collar, segmented abdomen, 6 legs."""

    @staticmethod
    def matches(skeleton: Skeleton) -> bool:
        return {"Thorax", "Head", "Abdomen_Mid", "FrontLeft_Coxa", "MidLeft_Coxa", "HindLeft_Coxa"}.issubset(
            set(skeleton.joints.keys())
        )

    @classmethod
    def build(cls, skeleton: Skeleton):
        jpos, jidx = _jhelpers(skeleton)
        parts = []

        p_th, p_hd = jpos("Thorax"), jpos("Head")
        p_am, p_at = jpos("Abdomen_Mid"), jpos("Abdomen_Tip")

        # 1. Segmented Tagmata (Abdomen -> Petiole Waist -> Thorax -> Head)
        body_st = [
            {"center": p_at, "tangent": p_am - p_at, "rx": 0.030, "ry_top": 0.030, "ry_bot": 0.026, "weights": [(jidx("Abdomen_Tip"), 1.0)]},
            {"center": p_am, "tangent": p_th - p_at, "rx": 0.145, "ry_top": 0.125, "ry_bot": 0.115, "weights": [(jidx("Abdomen_Mid"), 0.80), (jidx("Abdomen_Tip"), 0.20)]},
            {"center": 0.55 * p_am + 0.45 * p_th, "tangent": p_th - p_am, "rx": 0.068, "ry_top": 0.062, "ry_bot": 0.058, "weights": [(jidx("Thorax"), 0.50), (jidx("Abdomen_Mid"), 0.50)]},
            {"center": p_th, "tangent": p_hd - p_am, "rx": 0.120, "ry_top": 0.105, "ry_bot": 0.095, "weights": [(jidx("Thorax"), 0.90), (jidx("Abdomen_Mid"), 0.10)]},
            {"center": 0.55 * p_th + 0.45 * p_hd, "tangent": p_hd - p_th, "rx": 0.062, "ry_top": 0.055, "ry_bot": 0.050, "weights": [(jidx("Thorax"), 0.45), (jidx("Head"), 0.55)]},
            {"center": p_hd, "tangent": p_hd - p_th, "rx": 0.095, "ry_top": 0.082, "ry_bot": 0.072, "weights": [(jidx("Head"), 0.95), (jidx("Thorax"), 0.05)]},
            {"center": p_hd + np.array([0.0, -0.02, 0.06], dtype=np.float32), "tangent": p_hd - p_th, "rx": 0.048, "ry_top": 0.040, "ry_bot": 0.040, "weights": [(jidx("Head"), 1.0)]},
        ]
        parts.append(build_closed_faceted_loft(body_st, slices=8, cap_offset_start=0.04, cap_offset_end=0.025))

        # 2. Twin Segmented Antennae
        for side in ("Left", "Right"):
            if f"{side}Antenna" in skeleton.joints:
                pa = jpos(f"{side}Antenna")
                pts = [p_hd + np.array([(-0.04 if side == "Left" else 0.04), 0.03, 0.04], dtype=np.float32), 0.5 * (p_hd + pa), pa]
                idxs = [jidx("Head"), jidx(f"{side}Antenna"), jidx(f"{side}Antenna")]
                parts.append(_make_limb_loft(pts, idxs, [(0.014, 0.014), (0.011, 0.011), (0.007, 0.007)], slices=6))

        # 3. Six Articulated Chitinous Legs
        for prefix in ("Front", "Mid", "Hind"):
            for side in ("Left", "Right"):
                pc, pk, pf = jpos(f"{prefix}{side}_Coxa"), jpos(f"{prefix}{side}_Knee"), jpos(f"{prefix}{side}_Foot")
                ic, ik, ift = jidx(f"{prefix}{side}_Coxa"), jidx(f"{prefix}{side}_Knee"), jidx(f"{prefix}{side}_Foot")
                pts = [pc, 0.5 * (pc + pk), pk, 0.5 * (pk + pf), pf]
                idxs = [ic, ic, ik, ik, ift]
                rads = [(0.028, 0.030), (0.024, 0.026), (0.020, 0.022), (0.015, 0.015), (0.018, 0.010)]
                parts.append(_make_limb_loft(pts, idxs, rads, slices=6))

        return _merge_parts(parts)


class AquaticMeshBuilder:
    """Sculpted hydrodynamic aquatic mesh: fusiform body, dorsal fin, pectoral flippers, caudal fluke."""

    @staticmethod
    def matches(skeleton: Skeleton) -> bool:
        return {"Body_Core", "Snout", "Tail_Peduncle", "Tail_Fluke_Top", "Tail_Fluke_Bot"}.issubset(
            set(skeleton.joints.keys())
        )

    @classmethod
    def build(cls, skeleton: Skeleton):
        jpos, jidx = _jhelpers(skeleton)
        parts = []

        p_sn, p_hd, p_core = jpos("Snout"), jpos("Head"), jpos("Body_Core")
        p_s1, p_s2, p_ped = jpos("Spine_1"), jpos("Spine_2"), jpos("Tail_Peduncle")

        # 1. Streamlined Torpedo Body (Tail Peduncle -> Spine_2 -> Spine_1 -> Core -> Head -> Snout)
        body_st = [
            {"center": p_ped, "tangent": p_s2 - p_ped, "rx": 0.038, "ry_top": 0.068, "ry_bot": 0.062, "weights": [(jidx("Tail_Peduncle"), 0.85), (jidx("Spine_2"), 0.15)]},
            {"center": p_s2, "tangent": p_s1 - p_ped, "rx": 0.072, "ry_top": 0.115, "ry_bot": 0.110, "weights": [(jidx("Spine_2"), 0.72), (jidx("Spine_1"), 0.28)]},
            {"center": p_s1, "tangent": p_core - p_s2, "rx": 0.125, "ry_top": 0.165, "ry_bot": 0.160, "weights": [(jidx("Spine_1"), 0.72), (jidx("Body_Core"), 0.28)]},
            {"center": p_core, "tangent": p_hd - p_s1, "rx": 0.155, "ry_top": 0.185, "ry_bot": 0.175, "weights": [(jidx("Body_Core"), 0.80), (jidx("Head"), 0.20)]},
            {"center": p_hd, "tangent": p_sn - p_core, "rx": 0.125, "ry_top": 0.145, "ry_bot": 0.130, "weights": [(jidx("Head"), 0.78), (jidx("Body_Core"), 0.22)]},
            {"center": p_sn, "tangent": p_sn - p_hd, "rx": 0.048, "ry_top": 0.048, "ry_bot": 0.042, "weights": [(jidx("Snout"), 1.0)]},
        ]
        parts.append(build_closed_faceted_loft(body_st, slices=10, cap_offset_start=0.03, cap_offset_end=0.04))

        # 2. Crescent Caudal Tail Flukes (Upper & Lower Fin Blades)
        for fluke_name in ("Tail_Fluke_Top", "Tail_Fluke_Bot"):
            pf = jpos(fluke_name)
            fluke_st = [
                {"center": p_ped, "tangent": pf - p_ped, "rx": 0.025, "ry_top": 0.065, "ry_bot": 0.065, "weights": [(jidx("Tail_Peduncle"), 0.70), (jidx(fluke_name), 0.30)]},
                {"center": 0.55 * p_ped + 0.45 * pf, "tangent": pf - p_ped, "rx": 0.016, "ry_top": 0.095, "ry_bot": 0.095, "weights": [(jidx(fluke_name), 0.75), (jidx("Tail_Peduncle"), 0.25)]},
                {"center": pf, "tangent": pf - p_ped, "rx": 0.008, "ry_top": 0.030, "ry_bot": 0.030, "weights": [(jidx(fluke_name), 1.0)]},
            ]
            parts.append(build_closed_faceted_loft(fluke_st, slices=6, cap_offset_start=0.015, cap_offset_end=0.025))

        # 3. Dorsal Fin & Pelvic Fin
        if "Dorsal_Fin" in skeleton.joints:
            pd = jpos("Dorsal_Fin")
            base_d = np.array([p_core[0], p_core[1] + 0.14, p_core[2] - 0.08], dtype=np.float32)
            parts.append(_make_limb_loft([base_d, 0.5 * (base_d + pd), pd], [jidx("Body_Core"), jidx("Dorsal_Fin"), jidx("Dorsal_Fin")], [(0.025, 0.11), (0.016, 0.075), (0.008, 0.025)], slices=6))
        if "Pelvic_Fin" in skeleton.joints:
            pp = jpos("Pelvic_Fin")
            base_p = np.array([p_s1[0], p_s1[1] - 0.12, p_s1[2]], dtype=np.float32)
            parts.append(_make_limb_loft([base_p, pp], [jidx("Spine_1"), jidx("Pelvic_Fin")], [(0.020, 0.065), (0.008, 0.025)], slices=6))

        # 4. Bilateral Pectoral Flippers
        for side in ("Left", "Right"):
            pb, pt = jpos(f"{side}Pectoral_Base"), jpos(f"{side}Pectoral_Tip")
            ib, it = jidx(f"{side}Pectoral_Base"), jidx(f"{side}Pectoral_Tip")
            pec_st = [
                {"center": pb, "tangent": pt - pb, "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.075, "ry_top": 0.028, "ry_bot": 0.024, "weights": [(ib, 0.72), (jidx("Body_Core"), 0.28)]},
                {"center": 0.5 * (pb + pt), "tangent": pt - pb, "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.090, "ry_top": 0.018, "ry_bot": 0.016, "weights": [(ib, 0.45), (it, 0.55)]},
                {"center": pt, "tangent": pt - pb, "up_hint": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.032, "ry_top": 0.010, "ry_bot": 0.010, "weights": [(it, 1.0)]},
            ]
            parts.append(build_closed_faceted_loft(pec_st, slices=6, cap_offset_start=0.015, cap_offset_end=0.025))

        return _merge_parts(parts)


class TentacularMeshBuilder:
    """Sculpted multi-limbed / radial creature mesh (bulbous mantle cap + M tapering tentacles)."""

    @staticmethod
    def matches(skeleton: Skeleton) -> bool:
        return "CentralBody" in skeleton.joints or any(k.startswith("Tentacle_") for k in skeleton.joints)

    @classmethod
    def build(cls, skeleton: Skeleton):
        jpos, jidx = _jhelpers(skeleton)
        parts = []
        root_name = skeleton.root_name if skeleton.root_name in skeleton.joints else next(iter(skeleton.joints))
        p_root = jpos(root_name)
        i_root = jidx(root_name)

        # 1. Bulbous Cephalopod Mantle / Core Dome
        dome_st = [
            {"center": p_root + np.array([0.0, -0.06, 0.0], dtype=np.float32), "tangent": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.16, "ry_top": 0.16, "ry_bot": 0.16, "weights": [(i_root, 1.0)]},
            {"center": p_root + np.array([0.0, 0.12, 0.0], dtype=np.float32), "tangent": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.22, "ry_top": 0.22, "ry_bot": 0.22, "weights": [(i_root, 1.0)]},
            {"center": p_root + np.array([0.0, 0.34, 0.0], dtype=np.float32), "tangent": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.19, "ry_top": 0.19, "ry_bot": 0.19, "weights": [(i_root, 1.0)]},
            {"center": p_root + np.array([0.0, 0.48, 0.0], dtype=np.float32), "tangent": np.array([0.0, 1.0, 0.0], dtype=np.float32), "rx": 0.09, "ry_top": 0.09, "ry_bot": 0.09, "weights": [(i_root, 1.0)]},
        ]
        parts.append(build_closed_faceted_loft(dome_st, slices=10, cap_offset_start=0.04, cap_offset_end=0.05))

        # 2. Each limb branch radiating out from root recursively
        root_node = skeleton.joints[root_name]
        for child_name in root_node.children_names:
            chain_pts = [p_root]
            chain_idxs = [i_root]
            cur: Optional[str] = child_name
            while cur is not None:
                chain_pts.append(jpos(cur))
                chain_idxs.append(jidx(cur))
                kids = skeleton.joints[cur].children_names
                cur = kids[0] if kids else None

            N = len(chain_pts)
            rads = []
            for k in range(N):
                frac = k / max(1, N - 1)
                r = float(0.085 * (1.0 - 0.82 * frac))
                rads.append((r, r))
            parts.append(_make_limb_loft(chain_pts, chain_idxs, rads, slices=8, cap_start=0.02, cap_end=0.025))

        return _merge_parts(parts)


class AdaptiveDiscoveredMeshBuilder:
    """
    Watertight procedural low-poly proxy mesh generator for ANY motion-discovered
    unfamiliar creature skeleton (`Body_Core` + discovered `Limb_*` branches),
    using silhouette-measured cross-section radii (`skeleton.discovered_radii`).
    """

    @staticmethod
    def matches(skeleton: Skeleton) -> bool:
        return (
            skeleton.name.startswith("discovered_")
            or (
                "Body_Core" in skeleton.joints
                and any(j.startswith("Limb_") for j in skeleton.joints)
            )
        )

    @classmethod
    def build(
        cls, skeleton: Skeleton
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        jpos, jidx = _jhelpers(skeleton)
        parts = []
        root_name = skeleton.root_name
        p_root = jpos(root_name)
        i_root = jidx(root_name)
        radii_map: Dict[str, float] = getattr(skeleton, "discovered_radii", {}) or {}
        core_r = float(radii_map.get(root_name, 0.16))
        aspect = float(np.clip(getattr(skeleton, "discovered_core_aspect", 1.25), 1.0, 2.2))

        # 1. Sculpted organic carapace / central body shell sized to measured core radius & aspect
        half_len = core_r * min(1.35, 0.75 + 0.35 * aspect)
        body_stations = [
            {"center": p_root + np.array([0.0, 0.0, -half_len]), "tangent": np.array([0.0, 0.0, 1.0], dtype=np.float32), "rx": core_r * 0.62, "ry_top": core_r * 0.42, "ry_bot": core_r * 0.30, "weights": [(i_root, 1.0)]},
            {"center": p_root + np.array([0.0, 0.02, -half_len * 0.35]), "tangent": np.array([0.0, 0.0, 1.0], dtype=np.float32), "rx": core_r * 0.98, "ry_top": core_r * 0.62, "ry_bot": core_r * 0.40, "weights": [(i_root, 1.0)]},
            {"center": p_root + np.array([0.0, 0.02, half_len * 0.35]), "tangent": np.array([0.0, 0.0, 1.0], dtype=np.float32), "rx": core_r * 0.94, "ry_top": core_r * 0.58, "ry_bot": core_r * 0.38, "weights": [(i_root, 1.0)]},
            {"center": p_root + np.array([0.0, 0.0, half_len]), "tangent": np.array([0.0, 0.0, 1.0], dtype=np.float32), "rx": core_r * 0.55, "ry_top": core_r * 0.38, "ry_bot": core_r * 0.28, "weights": [(i_root, 1.0)]},
        ]
        parts.append(build_closed_faceted_loft(body_stations, slices=10, cap_offset_start=0.03, cap_offset_end=0.03))

        # 2. Tapered articulated appendage lofts along every discovered limb chain
        root_node = skeleton.joints[root_name]
        for child_name in root_node.children_names:
            chain_names = [root_name]
            chain_pts = [p_root]
            chain_idxs = [i_root]
            cur: Optional[str] = child_name
            while cur is not None:
                chain_names.append(cur)
                chain_pts.append(jpos(cur))
                chain_idxs.append(jidx(cur))
                kids = skeleton.joints[cur].children_names
                cur = kids[0] if kids else None

            n_pts = len(chain_pts)
            rads = []
            for k, jn in enumerate(chain_names):
                if k == 0:
                    r = float(radii_map.get(chain_names[min(1, n_pts - 1)], 0.055)) * 1.08
                else:
                    r = float(radii_map.get(jn, max(0.018, 0.06 * (1.0 - 0.68 * (k / max(1, n_pts - 1))))))
                r = float(np.clip(r, 0.015, core_r * 0.72))
                rads.append((r, r * 0.85))
            parts.append(_make_limb_loft(chain_pts, chain_idxs, rads, slices=8, cap_start=0.015, cap_end=0.02))

        return _merge_parts(parts)


class CreatureMeshDispatcher:
    """Routes any non-human skeleton to its sculpted watertight anatomical proxy mesh."""

    @staticmethod
    def is_sculpted_creature(skeleton: Skeleton) -> bool:
        return (
            QuadrupedCowMeshBuilder.is_quadruped_skeleton(skeleton)
            or AvianMeshBuilder.matches(skeleton)
            or SerpentineMeshBuilder.matches(skeleton)
            or InsectMeshBuilder.matches(skeleton)
            or AquaticMeshBuilder.matches(skeleton)
            or TentacularMeshBuilder.matches(skeleton)
            or AdaptiveDiscoveredMeshBuilder.matches(skeleton)
        )

    @classmethod
    def build_creature_mesh(
        cls,
        skeleton: Skeleton,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        if QuadrupedCowMeshBuilder.is_quadruped_skeleton(skeleton):
            return QuadrupedCowMeshBuilder.build_cow_mesh(skeleton)
        if AvianMeshBuilder.matches(skeleton):
            return AvianMeshBuilder.build(skeleton)
        if SerpentineMeshBuilder.matches(skeleton):
            return SerpentineMeshBuilder.build(skeleton)
        if InsectMeshBuilder.matches(skeleton):
            return InsectMeshBuilder.build(skeleton)
        if AquaticMeshBuilder.matches(skeleton):
            return AquaticMeshBuilder.build(skeleton)
        if TentacularMeshBuilder.matches(skeleton):
            return TentacularMeshBuilder.build(skeleton)
        if AdaptiveDiscoveredMeshBuilder.matches(skeleton):
            return AdaptiveDiscoveredMeshBuilder.build(skeleton)
        return None
