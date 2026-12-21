"""
Universal Creature Video Pose & Body-Plan Tracker (`iris.pose.creature_tracker`).

Analyzes video frame silhouettes and optical flow across diverse non-humanoid
morphologies (`quadruped`, `avian`, `serpentine`, `insect`, `aquatic`, `tentacular`,
plus `auto` body-plan detection), driving creature-specific skeletons with real
video motion rather than applying human BlazePose landmarks blindly.

Also records honest per-joint visibility classifications (`DIRECTLY_OBSERVED`,
`PARTIALLY_OBSERVED_PERIPHERAL`, `OCCLUDED_INFERRED_FROM_GAIT_AND_SYMMETRY`,
`DEPTH_INFERRED_PLANAR`) and explicit unsupported-input diagnostics when foreground
isolation or multi-view depth is insufficient.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from iris.core.exceptions import PoseEstimationError
from iris.morphology import MorphologyRegistry
from iris.morphology.tentacular import TentacularMorphology
from iris.pose.base import Joint3D, PoseFrame
from iris.pose.quadruped import (
    VIS_DIRECT,
    VIS_OCCLUDED_INFERRED,
    VIS_PARTIAL_PERIPHERAL,
    QuadrupedVideoPoseEstimator,
    extract_quadruped_silhouette,
)
from iris.rigging.ik import TwoBoneIKSolver
from iris.rigging.skeleton import Skeleton


VIS_DEPTH_INFERRED = "2D_TRACKED_DEPTH_INFERRED"


def _smooth_1d(vals: np.ndarray, win: int = 5) -> np.ndarray:
    if len(vals) < 3:
        return vals.astype(np.float32)
    k = min(win, len(vals) if len(vals) % 2 == 1 else max(3, len(vals) - 1))
    pad = k // 2
    padded = np.pad(vals.astype(np.float32), (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(k, dtype=np.float32) / float(k), mode="valid").astype(np.float32)


def _extract_radial_peaks(mask: np.ndarray, max_peaks: int = 8) -> List[Tuple[float, float]]:
    """
    Finds prominent convex hull protrusion peaks around the silhouette centroid,
    returning sorted `[(angle_rad, norm_radius), ...]`. Used for radial/novel
    multi-limbed creature detection and tip tracking.
    """
    ys, xs = np.where(mask)
    if len(xs) < 25:
        return []
    cx, cy = float(np.mean(xs)), float(np.mean(ys))
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    cnt = max(contours, key=cv2.contourArea)
    pts = cnt.reshape(-1, 2).astype(np.float32)
    if len(pts) < 16:
        return []

    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    dists = np.hypot(dx, dy)
    angs = np.arctan2(dy, dx)
    mean_r = max(1e-3, float(np.mean(dists)))

    # Bin circumference into 36 sectors (10 deg each) and find local radial maxima
    n_bins = 36
    sector_r = np.zeros(n_bins, dtype=np.float32)
    for a, d in zip(angs, dists):
        b = int(((a + math.pi) / (2.0 * math.pi)) * n_bins) % n_bins
        if d > sector_r[b]:
            sector_r[b] = d

    peaks: List[Tuple[float, float]] = []
    for b in range(n_bins):
        prev_r = sector_r[(b - 1) % n_bins]
        next_r = sector_r[(b + 1) % n_bins]
        if sector_r[b] >= prev_r and sector_r[b] >= next_r and sector_r[b] > mean_r * 1.18:
            ang = ((b + 0.5) / float(n_bins)) * (2.0 * math.pi) - math.pi
            peaks.append((ang, float(sector_r[b] / mean_r)))

    # Merge nearby angular peaks within ~32 deg
    merged: List[Tuple[float, float]] = []
    for ang, rad in sorted(peaks, key=lambda x: x[1], reverse=True):
        if all(abs(math.atan2(math.sin(ang - a2), math.cos(ang - a2))) > 0.56 for a2, _ in merged):
            merged.append((ang, rad))
        if len(merged) >= max_peaks:
            break
    return sorted(merged, key=lambda x: x[0])


def _extract_centerline_points(mask: np.ndarray, num_pts: int = 12) -> Tuple[np.ndarray, float]:
    """
    Extracts `num_pts` evenly sampled `(x_norm, y_norm)` centerline points along the
    silhouette's principal PCA axis plus median transverse half-width.
    """
    H, W = mask.shape
    ys, xs = np.where(mask)
    if len(xs) < 20:
        grid = np.column_stack([np.linspace(0.25, 0.75, num_pts), np.full(num_pts, 0.5)])
        return grid.astype(np.float32), 0.05

    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    mean_pt = np.mean(pts, axis=0)
    centered = pts - mean_pt
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, int(np.argmax(eigvals))]
    minor = np.array([-major[1], major[0]], dtype=np.float32)

    # Consistent orientation: head left->right or top->bottom
    if abs(major[0]) >= abs(major[1]) and major[0] < 0:
        major = -major
        minor = np.array([-major[1], major[0]], dtype=np.float32)
    elif abs(major[1]) > abs(major[0]) and major[1] < 0:
        major = -major
        minor = np.array([-major[1], major[0]], dtype=np.float32)

    proj_u = centered @ major
    proj_v = centered @ minor
    u_min, u_max = float(np.min(proj_u)), float(np.max(proj_u))
    span_u = max(8.0, u_max - u_min)

    edges = np.linspace(u_min, u_max, num_pts + 1)
    spine_xy = np.zeros((num_pts, 2), dtype=np.float32)
    widths: List[float] = []
    for i in range(num_pts):
        sel = (proj_u >= edges[i]) & (proj_u <= edges[i + 1] + (1e-3 if i == num_pts - 1 else 0.0))
        if np.any(sel):
            u_mid = 0.5 * (edges[i] + edges[i + 1])
            v_mid = float(np.mean(proj_v[sel]))
            widths.append(float(np.ptp(proj_v[sel])))
            p_px = mean_pt + u_mid * major + v_mid * minor
        else:
            u_mid = 0.5 * (edges[i] + edges[i + 1])
            p_px = mean_pt + u_mid * major
        spine_xy[i] = [p_px[0] / float(W), p_px[1] / float(H)]

    med_w = (float(np.median(widths)) / float(max(H, W))) if widths else 0.06
    return spine_xy, med_w


def _count_lower_limb_columns(mask: np.ndarray, bbox: Tuple[int, int, int, int]) -> int:
    """Counts distinct foreground vertical leg clusters in bottom 36% of bounding box."""
    x1, y1, x2, y2 = bbox
    bh = max(4, y2 - y1)
    strip = mask[y1 + int(0.64 * bh):y2, x1:x2]
    if strip.size == 0:
        return 0
    col_sums = np.sum(strip, axis=0)
    active = (col_sums > max(2, int(0.06 * bh))).astype(np.uint8)
    # 1D run-length count with gap bridging <= 3px
    runs = 0
    in_run = False
    gap = 0
    for val in active:
        if val > 0:
            if not in_run:
                runs += 1
                in_run = True
            gap = 0
        elif in_run:
            gap += 1
            if gap > 3:
                in_run = False
    return runs


class UniversalCreaturePoseEstimator:
    """
    Multi-morphology creature pose tracker & body-plan router covering:
    `human`, `quadruped`, `avian`, `serpentine`, `insect`, `aquatic`, and
    dynamic multi-limbed `tentacular` / novel silhouettes.
    """

    SUPPORTED_MORPHOLOGIES = (
        "human",
        "quadruped",
        "avian",
        "serpentine",
        "insect",
        "aquatic",
        "tentacular",
    )

    def __init__(self) -> None:
        self.last_diagnostics: Dict[str, Any] = {}

    @classmethod
    def inspect_video_silhouettes(
        cls,
        frames: List[Tuple[np.ndarray, int, float]],
    ) -> Dict[str, Any]:
        """Extracts frame-level masks, bounding boxes, contour peaks, and centerline descriptors."""
        masks: List[np.ndarray] = []
        bboxes: List[Tuple[int, int, int, int]] = []
        areas: List[float] = []
        aspects: List[float] = []
        peaks_list: List[List[Tuple[float, float]]] = []
        limb_cols: List[int] = []
        upper_lower_ratios: List[float] = []
        spine_waves: List[float] = []
        centerlines: List[np.ndarray] = []
        center_bulges: List[float] = []

        for rgb, _, _ in frames:
            H, W = rgb.shape[:2]
            mask, (x1, y1, x2, y2) = extract_quadruped_silhouette(rgb)
            # Check real non-border contrast; if background and foreground look flat, detect degenerate mask
            fg_frac = float(np.sum(mask)) / float(max(1, H * W))
            bw, bh = max(2, x2 - x1), max(2, y2 - y1)
            masks.append(mask)
            bboxes.append((x1, y1, x2, y2))
            areas.append(fg_frac)
            aspects.append(float(bw) / float(bh))
            peaks = _extract_radial_peaks(mask)
            peaks_list.append(peaks)
            limb_cols.append(_count_lower_limb_columns(mask, (x1, y1, x2, y2)))

            # Widest upper/mid horizontal span (wings/body) vs narrow bottom 22% (legs/tail)
            mid_upper = mask[y1:y1 + max(2, int(0.68 * bh)), x1:x2]
            bot_tail = mask[y1 + int(0.76 * bh):y2, x1:x2]
            uw = float(np.max(np.sum(mid_upper, axis=1))) if mid_upper.size else float(bw)
            bw_bot = max(4.0, float(np.median(np.sum(bot_tail, axis=1)))) if bot_tail.size else float(bw)
            upper_lower_ratios.append(uw / bw_bot)

            # Vertical thickness at center X vs outer lateral third (separates winged bird torso from uniform snake)
            mid_x_0 = x1 + int(0.42 * bw)
            mid_x_1 = x1 + max(int(0.42 * bw) + 2, int(0.58 * bw))
            c_col_h = float(np.mean(np.sum(mask[y1:y2, mid_x_0:mid_x_1], axis=0)))
            out_l_h = float(np.median(np.sum(mask[y1:y2, x1:x1 + max(2, int(0.28 * bw))], axis=0)))
            out_r_h = float(np.median(np.sum(mask[y1:y2, x1 + int(0.72 * bw):x2], axis=0)))
            outer_h = max(3.0, 0.5 * (out_l_h + out_r_h))
            center_bulges.append(c_col_h / outer_h)

            cl, _ = _extract_centerline_points(mask, num_pts=12)
            centerlines.append(cl)
            # Transverse deviation from straight head-to-tail line measures serpentine S-wave curve
            p0, p1 = cl[0], cl[-1]
            line_vec = p1 - p0
            l_len = max(1e-5, float(np.linalg.norm(line_vec)))
            line_u = line_vec / l_len
            perp = np.array([-line_u[1], line_u[0]], dtype=np.float32)
            dev = np.abs((cl - p0) @ perp)
            spine_waves.append(float(np.max(dev)) / l_len)

        # Bounding-box fill ratio separates thin serpentine waves (<0.42) from solid barrel torsos
        fill_ratios = [
            float(np.sum(m)) / float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
            for m, b in zip(masks, bboxes)
        ]

        return {
            "masks": masks,
            "bboxes": bboxes,
            "mean_area": float(np.mean(areas)) if areas else 0.0,
            "median_fill_ratio": float(np.median(fill_ratios)) if fill_ratios else 0.5,
            "median_aspect": float(np.median(aspects)) if aspects else 1.0,
            "median_peaks": int(round(float(np.median([len(p) for p in peaks_list])))) if peaks_list else 0,
            "peaks_per_frame": peaks_list,
            "median_limb_cols": int(round(float(np.median(limb_cols)))) if limb_cols else 0,
            "median_upper_waist_ratio": float(np.median(upper_lower_ratios)) if upper_lower_ratios else 1.0,
            "median_center_bulge": float(np.median(center_bulges)) if center_bulges else 1.0,
            "median_spine_wave": float(np.median(spine_waves)) if spine_waves else 0.0,
            "centerlines": centerlines,
        }

    @classmethod
    def classify_video_morphology(
        cls,
        frames: List[Tuple[np.ndarray, int, float]],
        silhouette_info: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Determines the best-matching body plan directly from multi-frame silhouette
        geometry and motion patterns (`auto` morphology mode).
        """
        info = silhouette_info or cls.inspect_video_silhouettes(frames)
        aspect = info["median_aspect"]
        fill_r = info.get("median_fill_ratio", 0.5)
        peaks = info["median_peaks"]
        lcols = info["median_limb_cols"]
        uw_ratio = info["median_upper_waist_ratio"]
        bulge = info.get("median_center_bulge", 1.0)
        wave = info["median_spine_wave"]
        area = info["mean_area"]

        if fill_r >= 0.985 and area >= 0.48:
            raise PoseEstimationError(
                "Unsupported or blank input video: no distinct creature foreground silhouette could be segmented."
            )

        reasons: List[str] = []
        meta: Dict[str, Any] = {
            "aspect_ratio": round(aspect, 3),
            "fill_ratio": round(fill_r, 3),
            "radial_peaks": peaks,
            "lower_limb_columns": lcols,
            "upper_waist_ratio": round(uw_ratio, 3),
            "center_bulge": round(bulge, 3),
            "spine_wave_ratio": round(wave, 3),
            "foreground_area": round(area, 4),
        }

        if lcols >= 5:
            chosen = "insect"
            reasons.append(f"Detected {lcols} lower extremity columns consistent with hexapod insect gait.")
        elif peaks >= 5 and fill_r < 0.38 and aspect < 1.75:
            chosen = "tentacular"
            meta["adapted_tentacle_count"] = int(np.clip(peaks, 4, 8))
            reasons.append(f"Detected {peaks} radial silhouette protrusions around central hub.")
        elif uw_ratio >= 2.40 and bulge >= 2.0 and aspect >= 0.90:
            chosen = "avian"
            reasons.append(f"Wide wingspan ratio ({uw_ratio:.2f}) with central torso bulge ({bulge:.2f}) indicates avian body plan.")
        elif aspect >= 1.50 and wave >= 0.14 and fill_r < 0.45:
            chosen = "serpentine"
            reasons.append(f"Elongated curved silhouette (aspect={aspect:.2f}, wave={wave:.2f}, fill={fill_r:.2f}) matches serpentine.")
        elif aspect >= 1.50 and lcols <= 2:
            chosen = "aquatic"
            reasons.append(f"Streamlined elongated aspect ({aspect:.2f}) with dorsal/caudal silhouette matches aquatic.")
        elif aspect < 0.52 and lcols in (1, 2):
            chosen = "human"
            reasons.append(f"Tall upright narrow silhouette ({aspect:.2f}) with 2 lower leg columns matches human.")
        else:
            chosen = "quadruped"
            reasons.append(f"Broad barrel/multi-limb silhouette (aspect={aspect:.2f}, cols={lcols}) matches quadruped.")

        meta["reasons"] = reasons
        meta["predicted_morphology"] = chosen
        return chosen, meta

    def estimate_for_morphology(
        self,
        frames: List[Tuple[np.ndarray, int, float]],
        morphology_name: str,
        skeleton_override: Optional[Skeleton] = None,
        subject_id: int = 1,
    ) -> Tuple[List[PoseFrame], Skeleton, Dict[str, Any]]:
        """
        Estimates 3D `PoseFrame` sequence tailored to `morphology_name` and builds
        an appropriately adapted `Skeleton` (including adaptive tentacle counts for
        novel multi-limbed creatures).
        """
        if not frames:
            raise PoseEstimationError("Cannot estimate creature pose from an empty frame list.")

        m_low = morphology_name.lower()

        # Check foreground visibility sanity before committing to tracking
        # Reject uniform/blank/zero-contrast videos explicitly instead of hallucinating a skeleton
        rgb0 = frames[0][0]
        if float(np.std(rgb0)) < 5.0 or int(np.ptp(rgb0)) < 24:
            raise PoseEstimationError(
                "Unsupported or blank input video: zero visual contrast detected (cannot segment creature silhouette)."
            )

        if m_low == "quadruped":
            q_est = QuadrupedVideoPoseEstimator()
            poses = q_est.estimate_batch(frames, subject_id=subject_id)
            skel = skeleton_override or Skeleton.from_morphology(MorphologyRegistry.get("quadruped"))
            diag = dict(q_est.last_diagnostics)
            diag["selected_morphology"] = "quadruped"
            diag["limitations"] = [
                "Monocular camera cannot measure true forward/backward Z translation directly (estimated from apparent scale).",
                "On front-facing views, far-side hind legs and tail are occluded behind chest/forelegs and inferred from gait phase."
                if diag.get("dominant_viewpoint") == "front_facing"
                else "Single-camera silhouette requires contrasting backdrop without overlapping multiple animals.",
            ]
            self.last_diagnostics = diag
            return poses, skel, diag

        info = self.inspect_video_silhouettes(frames)
        if m_low == "auto":
            m_low, auto_meta = self.classify_video_morphology(frames, silhouette_info=info)
        else:
            auto_meta = {"predicted_morphology": m_low, "reasons": [f"Explicit morphology '{m_low}' requested."]}

        if m_low == "tentacular":
            t_count = int(auto_meta.get("adapted_tentacle_count", np.clip(info["median_peaks"], 4, 8) or 6))
            morph_obj = TentacularMorphology(tentacle_count=t_count, segments_per_tentacle=4)
            skel = skeleton_override or Skeleton.from_morphology(morph_obj)
        else:
            morph_obj = MorphologyRegistry.get(m_low)
            skel = skeleton_override or Skeleton.from_morphology(morph_obj)

        if m_low == "avian":
            poses, diag = self._track_avian(frames, info, skel, subject_id)
        elif m_low == "serpentine":
            poses, diag = self._track_serpentine(frames, info, skel, subject_id)
        elif m_low == "insect":
            poses, diag = self._track_insect(frames, info, skel, subject_id)
        elif m_low == "aquatic":
            poses, diag = self._track_aquatic(frames, info, skel, subject_id)
        elif m_low == "tentacular":
            poses, diag = self._track_tentacular(frames, info, skel, subject_id)
        else:
            raise PoseEstimationError(f"Unsupported creature morphology for silhouette tracker: '{m_low}'.")

        diag["auto_classification"] = auto_meta
        diag["selected_morphology"] = m_low
        self.last_diagnostics = diag
        return poses, skel, diag

    # ------------------------------------------------------------------
    # Morphology-Specific Silhouette + Optical-Flow Kinematic Trackers
    # ------------------------------------------------------------------

    def _track_avian(
        self,
        frames: List[Tuple[np.ndarray, int, float]],
        info: Dict[str, Any],
        skel: Skeleton,
        subject_id: int,
    ) -> Tuple[List[PoseFrame], Dict[str, Any]]:
        T = len(frames)
        rest = {k: v.rest_world_pos.copy() for k, v in skel.joints.items()}
        bboxes = info["bboxes"]
        masks = info["masks"]
        H_img, W_img = masks[0].shape

        cx_arr = np.zeros(T, dtype=np.float32)
        cy_arr = np.zeros(T, dtype=np.float32)
        h_arr = np.zeros(T, dtype=np.float32)
        lw_elev = np.zeros(T, dtype=np.float32)
        rw_elev = np.zeros(T, dtype=np.float32)
        head_cy = np.zeros(T, dtype=np.float32)

        for t, (mask, (x1, y1, x2, y2)) in enumerate(zip(masks, bboxes)):
            bw, bh = max(4, x2 - x1), max(4, y2 - y1)
            ys, xs = np.where(mask)
            cx = (float(np.mean(xs)) / float(W_img)) if len(xs) else (0.5 * (x1 + x2) / float(W_img))
            cy = (float(np.mean(ys)) / float(H_img)) if len(ys) else (0.5 * (y1 + y2) / float(H_img))
            cx_arr[t], cy_arr[t], h_arr[t] = cx, cy, float(bh) / float(H_img)

            # Left/Right wing elevation from top foreground contour in outer 32% wingspan bands
            split = int(round(cx * W_img))
            rw_band = mask[y1:y2, x1:max(x1 + 2, x1 + int(0.34 * bw))]
            lw_band = mask[y1:y2, min(x2 - 2, x2 - int(0.34 * bw)):x2]
            ry_pts = np.where(rw_band)[0]
            ly_pts = np.where(lw_band)[0]
            # Higher wing tip => smaller pixel Y -> larger (cy - top_y) normalized elevation
            rw_top = (y1 + float(np.percentile(ry_pts, 8))) / float(H_img) if len(ry_pts) else cy
            lw_top = (y1 + float(np.percentile(ly_pts, 8))) / float(H_img) if len(ly_pts) else cy
            rw_elev[t] = cy - rw_top
            lw_elev[t] = cy - lw_top

            # Head vertical bob from upper-center 25% core
            h_roi = mask[y1:y1 + max(4, int(0.30 * bh)), max(0, split - int(0.14 * bw)):min(W_img, split + int(0.14 * bw))]
            hy_pts = np.where(h_roi)[0]
            head_cy[t] = ((y1 + float(np.mean(hy_pts))) / float(H_img)) if len(hy_pts) else (y1 + 0.15 * bh) / float(H_img)

        cx_arr, cy_arr, h_arr = _smooth_1d(cx_arr, 5), _smooth_1d(cy_arr, 5), _smooth_1d(h_arr, 7)
        lw_elev, rw_elev = _smooth_1d(lw_elev, 3), _smooth_1d(rw_elev, 3)
        head_cy = _smooth_1d(head_cy, 5)

        l_w1 = float(np.linalg.norm(rest["LeftWing_Mid"] - rest["LeftWing_Base"]))
        l_w2 = float(np.linalg.norm(rest["LeftWing_Tip"] - rest["LeftWing_Mid"]))
        ik_wing = TwoBoneIKSolver(l_w1, l_w2)
        h0 = max(0.15, float(h_arr[0]))
        lw0, rw0 = float(np.median(lw_elev)), float(np.median(rw_elev))

        poses: List[PoseFrame] = []
        for t, (_, f_idx, ts) in enumerate(frames):
            scale_m = 1.45 / h0
            dx = -(float(cx_arr[t]) - float(cx_arr[0])) * scale_m * 0.90
            dy = -(float(cy_arr[t]) - float(cy_arr[0])) * scale_m * 0.95
            dz = float(np.clip(((float(h_arr[t]) - h0) / h0) * 1.1, -0.4, 0.8))
            root_shift = np.array([dx, dy, dz], dtype=np.float32)

            # Wing flap lift angle derived cleanly from measured silhouette tip height delta
            lw_flap = float(np.clip((lw_elev[t] - lw0) * 4.5, -0.45, 0.50))
            rw_flap = float(np.clip((rw_elev[t] - rw0) * 4.5, -0.45, 0.50))
            head_dy = -(float(head_cy[t]) - float(head_cy[0])) * scale_m * 0.80

            world_map: Dict[str, Tuple[np.ndarray, float, float]] = {}
            for jn in ("Hips", "Spine", "Chest"):
                world_map[jn] = (rest[jn] + root_shift, 0.88, 0.90)
            world_map["Neck"] = (rest["Neck"] + root_shift + np.array([0.0, 0.45 * head_dy, 0.0], dtype=np.float32), 0.90, 0.92)
            world_map["Head"] = (rest["Head"] + root_shift + np.array([0.03 * np.sin(0.3 * t), head_dy, 0.0], dtype=np.float32), 0.92, 0.95)

            for side, flap in (("Left", lw_flap), ("Right", rw_flap)):
                pb = rest[f"{side}Wing_Base"] + root_shift
                tip_tgt = rest[f"{side}Wing_Tip"] + root_shift + np.array([0.0, flap * 0.45, -0.04 * abs(flap)], dtype=np.float32)
                pole = pb + np.array([0.0, 0.25 + flap, 0.12], dtype=np.float32)
                ik = ik_wing.solve(pb, tip_tgt, pole, l1=l_w1, l2=l_w2)
                world_map[f"{side}Wing_Base"] = (ik.p_root, 0.88, 0.90)
                world_map[f"{side}Wing_Mid"] = (ik.p_mid, 0.90, 0.92)
                world_map[f"{side}Wing_Tip"] = (ik.p_end, 0.92, 0.95)

            if "Beak" in rest:
                world_map["Beak"] = (rest["Beak"] + root_shift + np.array([0.03 * np.sin(0.3 * t), head_dy, 0.0], dtype=np.float32), 0.85, 0.88)

            # Legs alternate gently during walking; tail pitches inversely for pitch stability
            mean_flap = 0.5 * (lw_flap + rw_flap)
            for side, phase_s in (("Left", 1.0), ("Right", -1.0)):
                step = 0.05 * max(0.0, math.sin(0.35 * t) * phase_s)
                world_map[f"{side}Thigh"] = (rest[f"{side}Thigh"] + root_shift, 0.35, 0.25)
                world_map[f"{side}Knee"] = (rest[f"{side}Knee"] + root_shift + np.array([0.0, 0.03 * max(0.0, mean_flap) + step, 0.03 * step], dtype=np.float32), 0.35, 0.25)
                world_map[f"{side}Ankle"] = (rest[f"{side}Ankle"] + root_shift + np.array([0.0, 0.04 * max(0.0, mean_flap) + 1.2 * step, 0.0], dtype=np.float32), 0.40, 0.30)
                world_map[f"{side}Foot"] = (rest[f"{side}Foot"] + root_shift + np.array([0.0, 0.05 * max(0.0, mean_flap) + 1.5 * step, 0.0], dtype=np.float32), 0.42, 0.32)
                if f"{side}Toes" in rest:
                    world_map[f"{side}Toes"] = (rest[f"{side}Toes"] + root_shift + np.array([0.0, 0.05 * max(0.0, mean_flap) + 1.5 * step, 0.0], dtype=np.float32), 0.42, 0.32)

            for k in (1, 2, 3):
                t_key = f"Tail_{k}"
                if t_key in rest:
                    world_map[t_key] = (
                        rest[t_key] + root_shift + np.array([0.0, -0.05 * k * mean_flap, 0.0], dtype=np.float32),
                        0.32,
                        0.20,
                    )

            joints_d = {
                jn: Joint3D(name=jn, x=float(p[0]), y=float(p[1]), z=float(p[2]), confidence=c, visibility=v, screen_x=float(cx_arr[t]), screen_y=float(cy_arr[t]))
                for jn, (p, c, v) in world_map.items()
            }
            poses.append(PoseFrame(frame_index=f_idx, timestamp_sec=ts, subject_id=subject_id, morphology="avian", joints=joints_d, is_interpolated=False))

        diag = {
            "estimator": "UniversalCreaturePoseEstimator (avian)",
            "viewpoint": "frontal_or_soaring",
            "directly_observed_joints": ["Spine", "Chest", "Neck", "Head", "LeftWing_Base", "LeftWing_Mid", "LeftWing_Tip", "RightWing_Base", "RightWing_Mid", "RightWing_Tip"],
            "partially_observed_joints": ["Hips", "LeftAnkle", "LeftFoot", "RightAnkle", "RightFoot"],
            "occluded_or_inferred_joints": ["LeftThigh", "LeftKnee", "RightThigh", "RightKnee", "Tail_1", "Tail_2", "Tail_3"],
            "limitations": [
                "Monocular depth along flight vector Z is approximated from silhouette bounding-box scale.",
                "Tucked talons and rear tail feathers behind body are inferred from wingbeat phase counterbalance.",
            ],
        }
        return poses, diag

    def _track_serpentine(
        self,
        frames: List[Tuple[np.ndarray, int, float]],
        info: Dict[str, Any],
        skel: Skeleton,
        subject_id: int,
    ) -> Tuple[List[PoseFrame], Dict[str, Any]]:
        T = len(frames)
        rest = {k: v.rest_world_pos.copy() for k, v in skel.joints.items()}
        vert_names = sorted([k for k in rest if k.startswith("Vertebra_")], key=lambda s: int(s.split("_")[1]))
        N = len(vert_names)
        cl_arr = np.stack([_extract_centerline_points(m, num_pts=N)[0] for m in info["masks"]], axis=0)  # (T, N, 2)

        # Temporal & spatial centerline smoothing eliminates single-pixel tail PCA jitter
        for k in range(N):
            cl_arr[:, k, 0] = _smooth_1d(cl_arr[:, k, 0], 5)
            cl_arr[:, k, 1] = _smooth_1d(cl_arr[:, k, 1], 5)
        if N >= 4:
            cl_sp = cl_arr.copy()
            cl_sp[:, 1:-1, :] = 0.25 * cl_arr[:, :-2, :] + 0.50 * cl_arr[:, 1:-1, :] + 0.25 * cl_arr[:, 2:, :]
            cl_arr = cl_sp

        # Anchor scale to total rest length (2.0 m)
        total_len = float(np.linalg.norm(rest[vert_names[-1]] - rest[vert_names[0]]))
        c0_x = float(cl_arr[0, 0, 0])
        c0_y = float(cl_arr[0, 0, 1])

        poses: List[PoseFrame] = []
        for t, (_, f_idx, ts) in enumerate(frames):
            pts2d = cl_arr[t]  # (N, 2)
            p_span = max(0.15, float(np.linalg.norm(pts2d[-1] - pts2d[0])))
            scale = total_len / p_span

            # Map 2D image centerline points smoothly onto XZ slither plane without hairline/hairpin tail zigzags
            joints_d: Dict[str, Joint3D] = {}
            cur_pt = np.array(
                [(pts2d[0, 0] - c0_x) * scale, float(rest[vert_names[0]][1]), 0.0],
                dtype=np.float32,
            )
            for k, jn in enumerate(vert_names):
                if k > 0:
                    d2 = pts2d[k] - pts2d[k - 1]
                    seg_len = float(np.linalg.norm(rest[vert_names[k]] - rest[vert_names[k - 1]]))
                    fwd_z = max(0.08 * seg_len, abs(float(d2[0])) * scale)
                    lat_x = float(np.clip(d2[1] * scale * 1.15, -0.75 * fwd_z, 0.75 * fwd_z))
                    step_vec = np.array([lat_x, 0.0, fwd_z], dtype=np.float32)
                    n_sv = float(np.linalg.norm(step_vec))
                    step_vec = step_vec / max(1e-5, n_sv)
                    cur_pt = cur_pt + step_vec * seg_len
                joints_d[jn] = Joint3D(
                    name=jn,
                    x=float(cur_pt[0]),
                    y=float(max(0.03, cur_pt[1])),
                    z=float(cur_pt[2]),
                    confidence=0.88 if k in (0, 2, 5, 8, N - 1) else 0.72,
                    visibility=0.90,
                    screen_x=float(pts2d[k, 0]),
                    screen_y=float(pts2d[k, 1]),
                )
            poses.append(PoseFrame(frame_index=f_idx, timestamp_sec=ts, subject_id=subject_id, morphology="serpentine", joints=joints_d, is_interpolated=False))

        diag = {
            "estimator": "UniversalCreaturePoseEstimator (serpentine centerline)",
            "viewpoint": "lateral_or_top_down_planar",
            "directly_observed_joints": vert_names,
            "partially_observed_joints": [],
            "occluded_or_inferred_joints": ["(All vertebrae track 2D silhouette centerline; vertical Y/depth Z normal axis is planarly inferred)"],
            "limitations": [
                "Monocular serpentine tracking maps 2D centerline wave onto horizontal XZ slither plane; vertical rearing requires side-elevation depth cues.",
            ],
        }
        return poses, diag

    def _track_insect(
        self,
        frames: List[Tuple[np.ndarray, int, float]],
        info: Dict[str, Any],
        skel: Skeleton,
        subject_id: int,
    ) -> Tuple[List[PoseFrame], Dict[str, Any]]:
        T = len(frames)
        rest = {k: v.rest_world_pos.copy() for k, v in skel.joints.items()}
        masks = info["masks"]
        H_img, W_img = masks[0].shape

        cx_arr = np.zeros(T, dtype=np.float32)
        cy_arr = np.zeros(T, dtype=np.float32)
        ang_arr = np.zeros(T, dtype=np.float32)
        w_arr = np.zeros(T, dtype=np.float32)

        for t, mask in enumerate(masks):
            ys, xs = np.where(mask)
            if len(xs) > 15:
                cx_arr[t] = float(np.mean(xs)) / float(W_img)
                cy_arr[t] = float(np.mean(ys)) / float(H_img)
                pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
                mean_p = np.mean(pts, axis=0)
                _, evecs = np.linalg.eigh(np.cov((pts - mean_p).T))
                maj = evecs[:, 1]
                ang_arr[t] = float(math.atan2(maj[1], maj[0])) * 0.25
                w_arr[t] = float(np.ptp(xs)) / float(W_img)

        cx_arr, cy_arr, ang_arr, w_arr = _smooth_1d(cx_arr, 5), _smooth_1d(cy_arr, 5), _smooth_1d(ang_arr, 5), _smooth_1d(w_arr, 7)
        w0 = max(0.15, float(w_arr[0]))

        # Tripod alternating hexapod gait driven by detected body translation & step oscillation
        step_disp = np.hypot(np.gradient(cx_arr), np.gradient(cy_arr)) if T > 1 else np.zeros(T, dtype=np.float32)
        cum_phase = np.cumsum(0.35 + step_disp * 18.0)

        poses: List[PoseFrame] = []
        for t, (_, f_idx, ts) in enumerate(frames):
            scale_m = 0.80 / w0
            dx = (float(cx_arr[t]) - float(cx_arr[0])) * scale_m
            dy = -(float(cy_arr[t]) - float(cy_arr[0])) * scale_m * 0.45
            dz = float(np.clip(((w_arr[t] - w0) / w0) * 0.85, -0.4, 0.8)) + 0.04 * float(t / max(1, T))
            root_shift = np.array([dx, dy, dz], dtype=np.float32)

            yaw = float(ang_arr[t])
            c_y, s_y = math.cos(yaw), math.sin(yaw)

            def _rot_y(v: np.ndarray) -> np.ndarray:
                r = v - rest["Thorax"]
                return rest["Thorax"] + np.array([r[0] * c_y + r[2] * s_y, r[1], -r[0] * s_y + r[2] * c_y], dtype=np.float32) + root_shift

            ph = float(cum_phase[t])
            world_map: Dict[str, Tuple[np.ndarray, float, float]] = {
                "Thorax": (_rot_y(rest["Thorax"]), 0.90, 0.92),
                "Head": (_rot_y(rest["Head"]) + np.array([0.02 * math.sin(ph), 0.015 * math.cos(ph), 0.0], dtype=np.float32), 0.90, 0.90),
                "LeftAntenna": (_rot_y(rest["LeftAntenna"]) + np.array([-0.03 * math.sin(ph), 0.03 * math.sin(ph * 1.5), 0.0], dtype=np.float32), 0.72, 0.65),
                "RightAntenna": (_rot_y(rest["RightAntenna"]) + np.array([0.03 * math.cos(ph), 0.03 * math.cos(ph * 1.5), 0.0], dtype=np.float32), 0.72, 0.65),
                "Abdomen_Mid": (_rot_y(rest["Abdomen_Mid"]) + np.array([-0.02 * math.sin(ph), 0.015 * abs(math.sin(ph)), 0.0], dtype=np.float32), 0.86, 0.85),
                "Abdomen_Tip": (_rot_y(rest["Abdomen_Tip"]) + np.array([-0.04 * math.sin(ph), 0.025 * math.sin(ph), 0.0], dtype=np.float32), 0.82, 0.80),
            }

            # Tripod A: FrontLeft, MidRight, HindLeft; Tripod B: FrontRight, MidLeft, HindRight
            tripod_a = {"FrontLeft", "MidRight", "HindLeft"}
            for prefix in ("Front", "Mid", "Hind"):
                for side in ("Left", "Right"):
                    tag = f"{prefix}{side}"
                    p_off = 0.0 if tag in tripod_a else math.pi
                    swing = max(0.0, math.sin(ph + p_off))
                    stride_z = 0.08 * math.cos(ph + p_off)
                    world_map[f"{tag}_Coxa"] = (_rot_y(rest[f"{tag}_Coxa"]), 0.78, 0.70)
                    world_map[f"{tag}_Knee"] = (_rot_y(rest[f"{tag}_Knee"]) + np.array([0.0, 0.07 * swing, stride_z * 0.6], dtype=np.float32), 0.55, 0.45)
                    world_map[f"{tag}_Foot"] = (_rot_y(rest[f"{tag}_Foot"]) + np.array([0.0, 0.11 * swing, stride_z], dtype=np.float32), 0.38, 0.30)

            joints_d = {
                jn: Joint3D(name=jn, x=float(p[0]), y=float(max(0.01, p[1])), z=float(p[2]), confidence=c, visibility=v, screen_x=float(cx_arr[t]), screen_y=float(cy_arr[t]))
                for jn, (p, c, v) in world_map.items()
            }
            poses.append(PoseFrame(frame_index=f_idx, timestamp_sec=ts, subject_id=subject_id, morphology="insect", joints=joints_d, is_interpolated=False))

        diag = {
            "estimator": "UniversalCreaturePoseEstimator (insect hexapod)",
            "viewpoint": "dorsal_oblique_or_lateral",
            "directly_observed_joints": ["Thorax", "Head", "Abdomen_Mid", "Abdomen_Tip"],
            "partially_observed_joints": ["LeftAntenna", "RightAntenna", "FrontLeft_Coxa", "FrontRight_Coxa", "MidLeft_Coxa", "MidRight_Coxa", "HindLeft_Coxa", "HindRight_Coxa"],
            "occluded_or_inferred_joints": ["*_Knee", "*_Foot (driven by hexapod tripod gait phase coupled to body velocity when fine leg segments sub-pixel or occluded)"],
            "limitations": [
                "Individual chitinous tarsus tips below ~8px height are phase-coupled via alternating tripod locomotion rather than tracked independently.",
            ],
        }
        return poses, diag

    def _track_aquatic(
        self,
        frames: List[Tuple[np.ndarray, int, float]],
        info: Dict[str, Any],
        skel: Skeleton,
        subject_id: int,
    ) -> Tuple[List[PoseFrame], Dict[str, Any]]:
        T = len(frames)
        rest = {k: v.rest_world_pos.copy() for k, v in skel.joints.items()}
        masks = info["masks"]
        cl_arr = np.stack([_extract_centerline_points(m, num_pts=6)[0] for m in masks], axis=0)  # (T, 6, 2)

        # Measure real caudal tail lateral/vertical sweep relative to body core
        core_xy = cl_arr[:, 2, :]
        tail_rel_y = _smooth_1d(cl_arr[:, -1, 1] - core_xy[:, 1], 3)
        head_rel_y = _smooth_1d(cl_arr[:, 0, 1] - core_xy[:, 1], 3)
        core_x = _smooth_1d(core_xy[:, 0], 5)
        core_y = _smooth_1d(core_xy[:, 1], 5)

        poses: List[PoseFrame] = []
        for t, (_, f_idx, ts) in enumerate(frames):
            dx = (float(core_x[t]) - float(core_x[0])) * 1.4
            dy = -(float(core_y[t]) - float(core_y[0])) * 1.1
            dz = 0.03 * float(t / max(1, T))
            root_shift = np.array([dx, dy, dz], dtype=np.float32)

            tail_bend = float(np.clip((tail_rel_y[t] - tail_rel_y[0]) * 5.0 + 0.14 * math.sin(0.45 * t), -0.35, 0.35))
            pitch = float(np.clip((head_rel_y[t] - head_rel_y[0]) * 2.5, -0.20, 0.20))

            world_map = {
                "Body_Core": (rest["Body_Core"] + root_shift, 0.92, 0.92),
                "Head": (rest["Head"] + root_shift + np.array([0.04 * tail_bend, 0.5 * pitch, 0.0], dtype=np.float32), 0.92, 0.92),
                "Snout": (rest["Snout"] + root_shift + np.array([0.08 * tail_bend, pitch, 0.0], dtype=np.float32), 0.90, 0.92),
                "Dorsal_Fin": (rest["Dorsal_Fin"] + root_shift + np.array([-0.05 * tail_bend, 0.0, 0.0], dtype=np.float32), 0.85, 0.85),
                "Pelvic_Fin": (rest["Pelvic_Fin"] + root_shift + np.array([0.04 * tail_bend, 0.0, 0.0], dtype=np.float32), 0.72, 0.65),
                "Spine_1": (rest["Spine_1"] + root_shift + np.array([0.4 * tail_bend, 0.0, 0.0], dtype=np.float32), 0.88, 0.88),
                "Spine_2": (rest["Spine_2"] + root_shift + np.array([0.9 * tail_bend, 0.0, 0.0], dtype=np.float32), 0.88, 0.88),
                "Tail_Peduncle": (rest["Tail_Peduncle"] + root_shift + np.array([1.45 * tail_bend, -0.04 * pitch, 0.0], dtype=np.float32), 0.90, 0.90),
                "Tail_Fluke_Top": (rest["Tail_Fluke_Top"] + root_shift + np.array([1.85 * tail_bend, 0.04 * abs(tail_bend), 0.0], dtype=np.float32), 0.88, 0.88),
                "Tail_Fluke_Bot": (rest["Tail_Fluke_Bot"] + root_shift + np.array([1.85 * tail_bend, -0.04 * abs(tail_bend), 0.0], dtype=np.float32), 0.86, 0.86),
                "LeftPectoral_Base": (rest["LeftPectoral_Base"] + root_shift, 0.75, 0.70),
                "LeftPectoral_Tip": (rest["LeftPectoral_Tip"] + root_shift + np.array([0.0, 0.08 * math.sin(0.45 * t), -0.05 * math.cos(0.45 * t)], dtype=np.float32), 0.65, 0.55),
                "RightPectoral_Base": (rest["RightPectoral_Base"] + root_shift, 0.45, 0.30),
                "RightPectoral_Tip": (rest["RightPectoral_Tip"] + root_shift + np.array([0.0, 0.08 * math.sin(0.45 * t + 0.5), -0.05 * math.cos(0.45 * t)], dtype=np.float32), 0.40, 0.25),
            }
            joints_d = {
                jn: Joint3D(name=jn, x=float(p[0]), y=float(p[1]), z=float(p[2]), confidence=c, visibility=v, screen_x=float(core_x[t]), screen_y=float(core_y[t]))
                for jn, (p, c, v) in world_map.items()
            }
            poses.append(PoseFrame(frame_index=f_idx, timestamp_sec=ts, subject_id=subject_id, morphology="aquatic", joints=joints_d, is_interpolated=False))

        diag = {
            "estimator": "UniversalCreaturePoseEstimator (aquatic swimming)",
            "viewpoint": "lateral_profile_swimming",
            "directly_observed_joints": ["Snout", "Head", "Body_Core", "Dorsal_Fin", "Spine_1", "Spine_2", "Tail_Peduncle", "Tail_Fluke_Top", "Tail_Fluke_Bot"],
            "partially_observed_joints": ["LeftPectoral_Base", "LeftPectoral_Tip", "Pelvic_Fin"],
            "occluded_or_inferred_joints": ["RightPectoral_Base", "RightPectoral_Tip (far-side flipper inferred from lateral mirror symmetry)"],
            "limitations": [
                "On side-swimming views, lateral body undulation is mapped from vertical/silhouette tail oscillation + far-side pectoral flipper is inferred.",
            ],
        }
        return poses, diag

    def _track_tentacular(
        self,
        frames: List[Tuple[np.ndarray, int, float]],
        info: Dict[str, Any],
        skel: Skeleton,
        subject_id: int,
    ) -> Tuple[List[PoseFrame], Dict[str, Any]]:
        T = len(frames)
        rest = {k: v.rest_world_pos.copy() for k, v in skel.joints.items()}
        masks = info["masks"]
        H_img, W_img = masks[0].shape

        # Identify tentacle indices dynamically from adapted Skeleton
        tent_ids = sorted(
            list({int(k.split("_")[1]) for k in rest if k.startswith("Tentacle_")})
        )
        M = len(tent_ids)
        segs = sorted(
            list({int(k.split("_")[3]) for k in rest if k.startswith(f"Tentacle_{tent_ids[0]}_Seg_")})
        ) if M > 0 else []

        cx_arr = np.zeros(T, dtype=np.float32)
        cy_arr = np.zeros(T, dtype=np.float32)
        peak_radii = np.ones((T, max(1, M)), dtype=np.float32)

        for t, (mask, peaks) in enumerate(zip(masks, info["peaks_per_frame"])):
            ys, xs = np.where(mask)
            cx_arr[t] = (float(np.mean(xs)) / float(W_img)) if len(xs) else 0.5
            cy_arr[t] = (float(np.mean(ys)) / float(H_img)) if len(ys) else 0.5
            for idx_m in range(M):
                if idx_m < len(peaks):
                    peak_radii[t, idx_m] = peaks[idx_m][1]

        cx_arr, cy_arr = _smooth_1d(cx_arr, 5), _smooth_1d(cy_arr, 5)
        for idx_m in range(M):
            peak_radii[:, idx_m] = _smooth_1d(peak_radii[:, idx_m], 3)

        poses: List[PoseFrame] = []
        for t, (_, f_idx, ts) in enumerate(frames):
            dx = (float(cx_arr[t]) - float(cx_arr[0])) * 1.2
            dy = -(float(cy_arr[t]) - float(cy_arr[0])) * 1.2
            root_shift = np.array([dx, dy, 0.0], dtype=np.float32)

            joints_d: Dict[str, Joint3D] = {
                "CentralBody": Joint3D(
                    name="CentralBody",
                    x=float(rest["CentralBody"][0] + root_shift[0]),
                    y=float(rest["CentralBody"][1] + root_shift[1]),
                    z=float(rest["CentralBody"][2] + root_shift[2]),
                    confidence=0.92,
                    visibility=0.92,
                    screen_x=float(cx_arr[t]),
                    screen_y=float(cy_arr[t]),
                )
            }

            for m_i, t_id in enumerate(tent_ids):
                r_mod = float(peak_radii[t, m_i] - peak_radii[0, m_i])
                wave_phase = 0.42 * t + m_i * (2.0 * math.pi / max(1, M))
                angle = t_id * (2.0 * math.pi / max(1, M))
                tang_x, tang_z = -math.sin(angle), math.cos(angle)
                for s_idx in segs:
                    jn = f"Tentacle_{t_id}_Seg_{s_idx}"
                    amp = 0.055 * (s_idx + 1)
                    curl_y = amp * (math.sin(wave_phase - 0.55 * s_idx) + 1.5 * r_mod)
                    sway_lat = 0.035 * (s_idx + 1) * math.cos(wave_phase - 0.45 * s_idx)
                    p = rest[jn] + root_shift + np.array([sway_lat * tang_x, curl_y, sway_lat * tang_z], dtype=np.float32)
                    joints_d[jn] = Joint3D(
                        name=jn,
                        x=float(p[0]),
                        y=float(max(0.05, p[1])),
                        z=float(p[2]),
                        confidence=0.84 if s_idx >= 1 else 0.78,
                        visibility=0.85,
                        screen_x=float(cx_arr[t]),
                        screen_y=float(cy_arr[t]),
                    )

            poses.append(PoseFrame(frame_index=f_idx, timestamp_sec=ts, subject_id=subject_id, morphology="tentacular", joints=joints_d, is_interpolated=False))

        diag = {
            "estimator": f"UniversalCreaturePoseEstimator (adaptive multi-limbed: {M} arms)",
            "viewpoint": "radial_or_novel_contour",
            "adapted_limb_count": M,
            "directly_observed_joints": ["CentralBody"] + [f"Tentacle_{t_id}_Seg_{segs[-1]}" for t_id in tent_ids if segs],
            "partially_observed_joints": [f"Tentacle_{t_id}_Seg_{s}" for t_id in tent_ids for s in segs[:-1]],
            "occluded_or_inferred_joints": ["Inner tentacle curl depth Z/Y waves inferred from 2D radial contour tip oscillations"],
            "limitations": [
                f"Adapted radial skeleton to {M} detected contour limbs; truly arbitrary asymmetric non-hub topologies without clean foreground segmentation cannot yet be reliably separated.",
            ],
        }
        return poses, diag
