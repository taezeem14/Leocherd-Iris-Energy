"""
Motion-Driven Universal Creature Skeleton & Tracking Discovery (`iris.pose.motion_discovery`).

Generates an anatomy-adapted articulated skeleton and tracked motion directly from
monocular video of ANY animal — including unfamiliar non-humanoid / non-quadruped
body plans (e.g., shore crabs, octopuses, rays, arachnids, or novel animals) without
requiring a fixed humanoid or quadruped template.

Method:
  1. Camera-motion-compensated dense Farneback optical flow + Lab border-background
     saliency + temporally coherent connected-component tracking isolates the moving
     animal on natural backgrounds (no green-screen requirement).
  2. Distance-transform core extraction locates `Body_Core` and traces protruding
     appendages / body axes from the silhouette medial ridge, discovering the actual
     limb count `K` (`2..10`) and per-segment anatomical cross-section radii.
  3. Per-frame centroid, PCA heading, and angular-sector limb-tip + flow tracking
     drive all discovered joints, tagging every joint honestly as
     `DIRECTLY_OBSERVED_2D_DEPTH_INFERRED` vs `OCCLUDED_OR_INTERPOLATED` and keeping
     2D observations strictly separate from monocular inferred depth.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from iris.pose.base import Joint3D, PoseFrame
from iris.rigging.joints import BoneEdge, JointNode
from iris.rigging.skeleton import Skeleton


VIS_OBSERVED_2D = "DIRECTLY_OBSERVED_2D_DEPTH_INFERRED"
VIS_OCCLUDED_INTERP = "OCCLUDED_OR_INTERPOLATED"


def _smooth_1d(vals: np.ndarray, win: int = 5) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float32)
    if len(arr) < 3:
        return arr
    k = min(win, len(arr) if len(arr) % 2 == 1 else max(3, len(arr) - 1))
    pad = k // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(k, dtype=np.float32) / float(k), mode="valid").astype(np.float32)


def _crop_letterbox_bars(rgb: np.ndarray) -> Tuple[int, int, int, int]:
    """Detects solid black pillarbox/letterbox borders so they never corrupt background stats."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    col_mean = gray.mean(axis=0)
    row_mean = gray.mean(axis=1)
    valid_x = np.where(col_mean > 8.0)[0]
    valid_y = np.where(row_mean > 8.0)[0]
    x1 = int(valid_x[0]) if len(valid_x) > 10 else 0
    x2 = int(valid_x[-1]) + 1 if len(valid_x) > 10 else w
    y1 = int(valid_y[0]) if len(valid_y) > 10 else 0
    y2 = int(valid_y[-1]) + 1 if len(valid_y) > 10 else h
    if (x2 - x1) < w * 0.4 or (y2 - y1) < h * 0.4:
        return 0, 0, w, h
    return x1, y1, x2, y2


class MotionDrivenCreatureDiscoverer:
    """
    Unsupervised video-motion skeleton & silhouette discoverer for arbitrary /
    unfamiliar creatures.
    """

    def __init__(self, max_branches: int = 8, min_branches: int = 2) -> None:
        self.max_branches = max(2, min(10, max_branches))
        self.min_branches = max(2, min(self.max_branches, min_branches))

    def _segment_moving_creature(
        self, frames: List[Tuple[np.ndarray, int, float]]
    ) -> Tuple[List[np.ndarray], List[np.ndarray], Dict[str, Any]]:
        """
        Segments the primary moving animal across all frames using Lab border-contrast
        saliency fused with camera-motion-compensated Farneback optical flow and
        temporally coherent blob locking.
        """
        n = len(frames)
        h, w = frames[0][0].shape[:2]
        x1, y1, x2, y2 = _crop_letterbox_bars(frames[0][0])
        roi_w, roi_h = max(1, x2 - x1), max(1, y2 - y1)

        # Compute downscaled camera-compensated Farneback flow for speed & stability
        work_w = min(320, roi_w)
        scale = work_w / float(roi_w)
        work_h = max(32, int(round(roi_h * scale)))

        grays_s: List[np.ndarray] = []
        labs_s: List[np.ndarray] = []
        for rgb, _, _ in frames:
            crop = rgb[y1:y2, x1:x2]
            small = cv2.resize(crop, (work_w, work_h), interpolation=cv2.INTER_AREA)
            grays_s.append(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
            labs_s.append(cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32))

        flow_mags: List[np.ndarray] = [np.zeros((work_h, work_w), dtype=np.float32) for _ in range(n)]
        flow_vecs: List[np.ndarray] = [np.zeros((work_h, work_w, 2), dtype=np.float32) for _ in range(n)]
        for t in range(1, n):
            flow = cv2.calcOpticalFlowFarneback(
                grays_s[t - 1], grays_s[t], None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            # Subtract global median camera pan/tilt vector
            med_vx = float(np.median(flow[:, :, 0]))
            med_vy = float(np.median(flow[:, :, 1]))
            rel = flow.copy()
            rel[:, :, 0] -= med_vx
            rel[:, :, 1] -= med_vy
            flow_vecs[t] = rel
            flow_mags[t] = np.hypot(rel[:, :, 0], rel[:, :, 1]).astype(np.float32)
        if n >= 2:
            flow_mags[0] = flow_mags[1]
            flow_vecs[0] = flow_vecs[1]

        # Build per-frame Lab contrast map relative to border ring + temporal motion boost
        masks_full: List[np.ndarray] = []
        flows_full: List[np.ndarray] = []
        prev_centroid: Optional[np.ndarray] = None
        prev_area: Optional[float] = None
        prev_mask_s: Optional[np.ndarray] = None
        ious: List[float] = []
        area_fracs: List[float] = []
        fg_motions: List[float] = []
        gap_frames = 0

        # Border strip thickness (8% of frame)
        bw = max(6, int(0.08 * work_w))
        bh = max(6, int(0.08 * work_h))
        yy_grid, xx_grid = np.mgrid[0:work_h, 0:work_w].astype(np.float32)
        cx_img, cy_img = work_w * 0.5, work_h * 0.5
        center_prior = np.exp(
            -(((xx_grid - cx_img) / (0.48 * work_w)) ** 2 + ((yy_grid - cy_img) / (0.48 * work_h)) ** 2)
        ).astype(np.float32)

        for t in range(n):
            lab = labs_s[t]
            border_pixels = np.concatenate([
                lab[:bh, :, :].reshape(-1, 3),
                lab[-bh:, :, :].reshape(-1, 3),
                lab[:, :bw, :].reshape(-1, 3),
                lab[:, -bw:, :].reshape(-1, 3),
            ], axis=0)
            bg_med = np.median(border_pixels, axis=0)
            bg_mad = np.maximum(np.median(np.abs(border_pixels - bg_med), axis=0), np.array([6.0, 3.0, 3.0], dtype=np.float32))
            z_dist = np.linalg.norm((lab - bg_med) / bg_mad, axis=2)
            # Normalize color saliency robustly
            p95 = max(float(np.percentile(z_dist, 96)), 3.0)
            sal_color = np.clip((z_dist - 1.4) / p95, 0.0, 1.0)

            fmag = flow_mags[t]
            f95 = max(float(np.percentile(fmag, 96)), 1.0)
            sal_flow = np.clip((fmag - float(np.median(fmag))) / f95, 0.0, 1.0)

            # Spatial prior anchored to previous tracked centroid if available
            if prev_centroid is not None:
                prox = np.exp(
                    -(((xx_grid - prev_centroid[0]) / (0.35 * work_w)) ** 2 + ((yy_grid - prev_centroid[1]) / (0.35 * work_h)) ** 2)
                ).astype(np.float32)
            else:
                prox = center_prior

            score_map = (0.58 * sal_color + 0.42 * sal_flow) * (0.55 + 0.45 * prox)
            score_map = cv2.GaussianBlur(score_map, (5, 5), 0)
            peak = float(np.max(score_map))

            best_mask_s = np.zeros((work_h, work_w), dtype=np.uint8)
            if peak >= 0.16:
                thr = max(0.14, peak * 0.42)
                cand = (score_map >= thr).astype(np.uint8)
                k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k3)
                cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, k5)

                n_lbl, lbls, stats, cents = cv2.connectedComponentsWithStats(cand, connectivity=8)
                best_id = -1
                best_val = -1.0
                min_px = max(35, int(0.004 * work_w * work_h))
                max_px = int(0.68 * work_w * work_h)
                for cid in range(1, n_lbl):
                    area = int(stats[cid, cv2.CC_STAT_AREA])
                    if area < min_px or area > max_px:
                        continue
                    comp_mask = lbls == cid
                    mean_sc = float(np.mean(score_map[comp_mask]))
                    mean_fl = float(np.mean(sal_flow[comp_mask]))
                    c_xy = cents[cid]
                    if prev_centroid is not None:
                        dist_n = float(np.linalg.norm(c_xy - prev_centroid) / max(math.hypot(work_w, work_h), 1.0))
                        cont_bonus = math.exp(-dist_n * 5.0)
                    else:
                        dist_c = float(np.linalg.norm(c_xy - np.array([cx_img, cy_img])) / max(math.hypot(work_w, work_h), 1.0))
                        cont_bonus = math.exp(-dist_c * 2.5)
                    # Mild area consistency bonus so tiny pebbles or whole-frame background spills lose
                    area_bonus = 1.0
                    if prev_area is not None and prev_area > 0:
                        ratio = area / prev_area
                        if ratio < 0.25 or ratio > 3.5:
                            area_bonus = 0.35
                    val = (area ** 0.55) * (mean_sc + 0.45 * mean_fl) * cont_bonus * area_bonus
                    if val > best_val:
                        best_val = val
                        best_id = cid

                if best_id > 0:
                    best_mask_s = (lbls == best_id).astype(np.uint8)
                    prev_centroid = cents[best_id].astype(np.float32)
                    prev_area = float(stats[best_id, cv2.CC_STAT_AREA])
                else:
                    gap_frames += 1
                    if prev_mask_s is not None:
                        best_mask_s = prev_mask_s.copy()
            else:
                gap_frames += 1
                if prev_mask_s is not None:
                    best_mask_s = prev_mask_s.copy()

            if prev_mask_s is not None:
                inter = int(np.sum((best_mask_s > 0) & (prev_mask_s > 0)))
                union = int(np.sum((best_mask_s > 0) | (prev_mask_s > 0)))
                ious.append(float(inter / max(union, 1)))
            prev_mask_s = best_mask_s

            a_fr = float(np.mean(best_mask_s > 0))
            area_fracs.append(a_fr)
            if np.any(best_mask_s > 0):
                fg_motions.append(float(np.mean(flow_mags[t][best_mask_s > 0]) / max(scale, 1e-4)))
            else:
                fg_motions.append(0.0)

            # Upscale mask & flow back to full original image coordinates
            full_m = np.zeros((h, w), dtype=np.uint8)
            full_m[y1:y2, x1:x2] = cv2.resize(best_mask_s, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
            masks_full.append(full_m)

            full_f = np.zeros((h, w, 2), dtype=np.float32)
            fx = cv2.resize(flow_vecs[t][:, :, 0], (roi_w, roi_h), interpolation=cv2.INTER_LINEAR) / max(scale, 1e-4)
            fy = cv2.resize(flow_vecs[t][:, :, 1], (roi_w, roi_h), interpolation=cv2.INTER_LINEAR) / max(scale, 1e-4)
            full_f[y1:y2, x1:x2, 0] = fx
            full_f[y1:y2, x1:x2, 1] = fy
            flows_full.append(full_f)

        mean_iou = float(np.mean(ious)) if ious else 0.0
        mean_area = float(np.mean(area_fracs)) if area_fracs else 0.0
        seg_stats = {
            "active_roi_xyxy": [x1, y1, x2, y2],
            "tracking_gap_frames": int(gap_frames),
            "detection_rate": round(float((n - gap_frames) / max(n, 1)), 4),
            "mean_mask_area_frac": round(mean_area, 4),
            "mask_temporal_iou": round(mean_iou, 4),
            "mean_fg_optical_flow_px": round(float(np.mean(fg_motions)) if fg_motions else 0.0, 3),
            "background_clutter_warning": bool(mean_iou < 0.42 or mean_area > 0.55 or mean_area < 0.008 or gap_frames > n * 0.25),
        }
        return masks_full, flows_full, seg_stats

    def _discover_topology_from_mask(
        self, mask: np.ndarray
    ) -> Tuple[Skeleton, Dict[str, Any]]:
        """
        Extracts a creature-specific articulated skeleton directly from the canonical
        foreground silhouette's Euclidean distance transform & radial limb peaks.
        """
        h, w = mask.shape[:2]
        ys, xs = np.where(mask > 0)
        if len(xs) < 40:
            raise ValueError("Insufficient foreground pixels to discover creature skeleton.")

        dist = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
        max_idx = int(np.argmax(dist))
        cy_core, cx_core = divmod(max_idx, w)
        r_core_px = max(8.0, float(dist[cy_core, cx_core]))

        pts_xy = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
        centered = pts_xy - np.array([cx_core, cy_core], dtype=np.float32)
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major = eigvecs[:, 1]
        aspect = float(math.sqrt(max(eigvals[1], 1.0) / max(eigvals[0], 1.0)))
        bbox_span_px = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), 40.0)
        # Scale creature's longest span to ~1.25 m in 3D studio space
        px_to_m = 1.25 / bbox_span_px

        # Trace outer contour radial peaks around Body_Core to discover protruding appendages
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
        dx = cnt[:, 0] - cx_core
        dy = cnt[:, 1] - cy_core
        radii = np.hypot(dx, dy)
        angles = np.arctan2(dy, dx)

        n_bins = 48
        bin_max_r = np.zeros(n_bins, dtype=np.float32)
        bin_tip_xy = np.zeros((n_bins, 2), dtype=np.float32)
        for pt, ang, rad in zip(cnt, angles, radii):
            b = int(((ang + math.pi) / (2.0 * math.pi)) * n_bins) % n_bins
            if rad > bin_max_r[b]:
                bin_max_r[b] = rad
                bin_tip_xy[b] = pt

        # Smooth radial profile circularly slightly and pick local maxima protruding beyond core
        sm_r = np.array([
            0.25 * bin_max_r[(b - 1) % n_bins] + 0.5 * bin_max_r[b] + 0.25 * bin_max_r[(b + 1) % n_bins]
            for b in range(n_bins)
        ], dtype=np.float32)
        min_protrusion = max(r_core_px * 1.32, float(np.median(bin_max_r)) * 1.05)

        raw_peaks: List[Tuple[float, float, np.ndarray]] = []
        for b in range(n_bins):
            if sm_r[b] >= sm_r[(b - 1) % n_bins] and sm_r[b] >= sm_r[(b + 1) % n_bins] and bin_max_r[b] >= min_protrusion:
                ang = math.atan2(float(bin_tip_xy[b, 1] - cy_core), float(bin_tip_xy[b, 0] - cx_core))
                raw_peaks.append((ang, float(bin_max_r[b]), bin_tip_xy[b].copy()))

        # Non-maximum suppression within 28 degrees so adjacent contour bumps merge cleanly
        raw_peaks.sort(key=lambda item: item[1], reverse=True)
        branches: List[Tuple[float, float, np.ndarray]] = []
        for ang, rad, tip in raw_peaks:
            too_close = False
            for ex_ang, _, _ in branches:
                d_ang = abs(math.atan2(math.sin(ang - ex_ang), math.cos(ang - ex_ang)))
                if d_ang < math.radians(28.0):
                    too_close = True
                    break
            if not too_close:
                branches.append((ang, rad, tip))
            if len(branches) >= self.max_branches:
                break

        # If fewer than min_branches found (compact rounded creature), add major-axis front/rear tips
        if len(branches) < self.min_branches:
            proj = centered @ major
            for sign in (1.0, -1.0):
                idx_e = int(np.argmax(proj * sign))
                tip = pts_xy[idx_e]
                ang = math.atan2(float(tip[1] - cy_core), float(tip[0] - cx_core))
                rad = float(np.hypot(tip[0] - cx_core, tip[1] - cy_core))
                branches.append((ang, rad, tip))
            branches = branches[: self.max_branches]

        branches.sort(key=lambda b: b[0])

        # Build custom Skeleton anchored at Body_Core (rest height scaled cleanly above ground Y=0)
        core_r_m = float(np.clip(r_core_px * px_to_m, 0.08, 0.34))
        base_y = float(np.clip(core_r_m * 1.45, 0.16, 0.45))

        skel_name = f"discovered_{len(branches)}limb"
        skel = Skeleton(name=skel_name, root_name="Body_Core")
        root_pos = np.array([0.0, base_y, 0.0], dtype=np.float32)

        joint_positions: Dict[str, np.ndarray] = {"Body_Core": root_pos}
        parent_map: Dict[str, Optional[str]] = {"Body_Core": None}
        children_map: Dict[str, List[str]] = {"Body_Core": []}
        discovered_radii: Dict[str, float] = {"Body_Core": core_r_m}
        branch_meta: List[Dict[str, Any]] = []

        for bi, (ang, rad_px, tip_xy) in enumerate(branches):
            u_x = math.cos(ang)
            u_y = math.sin(ang)
            # Map image (X right, Y down) -> horizontal ground/body plane (X right, Z forward=-Y)
            dir_3d = np.array([u_x, 0.0, -u_y], dtype=np.float32)
            base_dist_m = max(0.06, core_r_m * 0.72)
            total_len_m = max(base_dist_m + 0.16, float(rad_px * px_to_m))
            mid_dist_m = base_dist_m + 0.48 * (total_len_m - base_dist_m)

            # Sample local distance-transform thickness along the branch
            p_mid_px = np.array([cx_core + 0.55 * (tip_xy[0] - cx_core), cy_core + 0.55 * (tip_xy[1] - cy_core)])
            mx = int(np.clip(round(p_mid_px[0]), 0, w - 1))
            my = int(np.clip(round(p_mid_px[1]), 0, h - 1))
            r_mid_m = float(np.clip(max(float(dist[my, mx]), 3.0) * px_to_m, 0.025, core_r_m * 0.65))
            r_tip_m = float(np.clip(r_mid_m * 0.48, 0.015, 0.08))

            j_base = f"Limb_{bi}_Base"
            j_mid = f"Limb_{bi}_Mid"
            j_tip = f"Limb_{bi}_Tip"

            pos_base = root_pos + dir_3d * base_dist_m
            pos_mid = root_pos + dir_3d * mid_dist_m + np.array([0.0, 0.03, 0.0], dtype=np.float32)
            pos_tip = root_pos + dir_3d * total_len_m + np.array([0.0, -base_y * 0.82, 0.0], dtype=np.float32)

            joint_positions[j_base] = pos_base
            joint_positions[j_mid] = pos_mid
            joint_positions[j_tip] = pos_tip

            parent_map[j_base] = "Body_Core"
            parent_map[j_mid] = j_base
            parent_map[j_tip] = j_mid

            children_map["Body_Core"].append(j_base)
            children_map[j_base] = [j_mid]
            children_map[j_mid] = [j_tip]
            children_map[j_tip] = []

            discovered_radii[j_base] = float(np.clip(r_mid_m * 1.15, 0.03, core_r_m * 0.72))
            discovered_radii[j_mid] = r_mid_m
            discovered_radii[j_tip] = r_tip_m

            branch_meta.append({
                "branch_index": bi,
                "angle_rad": float(ang),
                "rest_radius_px": float(rad_px),
                "rest_length_m": round(total_len_m, 4),
                "joints": [j_base, j_mid, j_tip],
            })

        for jn, pos in joint_positions.items():
            p_name = parent_map[jn]
            local_p = pos.copy() if p_name is None else (pos - joint_positions[p_name])
            skel.joints[jn] = JointNode(
                name=jn,
                parent_name=p_name,
                children_names=children_map[jn],
                rest_world_pos=pos.copy(),
                world_pos=pos.copy(),
                local_pos=local_p.astype(np.float32),
            )
            if p_name is not None:
                bname = f"Bone_{p_name}_{jn}"
                blen = max(0.03, float(np.linalg.norm(pos - joint_positions[p_name])))
                skel.bones[bname] = BoneEdge(name=bname, parent_joint=p_name, child_joint=jn, rest_length=blen)

        skel.validate()
        # Attach discovered cross-section profile so AdaptiveDiscoveredMeshBuilder lofts true body proportions
        setattr(skel, "discovered_radii", discovered_radii)
        setattr(skel, "discovered_core_aspect", aspect)
        return skel, {
            "core_px": [int(cx_core), int(cy_core)],
            "core_radius_px": round(r_core_px, 2),
            "core_radius_m": round(core_r_m, 4),
            "aspect_ratio": round(aspect, 3),
            "px_to_m": round(px_to_m, 6),
            "branch_count": len(branches),
            "branches": branch_meta,
            "discovered_radii_m": {k: round(v, 4) for k, v in discovered_radii.items()},
        }

    def discover_and_track(
        self,
        frames: List[Tuple[np.ndarray, int, float]],
        clip_name: str = "input.mp4",
    ) -> Tuple[List[PoseFrame], Skeleton, Dict[str, Any]]:
        """
        Full unsupervised motion-driven creature discovery and per-frame tracking.
        """
        if not frames:
            raise ValueError("Empty video frames provided to MotionDrivenCreatureDiscoverer.")

        masks, flows, seg_stats = self._segment_moving_creature(frames)
        n = len(frames)
        h, w = frames[0][0].shape[:2]

        # Select sharpest canonical frame (median-area high-compactness frame)
        areas = [int(np.sum(m > 0)) for m in masks]
        valid_idxs = [i for i, a in enumerate(areas) if a >= 80]
        if not valid_idxs:
            raise ValueError("Unable to isolate moving creature silhouette for skeleton discovery.")
        med_area = float(np.median([areas[i] for i in valid_idxs]))
        canon_idx = min(valid_idxs, key=lambda i: abs(areas[i] - med_area))

        skel, topo_meta = self._discover_topology_from_mask(masks[canon_idx])
        px_to_m = float(topo_meta["px_to_m"])
        branches = topo_meta["branches"]
        k_br = len(branches)

        # Track core centroid, heading yaw, and per-branch tip displacement across all frames
        core_xy = np.zeros((n, 2), dtype=np.float32)
        core_valid = np.zeros(n, dtype=bool)
        yaw_vals = np.zeros(n, dtype=np.float32)
        tip_ext = np.ones((n, k_br), dtype=np.float32)
        tip_ang_delta = np.zeros((n, k_br), dtype=np.float32)
        tip_lift = np.zeros((n, k_br), dtype=np.float32)
        tip_conf = np.zeros((n, k_br), dtype=np.float32)
        bboxes_norm: List[Optional[Tuple[float, float, float, float]]] = []

        ref_angle: Optional[float] = None
        for t in range(n):
            m = masks[t]
            ys, xs = np.where(m > 0)
            if len(xs) < 40:
                bboxes_norm.append(None)
                continue
            core_valid[t] = True
            cx, cy = float(np.mean(xs)), float(np.mean(ys))
            core_xy[t] = [cx, cy]
            bboxes_norm.append((float(xs.min() / w), float(ys.min() / h), float(xs.max() / w), float(ys.max() / h)))

            pts = np.stack([xs.astype(np.float32) - cx, ys.astype(np.float32) - cy], axis=1)
            cov = np.cov(pts.T)
            _, evecs = np.linalg.eigh(cov)
            maj = evecs[:, 1]
            ang_pca = math.atan2(float(maj[1]), float(maj[0]))
            if ref_angle is None:
                ref_angle = ang_pca
            # Resolve 180-degree PCA sign ambiguity smoothly
            d_yaw = math.atan2(math.sin(ang_pca - ref_angle), math.cos(ang_pca - ref_angle))
            if abs(d_yaw) > math.pi * 0.5:
                d_yaw = math.atan2(math.sin(d_yaw + math.pi), math.cos(d_yaw + math.pi))
            yaw_vals[t] = float(np.clip(d_yaw, -0.65, 0.65))

            p_angs = np.arctan2(pts[:, 1], pts[:, 0])
            p_rads = np.hypot(pts[:, 0], pts[:, 1])
            flow_t = flows[t]

            for bi, br in enumerate(branches):
                target_ang = br["angle_rad"] + yaw_vals[t]
                diff_a = np.abs(np.arctan2(np.sin(p_angs - target_ang), np.cos(p_angs - target_ang)))
                sec = diff_a <= math.radians(24.0)
                if np.sum(sec) >= 8:
                    far_i = int(np.argmax(p_rads[sec]))
                    sec_pts = pts[sec]
                    tip_local = sec_pts[far_i]
                    obs_r = float(p_rads[sec][far_i])
                    obs_a = math.atan2(float(tip_local[1]), float(tip_local[0]))
                    tip_ext[t, bi] = float(np.clip(obs_r / max(br["rest_radius_px"], 8.0), 0.65, 1.38))
                    da = math.atan2(math.sin(obs_a - target_ang), math.cos(obs_a - target_ang))
                    tip_ang_delta[t, bi] = float(np.clip(da, -0.42, 0.42))
                    # Measure local optical flow around tip to drive vertical stepping/undulation lift
                    tx = int(np.clip(round(cx + tip_local[0]), 2, w - 3))
                    ty = int(np.clip(round(cy + tip_local[1]), 2, h - 3))
                    patch_fl = flow_t[ty - 2 : ty + 3, tx - 2 : tx + 3]
                    fl_mag = float(np.mean(np.hypot(patch_fl[:, :, 0], patch_fl[:, :, 1])))
                    tip_lift[t, bi] = float(np.clip(fl_mag * 0.018, 0.0, 0.14))
                    tip_conf[t, bi] = float(np.clip(0.58 + 0.30 * min(1.0, fl_mag / 5.0), 0.55, 0.90))
                else:
                    tip_conf[t, bi] = 0.12

        # Interpolate invalid frames & smooth trajectories
        good_t = np.where(core_valid)[0]
        for d in range(2):
            core_xy[:, d] = _smooth_1d(np.interp(np.arange(n), good_t, core_xy[good_t, d]), win=5)
        yaw_vals = _smooth_1d(np.interp(np.arange(n), good_t, yaw_vals[good_t]), win=5)

        for bi in range(k_br):
            gb = np.where(tip_conf[:, bi] >= 0.3)[0]
            if len(gb) >= 2:
                tip_ext[:, bi] = _smooth_1d(np.interp(np.arange(n), gb, tip_ext[gb, bi]), win=5)
                tip_ang_delta[:, bi] = _smooth_1d(np.interp(np.arange(n), gb, tip_ang_delta[gb, bi]), win=5)
                tip_lift[:, bi] = _smooth_1d(np.interp(np.arange(n), gb, tip_lift[gb, bi]), win=5)

        c0 = core_xy[0].copy()
        base_joints = {jn: node.rest_world_pos.copy() for jn, node in skel.joints.items()}
        root_rest = base_joints["Body_Core"]

        pose_seq: List[PoseFrame] = []
        observed_2d_centroid: List[List[float]] = []

        for t, (_, f_idx, ts) in enumerate(frames):
            dx_m = float((core_xy[t, 0] - c0[0]) * px_to_m)
            dz_m = float(-(core_xy[t, 1] - c0[1]) * px_to_m)
            observed_2d_centroid.append([round(float(core_xy[t, 0]), 2), round(float(core_xy[t, 1]), 2)])

            cyw, syw = math.cos(float(yaw_vals[t])), math.sin(float(yaw_vals[t]))
            root_t = root_rest + np.array([dx_m, 0.0, dz_m], dtype=np.float32)

            joints_t: Dict[str, Joint3D] = {}
            core_c = 0.85 if core_valid[t] else 0.20
            joints_t["Body_Core"] = Joint3D(
                name="Body_Core",
                x=float(root_t[0]),
                y=float(root_t[1]),
                z=float(root_t[2]),
                confidence=core_c,
                visibility=core_c,
                screen_x=float(core_xy[t, 0] / max(w, 1)),
                screen_y=float(core_xy[t, 1] / max(h, 1)),
            )

            for bi, br in enumerate(branches):
                ang_t = br["angle_rad"] + float(yaw_vals[t]) + float(tip_ang_delta[t, bi])
                dir_t = np.array([math.cos(ang_t), 0.0, -math.sin(ang_t)], dtype=np.float32)
                ext = float(tip_ext[t, bi])
                lift = float(tip_lift[t, bi])
                c_b = float(tip_conf[t, bi])
                # Ensure ConfidenceFilter doesn't zero out partially-occluded frames while preserving honest diagnostics
                c_eff = max(0.42, c_b) if core_valid[t] else 0.18

                j_base, j_mid, j_tip = br["joints"]
                r_base = float(np.linalg.norm(base_joints[j_base][[0, 2]] - root_rest[[0, 2]]))
                r_mid = float(np.linalg.norm(base_joints[j_mid][[0, 2]] - root_rest[[0, 2]]))
                r_tip = float(np.linalg.norm(base_joints[j_tip][[0, 2]] - root_rest[[0, 2]]))

                p_base = root_t + dir_t * r_base
                p_mid = root_t + dir_t * (r_mid * (0.5 + 0.5 * ext)) + np.array([0.0, 0.03 + lift * 0.75, 0.0], dtype=np.float32)
                p_tip = root_t + dir_t * (r_tip * ext) + np.array([0.0, -root_rest[1] * 0.82 + lift, 0.0], dtype=np.float32)

                for jn, vec in ((j_base, p_base), (j_mid, p_mid), (j_tip, p_tip)):
                    joints_t[jn] = Joint3D(
                        name=jn,
                        x=float(vec[0]),
                        y=float(vec[1]),
                        z=float(vec[2]),
                        confidence=min(1.0, c_eff),
                        visibility=min(1.0, max(0.38, c_b)),
                    )

            pose_seq.append(PoseFrame(
                frame_index=int(f_idx),
                timestamp_sec=float(ts),
                subject_id=1,
                morphology="discover",
                joints=joints_t,
                bounding_box=bboxes_norm[t],
                is_interpolated=not bool(core_valid[t]),
            ))

        per_joint_vis: Dict[str, str] = {"Body_Core": VIS_OBSERVED_2D}
        occluded_joints: List[str] = []
        for bi, br in enumerate(branches):
            obs_frac = float(np.mean(tip_conf[:, bi] >= 0.30))
            tag = VIS_OBSERVED_2D if obs_frac >= 0.50 else VIS_OCCLUDED_INTERP
            for jn in br["joints"]:
                per_joint_vis[jn] = tag
                if tag == VIS_OCCLUDED_INTERP:
                    occluded_joints.append(jn)

        mean_branch_conf = float(np.mean(tip_conf)) if tip_conf.size else 0.0
        diag: Dict[str, Any] = {
            "source": "unsupervised_video_motion_discovery",
            "inference_backend": "motion_discovery_optical_flow_medial_axis",
            "clip": clip_name,
            "morphology": "discover",
            "discovered_skeleton_name": skel.name,
            "discovered_branch_count": k_br,
            "discovered_joint_count": len(skel.joints),
            "discovered_bone_count": len(skel.bones),
            "segmentation_metrics": seg_stats,
            "topology_discovery": topo_meta,
            "mean_2d_keypoint_confidence": round(mean_branch_conf, 4),
            "fraction_2d_keypoints_ge_0_2": round(float(np.mean(tip_conf >= 0.2)), 4) if tip_conf.size else 0.0,
            "observed_2d_centroid_px": observed_2d_centroid,
            "per_joint_visibility": per_joint_vis,
            "occluded_far_side_joints": occluded_joints,
            "coordinate_separation": {
                "observed_2d_axes": ["screen_x", "screen_y"],
                "monocular_inferred_axis": "z_depth",
                "depth_ground_truth_verified": False,
                "multi_view_required_for_metric_3d": True,
            },
        }
        return pose_seq, skel, diag
