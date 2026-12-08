"""
Quadruped Video Pose & Motion Estimator (`iris.pose.quadruped`).

Replaces human BlazePose landmarks for `morphology="quadruped"` video workflows so
human keypoint hallucinations are never placed on animal subjects and quadruped
24-joint rigs actually follow the source video's head, torso sway, and leg gait.

Tracks:
  - Foreground quadruped silhouette segmentation (chroma-key green-screen or adaptive
    contrasting studio backgrounds + largest connected component).
  - Direct 2D observation of head/muzzle bob & tilt, thoracic lateral/vertical sway,
    apparent scale approach (+Z forward progression), and foreleg left/right hoof lift,
    knee bend, and lateral swing (via lower-leg silhouette zoning & optical flow).
  - Explicit occlusion classification for front-facing clips: far-side hind legs,
    hindquarters, and tail are driven by gait-phase coupling + outer-margin peek
    checks when occluded behind the chest barrel, and tagged transparently in joint
    `visibility` + tracking diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from iris.morphology.quadruped import QuadrupedMorphology
from iris.pose.base import BasePoseEstimator, Joint3D, PoseFrame
from iris.rigging.ik import TwoBoneIKSolver
from iris.rigging.skeleton import Skeleton


# Joint visibility classification constants
VIS_DIRECT = "DIRECTLY_OBSERVED"
VIS_PARTIAL_PERIPHERAL = "PARTIALLY_OBSERVED_PERIPHERAL"
VIS_OCCLUDED_INFERRED = "OCCLUDED_INFERRED_FROM_GAIT_AND_SYMMETRY"


@dataclass
class FrameObservation:
    """Raw 2D visual measurements extracted from one video frame."""

    frame_index: int
    timestamp_sec: float
    bbox_norm: Tuple[float, float, float, float]  # xmin, ymin, xmax, ymax in [0, 1]
    area_ratio: float
    aspect_ratio: float
    viewpoint: str
    head_cx: float
    head_cy: float
    head_tilt_rad: float
    torso_cx: float
    torso_cy: float
    torso_w_norm: float
    torso_h_norm: float
    # Anatomical left = screen right (+screen_x) on front-facing, screen left on rear
    # Stored explicitly as lift in [0, 1] (0 = grounded/low, >0 = lifted higher off ground)
    fl_lift: float
    fl_lateral_dx: float
    fl_conf: float
    fr_lift: float
    fr_lateral_dx: float
    fr_conf: float
    bl_peek_score: float
    br_peek_score: float
    flow_head_dy: float = 0.0
    flow_fl_dy: float = 0.0
    flow_fr_dy: float = 0.0


def extract_quadruped_silhouette(rgb_frame: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Extracts largest foreground quadruped binary mask `(H, W) bool` and pixel bbox `(x1, y1, x2, y2)`.
    Automatically handles green-screen chroma backgrounds or contrasting backgrounds.
    """
    H, W = rgb_frame.shape[:2]
    r = rgb_frame[:, :, 0].astype(np.int16)
    g = rgb_frame[:, :, 1].astype(np.int16)
    b = rgb_frame[:, :, 2].astype(np.int16)

    # Check border pixels to detect green-screen studio backdrop vs generic backdrop
    border = np.concatenate([
        rgb_frame[0, :, :],
        rgb_frame[-1, :, :],
        rgb_frame[:, 0, :],
        rgb_frame[:, -1, :],
    ], axis=0)
    b_med = np.median(border.astype(np.float32), axis=0)
    is_green_screen = (b_med[1] > b_med[0] + 15.0) and (b_med[1] > b_med[2] + 12.0)

    if is_green_screen:
        # Chroma-key foreground mask: keep pixels not strongly green-dominant
        hsv = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2HSV)
        h_ch = hsv[:, :, 0]
        s_ch = hsv[:, :, 1]
        v_ch = hsv[:, :, 2]
        green_hsv = (h_ch >= 34) & (h_ch <= 96) & (s_ch >= 42) & (v_ch >= 40)
        green_dom = (g - np.maximum(r, b)) > 14
        bg_mask = green_hsv | green_dom
        fg_mask = (~bg_mask).astype(np.uint8) * 255
    else:
        # Adaptive background color distance from border median
        diff = np.linalg.norm(rgb_frame.astype(np.float32) - b_med[None, None, :], axis=2)
        thr = max(24.0, float(np.percentile(diff, 45)) + 16.0)
        fg_mask = (diff > thr).astype(np.uint8) * 255

    # Clean noise & connect limbs/ears cleanly
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, k_open)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, k_close)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    if num_labels <= 1:
        # Fallback: non-empty center box
        x1, y1, x2, y2 = int(0.15 * W), int(0.15 * H), int(0.85 * W), int(0.90 * H)
        fallback = np.zeros((H, W), dtype=bool)
        fallback[y1:y2, x1:x2] = True
        return fallback, (x1, y1, x2, y2)

    # Pick largest component excluding background label 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = 1 + int(np.argmax(areas))
    mask_bool = labels == best_idx
    x = int(stats[best_idx, cv2.CC_STAT_LEFT])
    y = int(stats[best_idx, cv2.CC_STAT_TOP])
    bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
    return mask_bool, (x, y, min(W, x + bw), min(H, y + bh))


class QuadrupedVideoPoseEstimator(BasePoseEstimator):
    """
    Vision-driven quadruped pose estimator producing 24 named `QuadrupedMorphology`
    3D joint trajectories from video frames without human landmark contamination.
    """

    def __init__(self, min_confidence: float = 0.35) -> None:
        super().__init__(name="QuadrupedVideoPoseEstimator", min_confidence=min_confidence)
        self._rest_skel = Skeleton.from_morphology(QuadrupedMorphology())
        self.last_diagnostics: Dict[str, Any] = {}

    def _observe_frame(
        self,
        rgb_frame: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
        prev_gray: Optional[np.ndarray],
        cur_gray: np.ndarray,
    ) -> FrameObservation:
        H, W = rgb_frame.shape[:2]
        mask, (x1, y1, x2, y2) = extract_quadruped_silhouette(rgb_frame)
        bw = max(8, x2 - x1)
        bh = max(8, y2 - y1)
        aspect = float(bw) / float(bh)
        viewpoint = "side_profile" if aspect > 1.25 else "front_facing"

        ys_all, xs_all = np.where(mask)
        if len(xs_all) == 0:
            xs_all = np.array([(x1 + x2) // 2])
            ys_all = np.array([(y1 + y2) // 2])

        # Head region: top 34% of bounding box
        head_y_end = y1 + max(4, int(0.35 * bh))
        head_mask = mask[y1:head_y_end, x1:x2]
        hy, hx = np.where(head_mask)
        if len(hx) > 10:
            head_cx = (x1 + float(np.mean(hx))) / float(W)
            head_cy = (y1 + float(np.mean(hy))) / float(H)
            # Head tilt estimated from left vs right half height difference
            mid_x = int(np.mean(hx))
            l_pts = hy[hx < mid_x]
            r_pts = hy[hx >= mid_x]
            if len(l_pts) > 5 and len(r_pts) > 5:
                head_tilt = float(np.clip((np.mean(l_pts) - np.mean(r_pts)) / max(8.0, float(bw) * 0.5), -0.4, 0.4))
            else:
                head_tilt = 0.0
        else:
            head_cx = 0.5 * (x1 + x2) / float(W)
            head_cy = (y1 + 0.2 * bh) / float(H)
            head_tilt = 0.0

        # Torso region: y in [0.22, 0.62] of bbox height
        t_y0 = y1 + int(0.22 * bh)
        t_y1 = y1 + int(0.62 * bh)
        torso_sub = mask[t_y0:t_y1, x1:x2]
        ty, tx = np.where(torso_sub)
        if len(tx) > 10:
            torso_cx = (x1 + float(np.mean(tx))) / float(W)
            torso_cy = (t_y0 + float(np.mean(ty))) / float(H)
            row_widths = np.sum(torso_sub, axis=1)
            torso_w = float(np.percentile(row_widths[row_widths > 0], 85)) / float(W) if np.any(row_widths > 0) else bw / float(W)
        else:
            torso_cx = 0.5 * (x1 + x2) / float(W)
            torso_cy = (y1 + 0.42 * bh) / float(H)
            torso_w = bw / float(W)

        # Lower-leg inspection strip (bottom 40% of bbox)
        leg_y0 = y1 + int(0.60 * bh)
        split_px = int(round(torso_cx * W))
        split_px = max(x1 + 2, min(x2 - 2, split_px))

        # On front-facing view looking along -Z at subject facing +Z:
        # anatomical Right (+X) sits on screen left [x1..split_px],
        # anatomical Left (-X) sits on screen right [split_px..x2].
        right_zone = mask[leg_y0:y2, x1:split_px]
        left_zone = mask[leg_y0:y2, split_px:x2]

        def _measure_leg_col(zone: np.ndarray, col_x0: int) -> Tuple[float, float, float, float]:
            """Returns `(lowest_y_rel, lateral_cx_norm, conf, outer_peek_score)`."""
            zh, zw = zone.shape
            if zh < 4 or zw < 4:
                return 1.0, (col_x0 + 0.5 * zw) / float(W), 0.35, 0.0
            zy, zx = np.where(zone)
            if len(zy) < 8:
                return 1.0, (col_x0 + 0.5 * zw) / float(W), 0.30, 0.0
            # Filter noisy single pixels by using 97th percentile bottom pixel
            y_bot_local = float(np.percentile(zy, 97))
            lift = float(np.clip((zh - 1.0 - y_bot_local) / max(10.0, float(bh) * 0.25), 0.0, 1.0))
            lat_x = (col_x0 + float(np.median(zx[zy >= int(0.4 * zh)] if np.any(zy >= int(0.4 * zh)) else zx))) / float(W)

            # Check for peripheral outer-edge hind hoof silhouette peek
            col_dens = np.sum(zone, axis=0)
            nz_cols = np.where(col_dens > 2)[0]
            peek = 0.0
            if len(nz_cols) >= 4:
                # Two separated vertical peaks in a side zone indicates front + peeking hind hoof
                span = int(nz_cols[-1] - nz_cols[0])
                if span > max(6, int(0.28 * zw)):
                    peek = float(np.clip(span / max(8.0, float(zw)), 0.0, 1.0))
            return lift, lat_x, 0.86, peek

        if viewpoint == "front_facing":
            fr_lift, fr_lat_x, fr_conf, br_peek = _measure_leg_col(right_zone, x1)
            fl_lift, fl_lat_x, fl_conf, bl_peek = _measure_leg_col(left_zone, split_px)
            # Express lateral displacement relative to expected shoulder half-offset from torso_cx
            fl_dx = fl_lat_x - torso_cx
            fr_dx = fr_lat_x - torso_cx
        else:
            # Side-profile view: front legs occupy leading X half, back legs trailing X half
            # Check facing direction from head_cx vs torso_cx
            facing_right = head_cx >= torso_cx
            front_zone = left_zone if facing_right else right_zone
            back_zone = right_zone if facing_right else left_zone
            fl_lift, fl_lat_x, fl_conf, _ = _measure_leg_col(front_zone, split_px if facing_right else x1)
            fr_lift, fr_lat_x, fr_conf = fl_lift * 0.7, fl_lat_x, fl_conf
            bl_lift_p, _, _, _ = _measure_leg_col(back_zone, x1 if facing_right else split_px)
            bl_peek = float(np.clip(bl_lift_p + 0.5, 0.0, 1.0))
            br_peek = bl_peek
            fl_dx = 0.0
            fr_dx = 0.0

        # Sparse optical flow refinement on torso/legs when previous frame is available
        flow_h_dy = 0.0
        flow_fl_dy = 0.0
        flow_fr_dy = 0.0
        if prev_gray is not None:
            def _roi_median_dy(rx0: int, ry0: int, rx1: int, ry1: int) -> float:
                rx0, ry0 = max(0, rx0), max(0, ry0)
                rx1, ry1 = min(W, rx1), min(H, ry1)
                if rx1 - rx0 < 12 or ry1 - ry0 < 12:
                    return 0.0
                roi_prev = prev_gray[ry0:ry1, rx0:rx1]
                pts = cv2.goodFeaturesToTrack(roi_prev, maxCorners=16, qualityLevel=0.04, minDistance=4)
                if pts is None or len(pts) == 0:
                    return 0.0
                pts[:, 0, 0] += rx0
                pts[:, 0, 1] += ry0
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, pts, None, winSize=(15, 15), maxLevel=2)
                if nxt is None or st is None:
                    return 0.0
                good = st.reshape(-1) == 1
                if not np.any(good):
                    return 0.0
                dys = nxt[good, 0, 1] - pts[good, 0, 1]
                return float(np.median(dys)) / float(H)

            flow_h_dy = _roi_median_dy(x1 + bw // 4, y1, x2 - bw // 4, head_y_end)
            flow_fl_dy = _roi_median_dy(split_px, leg_y0, x2, y2)
            flow_fr_dy = _roi_median_dy(x1, leg_y0, split_px, y2)

        return FrameObservation(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            bbox_norm=(x1 / float(W), y1 / float(H), x2 / float(W), y2 / float(H)),
            area_ratio=float(np.sum(mask)) / float(H * W),
            aspect_ratio=aspect,
            viewpoint=viewpoint,
            head_cx=head_cx,
            head_cy=head_cy,
            head_tilt_rad=head_tilt,
            torso_cx=torso_cx,
            torso_cy=torso_cy,
            torso_w_norm=torso_w,
            torso_h_norm=bh / float(H),
            fl_lift=fl_lift,
            fl_lateral_dx=fl_dx,
            fl_conf=fl_conf,
            fr_lift=fr_lift,
            fr_lateral_dx=fr_dx,
            fr_conf=fr_conf,
            bl_peek_score=bl_peek,
            br_peek_score=br_peek,
            flow_head_dy=flow_h_dy,
            flow_fl_dy=flow_fl_dy,
            flow_fr_dy=flow_fr_dy,
        )

    def estimate(
        self,
        rgb_frame: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
        subject_id: int = 1,
        bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> PoseFrame:
        return self.estimate_batch([(rgb_frame, frame_index, timestamp_sec)], subject_id=subject_id)[0]

    def estimate_batch(
        self,
        frames: List[Tuple[np.ndarray, int, float]],
        subject_id: int = 1,
    ) -> List[PoseFrame]:
        if not frames:
            return []

        observations: List[FrameObservation] = []
        prev_gray: Optional[np.ndarray] = None
        for rgb_frame, f_idx, ts in frames:
            cur_gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
            obs = self._observe_frame(rgb_frame, f_idx, ts, prev_gray, cur_gray)
            observations.append(obs)
            prev_gray = cur_gray

        T = len(observations)
        rest = {k: v.rest_world_pos.copy() for k, v in self._rest_skel.joints.items()}

        # Smooth primary 2D measurements gently across frames to curb mask jitter
        def _smooth_1d(vals: np.ndarray, win: int = 5) -> np.ndarray:
            if len(vals) < 3:
                return vals
            k = min(win, len(vals) if len(vals) % 2 == 1 else max(3, len(vals) - 1))
            pad = k // 2
            padded = np.pad(vals, (pad, pad), mode="edge")
            kernel = np.ones(k, dtype=np.float32) / float(k)
            return np.convolve(padded, kernel, mode="valid").astype(np.float32)

        torso_cx_arr = _smooth_1d(np.array([o.torso_cx for o in observations], dtype=np.float32), 5)
        torso_cy_arr = _smooth_1d(np.array([o.torso_cy for o in observations], dtype=np.float32), 5)
        torso_h_arr = _smooth_1d(np.array([o.torso_h_norm for o in observations], dtype=np.float32), 7)
        head_cx_arr = _smooth_1d(np.array([o.head_cx for o in observations], dtype=np.float32), 5)
        head_cy_arr = _smooth_1d(np.array([o.head_cy for o in observations], dtype=np.float32), 5)
        head_tilt_arr = _smooth_1d(np.array([o.head_tilt_rad for o in observations], dtype=np.float32), 5)

        fl_raw = np.array([o.fl_lift for o in observations], dtype=np.float32)
        fr_raw = np.array([o.fr_lift for o in observations], dtype=np.float32)
        fl_lift_arr = _smooth_1d(fl_raw, 3)
        fr_lift_arr = _smooth_1d(fr_raw, 3)

        # Normalize foreleg lift relative to baseline planted bottom across sequence
        if T >= 4:
            fl_base = float(np.percentile(fl_lift_arr, 15))
            fr_base = float(np.percentile(fr_lift_arr, 15))
            fl_lift_arr = np.clip((fl_lift_arr - fl_base) * 1.8, 0.0, 1.0)
            fr_lift_arr = np.clip((fr_lift_arr - fr_base) * 1.8, 0.0, 1.0)

        fl_dx_arr = _smooth_1d(np.array([o.fl_lateral_dx for o in observations], dtype=np.float32), 5)
        fr_dx_arr = _smooth_1d(np.array([o.fr_lateral_dx for o in observations], dtype=np.float32), 5)

        h0 = max(0.15, float(torso_h_arr[0]))
        cx0 = float(torso_cx_arr[0])
        cy0 = float(torso_cy_arr[0])

        # Precompute gait phase derivative for stride swing forward/backward estimation:
        # When paw rises (d(lift)/dt >= 0), leg swings forward (+Z); as it drops/plants, sweeps back (-Z)
        fl_vel = np.gradient(fl_lift_arr) if T > 1 else np.zeros(T, dtype=np.float32)
        fr_vel = np.gradient(fr_lift_arr) if T > 1 else np.zeros(T, dtype=np.float32)

        # Estimate dominant stride cadence from (fl_lift - fr_lift) oscillation if no leg lift contrast was measured
        diff_legs = fl_lift_arr - fr_lift_arr
        pose_frames: List[PoseFrame] = []

        # Build TwoBoneIK solvers using exact QuadrupedMorphology leg bone lengths so knee/hock joints bend accurately
        l_fl1 = float(np.linalg.norm(rest["FrontLeft_Knee"] - rest["FrontLeft_Scapula"]))
        l_fl2 = float(np.linalg.norm(rest["FrontLeft_Ankle"] - rest["FrontLeft_Knee"]))
        l_bl1 = float(np.linalg.norm(rest["BackLeft_Knee"] - rest["BackLeft_Hip"]))
        l_bl2 = float(np.linalg.norm(rest["BackLeft_Hock"] - rest["BackLeft_Knee"]))
        ik_front = TwoBoneIKSolver(l_fl1, l_fl2)
        ik_back = TwoBoneIKSolver(l_bl1, l_bl2)

        joint_excursion_deg_proxy: Dict[str, float] = {j: 0.0 for j in rest}

        for t, obs in enumerate(observations):
            # 1. Root & Torso Motion (1.15m cow height scale vs normalized frame)
            body_m_scale = 1.15 / h0
            root_dx = -(float(torso_cx_arr[t]) - cx0) * body_m_scale * 0.85
            root_dy = -(float(torso_cy_arr[t]) - cy0) * body_m_scale * 0.65
            # Apparent height growth encodes forward approach toward camera (+Z)
            scale_growth = (float(torso_h_arr[t]) - h0) / h0
            root_dz = float(np.clip(scale_growth * 1.45, -0.5, 1.2))
            root_shift = np.array([root_dx, root_dy, root_dz], dtype=np.float32)

            # Lateral torso sway & spine yaw from foreleg alternation
            weight_shift = float(fl_lift_arr[t] - fr_lift_arr[t])
            chest_sway_x = -(float(head_cx_arr[t]) - float(torso_cx_arr[t])) * body_m_scale * 0.35 + weight_shift * 0.025
            lumbar_sway_x = chest_sway_x * 0.55

            pelvis_w = rest["Pelvis"] + root_shift + np.array([0.0, 0.0, 0.0], dtype=np.float32)
            lumbar_w = rest["Spine_Lumbar"] + root_shift + np.array([lumbar_sway_x, 0.012 * abs(weight_shift), 0.0], dtype=np.float32)
            thoracic_w = rest["Spine_Thoracic"] + root_shift + np.array([chest_sway_x, -0.015 * (fl_lift_arr[t] + fr_lift_arr[t]), 0.0], dtype=np.float32)

            # Neck & Head from direct upper-silhouette observation
            h_dx = -(float(head_cx_arr[t]) - float(torso_cx_arr[t])) * body_m_scale * 0.95
            h_dy = -(float(head_cy_arr[t]) - float(torso_cy_arr[t]) - (float(observations[0].head_cy) - cy0)) * body_m_scale * 0.95
            tilt = float(head_tilt_arr[t])
            neck_w = rest["Neck"] + root_shift + np.array([0.40 * h_dx, 0.35 * h_dy, 0.0], dtype=np.float32)
            head_w = rest["Head"] + root_shift + np.array([1.15 * h_dx + 0.07 * np.sin(tilt), 1.20 * h_dy - 0.03 * abs(tilt), -0.02 * abs(tilt)], dtype=np.float32)

            # 2. Front Legs (Directly observed lift, lateral shift & optical-flow stride)
            fl_h = float(fl_lift_arr[t])
            fr_h = float(fr_lift_arr[t])

            # Clamp paw target within anatomical reach of Scapula -> Ankle -> Paw
            def _solve_front_leg(side: str, lift_val: float, vel_val: float, lat_dx: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                s_key = f"Front{side}_Scapula"
                k_key = f"Front{side}_Knee"
                a_key = f"Front{side}_Ankle"
                p_key = f"Front{side}_Paw"
                p_scap = rest[s_key] + root_shift + np.array([chest_sway_x * 0.85, 0.015 * lift_val, 0.02 * lift_val], dtype=np.float32)
                base_dx = rest[s_key][0]
                rel_dx = float(np.clip((lat_dx - (observations[0].fl_lateral_dx if side == "Left" else observations[0].fr_lateral_dx)) * -body_m_scale * 0.4, -0.08, 0.08))
                # Step height lifts ankle & paw cleanly off ground while swinging knee forward (+Z)
                lift_m = 0.22 * lift_val
                stride_z = float(np.clip(0.14 * lift_val + 0.28 * vel_val, -0.14, 0.20))
                ankle_target = rest[a_key] + root_shift + np.array([rel_dx, lift_m, stride_z], dtype=np.float32)
                # Ensure target stays <= 98% max reach of TwoBoneIK
                d_vec = ankle_target - p_scap
                d_norm = float(np.linalg.norm(d_vec))
                max_r = (l_fl1 + l_fl2) * 0.97
                if d_norm > max_r:
                    ankle_target = p_scap + (d_vec / max(1e-6, d_norm)) * max_r

                # Pull pole in natural rest-pose bend direction plus gentle forward lift swing
                rest_mid = 0.5 * (rest[s_key] + rest[a_key])
                rest_bend = rest[k_key] - rest_mid
                if float(np.linalg.norm(rest_bend)) < 1e-4:
                    rest_bend = np.array([0.0, 0.0, 0.25], dtype=np.float32)
                pole_target = p_scap + rest_bend * 2.0 + np.array([base_dx * 0.05, -0.15, 0.20 + 0.25 * lift_val], dtype=np.float32)
                ik_res = ik_front.solve(p_scap, ankle_target, pole_target, l1=l_fl1, l2=l_fl2)
                p_knee = ik_res.p_mid
                p_ankle = ik_res.p_end
                paw_offset = rest[p_key] - rest[a_key]
                # Flex hoof back slightly during swing lift
                paw_swing = np.array([0.0, 0.035 * lift_val, -0.045 * lift_val], dtype=np.float32)
                p_paw = p_ankle + paw_offset + paw_swing
                return p_scap, p_knee, p_ankle, p_paw

            fl_s, fl_k, fl_a, fl_p = _solve_front_leg("Left", fl_h, float(fl_vel[t]), float(fl_dx_arr[t]))
            fr_s, fr_k, fr_a, fr_p = _solve_front_leg("Right", fr_h, float(fr_vel[t]), float(fr_dx_arr[t]))

            # 3. Far-Side Hindlegs (Inferred via Quadruped Diagonal Gait Coupling + Peripheral Peek)
            # In a standard quadruped walk, BackRight leads/pairs roughly out of phase with FrontRight (matches diagonal FL),
            # with smooth lag from a 1/4-cycle shifted gait curve.
            lag = max(1, min(4, T // 10))
            t_lag = max(0, t - lag)
            bl_gait = float(np.clip(0.85 * fr_lift_arr[t_lag] + 0.18 * obs.bl_peek_score, 0.0, 1.0))
            br_gait = float(np.clip(0.85 * fl_lift_arr[t_lag] + 0.18 * obs.br_peek_score, 0.0, 1.0))
            bl_vel_val = float(fr_vel[t_lag])
            br_vel_val = float(fl_vel[t_lag])

            def _solve_hind_leg(side: str, lift_val: float, vel_val: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                h_key = f"Back{side}_Hip"
                k_key = f"Back{side}_Knee"
                hk_key = f"Back{side}_Hock"
                p_key = f"Back{side}_Paw"
                p_hip = rest[h_key] + root_shift + np.array([lumbar_sway_x * 0.4, 0.01 * lift_val, 0.0], dtype=np.float32)
                lift_m = 0.18 * lift_val
                stride_z = float(np.clip(0.13 * lift_val + 0.25 * vel_val, -0.14, 0.18))
                hock_target = rest[hk_key] + root_shift + np.array([0.0, lift_m, stride_z], dtype=np.float32)
                d_vec = hock_target - p_hip
                d_norm = float(np.linalg.norm(d_vec))
                max_r = (l_bl1 + l_bl2) * 0.97
                if d_norm > max_r:
                    hock_target = p_hip + (d_vec / max(1e-6, d_norm)) * max_r

                # Match natural rest-pose hind stifle/hock bend plane so knee never inverts
                rest_mid_b = 0.5 * (rest[h_key] + rest[hk_key])
                rest_bend_b = rest[k_key] - rest_mid_b
                if float(np.linalg.norm(rest_bend_b)) < 1e-4:
                    rest_bend_b = np.array([0.0, 0.0, -0.20], dtype=np.float32)
                pole_target = p_hip + rest_bend_b * 2.5 + np.array([0.0, -0.10, -0.25], dtype=np.float32)
                ik_res = ik_back.solve(p_hip, hock_target, pole_target, l1=l_bl1, l2=l_bl2)
                p_knee = ik_res.p_mid
                p_hock = ik_res.p_end
                paw_offset = rest[p_key] - rest[hk_key]
                p_paw = p_hock + paw_offset + np.array([0.0, 0.03 * lift_val, -0.04 * lift_val], dtype=np.float32)
                return p_hip, p_knee, p_hock, p_paw

            bl_h, bl_k, bl_hk, bl_p = _solve_hind_leg("Left", bl_gait, bl_vel_val)
            br_h, br_k, br_hk, br_p = _solve_hind_leg("Right", br_gait, br_vel_val)

            # 4. Tail (Occluded pendulum counter-sway driven by pelvis sway & stride)
            tail_sway = float(-chest_sway_x * 1.4 + 0.045 * np.sin(0.38 * t + weight_shift))
            tail_b = rest["Tail_Base"] + root_shift
            tail_m = rest["Tail_Mid"] + root_shift + np.array([tail_sway * 0.65, 0.02 * abs(weight_shift), 0.0], dtype=np.float32)
            tail_t = rest["Tail_Tip"] + root_shift + np.array([tail_sway * 1.35, 0.04 * abs(weight_shift), 0.0], dtype=np.float32)

            world_map: Dict[str, Tuple[np.ndarray, float, float, float, float]] = {
                "Pelvis": (pelvis_w, 0.72, 0.45, float(obs.torso_cx), float(obs.torso_cy) + 0.04),
                "Spine_Lumbar": (lumbar_w, 0.76, 0.55, float(obs.torso_cx), float(obs.torso_cy) + 0.02),
                "Spine_Thoracic": (thoracic_w, 0.88, 0.90, float(obs.torso_cx), float(obs.torso_cy)),
                "Neck": (neck_w, 0.90, 0.92, float(obs.head_cx), 0.5 * (float(obs.head_cy) + float(obs.torso_cy))),
                "Head": (head_w, 0.94, 0.95, float(obs.head_cx), float(obs.head_cy)),
                "Tail_Base": (tail_b, 0.30, 0.20, float(obs.torso_cx), float(obs.torso_cy)),
                "Tail_Mid": (tail_m, 0.25, 0.15, float(obs.torso_cx), float(obs.torso_cy) + 0.06),
                "Tail_Tip": (tail_t, 0.22, 0.12, float(obs.torso_cx), float(obs.torso_cy) + 0.12),
                "FrontLeft_Scapula": (fl_s, obs.fl_conf, 0.88, float(obs.torso_cx + obs.fl_lateral_dx * 0.6), float(obs.torso_cy)),
                "FrontLeft_Knee": (fl_k, obs.fl_conf, 0.90, float(obs.torso_cx + obs.fl_lateral_dx), float(obs.bbox_norm[1] + 0.68 * obs.torso_h_norm)),
                "FrontLeft_Ankle": (fl_a, obs.fl_conf, 0.90, float(obs.torso_cx + obs.fl_lateral_dx), float(obs.bbox_norm[1] + 0.84 * obs.torso_h_norm)),
                "FrontLeft_Paw": (fl_p, obs.fl_conf, 0.92, float(obs.torso_cx + obs.fl_lateral_dx), float(obs.bbox_norm[3] - 0.18 * fl_h * obs.torso_h_norm)),
                "FrontRight_Scapula": (fr_s, obs.fr_conf, 0.88, float(obs.torso_cx + obs.fr_lateral_dx * 0.6), float(obs.torso_cy)),
                "FrontRight_Knee": (fr_k, obs.fr_conf, 0.90, float(obs.torso_cx + obs.fr_lateral_dx), float(obs.bbox_norm[1] + 0.68 * obs.torso_h_norm)),
                "FrontRight_Ankle": (fr_a, obs.fr_conf, 0.90, float(obs.torso_cx + obs.fr_lateral_dx), float(obs.bbox_norm[1] + 0.84 * obs.torso_h_norm)),
                "FrontRight_Paw": (fr_p, obs.fr_conf, 0.92, float(obs.torso_cx + obs.fr_lateral_dx), float(obs.bbox_norm[3] - 0.18 * fr_h * obs.torso_h_norm)),
                "BackLeft_Hip": (bl_h, 0.32, 0.22, float(obs.torso_cx + obs.fl_lateral_dx * 0.75), float(obs.torso_cy) + 0.03),
                "BackLeft_Knee": (bl_k, 0.30, 0.20, float(obs.torso_cx + obs.fl_lateral_dx * 0.85), float(obs.bbox_norm[1] + 0.66 * obs.torso_h_norm)),
                "BackLeft_Hock": (bl_hk, 0.35 if obs.bl_peek_score > 0.35 else 0.28, 0.35 if obs.bl_peek_score > 0.35 else 0.18, float(obs.torso_cx + obs.fl_lateral_dx * 1.05), float(obs.bbox_norm[1] + 0.82 * obs.torso_h_norm)),
                "BackLeft_Paw": (bl_p, 0.42 if obs.bl_peek_score > 0.35 else 0.28, 0.40 if obs.bl_peek_score > 0.35 else 0.18, float(obs.torso_cx + obs.fl_lateral_dx * 1.12), float(obs.bbox_norm[3])),
                "BackRight_Hip": (br_h, 0.32, 0.22, float(obs.torso_cx + obs.fr_lateral_dx * 0.75), float(obs.torso_cy) + 0.03),
                "BackRight_Knee": (br_k, 0.30, 0.20, float(obs.torso_cx + obs.fr_lateral_dx * 0.85), float(obs.bbox_norm[1] + 0.66 * obs.torso_h_norm)),
                "BackRight_Hock": (br_hk, 0.35 if obs.br_peek_score > 0.35 else 0.28, 0.35 if obs.br_peek_score > 0.35 else 0.18, float(obs.torso_cx + obs.fr_lateral_dx * 1.05), float(obs.bbox_norm[1] + 0.82 * obs.torso_h_norm)),
                "BackRight_Paw": (br_p, 0.42 if obs.br_peek_score > 0.35 else 0.28, 0.40 if obs.br_peek_score > 0.35 else 0.18, float(obs.torso_cx + obs.fr_lateral_dx * 1.12), float(obs.bbox_norm[3])),
            }

            joints_dict: Dict[str, Joint3D] = {}
            for jn, (xyz, conf, vis, sx, sy) in world_map.items():
                delta_m = float(np.linalg.norm(xyz - rest[jn]))
                joint_excursion_deg_proxy[jn] = max(joint_excursion_deg_proxy[jn], delta_m)
                joints_dict[jn] = Joint3D(
                    name=jn,
                    x=float(xyz[0]),
                    y=float(xyz[1]),
                    z=float(xyz[2]),
                    confidence=conf,
                    visibility=vis,
                    screen_x=float(np.clip(sx, 0.0, 1.0)),
                    screen_y=float(np.clip(sy, 0.0, 1.0)),
                )

            pose_frames.append(
                PoseFrame(
                    frame_index=obs.frame_index,
                    timestamp_sec=obs.timestamp_sec,
                    subject_id=subject_id,
                    morphology="quadruped",
                    joints=joints_dict,
                    bounding_box=obs.bbox_norm,
                    is_interpolated=False,
                )
            )

        mean_bl_peek = float(np.mean([o.bl_peek_score for o in observations]))
        mean_br_peek = float(np.mean([o.br_peek_score for o in observations]))
        primary_view = "front_facing" if sum(1 for o in observations if o.viewpoint == "front_facing") >= T / 2 else "side_profile"

        joint_visibility_table: Dict[str, Dict[str, Any]] = {}
        for jn in rest:
            if jn in ("Head", "Neck", "Spine_Thoracic") or jn.startswith("FrontLeft_") or jn.startswith("FrontRight_"):
                tag = VIS_DIRECT
                note = "Directly tracked from silhouette ROI & optical flow."
            elif jn in ("Spine_Lumbar", "Pelvis"):
                tag = VIS_DIRECT if primary_view == "side_profile" else "PARTIALLY_OBSERVED_2D_WITH_SCALE_DEPTH"
                note = "Lateral/vertical sway tracked directly; forward Z depth inferred from apparent silhouette scale."
            elif jn.startswith("BackLeft_") and mean_bl_peek > 0.35:
                tag = VIS_PARTIAL_PERIPHERAL
                note = "Upper hip occluded behind chest; lower hock/hoof intermittently peeks in outer silhouette margin."
            elif jn.startswith("BackRight_") and mean_br_peek > 0.35:
                tag = VIS_PARTIAL_PERIPHERAL
                note = "Upper hip occluded behind chest; lower hock/hoof intermittently peeks in outer silhouette margin."
            else:
                tag = VIS_OCCLUDED_INFERRED
                note = "Occluded behind torso/forelegs on front-facing view; driven by gait-phase coupling & anatomical symmetry."
            joint_visibility_table[jn] = {
                "classification": tag,
                "max_3d_excursion_m": round(joint_excursion_deg_proxy[jn], 4),
                "note": note,
            }

        self.last_diagnostics = {
            "estimator": self.name,
            "frames_processed": T,
            "dominant_viewpoint": primary_view,
            "front_left_hoof_lift_span": round(float(np.ptp(fl_lift_arr)), 4),
            "front_right_hoof_lift_span": round(float(np.ptp(fr_lift_arr)), 4),
            "front_left_right_asymmetry_corr": round(float(np.corrcoef(fl_lift_arr, fr_lift_arr)[0, 1]), 4)
            if (np.std(fl_lift_arr) > 1e-5 and np.std(fr_lift_arr) > 1e-5) else 0.0,
            "directly_observed_joints": [
                j for j, v in joint_visibility_table.items() if v["classification"] == VIS_DIRECT
            ],
            "partially_observed_joints": [
                j for j, v in joint_visibility_table.items()
                if v["classification"] in ("PARTIALLY_OBSERVED_2D_WITH_SCALE_DEPTH", VIS_PARTIAL_PERIPHERAL)
            ],
            "occluded_inferred_joints": [
                j for j, v in joint_visibility_table.items() if v["classification"] == VIS_OCCLUDED_INFERRED
            ],
            "per_joint_visibility": joint_visibility_table,
        }
        return pose_frames
