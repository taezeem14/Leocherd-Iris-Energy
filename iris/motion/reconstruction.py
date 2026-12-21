"""
Temporal motion reconstruction orchestrator and pipeline stage.

Upgrades (M1/M2 Motion Quality):
  - Velocity-spike & low-confidence occlusion outlier rejection prior to imputation.
  - Monocular metric root travel recovery (`X`, `Y`) from normalized 2D hip screen
    displacements when upstream 3D landmarks are pelvis-centered (e.g. BlazePose).
  - Velocity-gated stance `FootLockingStabilizer` + `TwoBoneIKSolver` knee/ankle
    solving to curb stance foot-sliding while strictly preserving bone lengths.
"""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np

from iris.core.events import EventBus, EventType, PipelineEvent
from iris.core.exceptions import MotionError
from iris.core.logging import get_logger
from iris.core.pipeline import ExecutionContext, PipelineStage
from iris.motion.interpolation import TrajectoryInterpolator
from iris.motion.representation import JointTrajectory, MotionSequence
from iris.motion.smoothing import FootLockingStabilizer, TemporalSmoother
from iris.pose.base import Joint3D, PoseFrame
from iris.rigging.ik import TwoBoneIKSolver

logger = get_logger("iris.motion.reconstruction")


class MotionProcessingStage(PipelineStage):
    """Pipeline stage executing occlusion recovery, root travel recovery, smoothing, and stance stabilization."""

    def __init__(self, name: str = "MotionProcessingStage", smoothing_method: str = "one_euro") -> None:
        super().__init__(name)
        self.smoothing_method = smoothing_method

    @staticmethod
    def _reject_velocity_outliers(
        positions: np.ndarray,
        confidences: np.ndarray,
        timestamps: np.ndarray,
        max_spike_m: float = 0.28,
        high_conf_bypass: float = 0.84,
    ) -> np.ndarray:
        """
        Flags isolated AND short multi-frame (<=4 frame) tracking teleports caused by
        limb crossings, self-occlusion, or detector swaps so `TrajectoryInterpolator`
        imputes them cleanly from adjacent high-confidence anchors.
        """
        T = len(positions)
        cleaned_conf = confidences.copy()
        if T < 3:
            return cleaned_conf

        # Pass 1: single-frame linear-prediction spike rejection
        for t in range(1, T - 1):
            if cleaned_conf[t] <= 0.0 or cleaned_conf[t] >= high_conf_bypass:
                continue
            if cleaned_conf[t - 1] < 0.35 or cleaned_conf[t + 1] < 0.35:
                continue
            dt_total = max(1e-4, float(timestamps[t + 1] - timestamps[t - 1]))
            frac = float(timestamps[t] - timestamps[t - 1]) / dt_total
            expected = (1.0 - frac) * positions[t - 1] + frac * positions[t + 1]
            err = float(np.linalg.norm(positions[t] - expected))
            neighbor_step = float(np.linalg.norm(positions[t + 1] - positions[t - 1]))
            if err > max(max_spike_m, neighbor_step * 0.80):
                cleaned_conf[t] = 0.0

        # Pass 2: multi-frame burst outlier rejection against nearest trusted anchors
        max_speed_mps = 6.5
        last_good = -1
        for t in range(T):
            if cleaned_conf[t] >= 0.55:
                if last_good >= 0 and (t - last_good) <= 5:
                    dt = max(1e-3, float(timestamps[t] - timestamps[last_good]))
                    disp = float(np.linalg.norm(positions[t] - positions[last_good]))
                    if (disp / dt) > max_speed_mps and cleaned_conf[t] < high_conf_bypass:
                        cleaned_conf[t] = 0.0
                        continue
                last_good = t
        return cleaned_conf

    @staticmethod
    def _repair_bilateral_limb_swaps(
        trajectories: Dict[str, JointTrajectory],
        pairs: Optional[List[tuple]] = None,
    ) -> int:
        """
        Detects and repairs sudden frame-to-frame Left/Right limb-label swaps during
        occlusions or limb crossings (e.g., `LeftFoot`/`RightFoot` swapping identities
        for one or more frames while moving near each other).
        Returns the number of repaired frame swaps.
        """
        if pairs is None:
            pairs = [
                ("LeftFoot", "RightFoot"),
                ("LeftLeg", "RightLeg"),
                ("LeftHand", "RightHand"),
                ("LeftForeArm", "RightForeArm"),
            ]
        repairs = 0
        for jl, jr in pairs:
            if jl not in trajectories or jr not in trajectories:
                continue
            pl = trajectories[jl].positions
            pr = trajectories[jr].positions
            cl = trajectories[jl].confidences
            cr = trajectories[jr].confidences
            T = min(len(pl), len(pr))
            if T < 3:
                continue
            for t in range(1, T):
                # Only evaluate when at least one side is not rock-solid confident
                if min(float(cl[t]), float(cr[t])) >= 0.86:
                    continue
                d_keep = float(np.linalg.norm(pl[t] - pl[t - 1]) + np.linalg.norm(pr[t] - pr[t - 1]))
                d_swap = float(np.linalg.norm(pr[t] - pl[t - 1]) + np.linalg.norm(pl[t] - pr[t - 1]))
                # Trigger swap only when strongly closer and limbs are plausibly crossing (< 0.45 m apart)
                if d_swap + 0.10 < d_keep and float(np.linalg.norm(pl[t] - pr[t])) < 0.45:
                    tmp = pl[t].copy()
                    pl[t] = pr[t].copy()
                    pr[t] = tmp
                    tmp_c = float(cl[t])
                    cl[t] = float(cr[t])
                    cr[t] = tmp_c
                    repairs += 1
            if repairs > 0:
                trajectories[jl].compute_derivatives()
                trajectories[jr].compute_derivatives()
        return repairs

    @staticmethod
    def _recover_metric_root_travel(
        poses: List[PoseFrame],
        trajectories: Dict[str, JointTrajectory],
        timestamps: np.ndarray,
        aspect_ratio: float,
    ) -> None:
        """
        When upstream 3D landmarks are pelvis-centered (`ptp(Hips) < 0.05 m`), recovers
        metric X/Y world root travel from stabilized 2D `screen_x, screen_y` hip positions
        scaled by the clip's median 3D-to-2D torso scale ratio, and aligns stance floor Y.
        """
        if "Hips" not in trajectories or "Chest" not in trajectories:
            return

        T = len(poses)
        if T < 2:
            return

        hips_pos = trajectories["Hips"].positions
        if float(np.max(np.ptp(hips_pos, axis=0))) >= 0.05:
            # Input already carries real 3D root travel (e.g., synthetic/multi-view mocap)
            return

        screen_xy = np.full((T, 2), np.nan, dtype=np.float32)
        hip_confs = np.zeros(T, dtype=np.float32)
        torso_scales: List[float] = []

        for t, p in enumerate(poses):
            hj = p.joints.get("Hips")
            cj = p.joints.get("Chest")
            if hj is not None and hj.screen_x is not None and hj.screen_y is not None:
                screen_xy[t] = [float(hj.screen_x), float(hj.screen_y)]
                c_hip = float(hj.confidence)
                c_chest = float(cj.confidence) if cj is not None else c_hip
                hip_confs[t] = 0.0 if getattr(p, "is_interpolated", False) else min(c_hip, c_chest)

                if cj is not None and cj.screen_x is not None and cj.screen_y is not None and hip_confs[t] >= 0.50:
                    d2 = float(np.hypot((cj.screen_x - hj.screen_x) * aspect_ratio, cj.screen_y - hj.screen_y))
                    d3 = float(np.linalg.norm(trajectories["Chest"].positions[t] - hips_pos[t]))
                    if d2 > 0.03 and d3 > 0.15:
                        torso_scales.append(d3 / d2)

        valid_mask = (~np.isnan(screen_xy[:, 0])) & (hip_confs >= 0.40)
        if int(np.sum(valid_mask)) < 2 or not torso_scales:
            return

        # Check whether the subject actually translates in 2D image coordinates
        sx_span = float(np.ptp(screen_xy[valid_mask, 0]))
        sy_span = float(np.ptp(screen_xy[valid_mask, 1]))
        if sx_span < 1e-4 and sy_span < 1e-4:
            return

        m_per_norm_h = float(np.clip(np.median(torso_scales), 0.8, 7.5))

        # Impute low-confidence / NaN screen coordinates and apply gentle smoothing
        raw_s3 = np.zeros((T, 3), dtype=np.float32)
        s_conf = np.where(valid_mask, hip_confs, 0.0).astype(np.float32)
        first_valid = int(np.where(valid_mask)[0][0])
        for t in range(T):
            if valid_mask[t]:
                raw_s3[t, :2] = screen_xy[t]
            else:
                raw_s3[t, :2] = screen_xy[first_valid]

        s_imputed = TrajectoryInterpolator.impute_missing(raw_s3, s_conf, timestamps, min_conf=0.40)
        # Smooth root trajectory strongly enough to remove per-frame bounding/crop vertical bounce jitter
        s_smooth = TemporalSmoother.smooth_trajectory(s_imputed, timestamps, method="savgol")
        if T >= 7:
            s_smooth = TemporalSmoother.smooth_trajectory(s_smooth, timestamps, method="one_euro")

        # BlazePose +world_x is inverted vs image +screen_x; +world_y is up vs +screen_y down
        dx_m = -(s_smooth[:, 0] - s_smooth[0, 0]) * aspect_ratio * m_per_norm_h
        dy_m = -(s_smooth[:, 1] - s_smooth[0, 1]) * m_per_norm_h
        delta_root = np.column_stack([dx_m, dy_m, np.zeros(T, dtype=np.float32)]).astype(np.float32)

        # Shift all trajectories coherently so pose-relative limbs stay unchanged
        for traj in trajectories.values():
            traj.positions = (traj.positions + delta_root).astype(np.float32)

        # Ground baseline normalization: anchor 10th-percentile foot Y to natural ankle height (0.09 m)
        foot_ys: List[float] = []
        for fn in ("LeftFoot", "RightFoot"):
            if fn in trajectories:
                ftraj = trajectories[fn]
                usable = ftraj.confidences >= 0.40
                vals = ftraj.positions[usable, 1] if np.any(usable) else ftraj.positions[:, 1]
                foot_ys.extend(vals.tolist())
        if foot_ys:
            cur_floor_y = float(np.percentile(foot_ys, 10))
            y_shift = 0.09 - cur_floor_y
            for traj in trajectories.values():
                traj.positions[:, 1] += y_shift

        for traj in trajectories.values():
            traj.compute_derivatives()

    @staticmethod
    def _stabilize_human_stance_feet(
        trajectories: Dict[str, JointTrajectory],
        timestamps: np.ndarray,
        morphology: Optional[Any] = None,
    ) -> None:
        """
        Applies `FootLockingStabilizer` to `LeftFoot` and `RightFoot` trajectories and solves
        2-bone leg IK (`UpLeg -> Leg -> Foot`) using the target morphology's exact rest bone
        lengths (`Hips->UpLeg`, `UpLeg->Leg`, `Leg->Foot`) so FK lands cleanly on stance anchors.
        """
        required = ("Hips", "Chest", "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot")
        if not all(k in trajectories for k in required):
            return

        T = len(timestamps)
        if T < 4:
            return

        hips = trajectories["Hips"].positions
        chest = trajectories["Chest"].positions
        l_hip = trajectories["LeftUpLeg"].positions
        r_hip = trajectories["RightUpLeg"].positions
        dt = float(np.median(np.diff(timestamps))) if T > 1 else (1.0 / 15.0)

        # Resolve exact target skeleton bone lengths so IK matches AnimationGenerationStage FK
        morph_bones = getattr(morphology, "bones", {}) if morphology is not None else {}

        def _rest_len(parent_j: str, child_j: str, fallback: float) -> float:
            for b in morph_bones.values():
                if getattr(b, "parent", None) == parent_j and getattr(b, "child", None) == child_j:
                    return float(getattr(b, "rest_length", fallback))
            return fallback

        ik_solver = TwoBoneIKSolver()

        for side in ("Left", "Right"):
            up_traj = trajectories[f"{side}UpLeg"]
            knee_traj = trajectories[f"{side}Leg"]
            foot_traj = trajectories[f"{side}Foot"]

            up_pos = up_traj.positions
            knee_pos = knee_traj.positions
            foot_pos = foot_traj.positions

            l_hip_pelvis = _rest_len("Hips", f"{side}UpLeg", float(np.median(np.linalg.norm(up_pos - hips, axis=1))))
            l1 = _rest_len(f"{side}UpLeg", f"{side}Leg", float(np.median(np.linalg.norm(knee_pos - up_pos, axis=1))))
            l2 = _rest_len(f"{side}Leg", f"{side}Foot", float(np.median(np.linalg.norm(foot_pos - knee_pos, axis=1))))
            if l1 < 0.08 or l2 < 0.08:
                continue

            # Compute exact pre-stabilized FK foot positions with morphology bone lengths
            fk_up = np.zeros_like(up_pos)
            fk_knee = np.zeros_like(knee_pos)
            fk_foot = np.zeros_like(foot_pos)
            for t in range(T):
                d_hu = up_pos[t] - hips[t]
                n_hu = float(np.linalg.norm(d_hu))
                fk_up[t] = hips[t] + (d_hu / n_hu if n_hu > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float32)) * l_hip_pelvis
                d_uk = knee_pos[t] - fk_up[t]
                n_uk = float(np.linalg.norm(d_uk))
                fk_knee[t] = fk_up[t] + (d_uk / n_uk if n_uk > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float32)) * l1
                d_kf = foot_pos[t] - fk_knee[t]
                n_kf = float(np.linalg.norm(d_kf))
                fk_foot[t] = fk_knee[t] + (d_kf / n_kf if n_kf > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float32)) * l2

            # Match stance contact zone (low 25% elevation + bounded vertical speed).
            # Bridge short (<=3 frame) low-confidence occlusion gaps flanked by stance contacts
            # without dragging airborne swing feet to the floor.
            fy = fk_foot[:, 1]
            y_low = float(np.percentile(fy, 25))
            vy = np.zeros(T, dtype=np.float32)
            vy[1:] = np.abs(np.diff(fy) / max(dt, 1e-4))
            vy[0] = vy[1] if T > 1 else 0.0
            stabilizer = FootLockingStabilizer(
                height_thresh=0.065,
                vel_thresh=1.45,
                ground_height=y_low,
                blend_frames=2,
            )
            vel_contacts = stabilizer.detect_contacts(
                fk_foot, timestamps, height_thresh=0.065, vel_thresh=1.45, ground_height=y_low
            )
            contacts = vel_contacts & (vy <= 0.50) & (foot_traj.confidences >= 0.30)
            # Morphological gap-closing: bridge 1-3 frame occlusion drops inside a stance phase
            idx_c = np.where(contacts)[0]
            if len(idx_c) >= 2:
                for a, b in zip(idx_c[:-1], idx_c[1:]):
                    if 1 < (b - a) <= 4 and float(np.max(fy[a : b + 1])) <= y_low + 0.09:
                        contacts[a : b + 1] = True
            if not np.any(contacts):
                continue

            locked_foot = stabilizer.stabilize_trajectory(
                fk_foot, timestamps, contacts=contacts, ground_height=y_low, blend_frames=2
            )

            # Solve 2-bone IK from exact FK UpLeg using exact morphology lengths (l1, l2)
            for t in range(T):
                if float(np.linalg.norm(locked_foot[t] - fk_foot[t])) < 1e-4 and not contacts[t]:
                    continue

                p0 = fk_up[t]
                p_tgt = locked_foot[t]
                vec = p_tgt - p0
                dist = float(np.linalg.norm(vec))
                max_reach = 0.992 * (l1 + l2)
                if dist > max_reach and dist > 1e-6:
                    p_tgt = p0 + vec * (max_reach / dist)
                min_reach = 1.05 * abs(l1 - l2) + 0.05
                if dist < min_reach and dist > 1e-6:
                    p_tgt = p0 + vec * (min_reach / dist)

                v_lat = r_hip[t] - l_hip[t]
                v_up = chest[t] - hips[t]
                fwd = np.cross(v_lat, v_up)
                fnorm = float(np.linalg.norm(fwd))
                fwd_u = (fwd / fnorm) if fnorm > 1e-5 else np.array([0.0, 0.0, 1.0], dtype=np.float32)

                obs_knee_dir = fk_knee[t] - 0.5 * (p0 + p_tgt)
                ok_norm = float(np.linalg.norm(obs_knee_dir))
                if ok_norm > 1e-4 and float(np.dot(obs_knee_dir / ok_norm, fwd_u)) > 0.1:
                    pole_dir = 0.5 * (obs_knee_dir / ok_norm) + 0.5 * fwd_u
                else:
                    pole_dir = fwd_u
                p_pole = 0.5 * (p0 + p_tgt) + pole_dir.astype(np.float32)

                try:
                    ik_res = ik_solver.solve(
                        p_root=p0,
                        p_target=p_tgt,
                        p_pole=p_pole,
                        l1=l1,
                        l2=l2,
                        pole_is_vector=False,
                    )
                    knee_pos[t] = ik_res.positions[1]
                    foot_pos[t] = ik_res.positions[2]
                except Exception:
                    continue

            knee_traj.compute_derivatives()
            foot_traj.compute_derivatives()

    def run(self, context: ExecutionContext, event_bus: Optional[EventBus] = None) -> ExecutionContext:
        if not context.pose_sequence:
            raise MotionError("No pose_sequence available in ExecutionContext.")

        poses = context.pose_sequence
        T = len(poses)
        if T == 0:
            raise MotionError("Pose sequence is empty.")

        timestamps = np.array([p.timestamp_sec for p in poses], dtype=np.float64)
        all_joint_names = sorted(list(set().union(*(p.joints.keys() for p in poses))))

        logger.info(f"Reconstructing motion across {T} frames for {len(all_joint_names)} joints...")

        morphology_name = (context.morphology_name or "human").lower()
        if morphology_name in ("discover", "unsupervised"):
            morphology = None
            relaxed_dict = {}
        elif morphology_name == "auto":
            if context.morphology is not None:
                morphology = context.morphology
                relaxed_dict = morphology.relaxed_pose if hasattr(morphology, "relaxed_pose") else morphology.rest_pose
            elif context.morphology_prediction is not None:
                from iris.morphology import MorphologyRegistry
                inferred = context.morphology_prediction.predicted_type.value
                morphology = MorphologyRegistry.get(inferred)
                context.morphology = morphology
                relaxed_dict = morphology.relaxed_pose if hasattr(morphology, "relaxed_pose") else morphology.rest_pose
            else:
                from iris.morphology.classifier import MorphologyClassifier
                from iris.morphology import MorphologyRegistry
                pred = MorphologyClassifier().classify_from_poses(poses)
                context.morphology_prediction = pred
                inferred = pred.predicted_type.value
                morphology = MorphologyRegistry.get(inferred)
                context.morphology = morphology
                relaxed_dict = morphology.relaxed_pose if hasattr(morphology, "relaxed_pose") else morphology.rest_pose
        elif morphology_name in ("tentacular", "avian", "quadruped") and context.skeleton is not None:
            morphology = context.morphology
            relaxed_dict = {j: n.rest_world_pos for j, n in context.skeleton.joints.items()}
        else:
            from iris.morphology import MorphologyRegistry
            morphology = context.morphology or MorphologyRegistry.get(morphology_name)
            relaxed_dict = morphology.relaxed_pose if hasattr(morphology, "relaxed_pose") else morphology.rest_pose

        trajectories: Dict[str, JointTrajectory] = {}

        # Higher internal gating when frames carry screen coordinates from live video
        has_screen = any(
            j.screen_x is not None
            for p in poses
            for j in p.joints.values()
        )
        creature_morphs = ("quadruped", "avian", "serpentine", "insect", "aquatic", "tentacular")
        impute_conf = 0.15 if morphology_name in creature_morphs else (0.42 if has_screen else 0.35)

        for j_name in all_joint_names:
            raw_pos = np.zeros((T, 3), dtype=np.float32)
            confs = np.zeros(T, dtype=np.float32)

            for t, p in enumerate(poses):
                if j_name in p.joints:
                    j = p.joints[j_name]
                    raw_pos[t] = j.to_numpy()
                    # If frame was unobserved/empty, treat keypoints as zero confidence to trigger neutral blend
                    confs[t] = 0.0 if getattr(p, "is_interpolated", False) else j.confidence

            default_rest = relaxed_dict.get(j_name)

            # 1a. Reject single-frame velocity teleports caused by occlusion/swap glitches
            gated_confs = self._reject_velocity_outliers(raw_pos, confs, timestamps)

            # 1b. Impute missing / occluded / rejected keypoints anchored to neighboring valid motion
            imputed = TrajectoryInterpolator.impute_missing(
                raw_pos, gated_confs, timestamps, min_conf=impute_conf, default_rest_pos=default_rest
            )

            # 2. Smooth trajectory
            smoothed = TemporalSmoother.smooth_trajectory(imputed, timestamps, method=self.smoothing_method)

            # 3. Create trajectory and calculate derivatives
            traj = JointTrajectory(
                name=j_name,
                timestamps=timestamps,
                positions=smoothed,
                confidences=confs,
            )
            traj.compute_derivatives()
            trajectories[j_name] = traj

        # 4. Recover metric root travel & stabilize stance feet on live video human sequences
        if morphology_name in ("human", "biped") and has_screen:
            aspect_ratio = 16.0 / 9.0
            if context.video_metadata is not None and getattr(context.video_metadata, "aspect_ratio", None):
                aspect_ratio = float(context.video_metadata.aspect_ratio)
            elif context.frame_sequence and len(context.frame_sequence) > 0:
                f0 = context.frame_sequence[0]
                if getattr(f0, "rgb_image", None) is not None:
                    h_px, w_px = f0.rgb_image.shape[:2]
                    if h_px > 0:
                        aspect_ratio = float(w_px) / float(h_px)

            self._repair_bilateral_limb_swaps(trajectories)
            self._recover_metric_root_travel(poses, trajectories, timestamps, aspect_ratio=aspect_ratio)
            self._stabilize_human_stance_feet(trajectories, timestamps, morphology=morphology)

        # 5. Construct updated smoothed PoseFrame sequence
        fps = 1.0 / max(1e-4, (timestamps[-1] - timestamps[0]) / max(1, T - 1)) if T > 1 else 30.0
        motion_seq = MotionSequence(timestamps=timestamps, trajectories=trajectories, fps=fps)

        updated_poses: List[PoseFrame] = []
        for t in range(T):
            orig_pose = poses[t]
            new_joints: Dict[str, Joint3D] = {}
            for j_name, traj in trajectories.items():
                pos = traj.positions[t]
                conf = float(traj.confidences[t])
                orig_j = orig_pose.joints.get(j_name)
                new_joints[j_name] = Joint3D(
                    name=j_name,
                    x=round(float(pos[0]), 4),
                    y=round(float(pos[1]), 4),
                    z=round(float(pos[2]), 4),
                    confidence=round(conf, 3),
                    visibility=orig_j.visibility if orig_j is not None else 1.0,
                    screen_x=orig_j.screen_x if orig_j is not None else None,
                    screen_y=orig_j.screen_y if orig_j is not None else None,
                )
            updated_poses.append(
                PoseFrame(
                    frame_index=orig_pose.frame_index,
                    timestamp_sec=orig_pose.timestamp_sec,
                    subject_id=orig_pose.subject_id,
                    morphology=orig_pose.morphology,
                    joints=new_joints,
                    bounding_box=orig_pose.bounding_box,
                    is_interpolated=orig_pose.is_interpolated,
                )
            )

        context.motion_sequence = motion_seq
        context.pose_sequence = updated_poses

        logger.info(f"Temporal motion processing complete. Calculated velocities for {len(trajectories)} trajectories.")
        if event_bus:
            event_bus.emit(
                PipelineEvent(
                    event_type=EventType.STAGE_COMPLETED,
                    stage_name=self.name,
                    progress=1.0,
                    message="Motion smoothing, root travel recovery, and stance stabilization completed.",
                )
            )

        return context
