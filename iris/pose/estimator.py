"""
High-level pose estimation orchestrator and pipeline stage.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from iris.core.config import get_settings
from iris.core.events import EventBus, EventType, PipelineEvent
from iris.core.exceptions import PoseEstimationError
from iris.core.logging import get_logger
from iris.core.pipeline import ExecutionContext, PipelineStage
from iris.pose.base import BasePoseEstimator, PoseFrame
from iris.pose.confidence import ConfidenceFilter
from iris.pose.human import HumanPoseSynthesizer
from iris.vision.detection import SubjectDetector
from iris.vision.tracking import IoUTracker

logger = get_logger("iris.pose.estimator")


class PoseEstimatorFactory:
    """Instantiates the appropriate pose estimator depending on profile and availability."""

    @staticmethod
    def create(prefer_onnx: bool = True) -> BasePoseEstimator:
        if prefer_onnx:
            try:
                from iris.models.adapters.onnx_blazepose import ONNXBlazePoseEstimator

                return ONNXBlazePoseEstimator()
            except Exception as e:
                logger.warning(f"Could not initialize ONNX BlazePose ({e}). Falling back to KinematicPoseEstimator.")
        from iris.models.adapters.kinematic_tracker import KinematicPoseEstimator

        return KinematicPoseEstimator()


class PoseEstimationStage(PipelineStage):
    """Pipeline stage executing subject tracking and 3D pose reconstruction across frames."""

    def __init__(self, name: str = "PoseEstimationStage", prefer_onnx: bool = True) -> None:
        super().__init__(name)
        self.estimator = PoseEstimatorFactory.create(prefer_onnx=prefer_onnx)
        self.detector = SubjectDetector()
        self.tracker = IoUTracker()
        self.filter = ConfidenceFilter()

    def run(self, context: ExecutionContext, event_bus: Optional[EventBus] = None) -> ExecutionContext:
        if not context.frame_sequence:
            raise PoseEstimationError("No extracted frames available in ExecutionContext.")

        frames = context.frame_sequence
        total_frames = len(frames)
        morph = (context.morphology_name or "human").lower()
        pose_backend = str(context.config_overrides.get("pose_backend", "auto")).lower()

        learned_pose_json = context.config_overrides.get("learned_pose_json")
        if learned_pose_json:
            from iris.pose.learned_pose import LearnedCreaturePoseLifter

            lifter = LearnedCreaturePoseLifter()
            override = None if morph in ("auto", "discover") else morph
            pose_sequence, adapted_skel, diag = lifter.lift_from_json(
                learned_pose_json, morphology_override=override
            )
            if total_frames and len(pose_sequence) > total_frames:
                pose_sequence = pose_sequence[:total_frames]
            context.skeleton = adapted_skel
            context.morphology_name = diag.get("morphology", morph)
            context.config_overrides["creature_tracking_diagnostics"] = diag
            context.pose_sequence = self.filter.filter_sequence(pose_sequence)
            logger.info(
                f"Learned 2D pose ({context.morphology_name}) lifted from {learned_pose_json}: "
                f"{len(context.pose_sequence)} frames."
            )
            if event_bus:
                event_bus.emit(
                    PipelineEvent(
                        event_type=EventType.STAGE_PROGRESS,
                        stage_name=self.name,
                        progress=1.0,
                        message=f"Lifted {len(context.pose_sequence)} learned {context.morphology_name} frames",
                        payload={"frame_index": frames[-1].index if frames else 0},
                    )
                )
            return context

        batch = [(f.rgb_image, f.index, f.timestamp_sec) for f in frames]

        # Integrated Cloud GPU dispatch (`--pose-backend kaggle_gpu`)
        if pose_backend == "kaggle_gpu" and morph in ("quadruped", "avian"):
            from pathlib import Path
            from iris.models.adapters.kaggle_cloud_pose import run_kaggle_creature_pose

            if not context.input_path:
                raise PoseEstimationError("`--pose-backend kaggle_gpu` requires an input MP4 path.")
            out_dir = Path(context.output_dir or "outputs")
            pose_sequence, adapted_skel, diag = run_kaggle_creature_pose(
                Path(context.input_path), morph, out_dir
            )
            if total_frames and len(pose_sequence) > total_frames:
                pose_sequence = pose_sequence[:total_frames]
            context.skeleton = adapted_skel
            context.morphology_name = morph
            context.config_overrides["creature_tracking_diagnostics"] = diag
            context.pose_sequence = self.filter.filter_sequence(pose_sequence)
            return context

        # Integrated Local ONNX Learned Avian Inference (`--pose-backend auto|local_onnx`)
        if morph == "avian" and pose_backend in ("auto", "local_onnx"):
            from pathlib import Path
            try:
                from iris.models.adapters.onnx_creature_pose import ONNXAvianPoseEstimator

                avian_est = ONNXAvianPoseEstimator()
                save_json = (
                    Path(context.output_dir) / "learned_pose_2d.json"
                    if context.output_dir
                    else None
                )
                clip_name = Path(context.input_path).name if context.input_path else "bird.mp4"
                init_box = context.config_overrides.get("initial_box")
                pose_sequence, adapted_skel, diag = avian_est.estimate_video(
                    batch,
                    clip_name=clip_name,
                    fps=float(context.target_fps or 15.0),
                    save_pose_json=save_json,
                    initial_box=init_box,
                )
                if diag.get("detector_hit_rate", 0.0) > 0.0 or pose_backend == "local_onnx":
                    context.skeleton = adapted_skel
                    context.morphology_name = "avian"
                    context.config_overrides["creature_tracking_diagnostics"] = diag
                    context.pose_sequence = self.filter.filter_sequence(pose_sequence)
                    logger.info(
                        f"Integrated ONNX avian pose estimation complete: {len(context.pose_sequence)} frames "
                        f"(det_rate={diag.get('detector_hit_rate')}, mode={diag.get('detected_posture_mode')}, "
                        f"mean_conf={diag.get('mean_2d_keypoint_confidence')})."
                    )
                    if event_bus:
                        event_bus.emit(
                            PipelineEvent(
                                event_type=EventType.STAGE_PROGRESS,
                                stage_name=self.name,
                                progress=1.0,
                                message=f"Processed {total_frames} learned ONNX avian pose frames",
                                payload={"frame_index": frames[-1].index if frames else 0},
                            )
                        )
                    return context
                logger.warning(
                    "YOLOX found 0 bird detections (likely synthetic studio silhouette or X-ray); "
                    "falling back to UniversalCreaturePoseEstimator in auto mode."
                )
            except Exception as exc:
                if pose_backend == "local_onnx":
                    raise PoseEstimationError(f"Local ONNX avian inference failed: {exc}") from exc
                logger.warning(
                    f"Integrated ONNX avian estimator unavailable ({exc}); "
                    "falling back to silhouette tracker in auto mode."
                )

        # Integrated Local ONNX Learned Quadruped Inference (`--pose-backend auto|local_onnx`)
        if morph == "quadruped" and pose_backend in ("auto", "local_onnx"):
            from pathlib import Path
            try:
                from iris.models.adapters.onnx_creature_pose import ONNXQuadrupedPoseEstimator

                quad_est = ONNXQuadrupedPoseEstimator()
                save_json = (
                    Path(context.output_dir) / "learned_pose_2d.json"
                    if context.output_dir
                    else None
                )
                clip_name = Path(context.input_path).name if context.input_path else "input.mp4"
                pose_sequence, adapted_skel, diag = quad_est.estimate_video(
                    batch,
                    clip_name=clip_name,
                    fps=float(context.target_fps or 15.0),
                    save_pose_json=save_json,
                )
                if diag.get("detector_hit_rate", 0.0) > 0.0 or pose_backend == "local_onnx":
                    context.skeleton = adapted_skel
                    context.morphology_name = "quadruped"
                    context.config_overrides["creature_tracking_diagnostics"] = diag
                    context.pose_sequence = self.filter.filter_sequence(pose_sequence)
                    logger.info(
                        f"Integrated ONNX quadruped pose estimation complete: {len(context.pose_sequence)} frames "
                        f"(det_rate={diag.get('detector_hit_rate')}, mean_conf={diag.get('mean_2d_keypoint_confidence')})."
                    )
                    if event_bus:
                        event_bus.emit(
                            PipelineEvent(
                                event_type=EventType.STAGE_PROGRESS,
                                stage_name=self.name,
                                progress=1.0,
                                message=f"Processed {total_frames} learned ONNX quadruped pose frames",
                                payload={"frame_index": frames[-1].index if frames else 0},
                            )
                        )
                    return context
                logger.warning(
                    "YOLOX found 0 quadruped detections (likely synthetic studio silhouette); "
                    "falling back to UniversalCreaturePoseEstimator in auto mode."
                )
            except Exception as exc:
                if pose_backend == "local_onnx":
                    raise PoseEstimationError(f"Local ONNX quadruped inference failed: {exc}") from exc
                logger.warning(
                    f"Integrated ONNX quadruped estimator unavailable ({exc}); "
                    "falling back to silhouette tracker in auto mode."
                )

        # Motion-Driven Unsupervised Skeleton Discovery for any unfamiliar / arbitrary animal
        if morph in ("discover", "unsupervised") and total_frames > 0:
            from pathlib import Path
            from iris.pose.motion_discovery import MotionDrivenCreatureDiscoverer

            clip_name = Path(context.input_path).name if context.input_path else "input.mp4"
            discoverer = MotionDrivenCreatureDiscoverer()
            pose_sequence, discovered_skel, diag = discoverer.discover_and_track(batch, clip_name=clip_name)
            context.skeleton = discovered_skel
            context.discovered_skeleton = discovered_skel
            context.morphology_name = "discover"
            context.config_overrides["creature_tracking_diagnostics"] = diag
            context.pose_sequence = self.filter.filter_sequence(pose_sequence)
            logger.info(
                f"Unsupervised motion discovery complete: '{discovered_skel.name}' "
                f"({len(discovered_skel.joints)}J/{len(discovered_skel.bones)}B, "
                f"det_rate={diag['segmentation_metrics']['detection_rate']})."
            )
            if event_bus:
                event_bus.emit(
                    PipelineEvent(
                        event_type=EventType.STAGE_PROGRESS,
                        stage_name=self.name,
                        progress=1.0,
                        message=f"Discovered {discovered_skel.name} across {total_frames} frames",
                        payload={"frame_index": frames[-1].index if frames else 0},
                    )
                )
            return context

        creature_morphs = ("quadruped", "avian", "serpentine", "insect", "aquatic", "tentacular")
        if morph in creature_morphs or (morph == "auto" and total_frames > 0):
            from iris.pose.creature_tracker import UniversalCreaturePoseEstimator

            tracker = UniversalCreaturePoseEstimator()
            target_morph = morph
            if morph == "auto":
                rgb0 = frames[0].rgb_image
                spatial_std = float(np.max(np.std(rgb0.astype(np.float32), axis=(0, 1))))
                spatial_ptp = int(np.max(np.ptp(rgb0, axis=(0, 1))))
                if spatial_std < 5.0 or spatial_ptp < 24:
                    raise PoseEstimationError(
                        "Unsupported or blank input video: zero visual contrast detected (cannot classify creature)."
                    )
                sil_info = tracker.inspect_video_silhouettes(batch)
                target_morph, auto_meta = tracker.classify_video_morphology(batch, silhouette_info=sil_info)
                context.config_overrides["auto_morphology_metadata"] = auto_meta
                logger.info(f"Auto-classified video body plan as '{target_morph}' ({auto_meta.get('reasons', [])}).")
                context.morphology_name = target_morph

            if target_morph == "avian" and morph == "auto" and pose_backend in ("auto", "local_onnx"):
                from pathlib import Path
                try:
                    from iris.models.adapters.onnx_creature_pose import ONNXAvianPoseEstimator

                    avian_est = ONNXAvianPoseEstimator()
                    save_json = (
                        Path(context.output_dir) / "learned_pose_2d.json"
                        if context.output_dir
                        else None
                    )
                    clip_name = Path(context.input_path).name if context.input_path else "bird.mp4"
                    init_box = context.config_overrides.get("initial_box")
                    pose_sequence, adapted_skel, diag = avian_est.estimate_video(
                        batch,
                        clip_name=clip_name,
                        fps=float(context.target_fps or 15.0),
                        save_pose_json=save_json,
                        initial_box=init_box,
                    )
                    if diag.get("detector_hit_rate", 0.0) > 0.0 or pose_backend == "local_onnx":
                        context.skeleton = adapted_skel
                        context.morphology_name = "avian"
                        context.config_overrides["creature_tracking_diagnostics"] = diag
                        context.pose_sequence = self.filter.filter_sequence(pose_sequence)
                        return context
                except Exception as exc:
                    if pose_backend == "local_onnx":
                        raise PoseEstimationError(f"Local ONNX avian inference failed: {exc}") from exc
                    logger.warning(f"Auto-classified avian ONNX fallback ({exc}); using silhouette tracker.")

            if target_morph == "quadruped" and morph == "auto" and pose_backend in ("auto", "local_onnx"):
                from pathlib import Path
                try:
                    from iris.models.adapters.onnx_creature_pose import ONNXQuadrupedPoseEstimator

                    quad_est = ONNXQuadrupedPoseEstimator()
                    save_json = (
                        Path(context.output_dir) / "learned_pose_2d.json"
                        if context.output_dir
                        else None
                    )
                    clip_name = Path(context.input_path).name if context.input_path else "input.mp4"
                    pose_sequence, adapted_skel, diag = quad_est.estimate_video(
                        batch,
                        clip_name=clip_name,
                        fps=float(context.target_fps or 15.0),
                        save_pose_json=save_json,
                    )
                    if diag.get("detector_hit_rate", 0.0) > 0.0 or pose_backend == "local_onnx":
                        context.skeleton = adapted_skel
                        context.morphology_name = "quadruped"
                        context.config_overrides["creature_tracking_diagnostics"] = diag
                        context.pose_sequence = self.filter.filter_sequence(pose_sequence)
                        return context
                except Exception as exc:
                    if pose_backend == "local_onnx":
                        raise PoseEstimationError(f"Local ONNX quadruped inference failed: {exc}") from exc
                    logger.warning(f"Auto-classified quadruped ONNX fallback ({exc}); using silhouette tracker.")

            if target_morph in creature_morphs:
                logger.info(
                    f"Starting creature silhouette & optical-flow 3D pose estimation ({target_morph}) on {total_frames} frames..."
                )
                pose_sequence, adapted_skel, diag = tracker.estimate_for_morphology(batch, target_morph)
                context.skeleton = adapted_skel
                context.config_overrides["creature_tracking_diagnostics"] = diag
                context.pose_sequence = self.filter.filter_sequence(pose_sequence)
                logger.info(f"Creature pose estimation ({target_morph}) complete: {len(context.pose_sequence)} frames.")
                if event_bus:
                    event_bus.emit(
                        PipelineEvent(
                            event_type=EventType.STAGE_PROGRESS,
                            stage_name=self.name,
                            progress=1.0,
                            message=f"Processed {total_frames} {target_morph} pose frames",
                            payload={"frame_index": frames[-1].index if frames else 0},
                        )
                    )
                return context

        logger.info(f"Starting 3D pose estimation on {total_frames} frames using {self.estimator.name}...")

        pose_sequence: List[PoseFrame] = []

        for idx, frame in enumerate(frames):
            # 1. Detect & Track Subject
            detections = self.detector.detect(frame.rgb_image)
            active_tracks = self.tracker.update(detections)

            primary_track = active_tracks[0] if active_tracks else (1, detections[0] if detections else None)
            subject_id = primary_track[0]
            bbox = primary_track[1]
            bbox_tuple = (bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax) if bbox else None

            # 2. Run Estimator
            raw_pose = self.estimator.estimate(
                rgb_frame=frame.rgb_image,
                frame_index=frame.index,
                timestamp_sec=frame.timestamp_sec,
                subject_id=subject_id,
                bbox=bbox_tuple,
            )

            # 3. Synthesize Standard Rig Joints (if human/biped)
            if context.morphology_name in ("human", "biped"):
                rig_joints = HumanPoseSynthesizer.synthesize_rig_joints(raw_pose.joints)
                raw_pose.joints.update(rig_joints)

            pose_sequence.append(raw_pose)

            if event_bus and (idx % 10 == 0 or idx == total_frames - 1):
                event_bus.emit(
                    PipelineEvent(
                        event_type=EventType.STAGE_PROGRESS,
                        stage_name=self.name,
                        progress=(idx + 1) / total_frames,
                        message=f"Processed pose frame {idx+1}/{total_frames}",
                        payload={"frame_index": frame.index},
                    )
                )

        # 4. Filter and tag missing frames
        context.pose_sequence = self.filter.filter_sequence(pose_sequence)
        logger.info(f"Pose estimation complete. Reconstructed {len(context.pose_sequence)} pose frames.")
        return context
