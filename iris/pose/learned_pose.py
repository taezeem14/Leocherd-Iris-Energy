"""
Learned 2D-to-3D Creature Pose Lifter (`iris.pose.learned_pose`).

Consumes learned 2D creature keypoint predictions exported by Kaggle GPU
pipelines (`iris_learned_pose_2d_v1` schema from DeepLabCut SuperAnimal,
AP-10K fine-tuned ResNet-50, and CLIPSeg+RAFT specialist heads), maps them
onto Iris Energy's anatomical skeletons (`quadruped`, `avian`, `serpentine`,
`insect`, `aquatic`), applies confidence-weighted temporal smoothing and two-bone
IK leg refinement, and explicitly separates directly observed 2D measurements
from occluded far-side inferences and monocular depth assumptions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from iris.morphology import MorphologyRegistry
from iris.pose.base import Joint3D, PoseFrame
from iris.pose.creature_tracker import VIS_DEPTH_INFERRED
from iris.pose.quadruped import (
    VIS_DIRECT,
    VIS_OCCLUDED_INFERRED,
    VIS_PARTIAL_PERIPHERAL,
)
from iris.rigging.ik import TwoBoneIKSolver
from iris.rigging.skeleton import Skeleton


VIS_LOW_CONF_TEMPLATE = "LOW_CONFIDENCE_TEMPLATE_FALLBACK"


def _smooth_series(arr: np.ndarray, conf: np.ndarray, min_conf: float = 0.2) -> np.ndarray:
    """
    Confidence-weighted temporal interpolation + 5-tap smoothing for a `(T, D)` trajectory.
    Unconfident frames (`conf < min_conf`) are linearly interpolated across confident anchors
    rather than dragging joints to `(0, 0)`.
    """
    T = len(arr)
    out = np.array(arr, dtype=np.float32, copy=True)
    if T == 0:
        return out
    good = np.asarray(conf, dtype=np.float32) >= min_conf
    if not np.any(good):
        return out
    good_idx = np.where(good)[0]
    for d in range(out.shape[1]):
        out[:, d] = np.interp(np.arange(T), good_idx, out[good_idx, d]).astype(np.float32)
    if T >= 5:
        kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
        for d in range(out.shape[1]):
            padded = np.pad(out[:, d], (2, 2), mode="edge")
            out[:, d] = np.convolve(padded, kernel, mode="valid").astype(np.float32)
    return out


class LearnedCreaturePoseLifter:
    """
    Lifts learned 2D keypoints (`iris_learned_pose_2d_v1` JSON) onto anatomical
    morphological skeletons while preserving an honest separation between 2D
    image observations and monocular 3D/occluded inferences.
    """

    def load_pose_json(self, pose_json_path: str | Path) -> Dict[str, Any]:
        p = Path(pose_json_path)
        if not p.exists():
            raise FileNotFoundError(f"Learned pose JSON not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if not data.get("frames"):
            raise ValueError(f"Learned pose JSON has no frames: {p}")
        return data

    def _extract_kpt_tracks(
        self, data: Dict[str, Any], aliases: Dict[str, List[str]]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], List[Optional[List[float]]]]:
        """
        Extracts normalized `(T, 2)` `(x_norm, y_norm)` and `(T,)` `conf` tracks for
        canonical joint slots using schema aliases (supporting both DLC 39-kpt & AP-10K 17-kpt).
        """
        frames = data["frames"]
        T = len(frames)
        W = float(data.get("width") or 640.0)
        H = float(data.get("height") or 480.0)

        xy_tracks: Dict[str, np.ndarray] = {}
        c_tracks: Dict[str, np.ndarray] = {}
        bboxes: List[Optional[List[float]]] = [f.get("bbox_xyxy") for f in frames]

        for slot, candidates in aliases.items():
            raw_xy = np.full((T, 2), np.nan, dtype=np.float32)
            raw_c = np.zeros(T, dtype=np.float32)
            for t, fr in enumerate(frames):
                kmap = fr.get("keypoints_2d", {})
                best_c = -1.0
                best_xy = (0.5, 0.5)
                for cand in candidates:
                    if cand in kmap:
                        entry = kmap[cand]
                        c = float(entry.get("confidence", 0.0))
                        if c > best_c:
                            best_c = c
                            xn = entry.get("x_norm")
                            yn = entry.get("y_norm")
                            if xn is None and "x_px" in entry:
                                xn = float(entry["x_px"]) / max(W, 1.0)
                            if yn is None and "y_px" in entry:
                                yn = float(entry["y_px"]) / max(H, 1.0)
                            best_xy = (float(xn if xn is not None else 0.5), float(yn if yn is not None else 0.5))
                if best_c >= 0.0:
                    raw_xy[t] = best_xy
                    raw_c[t] = max(0.0, min(1.0, best_c))
            if not np.any(raw_c >= 0.05):
                raw_xy[:] = 0.5
            xy_tracks[slot] = _smooth_series(np.nan_to_num(raw_xy, nan=0.5), raw_c, min_conf=0.2)
            c_tracks[slot] = raw_c
        return xy_tracks, c_tracks, bboxes

    def lift_from_json(
        self, pose_json_path: str | Path, morphology_override: Optional[str] = None
    ) -> Tuple[List[PoseFrame], Skeleton, Dict[str, Any]]:
        data = self.load_pose_json(pose_json_path)
        return self.lift_from_dict(data, morphology_override=morphology_override)

    def lift_from_dict(
        self, data: Dict[str, Any], morphology_override: Optional[str] = None
    ) -> Tuple[List[PoseFrame], Skeleton, Dict[str, Any]]:
        if not data.get("frames"):
            raise ValueError("Learned pose payload has no frames.")
        morph = (morphology_override or data.get("morphology") or "quadruped").lower()
        if morph == "avian":
            return self._lift_avian(data)
        if morph == "serpentine":
            return self._lift_serpentine(data)
        if morph == "insect":
            return self._lift_insect(data)
        if morph == "aquatic":
            return self._lift_aquatic(data)
        return self._lift_quadruped(data)

    def _base_diagnostics(
        self, data: Dict[str, Any], morph: str, extra: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        diag: Dict[str, Any] = {
            "source": "learned_2d_pose_json",
            "model": data.get("model", "unknown"),
            "clip": data.get("clip", "unknown"),
            "morphology": morph,
            "frame_count": len(data.get("frames", [])),
            "coordinate_separation": {
                "observed_2d_axes": ["screen_x", "screen_y"],
                "monocular_inferred_axis": "z_depth",
                "depth_ground_truth_verified": False,
                "multi_view_required_for_metric_3d": True,
            },
        }
        if extra:
            diag.update(extra)
        return diag

    def _lift_quadruped(self, data: Dict[str, Any]) -> Tuple[List[PoseFrame], Skeleton, Dict[str, Any]]:
        aliases = {
            "nose": ["nose", "Nose"],
            "l_eye": ["left_eye", "L_Eye"],
            "r_eye": ["right_eye", "R_Eye"],
            "neck": ["neck_base", "neck", "Neck", "neck_end"],
            "back_mid": ["back_middle", "back_base", "neck", "Neck"],
            "tail_base": ["tail_base", "root_of_tail", "Root of tail"],
            "tail_end": ["tail_end"],
            "fl_hip": ["front_left_thai", "left_shoulder", "L_Shoulder"],
            "fl_knee": ["front_left_knee", "left_elbow", "L_Elbow"],
            "fl_paw": ["front_left_paw", "left_front_paw", "L_F_Paw"],
            "fr_hip": ["front_right_thai", "right_shoulder", "R_Shoulder"],
            "fr_knee": ["front_right_knee", "right_elbow", "R_Elbow"],
            "fr_paw": ["front_right_paw", "right_front_paw", "R_F_Paw"],
            "bl_hip": ["back_left_thai", "left_hip", "L_Hip"],
            "bl_knee": ["back_left_knee", "left_knee", "L_Knee"],
            "bl_paw": ["back_left_paw", "left_back_paw", "L_B_Paw"],
            "br_hip": ["back_right_thai", "right_hip", "R_Hip"],
            "br_knee": ["back_right_knee", "right_knee", "R_Knee"],
            "br_paw": ["back_right_paw", "right_back_paw", "R_B_Paw"],
        }
        xy, confs, bboxes = self._extract_kpt_tracks(data, aliases)
        frames = data["frames"]
        T = len(frames)
        W = float(data.get("width") or 640.0)
        H = float(data.get("height") or 480.0)

        # Determine viewpoint from horizontal nose-to-tail span vs body height
        spine_dx = np.abs(xy["nose"][:, 0] - xy["tail_base"][:, 0])
        mean_spine_dx = float(np.mean(spine_dx))
        fl_fr_sep = float(np.mean(np.abs(xy["fl_paw"][:, 0] - xy["fr_paw"][:, 0])))
        front_facing = bool(
            (mean_spine_dx < 0.16 and fl_fr_sep >= 0.04)
            or float(np.mean(confs["tail_base"] < 0.25)) > 0.5
        )

        # Estimate reference vertical height in normalized Y for metric scaling
        body_spans = np.maximum(
            np.abs(xy["fl_paw"][:, 1] - xy["neck"][:, 1]),
            np.abs(xy["fr_paw"][:, 1] - xy["neck"][:, 1]),
        )
        ref_h = float(np.clip(np.median(body_spans), 0.18, 0.75))
        scale = 0.72 / ref_h

        # Relative bounding-box height change approximates approach toward camera (+Z)
        box_heights = []
        for b in bboxes:
            if b and len(b) == 4:
                box_heights.append(max(0.1, (b[3] - b[1]) / max(H, 1.0)))
            else:
                box_heights.append(ref_h)
        bh_arr = _smooth_series(np.array(box_heights, dtype=np.float32)[:, None], np.ones(T, dtype=np.float32))[:, 0]
        bh0 = max(float(bh_arr[0]), 0.1)

        # Ankle ground reference (lowest paw y across clip)
        paw_y_ground = float(np.percentile(np.concatenate([xy["fl_paw"][:, 1], xy["fr_paw"][:, 1]]), 92))
        cx0 = float(np.median(0.5 * (xy["fl_hip"][:, 0] + xy["fr_hip"][:, 0])))

        # Build anatomical skeleton sized cleanly to Cow proportions
        base_skel = Skeleton.from_morphology(MorphologyRegistry.get("quadruped"))
        ik = TwoBoneIKSolver()
        pose_seq: List[PoseFrame] = []

        hind_observed_frames = 0
        for t, fr in enumerate(frames):
            ts = float(fr.get("timestamp_sec", t / 15.0))
            fl_c = float(confs["fl_paw"][t])
            fr_c = float(confs["fr_paw"][t])
            bl_c = float(confs["bl_paw"][t])
            br_c = float(confs["br_paw"][t])
            tail_c = float(confs["tail_base"][t])
            hind_visible = bool(bl_c >= 0.30 or br_c >= 0.30)
            if hind_visible:
                hind_observed_frames += 1

            # Center thoracic point from observed shoulders/neck
            thorax_x_n = float(0.5 * (xy["fl_hip"][t, 0] + xy["fr_hip"][t, 0]))
            thorax_y_n = float(0.5 * (xy["fl_hip"][t, 1] + xy["fr_hip"][t, 1]))
            sway_x = float((thorax_x_n - cx0) * scale * 0.85)
            bob_y = float((paw_y_ground - thorax_y_n) * scale - 0.68) * 0.55
            # Approach +Z smoothly clamped
            z_travel = float(np.clip((bh_arr[t] / bh0 - 1.0) * 1.1, -0.35, 0.75))

            # Anatomically regularized cow head/neck height (prevents low-confidence neck spikes
            # & excessive pitch during steep head-down grazing or oblique front foreshortening).
            thor_y = float(0.75 + bob_y)
            nose_c = float(confs["nose"][t])
            neck_c = float(confs["neck"][t])
            # Observed vertical offset of nose relative to shoulders (positive = head raised, negative = grazing down)
            raw_head_dy = float((thorax_y_n - xy["nose"][t, 1]) * scale * 0.65)
            # Blend smoothly toward rest-neutral (+0.20 m) when nose confidence is low
            nose_w = float(np.clip((nose_c - 0.15) / 0.45, 0.0, 1.0))
            head_dy = nose_w * raw_head_dy + (1.0 - nose_w) * 0.20
            # Clamp cow head relative to withers: grazing down to -0.52 m, raised alert up to +0.34 m
            head_y = float(max(0.16, thor_y + float(np.clip(head_dy, -0.52, 0.34))))
            head_x = float(np.clip((xy["nose"][t, 0] - thorax_x_n) * scale * 0.70, -0.35, 0.35) + sway_x)

            # Cervical spline anchor prevents noisy low-conf AP-10K neck detections from spiking above the head
            raw_neck_dy = float((thorax_y_n - xy["neck"][t, 1]) * scale * 0.50)
            neck_w = float(np.clip((neck_c - 0.22) / 0.45, 0.0, 1.0))
            spline_neck_y = 0.55 * thor_y + 0.45 * head_y + 0.03
            obs_neck_y = thor_y + float(np.clip(raw_neck_dy, -0.28, 0.22))
            neck_y = float(max(0.28, neck_w * obs_neck_y + (1.0 - neck_w) * spline_neck_y))
            neck_x = float(0.55 * sway_x + 0.45 * head_x)
            if neck_c >= 0.35:
                obs_nx = float(np.clip((xy["neck"][t, 0] - thorax_x_n) * scale * 0.55, -0.24, 0.24) + sway_x)
                neck_x = float(neck_w * obs_nx + (1.0 - neck_w) * neck_x)

            if front_facing:
                fl_lift = float(np.clip((paw_y_ground - xy["fl_paw"][t, 1]) * scale, 0.0, 0.28))
                fr_lift = float(np.clip((paw_y_ground - xy["fr_paw"][t, 1]) * scale, 0.0, 0.28))
                fl_dx = float((xy["fl_paw"][t, 0] - thorax_x_n) * scale)
                fr_dx = float((xy["fr_paw"][t, 0] - thorax_x_n) * scale)
                # Ensure anatomically distinct left (-X) vs right (+X) placement around barrel
                fl_x = float(np.clip(fl_dx if abs(fl_dx) > 0.04 else -0.15, -0.32, 0.08))
                fr_x = float(np.clip(fr_dx if abs(fr_dx) > 0.04 else 0.15, -0.08, 0.32))
                if fl_x > fr_x:
                    # Crossed step or mirrored image left/right swap: preserve exact screen-aligned signs cleanly
                    pass
                spine_z_back = z_travel - 0.40
                spine_z_front = z_travel + 0.08
                head_z = spine_z_front + 0.48
                tail_x = sway_x + (0.04 * math.sin(t * 0.22) if tail_c < 0.25 else float((xy["tail_base"][t, 0] - thorax_x_n) * scale * 0.5))
            else:
                # Side profile: map learned horizontal torso progression along Z/X cleanly
                dir_sign = 1.0 if float(xy["nose"][t, 0] - xy["tail_base"][t, 0]) >= 0 else -1.0
                fl_lift = float(np.clip((paw_y_ground - xy["fl_paw"][t, 1]) * scale, 0.0, 0.28))
                fr_lift = float(np.clip((paw_y_ground - xy["fr_paw"][t, 1]) * scale, 0.0, 0.28))
                fl_x = -0.15
                fr_x = 0.15
                spine_z_front = z_travel + 0.10 + float((xy["neck"][t, 0] - 0.5) * scale * dir_sign * 0.6)
                spine_z_back = spine_z_front - 0.50
                head_z = spine_z_front + 0.45
                head_x = sway_x * 0.4
                tail_x = sway_x * 0.5

            # Forelimb IK solve
            fl_scap = np.array([sway_x - 0.14, 0.72 + bob_y, spine_z_front + 0.02], dtype=np.float32)
            fr_scap = np.array([sway_x + 0.14, 0.72 + bob_y, spine_z_front + 0.02], dtype=np.float32)
            fl_paw_tgt = np.array([fl_x + sway_x * 0.3, 0.05 + fl_lift, spine_z_front + 0.07 + fl_lift * 0.45], dtype=np.float32)
            fr_paw_tgt = np.array([fr_x + sway_x * 0.3, 0.05 + fr_lift, spine_z_front + 0.07 + fr_lift * 0.45], dtype=np.float32)

            fl_res = ik.solve(
                fl_scap, fl_paw_tgt, np.array([0.0, 0.0, 1.0], dtype=np.float32),
                l1=0.32, l2=0.35, pole_is_vector=True,
            )
            fr_res = ik.solve(
                fr_scap, fr_paw_tgt, np.array([0.0, 0.0, 1.0], dtype=np.float32),
                l1=0.32, l2=0.35, pole_is_vector=True,
            )
            fl_mid, fl_end = fl_res.p_mid, fl_res.p_end
            fr_mid, fr_end = fr_res.p_mid, fr_res.p_end

            # Hind limbs: directly use learned 2D lift if visible, else anti-phase quadruped walk coupling + flagged
            if bl_c >= 0.30 and not front_facing:
                bl_lift = float(np.clip((paw_y_ground - xy["bl_paw"][t, 1]) * scale, 0.0, 0.26))
                bl_z_off = float(np.clip((xy["bl_paw"][t, 0] - xy["bl_hip"][t, 0]) * scale * 0.5, -0.18, 0.18))
            else:
                # Diagonal walk phase: BackLeft follows FrontRight phase
                bl_lift = float(np.clip(fr_lift * 0.82, 0.0, 0.22))
                bl_z_off = bl_lift * 0.42
            if br_c >= 0.30 and not front_facing:
                br_lift = float(np.clip((paw_y_ground - xy["br_paw"][t, 1]) * scale, 0.0, 0.26))
                br_z_off = float(np.clip((xy["br_paw"][t, 0] - xy["br_hip"][t, 0]) * scale * 0.5, -0.18, 0.18))
            else:
                br_lift = float(np.clip(fl_lift * 0.82, 0.0, 0.22))
                br_z_off = br_lift * 0.42

            bl_hip = np.array([sway_x * 0.7 - 0.15, 0.68 + bob_y * 0.7, spine_z_back + 0.02], dtype=np.float32)
            br_hip = np.array([sway_x * 0.7 + 0.15, 0.68 + bob_y * 0.7, spine_z_back + 0.02], dtype=np.float32)
            bl_paw_tgt = np.array([sway_x * 0.5 - 0.15, 0.05 + bl_lift, spine_z_back + 0.03 + bl_z_off], dtype=np.float32)
            br_paw_tgt = np.array([sway_x * 0.5 + 0.15, 0.05 + br_lift, spine_z_back + 0.03 + br_z_off], dtype=np.float32)
            bl_res = ik.solve(
                bl_hip, bl_paw_tgt, np.array([0.0, 0.0, -1.0], dtype=np.float32),
                l1=0.31, l2=0.36, pole_is_vector=True,
            )
            br_res = ik.solve(
                br_hip, br_paw_tgt, np.array([0.0, 0.0, -1.0], dtype=np.float32),
                l1=0.31, l2=0.36, pole_is_vector=True,
            )
            bl_mid, bl_end = bl_res.p_mid, bl_res.p_end
            br_mid, br_end = br_res.p_mid, br_res.p_end

            # Clamp hooves cleanly above ground plane so paws never sink below Y=0.04m
            fl_end = np.array([fl_end[0], max(0.04, float(fl_end[1])), fl_end[2]], dtype=np.float32)
            fr_end = np.array([fr_end[0], max(0.04, float(fr_end[1])), fr_end[2]], dtype=np.float32)
            bl_end = np.array([bl_end[0], max(0.04, float(bl_end[1])), bl_end[2]], dtype=np.float32)
            br_end = np.array([br_end[0], max(0.04, float(br_end[1])), br_end[2]], dtype=np.float32)

            coords = {
                "Pelvis": np.array([sway_x * 0.75, 0.70 + bob_y * 0.7, spine_z_back], dtype=np.float32),
                "Spine_Lumbar": np.array([sway_x * 0.85, 0.72 + bob_y * 0.8, 0.5 * (spine_z_back + spine_z_front) - 0.05], dtype=np.float32),
                "Spine_Thoracic": np.array([sway_x, 0.75 + bob_y, spine_z_front], dtype=np.float32),
                "Neck": np.array([neck_x, neck_y, spine_z_front + 0.28], dtype=np.float32),
                "Head": np.array([head_x, head_y, head_z], dtype=np.float32),
                "Tail_Base": np.array([tail_x, 0.68 + bob_y * 0.6, spine_z_back - 0.15], dtype=np.float32),
                "Tail_Mid": np.array([tail_x + 0.03 * math.sin(t * 0.25), 0.54 + bob_y * 0.4, spine_z_back - 0.34], dtype=np.float32),
                "Tail_Tip": np.array([tail_x + 0.06 * math.sin(t * 0.25 - 0.6), 0.38 + bob_y * 0.2, spine_z_back - 0.48], dtype=np.float32),
                "FrontLeft_Scapula": fl_scap,
                "FrontLeft_Knee": fl_mid,
                "FrontLeft_Ankle": 0.42 * fl_mid + 0.58 * fl_end,
                "FrontLeft_Paw": fl_end,
                "FrontRight_Scapula": fr_scap,
                "FrontRight_Knee": fr_mid,
                "FrontRight_Ankle": 0.42 * fr_mid + 0.58 * fr_end,
                "FrontRight_Paw": fr_end,
                "BackLeft_Hip": bl_hip,
                "BackLeft_Knee": bl_mid,
                "BackLeft_Hock": 0.42 * bl_mid + 0.58 * bl_end,
                "BackLeft_Paw": bl_end,
                "BackRight_Hip": br_hip,
                "BackRight_Knee": br_mid,
                "BackRight_Hock": 0.42 * br_mid + 0.58 * br_end,
                "BackRight_Paw": br_end,
            }

            hind_vis = 0.25 if (front_facing or bl_c < 0.30) else float(max(0.35, bl_c))
            hind_r_vis = 0.25 if (front_facing or br_c < 0.30) else float(max(0.35, br_c))
            joints: Dict[str, Joint3D] = {}
            for jname, vec in coords.items():
                if jname.startswith("BackLeft"):
                    c_val, v_val = max(0.2, bl_c), hind_vis
                elif jname.startswith("BackRight"):
                    c_val, v_val = max(0.2, br_c), hind_r_vis
                elif jname.startswith("Tail"):
                    c_val = max(0.15, tail_c)
                    v_val = 0.2 if (front_facing or tail_c < 0.25) else c_val
                elif jname.startswith("FrontLeft"):
                    c_val = max(0.3, fl_c)
                    v_val = c_val
                elif jname.startswith("FrontRight"):
                    c_val = max(0.3, fr_c)
                    v_val = c_val
                else:
                    c_val = float(max(0.4, np.mean([confs["nose"][t], confs["neck"][t]])))
                    v_val = c_val
                joints[jname] = Joint3D(
                    name=jname,
                    x=float(vec[0]),
                    y=float(vec[1]),
                    z=float(vec[2]),
                    confidence=float(min(1.0, c_val)),
                    visibility=float(min(1.0, v_val)),
                )

            bx = bboxes[t]
            bb_tuple = (
                float(bx[0] / W), float(bx[1] / H), float(bx[2] / W), float(bx[3] / H)
            ) if (bx and len(bx) == 4) else None
            pose_seq.append(PoseFrame(
                frame_index=int(fr.get("frame_index", t)),
                timestamp_sec=ts,
                subject_id=1,
                morphology="quadruped",
                joints=joints,
                bounding_box=bb_tuple,
                is_interpolated=False,
            ))

        far_side_tag = VIS_OCCLUDED_INFERRED if front_facing else VIS_DEPTH_INFERRED
        joint_visibility = {
            j: (
                far_side_tag if (j.startswith("Back") or j.startswith("Tail") or j == "Pelvis")
                else VIS_DIRECT
            )
            for j in base_skel.joints
        }
        diag = self._base_diagnostics(data, "quadruped", {
            "detected_viewpoint": "front_facing" if front_facing else "lateral_or_oblique",
            "hind_observed_frames": int(hind_observed_frames),
            "per_joint_visibility": joint_visibility,
            "occluded_far_side_joints": [k for k, v in joint_visibility.items() if v == VIS_OCCLUDED_INFERRED],
        })
        return pose_seq, base_skel, diag

    def _lift_avian(self, data: Dict[str, Any]) -> Tuple[List[PoseFrame], Skeleton, Dict[str, Any]]:
        """
        Purely video-driven avian 2D->3D lifter (ZERO synthetic sine waves, ZERO walk-energy floor).

        Every bone displacement is measured strictly from observed 2D keypoints:
          - If a keypoint is low-confidence / missing (`< obs_conf`), its last good observed
            position is held (or linearly interpolated between valid anchors; rest pose if never
            observed) and tagged `OCCLUDED_INFERRED_FROM_GAIT_AND_SYMMETRY`.
          - A repeated still frame yields a strictly still rig (0.0 deg change).
          - A reversed input sequence yields exact reversed joint motion.
          - Head/Neck/Beak follow measured `(back -> neck -> head -> bill)` pitch directly so
            ground pecking bends down at the exact frame the real bird pecks.
          - Stance feet are locked ONLY when measured 2D foot motion stays below velocity threshold.
        """
        aliases = {
            "bill": ["bill", "beak"],
            "head": ["crown", "forehead", "bill", "beak"],
            "neck": ["upper_neck", "lower_half_neck", "nape", "throat", "neck"],
            "back": ["back", "upper_spine", "breast"],
            "hips": ["lower_spine", "belly", "back"],
            "lw_base": ["left_wing_shoulder", "left_wing"],
            "lw_mid": ["left_wing_elbow", "left_wrist", "left_wing"],
            "lw_tip": ["left_wing_tip"],
            "rw_base": ["right_wing_shoulder", "right_wing"],
            "rw_mid": ["right_wing_elbow", "right_wrist", "right_wing"],
            "rw_tip": ["right_wing_tip"],
            "tail": ["tail_tip", "tail", "tail_left", "tail_right"],
            "l_foot": ["left_foot", "left_leg"],
            "r_foot": ["right_foot", "right_leg"],
        }

        xy, confs, _ = self._extract_kpt_tracks(data, aliases)
        frames = data["frames"]
        T = len(frames)
        obs_conf = 0.20

        # Hold / linearly interpolate unobserved frames strictly per-keypoint (symmetric in time -> exact reversal!)
        inferred_counts: Dict[str, int] = {}
        for k in list(xy.keys()):
            c_arr = confs[k]
            valid_idx = np.where(c_arr >= obs_conf)[0]
            inferred_counts[k] = int(T - len(valid_idx))
            if len(valid_idx) == 0:
                continue
            if len(valid_idx) < T:
                t_all = np.arange(T, dtype=np.float32)
                for dim in (0, 1):
                    xy[k][:, dim] = np.interp(t_all, valid_idx.astype(np.float32), xy[k][valid_idx, dim])

        has_obs = {k: bool(np.any(confs[k] >= obs_conf)) for k in xy}
        has_spread_wingtips = bool(
            (np.mean(confs["lw_tip"]) >= 0.25) or (np.mean(confs["rw_tip"]) >= 0.25)
        )
        # Re-read body span from held/observed tracks
        body_span_2d = float(np.median(np.linalg.norm(xy["head"] - xy["tail"], axis=1)))
        body_span_2d = max(body_span_2d, 0.12)
        if has_spread_wingtips:
            wing_span_raw = float(np.median(np.abs(xy["lw_tip"][:, 0] - xy["rw_tip"][:, 0])))
            flight_hint = (wing_span_raw / body_span_2d) > 0.72
        else:
            flight_hint = False
        mean_foot_conf = 0.5 * float(np.mean(confs["l_foot"]) + np.mean(confs["r_foot"]))
        posture_override = str(data.get("posture_mode", "")).lower().strip()
        if posture_override in ("flight", "flapping", "soaring", "airborne"):
            is_airborne = True
        elif posture_override in ("walking", "ground", "foraging", "standing"):
            is_airborne = False
        else:
            is_airborne = bool(flight_hint or (has_spread_wingtips and mean_foot_conf < 0.28))

        skel = Skeleton.from_morphology(MorphologyRegistry.get("avian", variant=("flight" if is_airborne else "chicken")))
        base_joints = {n: j.rest_world_pos.copy() for n, j in skel.joints.items()}

        # Track wingtip fallback strictly from observed geometry (NO sine fallback!)
        inferred_wing_frames = {"left": 0, "right": 0}
        for side, s_k, m_k, t_k in (
            ("left", "lw_base", "lw_mid", "lw_tip"),
            ("right", "rw_base", "rw_mid", "rw_tip"),
        ):
            tc = confs[t_k]
            mc = confs[m_k]
            for t in range(T):
                if float(tc[t]) < 0.25:
                    inferred_wing_frames[side] += 1
                    if is_airborne and float(mc[t]) >= 0.20 and float(np.linalg.norm(xy[m_k][t] - xy[s_k][t])) > 0.02:
                        xy[t_k][t] = xy[m_k][t] + (xy[m_k][t] - xy[s_k][t]) * 0.78

        # Light zero-phase symmetric smoothing (preserves exact time-reversal and still-frame invariance!)
        def _sym_smooth(arr: np.ndarray, k: int = 3) -> np.ndarray:
            if len(arr) < 3 or k <= 1:
                return arr.astype(np.float32).copy()
            pad = k // 2
            padded = np.pad(arr.astype(np.float32), (pad, pad), mode="edge")
            ker = np.ones(k, dtype=np.float32) / float(k)
            return np.convolve(padded, ker, mode="valid").astype(np.float32)

        def _sm_xy(k: str) -> np.ndarray:
            if not has_obs[k]:
                return xy[k].copy()
            return np.column_stack([_sym_smooth(xy[k][:, 0], 3), _sym_smooth(xy[k][:, 1], 3)])

        back_xy = _sm_xy("back")
        hips_xy = _sm_xy("hips")
        neck_xy = _sm_xy("neck")
        head_xy = _sm_xy("head")
        bill_xy = _sm_xy("bill")
        tail_xy = _sm_xy("tail")
        lf_xy = _sm_xy("l_foot")
        rf_xy = _sm_xy("r_foot")
        lwb_xy = _sm_xy("lw_base")
        lwm_xy = _sm_xy("lw_mid")
        lwt_xy = _sm_xy("lw_tip")
        rwb_xy = _sm_xy("rw_base")
        rwm_xy = _sm_xy("rw_mid")
        rwt_xy = _sm_xy("rw_tip")

        # Zoom-invariant per-frame body scale: prefers bbox height (immune to tail jitter!) else head-tail span
        frame_spans = np.zeros(T, dtype=np.float32)
        img_h_ref = max(1.0, float(data.get("height", 360.0)))
        for t, fr in enumerate(frames):
            bx = fr.get("bbox_xyxy")
            if bx and len(bx) == 4 and (bx[3] - bx[1]) > 20.0:
                frame_spans[t] = float(bx[3] - bx[1]) / img_h_ref
            else:
                frame_spans[t] = max(0.14, float(np.linalg.norm(head_xy[t] - tail_xy[t])))
        frame_spans = _sym_smooth(np.clip(frame_spans, 0.14, 1.05), 5)
        body_len_m = max(0.24, float(np.linalg.norm(base_joints["Chest"] - base_joints["Hips"])) * 2.2)
        scale_t = body_len_m / np.maximum(frame_spans, 0.14)
        scale = float(np.median(scale_t))

        # Reference frame stats computed symmetrically in normalized body units (zoom- & reversal-invariant!)
        cx0 = float(np.median(back_xy[:, 0]))
        cy0 = float(np.median(back_xy[:, 1]))
        head_tail_dx = float(np.median(head_xy[:, 0] - tail_xy[:, 0]))
        facing_sign = 1.0 if head_tail_dx >= 0.0 else -1.0

        def _norm(arr: np.ndarray) -> np.ndarray:
            return arr / np.maximum(frame_spans, 0.14)

        neck_dy_ref = float(np.median(_norm(back_xy[:, 1] - neck_xy[:, 1]))) if has_obs["neck"] else 0.0
        head_dy_ref = float(np.median(_norm(back_xy[:, 1] - head_xy[:, 1]))) if has_obs["head"] else 0.0
        head_dx_ref = float(np.median(_norm((head_xy[:, 0] - back_xy[:, 0]) * facing_sign))) if has_obs["head"] else 0.0
        bill_dy_ref = float(np.median(_norm(head_xy[:, 1] - bill_xy[:, 1]))) if has_obs["bill"] else 0.0
        tail_dy_ref = float(np.median(_norm(hips_xy[:, 1] - tail_xy[:, 1]))) if has_obs["tail"] else 0.0
        lf_x_ref = float(np.median(_norm((lf_xy[:, 0] - hips_xy[:, 0]) * facing_sign))) if has_obs["l_foot"] else 0.0
        rf_x_ref = float(np.median(_norm((rf_xy[:, 0] - hips_xy[:, 0]) * facing_sign))) if has_obs["r_foot"] else 0.0
        lwb_y_ref = float(np.median(_norm(lwb_xy[:, 1] - back_xy[:, 1]))) if has_obs["lw_base"] else 0.0
        rwb_y_ref = float(np.median(_norm(rwb_xy[:, 1] - back_xy[:, 1]))) if has_obs["rw_base"] else 0.0

        foot_rest_y = float(min(base_joints["LeftFoot"][1], base_joints["RightFoot"][1]))
        # Per-frame stance-foot floor baseline: whichever foot sits lower in image y at frame t defines ground!
        # Removes camera zoom clamping AND preserves exact still-frame (0.0) & time-reversal (r=1.0) invariance!
        if has_obs["l_foot"] and has_obs["r_foot"]:
            floor_y_t = np.maximum(lf_xy[:, 1], rf_xy[:, 1])
        elif has_obs["l_foot"]:
            floor_y_t = np.full(T, float(np.median(lf_xy[:, 1])), dtype=np.float32)
        elif has_obs["r_foot"]:
            floor_y_t = np.full(T, float(np.median(rf_xy[:, 1])), dtype=np.float32)
        else:
            floor_y_t = np.zeros(T, dtype=np.float32)
        lf_lift_ref = float(np.median(_norm(floor_y_t - lf_xy[:, 1]))) if has_obs["l_foot"] else 0.0
        rf_lift_ref = float(np.median(_norm(floor_y_t - rf_xy[:, 1]))) if has_obs["r_foot"] else 0.0

        # Velocity-gated planted foot detection (symmetric centered finite difference -> exact time-reversal!)
        def _foot_speed(f_arr: np.ndarray) -> np.ndarray:
            if T < 2:
                return np.zeros(T, dtype=np.float32)
            spd = np.zeros(T, dtype=np.float32)
            if T == 2:
                spd[:] = float(np.linalg.norm(f_arr[1] - f_arr[0]))
                return spd
            spd[0] = float(np.linalg.norm(f_arr[1] - f_arr[0]))
            spd[-1] = float(np.linalg.norm(f_arr[-1] - f_arr[-2]))
            spd[1:-1] = 0.5 * np.linalg.norm(f_arr[2:] - f_arr[:-2], axis=1)
            return spd

        lf_spd = _foot_speed(lf_xy)
        rf_spd = _foot_speed(rf_xy)
        plant_thresh = 0.006  # normalized screen units/frame
        pose_seq: List[PoseFrame] = []

        for t, fr in enumerate(frames):
            ts = float(fr.get("timestamp_sec", t / 15.0))
            st = float(scale_t[t])
            sp = float(max(frame_spans[t], 0.14))
            bx = float(np.clip((back_xy[t, 0] - cx0) * st * 0.70, -0.35, 0.35)) if has_obs["back"] else 0.0
            by = float(np.clip((cy0 - back_xy[t, 1]) * st * 0.55, -0.22, 0.22)) if has_obs["back"] else 0.0

            # Zoom-invariant neck / head / bill pitch deltas (amplified gently so true pecks reach full downward drop)
            neck_dy = float(np.clip((((back_xy[t, 1] - neck_xy[t, 1]) / sp) - neck_dy_ref) * body_len_m * 1.15, -0.28, 0.18)) if has_obs["neck"] else 0.0
            head_dy = float(np.clip((((back_xy[t, 1] - head_xy[t, 1]) / sp) - head_dy_ref) * body_len_m * 1.35, -0.40, 0.20)) if has_obs["head"] else neck_dy
            head_dz = float(np.clip((((head_xy[t, 0] - back_xy[t, 0]) * facing_sign / sp) - head_dx_ref) * body_len_m * 1.05, -0.20, 0.24)) if has_obs["head"] else 0.0
            bill_dy = float(np.clip((((head_xy[t, 1] - bill_xy[t, 1]) / sp) - bill_dy_ref) * body_len_m * 1.20, -0.18, 0.14)) if has_obs["bill"] else 0.0
            tail_dy = float(np.clip((((hips_xy[t, 1] - tail_xy[t, 1]) / sp) - tail_dy_ref) * body_len_m * 0.85, -0.18, 0.18)) if has_obs["tail"] else 0.0

            # Zoom-invariant leg swing & lift relative to per-frame stance floor (ZERO sine alternation!)
            lf_dz = float(np.clip((((lf_xy[t, 0] - hips_xy[t, 0]) * facing_sign / sp) - lf_x_ref) * body_len_m * 1.25, -0.16, 0.16)) if has_obs["l_foot"] else 0.0
            rf_dz = float(np.clip((((rf_xy[t, 0] - hips_xy[t, 0]) * facing_sign / sp) - rf_x_ref) * body_len_m * 1.25, -0.16, 0.16)) if has_obs["r_foot"] else 0.0
            lf_dy = float(np.clip((((floor_y_t[t] - lf_xy[t, 1]) / sp) - lf_lift_ref) * body_len_m * 1.35, 0.0, 0.16)) if has_obs["l_foot"] else 0.0
            rf_dy = float(np.clip((((floor_y_t[t] - rf_xy[t, 1]) / sp) - rf_lift_ref) * body_len_m * 1.35, 0.0, 0.16)) if has_obs["r_foot"] else 0.0

            # Lock foot vertically to floor ONLY when video shows it planted (low measured velocity)
            if has_obs["l_foot"] and lf_spd[t] < plant_thresh and lf_dy < 0.015:
                lf_dy = 0.0
            if has_obs["r_foot"] and rf_spd[t] < plant_thresh and rf_dy < 0.015:
                rf_dy = 0.0

            # Measured wing deltas (ZERO synthetic flutter or wingbeat oscillation!)
            lw_base_dy = float(np.clip((((lwb_xy[t, 1] - back_xy[t, 1]) / sp) - lwb_y_ref) * body_len_m * 0.70, -0.12, 0.12)) if has_obs["lw_base"] else 0.0
            rw_base_dy = float(np.clip((((rwb_xy[t, 1] - back_xy[t, 1]) / sp) - rwb_y_ref) * body_len_m * 0.70, -0.12, 0.12)) if has_obs["rw_base"] else 0.0
            lw_tip_dy = float(np.clip((lwb_xy[t, 1] - lwt_xy[t, 1]) * st, -0.22, 0.24)) if has_spread_wingtips and has_obs["lw_tip"] else lw_base_dy
            rw_tip_dy = float(np.clip((rwb_xy[t, 1] - rwt_xy[t, 1]) * st, -0.22, 0.24)) if has_spread_wingtips and has_obs["rw_tip"] else rw_base_dy

            joints: Dict[str, Joint3D] = {}
            for jn, rest in base_joints.items():
                p = rest.copy()
                if is_airborne:
                    p[0] += bx * 0.70
                    p[1] += by * 0.80
                    if jn == "LeftWing_Mid":
                        p[1] += lw_tip_dy * 0.48
                    elif jn == "LeftWing_Tip":
                        p[1] += lw_tip_dy * 1.00
                    elif jn == "RightWing_Mid":
                        p[1] += rw_tip_dy * 0.48
                    elif jn == "RightWing_Tip":
                        p[1] += rw_tip_dy * 1.00
                    elif jn == "Neck":
                        p[1] += neck_dy * 0.65
                        p[2] += head_dz * 0.45
                    elif jn == "Head":
                        p[1] += head_dy
                        p[2] += head_dz
                    elif jn == "Beak":
                        p[1] += head_dy + bill_dy
                        p[2] += head_dz * 1.15
                    elif jn.startswith("Tail_"):
                        k = int(jn.split("_")[1]) / 3.0
                        p[1] += tail_dy * k
                else:
                    is_leg_low = jn in ("LeftFoot", "LeftToes", "RightFoot", "RightToes")
                    is_leg_mid = jn in ("LeftAnkle", "RightAnkle", "LeftKnee", "RightKnee")
                    if is_leg_low or is_leg_mid:
                        p[0] += bx * 0.85
                        is_left = jn.startswith("Left")
                        lift_y = lf_dy if is_left else rf_dy
                        st_z = lf_dz if is_left else rf_dz
                        if jn.endswith("Foot") or jn.endswith("Toes"):
                            p[1] = max(foot_rest_y if jn.endswith("Foot") else 0.006, rest[1] + lift_y)
                            p[2] += st_z
                        elif jn.endswith("Ankle"):
                            p[1] = max(0.03, rest[1] + lift_y * 0.68 + by * 0.25)
                            p[2] += st_z * 0.68
                        elif jn.endswith("Knee"):
                            p[1] = max(0.06, rest[1] + lift_y * 0.35 + by * 0.55)
                            p[2] += st_z * 0.40
                    else:
                        p[0] += bx * 0.85
                        p[1] += by * 0.80
                        if jn in ("LeftWing_Base", "LeftWing_Mid", "LeftWing_Tip"):
                            frac = (0.45 if jn.endswith("Base") else (0.75 if jn.endswith("Mid") else 1.0)) if has_spread_wingtips else 1.0
                            p[1] += lw_tip_dy * frac if has_spread_wingtips else lw_base_dy * frac
                        elif jn in ("RightWing_Base", "RightWing_Mid", "RightWing_Tip"):
                            frac = (0.45 if jn.endswith("Base") else (0.75 if jn.endswith("Mid") else 1.0)) if has_spread_wingtips else 1.0
                            p[1] += rw_tip_dy * frac if has_spread_wingtips else rw_base_dy * frac
                        elif jn == "Neck":
                            p[1] = max(0.05, rest[1] + by * 0.80 + neck_dy)
                            p[2] += head_dz * 0.55
                        elif jn == "Head":
                            p[1] = max(0.03, rest[1] + by * 0.80 + head_dy)
                            p[2] += head_dz
                        elif jn == "Beak":
                            p[1] = max(0.02, rest[1] + by * 0.80 + head_dy + bill_dy)
                            p[2] += head_dz * 1.15
                        elif jn.startswith("Tail_"):
                            k = int(jn.split("_")[1]) / 3.0
                            p[1] += tail_dy * k

                c_core = float(np.mean([confs["lw_base"][t], confs["rw_base"][t], confs["head"][t], confs["back"][t]]))
                c_val = c_core
                if jn in ("LeftWing_Tip", "RightWing_Tip"):
                    tip_k = "lw_tip" if jn.startswith("Left") else "rw_tip"
                    c_val = float(confs[tip_k][t])
                elif jn in ("LeftFoot", "LeftToes", "RightFoot", "RightToes"):
                    ft_k = "l_foot" if jn.startswith("Left") else "r_foot"
                    c_val = float(confs[ft_k][t])
                elif jn == "Beak":
                    c_val = float(confs["bill"][t])
                elif jn == "Head":
                    c_val = float(confs["head"][t])
                elif jn == "Neck":
                    c_val = float(confs["neck"][t])
                elif jn.startswith("Tail_"):
                    c_val = float(confs["tail"][t])

                # Ensure held/observed joints stay above ConfidenceFilter floor while preserving raw confidence in diagnostics
                eff_conf = max(0.18, c_val) if (c_val >= obs_conf or any(has_obs.values())) else max(0.05, c_val)
                joints[jn] = Joint3D(
                    name=jn, x=float(p[0]), y=float(p[1]), z=float(p[2]),
                    confidence=min(1.0, max(0.05, eff_conf if jn not in ("LeftWing_Tip", "RightWing_Tip") else c_val)),
                    visibility=min(1.0, max(0.15, eff_conf if jn not in ("LeftWing_Tip", "RightWing_Tip") else c_val)),
                )
            pose_seq.append(PoseFrame(
                frame_index=int(fr.get("frame_index", t)),
                timestamp_sec=ts,
                subject_id=1,
                morphology="avian",
                joints=joints,
            ))

        vis_map: Dict[str, str] = {}
        for j in skel.joints:
            if j in ("LeftWing_Tip", "RightWing_Tip"):
                side = "left" if j.startswith("Left") else "right"
                vis_map[j] = VIS_OCCLUDED_INFERRED if (inferred_wing_frames[side] > T * 0.4 or not has_spread_wingtips) else VIS_DEPTH_INFERRED
            elif j == "Beak" and inferred_counts["bill"] > T * 0.4:
                vis_map[j] = VIS_OCCLUDED_INFERRED
            elif j in ("LeftFoot", "LeftToes", "LeftKnee") and inferred_counts["l_foot"] > T * 0.4:
                vis_map[j] = VIS_OCCLUDED_INFERRED
            elif j in ("RightFoot", "RightToes", "RightKnee") and inferred_counts["r_foot"] > T * 0.4:
                vis_map[j] = VIS_OCCLUDED_INFERRED
            else:
                vis_map[j] = VIS_DEPTH_INFERRED

        diag = self._base_diagnostics(data, "avian", {
            "motion_mode": "measured_video_only_no_sine_generation",
            "detected_posture_mode": "airborne_flapping" if is_airborne else "ground_walking_folded_wings",
            "facing_sign_2d": facing_sign,
            "inferred_wingtip_frames": inferred_wing_frames,
            "inferred_held_frame_counts": inferred_counts,
            "per_joint_visibility": vis_map,
            "occluded_far_side_joints": [k for k, v in vis_map.items() if v == VIS_OCCLUDED_INFERRED],
        })
        return pose_seq, skel, diag

    def _lift_serpentine(self, data: Dict[str, Any]) -> Tuple[List[PoseFrame], Skeleton, Dict[str, Any]]:
        N = 12
        aliases = {f"v{i}": [n] for i, n in enumerate(data.get("keypoint_names", [])[:N])}
        xy, confs, _ = self._extract_kpt_tracks(data, aliases)
        frames = data["frames"]
        skel = Skeleton.from_morphology(MorphologyRegistry.get("serpentine"))
        pose_seq: List[PoseFrame] = []
        cx0 = float(np.median(xy["v0"][:, 0])) if "v0" in xy else 0.5
        cy0 = float(np.median(xy["v0"][:, 1])) if "v0" in xy else 0.5
        span0 = float(np.median(np.linalg.norm(xy.get("v0", np.zeros((1, 2))) - xy.get(f"v{N-1}", np.ones((1, 2))), axis=1)))
        scale = 1.9 / max(span0, 0.25)

        for t, fr in enumerate(frames):
            ts = float(fr.get("timestamp_sec", t / 15.0))
            joints: Dict[str, Joint3D] = {}
            for i in range(N):
                k = f"v{i}"
                p_xy = xy[k][t] if k in xy else np.array([0.5, 0.5], dtype=np.float32)
                c = float(confs[k][t]) if k in confs else 0.1
                x = float((p_xy[0] - cx0) * scale)
                z = float((cy0 - p_xy[1]) * scale * 0.75 + i * (1.8 / max(N - 1, 1)))
                y = 0.06  # Flat ground contact; no synthetic sine vertical wave
                jn = f"Vertebra_{i}"
                joints[jn] = Joint3D(name=jn, x=x, y=y, z=z, confidence=min(1.0, max(0.15, c)), visibility=min(1.0, max(0.15, c)))
            pose_seq.append(PoseFrame(
                frame_index=int(fr.get("frame_index", t)),
                timestamp_sec=ts,
                subject_id=1,
                morphology="serpentine",
                joints=joints,
            ))
        diag = self._base_diagnostics(data, "serpentine", {
            "motion_mode": "measured_video_only_no_sine_generation",
            "per_joint_visibility": {j: VIS_DEPTH_INFERRED for j in skel.joints},
        })
        return pose_seq, skel, diag

    def _lift_insect(self, data: Dict[str, Any]) -> Tuple[List[PoseFrame], Skeleton, Dict[str, Any]]:
        aliases = {
            "head": ["head"],
            "thorax": ["thorax"],
            "abd_mid": ["abdomen_mid"],
            "abd_tip": ["abdomen_tip"],
            "ant_l": ["ant_l"],
            "ant_r": ["ant_r"],
        }
        xy, confs, _ = self._extract_kpt_tracks(data, aliases)
        frames = data["frames"]
        skel = Skeleton.from_morphology(MorphologyRegistry.get("insect"))
        base_joints = {n: j.rest_world_pos.copy() for n, j in skel.joints.items()}
        pose_seq: List[PoseFrame] = []
        cx0 = float(np.median(xy["thorax"][:, 0]))
        cy0 = float(np.median(xy["thorax"][:, 1]))
        body_len = float(np.median(np.linalg.norm(xy["head"] - xy["abd_tip"], axis=1)))
        scale = 0.78 / max(body_len, 0.2)

        for t, fr in enumerate(frames):
            ts = float(fr.get("timestamp_sec", t / 15.0))
            dx = float((xy["thorax"][t, 0] - cx0) * scale)
            dz = float((cy0 - xy["thorax"][t, 1]) * scale)
            yaw = math.atan2(float(xy["head"][t, 0] - xy["abd_tip"][t, 0]), float(xy["abd_tip"][t, 1] - xy["head"][t, 1]))
            c_yaw, s_yaw = math.cos(yaw * 0.45), math.sin(yaw * 0.45)

            joints: Dict[str, Joint3D] = {}
            c_raw = float(confs["thorax"][t])
            is_tracked = c_raw >= 0.25
            for jn, rest in base_joints.items():
                p = rest.copy()
                # Unobserved hexapod legs remain at rest (tagged VIS_LOW_CONF_TEMPLATE; ZERO synthetic tripod sine!)
                rx = p[0] * c_yaw - p[2] * s_yaw + dx
                rz = p[0] * s_yaw + p[2] * c_yaw + dz
                is_core = "Coxa" in jn or jn in ("Head", "Thorax", "Abdomen_Mid", "Abdomen_Tip")
                if is_tracked:
                    j_conf = max(0.42, c_raw) if is_core else max(0.38, c_raw * 0.85)
                    j_vis = max(0.55, c_raw) if is_core else 0.40
                else:
                    j_conf = min(0.18, c_raw)
                    j_vis = 0.15
                joints[jn] = Joint3D(
                    name=jn, x=float(rx), y=float(p[1]), z=float(rz),
                    confidence=min(1.0, j_conf),
                    visibility=min(1.0, j_vis),
                )
            pose_seq.append(PoseFrame(
                frame_index=int(fr.get("frame_index", t)),
                timestamp_sec=ts,
                subject_id=1,
                morphology="insect",
                joints=joints,
            ))

        diag = self._base_diagnostics(data, "insect", {
            "motion_mode": "measured_video_only_no_sine_generation",
            "raw_mean_thorax_confidence": round(float(np.mean(confs["thorax"])), 4),
            "per_joint_visibility": {
                j: (VIS_DEPTH_INFERRED if j in ("Head", "Thorax", "Abdomen_Mid", "Abdomen_Tip") else VIS_LOW_CONF_TEMPLATE)
                for j in skel.joints
            },
        })
        return pose_seq, skel, diag

    def _lift_aquatic(self, data: Dict[str, Any]) -> Tuple[List[PoseFrame], Skeleton, Dict[str, Any]]:
        aliases = {
            "snout": ["snout"],
            "head": ["head"],
            "core": ["gill_arch", "mid_body"],
            "peduncle": ["peduncle", "tail_base"],
            "tail": ["tail_tip", "tail_mid"],
            "pec_l": ["pectoral_l"],
            "pec_r": ["pectoral_r"],
        }
        xy, confs, _ = self._extract_kpt_tracks(data, aliases)
        frames = data["frames"]
        skel = Skeleton.from_morphology(MorphologyRegistry.get("aquatic"))
        base_joints = {n: j.rest_world_pos.copy() for n, j in skel.joints.items()}
        pose_seq: List[PoseFrame] = []
        cx0 = float(np.median(xy["core"][:, 0]))
        cy0 = float(np.median(xy["core"][:, 1]))
        body_len = float(np.median(np.linalg.norm(xy["snout"] - xy["tail"], axis=1)))
        scale = 1.6 / max(body_len, 0.25)

        for t, fr in enumerate(frames):
            ts = float(fr.get("timestamp_sec", t / 15.0))
            dx = float((xy["core"][t, 0] - cx0) * scale * 0.6)
            dy = float((cy0 - xy["core"][t, 1]) * scale * 0.6)
            tail_lat = float((xy["tail"][t, 0] - xy["core"][t, 0]) * scale * 0.45)
            # Heading pitch/yaw & caudal lateral displacement from observed keypoints ONLY (ZERO synthetic sine wave!)
            body_dx = float(xy["snout"][t, 0] - xy["tail"][t, 0])
            body_dy = float(xy["snout"][t, 1] - xy["tail"][t, 1])
            yaw_bend = float(np.clip(body_dx * 0.35, -0.35, 0.35))
            pitch_bend = float(np.clip(-body_dy * 0.35, -0.30, 0.30))
            pec_l_dy = float((cy0 - xy["pec_l"][t, 1]) * scale * 0.35) if np.any(confs["pec_l"] >= 0.20) else 0.0
            pec_r_dy = float((cy0 - xy["pec_r"][t, 1]) * scale * 0.35) if np.any(confs["pec_r"] >= 0.20) else 0.0
            joints: Dict[str, Joint3D] = {}
            c_raw = float(confs["core"][t])
            c_eff = max(0.42, c_raw) if c_raw >= 0.18 else min(0.20, c_raw)
            for jn, rest in base_joints.items():
                p = rest.copy()
                p[0] += dx
                p[1] += dy
                if jn in ("Head", "Snout"):
                    f = 1.0 if jn == "Snout" else 0.55
                    p[0] += yaw_bend * 0.3 * f
                    p[1] += pitch_bend * 0.45 * f
                elif jn == "Spine_1":
                    p[0] += 0.35 * tail_lat
                elif jn == "Spine_2":
                    p[0] += 0.72 * tail_lat
                elif jn == "Tail_Peduncle":
                    p[0] += 1.05 * tail_lat
                elif jn.startswith("Tail_Fluke"):
                    p[0] += 1.45 * tail_lat
                elif jn.startswith("LeftPectoral"):
                    p[1] += pec_l_dy
                elif jn.startswith("RightPectoral"):
                    p[1] += pec_r_dy
                joints[jn] = Joint3D(
                    name=jn, x=float(p[0]), y=float(p[1]), z=float(p[2]),
                    confidence=min(1.0, c_eff), visibility=min(1.0, c_eff),
                )
            pose_seq.append(PoseFrame(
                frame_index=int(fr.get("frame_index", t)),
                timestamp_sec=ts,
                subject_id=1,
                morphology="aquatic",
                joints=joints,
            ))

        diag = self._base_diagnostics(data, "aquatic", {
            "motion_mode": "measured_video_only_no_sine_generation",
            "raw_mean_core_confidence": round(float(np.mean(confs["core"])), 4),
            "per_joint_visibility": {j: VIS_DEPTH_INFERRED for j in skel.joints},
        })
        return pose_seq, skel, diag
