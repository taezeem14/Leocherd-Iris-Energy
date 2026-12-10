"""
Humanoid anatomical mappings, virtual joint generation, and kinematic depth constraints.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from iris.pose.base import Joint3D, PoseFrame

# Standard 33 MediaPipe BlazePose landmark indices
BLAZEPOSE_KEYPOINTS = {
    0: "nose",
    1: "left_eye_inner",
    2: "left_eye",
    3: "left_eye_outer",
    4: "right_eye_inner",
    5: "right_eye",
    6: "right_eye_outer",
    7: "left_ear",
    8: "right_ear",
    9: "mouth_left",
    10: "mouth_right",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    17: "left_pinky",
    18: "right_pinky",
    19: "left_index",
    20: "right_index",
    21: "left_thumb",
    22: "right_thumb",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}

# Standard COCO 17 keypoint indices
COCO_KEYPOINTS = {
    0: "nose",
    1: "left_eye",
    2: "right_eye",
    3: "left_ear",
    4: "right_ear",
    5: "left_shoulder",
    6: "right_shoulder",
    7: "left_elbow",
    8: "right_elbow",
    9: "left_wrist",
    10: "right_wrist",
    11: "left_hip",
    12: "right_hip",
    13: "left_knee",
    14: "right_knee",
    15: "left_ankle",
    16: "right_ankle",
}

# Standard humanoid rig bone hierarchy (Mixamo / Blender convention)
HUMANOID_RIG_MAPPING = {
    "Hips": ("left_hip", "right_hip"),  # Midpoint
    "Spine": "virtual_spine",
    "Chest": ("left_shoulder", "right_shoulder"),  # Midpoint
    "Neck": "virtual_neck",
    "Head": "nose",
    "LeftShoulder": "left_shoulder",
    "LeftArm": "left_shoulder",
    "LeftForeArm": "left_elbow",
    "LeftHand": "left_wrist",
    "RightShoulder": "right_shoulder",
    "RightArm": "right_shoulder",
    "RightForeArm": "right_elbow",
    "RightHand": "right_wrist",
    "LeftUpLeg": "left_hip",
    "LeftLeg": "left_knee",
    "LeftFoot": "left_ankle",
    "RightUpLeg": "right_hip",
    "RightLeg": "right_knee",
    "RightFoot": "right_ankle",
}


class HumanPoseSynthesizer:
    """Derives standard articulated 3D humanoid skeleton joints from raw landmark detections."""

    @staticmethod
    def synthesize_rig_joints(raw_joints: Dict[str, Joint3D]) -> Dict[str, Joint3D]:
        """
        Calculates virtual anatomical centers (Hips root, Spine, Chest, Neck)
        and formats coordinate space with metric 3D convention.
        """
        rig: Dict[str, Joint3D] = {}

        def get_pos(name: str) -> np.ndarray:
            if name in raw_joints:
                return raw_joints[name].to_numpy()
            return np.zeros(3, dtype=np.float32)

        def get_conf(name: str) -> float:
            if name in raw_joints:
                return raw_joints[name].confidence
            return 0.5

        def get_screen(name: str) -> Optional[np.ndarray]:
            j = raw_joints.get(name)
            if j is not None and j.screen_x is not None and j.screen_y is not None:
                return np.array([j.screen_x, j.screen_y], dtype=np.float32)
            return None

        def make_joint(
            name: str,
            pos: np.ndarray,
            conf: float,
            screen: Optional[np.ndarray] = None,
            visibility: float = 1.0,
        ) -> Joint3D:
            return Joint3D(
                name=name,
                x=float(pos[0]),
                y=float(pos[1]),
                z=float(pos[2]),
                confidence=conf,
                visibility=visibility,
                screen_x=round(float(screen[0]), 5) if screen is not None else None,
                screen_y=round(float(screen[1]), 5) if screen is not None else None,
            )

        def mix_screen(a: Optional[np.ndarray], b: Optional[np.ndarray], wa: float = 0.5, wb: float = 0.5) -> Optional[np.ndarray]:
            if a is not None and b is not None:
                return a * wa + b * wb
            return a if a is not None else b

        # 1. Hips (Root) - midpoint between left and right hip
        lh_pos = get_pos("left_hip")
        rh_pos = get_pos("right_hip")
        hips_pos = (lh_pos + rh_pos) * 0.5
        hips_conf = min(get_conf("left_hip"), get_conf("right_hip"))
        lh_s, rh_s = get_screen("left_hip"), get_screen("right_hip")
        hips_s = mix_screen(lh_s, rh_s, 0.5, 0.5)
        rig["Hips"] = make_joint("Hips", hips_pos, hips_conf, hips_s)

        # 2. Chest - midpoint between left and right shoulder
        ls_pos = get_pos("left_shoulder")
        rs_pos = get_pos("right_shoulder")
        chest_pos = (ls_pos + rs_pos) * 0.5
        chest_conf = min(get_conf("left_shoulder"), get_conf("right_shoulder"))
        ls_s, rs_s = get_screen("left_shoulder"), get_screen("right_shoulder")
        chest_s = mix_screen(ls_s, rs_s, 0.5, 0.5)
        rig["Chest"] = make_joint("Chest", chest_pos, chest_conf, chest_s)

        # 3. Spine - positioned midway between Hips and Chest
        spine_pos = hips_pos * 0.5 + chest_pos * 0.5
        rig["Spine"] = make_joint("Spine", spine_pos, min(hips_conf, chest_conf), mix_screen(hips_s, chest_s, 0.5, 0.5))

        # 4. Head & Neck (prevent collapsed/cropped head from folding Neck/Head down inside Chest)
        raw_head_ref = get_pos("nose") if "nose" in raw_joints else chest_pos + np.array([0, 0.25, 0], dtype=np.float32)
        head_collapsed = ("nose" in raw_joints) and (float(raw_head_ref[1]) < float(chest_pos[1]) + 0.135)
        head_ref = raw_head_ref
        if float(raw_head_ref[1]) < float(chest_pos[1]) + 0.08:
            spine_up = chest_pos - hips_pos
            up_n = float(np.linalg.norm(spine_up))
            up_u = (spine_up / up_n) if up_n > 1e-4 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            head_ref = chest_pos + up_u * 0.27
        head_s = None if (float(raw_head_ref[1]) < float(chest_pos[1]) + 0.08) else get_screen("nose")
        neck_pos = chest_pos * 0.65 + head_ref * 0.35
        rig["Neck"] = make_joint("Neck", neck_pos, min(chest_conf, get_conf("nose")), mix_screen(chest_s, head_s, 0.7, 0.3))
        rig["Head"] = make_joint("Head", head_ref, get_conf("nose"), head_s)

        # 5. Upper Limbs
        # Clavicles (midpoint from chest out toward the shoulder socket)
        left_clavicle = chest_pos * 0.4 + ls_pos * 0.6
        right_clavicle = chest_pos * 0.4 + rs_pos * 0.6

        # Guard per-arm against BlazePose inverted overhead-arm hallucinations on top-cropped/head-missing videos
        lw_raw = get_pos("left_wrist")
        rw_raw = get_pos("right_wrist")
        lw_s = get_screen("left_wrist")
        rw_s = get_screen("right_wrist")
        ankle_dz = float(get_pos("right_ankle")[2] - get_pos("left_ankle")[2])
        ankle_dx = float(get_pos("right_ankle")[0] - get_pos("left_ankle")[0])
        stride_swing = float(np.clip(ankle_dz * 0.55 + ankle_dx * 0.35, -0.14, 0.14))

        def _is_cropped_overhead_arm(w_pos: np.ndarray, w_s: Optional[np.ndarray], present: bool) -> bool:
            if not (present and head_collapsed):
                return False
            above_head = float(w_pos[1]) > float(raw_head_ref[1]) + 0.10
            at_top = (w_s is not None and float(w_s[1]) < 0.12) and float(w_pos[1]) > float(chest_pos[1]) + 0.18
            return above_head or at_top

        if _is_cropped_overhead_arm(lw_raw, lw_s, "nose" in raw_joints and "left_wrist" in raw_joints):
            l_el_pos = ls_pos + np.array([-0.03, -0.26, 0.45 * stride_swing], dtype=np.float32)
            l_hd_pos = l_el_pos + np.array([-0.01, -0.25, 0.85 * stride_swing + 0.05], dtype=np.float32)
            l_el_conf, l_hd_conf, l_el_s, l_hd_s = 0.50, 0.50, None, None
        else:
            l_el_pos, l_hd_pos = get_pos("left_elbow"), lw_raw
            l_el_conf, l_hd_conf = get_conf("left_elbow"), get_conf("left_wrist")
            l_el_s, l_hd_s = get_screen("left_elbow"), lw_s

        if _is_cropped_overhead_arm(rw_raw, rw_s, "nose" in raw_joints and "right_wrist" in raw_joints):
            r_el_pos = rs_pos + np.array([0.03, -0.26, -0.45 * stride_swing], dtype=np.float32)
            r_hd_pos = r_el_pos + np.array([0.01, -0.25, -0.85 * stride_swing + 0.05], dtype=np.float32)
            r_el_conf, r_hd_conf, r_el_s, r_hd_s = 0.50, 0.50, None, None
        else:
            r_el_pos, r_hd_pos = get_pos("right_elbow"), rw_raw
            r_el_conf, r_hd_conf = get_conf("right_elbow"), get_conf("right_wrist")
            r_el_s, r_hd_s = get_screen("right_elbow"), rw_s

        rig["LeftShoulder"] = make_joint("LeftShoulder", left_clavicle, min(chest_conf, get_conf("left_shoulder")), mix_screen(chest_s, ls_s, 0.4, 0.6))
        rig["LeftArm"] = make_joint("LeftArm", ls_pos, get_conf("left_shoulder"), ls_s)
        rig["LeftForeArm"] = make_joint("LeftForeArm", l_el_pos, l_el_conf, l_el_s)
        rig["LeftHand"] = make_joint("LeftHand", l_hd_pos, l_hd_conf, l_hd_s)

        rig["RightShoulder"] = make_joint("RightShoulder", right_clavicle, min(chest_conf, get_conf("right_shoulder")), mix_screen(chest_s, rs_s, 0.4, 0.6))
        rig["RightArm"] = make_joint("RightArm", rs_pos, get_conf("right_shoulder"), rs_s)
        rig["RightForeArm"] = make_joint("RightForeArm", r_el_pos, r_el_conf, r_el_s)
        rig["RightHand"] = make_joint("RightHand", r_hd_pos, r_hd_conf, r_hd_s)

        # 6. Lower Limbs
        rig["LeftUpLeg"] = make_joint("LeftUpLeg", lh_pos, get_conf("left_hip"), lh_s)
        rig["LeftLeg"] = make_joint("LeftLeg", get_pos("left_knee"), get_conf("left_knee"), get_screen("left_knee"))
        rig["LeftFoot"] = make_joint("LeftFoot", get_pos("left_ankle"), get_conf("left_ankle"), get_screen("left_ankle"))

        rig["RightUpLeg"] = make_joint("RightUpLeg", rh_pos, get_conf("right_hip"), rh_s)
        rig["RightLeg"] = make_joint("RightLeg", get_pos("right_knee"), get_conf("right_knee"), get_screen("right_knee"))
        rig["RightFoot"] = make_joint("RightFoot", get_pos("right_ankle"), get_conf("right_ankle"), get_screen("right_ankle"))

        return rig
