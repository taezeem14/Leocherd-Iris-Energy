"""
Anatomically accurate Avian / Chicken morphology plugin (`iris.morphology.avian`).

Replaces the generic upright 1.5 m dinosaur (`BipedMorphology`) mapping for `"avian"`
with realistic bird/galliform proportions (~0.52 m standing chicken height, facing +Z,
Y-up, Left = -X, Right = +X):
  - Oblique-horizontal plump torso (`Hips -> Spine -> Chest -> Neck -> Head -> Beak`)
  - Folded-at-rest Z-bent flank wings (`LeftWing_Base -> Mid -> Tip`, `RightWing_*`)
    that sit flush against the ribcage during ground walking and unfold cleanly into
    full airfoil wings during flapping / soaring flight
  - Digitigrade bird legs (`Thigh -> forward Knee -> backward Hock/Ankle -> Foot -> Toes`)
  - Upturned fanned tail (`Tail_1 -> Tail_2 -> Tail_3`)

Subclasses `BipedMorphology` so all existing `isinstance(..., BipedMorphology)` checks
and humanoid-to-avian retargeting mappings stay 100% compatible.
"""

from __future__ import annotations

import numpy as np

from iris.morphology.biped import BipedMorphology


class AvianMorphology(BipedMorphology):
    """Avian rig supporting both folded-wing ground birds (`chicken`) and outstretched soaring birds (`flight`)."""

    def __init__(
        self,
        with_tail: bool = True,
        with_toes: bool = True,
        with_beak: bool = True,
        variant: str = "chicken",
    ) -> None:
        self.with_toes = with_toes
        self.with_beak = with_beak
        self.variant = "flight" if str(variant).lower() in ("flight", "soaring", "raptor", "airborne") else "chicken"
        super().__init__(with_tail=with_tail)
        self.name = "avian"

    def _initialize_topology(self) -> None:
        if self.variant == "flight":
            # Streamlined horizontal soaring/flapping raptor rig (~0.92 m wingspan, legs tucked behind belly)
            joints = {
                "Hips": [0.0, 0.34, -0.06],
                "Spine": [0.0, 0.35, 0.02],
                "Chest": [0.0, 0.36, 0.11],
                "Neck": [0.0, 0.38, 0.19],
                "Head": [0.0, 0.39, 0.25],
                # Outstretched horizontal airfoil wings (zero 135-deg shoulder twist!)
                "LeftWing_Base": [-0.085, 0.365, 0.10],
                "LeftWing_Mid": [-0.275, 0.375, 0.07],
                "LeftWing_Tip": [-0.475, 0.385, 0.01],
                "RightWing_Base": [0.085, 0.365, 0.10],
                "RightWing_Mid": [0.275, 0.375, 0.07],
                "RightWing_Tip": [0.475, 0.385, 0.01],
                # Tucked streamlined legs
                "LeftThigh": [-0.048, 0.315, -0.05],
                "LeftKnee": [-0.048, 0.285, -0.09],
                "LeftAnkle": [-0.048, 0.265, -0.14],
                "LeftFoot": [-0.048, 0.255, -0.19],
                "RightThigh": [0.048, 0.315, -0.05],
                "RightKnee": [0.048, 0.285, -0.09],
                "RightAnkle": [0.048, 0.265, -0.14],
                "RightFoot": [0.048, 0.255, -0.19],
            }
            if self.with_beak:
                joints["Beak"] = [0.0, 0.382, 0.312]
            if self.with_toes:
                joints["LeftToes"] = [-0.048, 0.250, -0.225]
                joints["RightToes"] = [0.048, 0.250, -0.225]
            if self.with_tail:
                # Flat horizontal fanned raptor tail
                joints.update(
                    {
                        "Tail_1": [0.0, 0.34, -0.13],
                        "Tail_2": [0.0, 0.338, -0.22],
                        "Tail_3": [0.0, 0.335, -0.31],
                    }
                )
        else:
            # Standing galliform / chicken rest pose (~0.52 m tall including comb, feet at y = 0.0)
            joints = {
                # Oblique-horizontal keel torso -> graceful S-neck -> head
                "Hips": [0.0, 0.255, -0.055],
                "Spine": [0.0, 0.285, 0.015],
                "Chest": [0.0, 0.315, 0.095],
                "Neck": [0.0, 0.405, 0.145],
                "Head": [0.0, 0.475, 0.175],
                # Folded Z-bent flank wings resting flush against ribcage sides
                "LeftWing_Base": [-0.088, 0.322, 0.086],
                "LeftWing_Mid": [-0.106, 0.275, 0.016],
                "LeftWing_Tip": [-0.090, 0.240, -0.096],
                "RightWing_Base": [0.088, 0.322, 0.086],
                "RightWing_Mid": [0.106, 0.275, 0.016],
                "RightWing_Tip": [0.090, 0.240, -0.096],
                # Digitigrade chicken legs: internal forward knee, backward hock (Ankle), scaly tarsus (Foot)
                "LeftThigh": [-0.064, 0.242, -0.024],
                "LeftKnee": [-0.064, 0.194, 0.024],
                "LeftAnkle": [-0.064, 0.108, -0.018],
                "LeftFoot": [-0.064, 0.018, 0.008],
                "RightThigh": [0.064, 0.242, -0.024],
                "RightKnee": [0.064, 0.194, 0.024],
                "RightAnkle": [0.064, 0.108, -0.018],
                "RightFoot": [0.064, 0.018, 0.008],
            }
            if self.with_beak:
                joints["Beak"] = [0.0, 0.464, 0.236]
            if self.with_toes:
                joints["LeftToes"] = [-0.064, 0.010, 0.072]
                joints["RightToes"] = [0.064, 0.010, 0.072]
            if self.with_tail:
                # Upturned chicken fan tail profile
                joints.update(
                    {
                        "Tail_1": [0.0, 0.282, -0.105],
                        "Tail_2": [0.0, 0.342, -0.175],
                        "Tail_3": [0.0, 0.415, -0.222],
                    }
                )

        for name, pos in joints.items():
            self.add_joint(name, np.array(pos, dtype=np.float32))

        self.add_bone("Bone_Hips_Spine", "Hips", "Spine")
        self.add_bone("Bone_Spine_Chest", "Spine", "Chest")
        self.add_bone("Bone_Chest_Neck", "Chest", "Neck")
        self.add_bone("Bone_Neck_Head", "Neck", "Head")
        if self.with_beak:
            self.add_bone("Bone_Head_Beak", "Head", "Beak")

        self.add_bone("Bone_Chest_LWBase", "Chest", "LeftWing_Base")
        self.add_bone("Bone_LWBase_LWMid", "LeftWing_Base", "LeftWing_Mid")
        self.add_bone("Bone_LWMid_LWTip", "LeftWing_Mid", "LeftWing_Tip")

        self.add_bone("Bone_Chest_RWBase", "Chest", "RightWing_Base")
        self.add_bone("Bone_RWBase_RWMid", "RightWing_Base", "RightWing_Mid")
        self.add_bone("Bone_RWMid_RWTip", "RightWing_Mid", "RightWing_Tip")

        self.add_bone("Bone_Hips_LThigh", "Hips", "LeftThigh")
        self.add_bone("Bone_LThigh_LKnee", "LeftThigh", "LeftKnee")
        self.add_bone("Bone_LKnee_LAnkle", "LeftKnee", "LeftAnkle")
        self.add_bone("Bone_LAnkle_LFoot", "LeftAnkle", "LeftFoot")
        if self.with_toes:
            self.add_bone("Bone_LFoot_LToes", "LeftFoot", "LeftToes")

        self.add_bone("Bone_Hips_RThigh", "Hips", "RightThigh")
        self.add_bone("Bone_RThigh_RKnee", "RightThigh", "RightKnee")
        self.add_bone("Bone_RKnee_RAnkle", "RightKnee", "RightAnkle")
        self.add_bone("Bone_RAnkle_RFoot", "RightAnkle", "RightFoot")
        if self.with_toes:
            self.add_bone("Bone_RFoot_RToes", "RightFoot", "RightToes")

        if self.with_tail:
            self.add_bone("Bone_Hips_Tail1", "Hips", "Tail_1")
            self.add_bone("Bone_Tail1_Tail2", "Tail_1", "Tail_2")
            self.add_bone("Bone_Tail2_Tail3", "Tail_2", "Tail_3")
