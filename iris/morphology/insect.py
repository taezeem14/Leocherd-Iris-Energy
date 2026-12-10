"""
Insect / hexapod arthropod morphology plugin (beetles, mantids, ants, locusts).
"""

from __future__ import annotations

import numpy as np

from iris.morphology.base import BaseMorphology


class InsectMorphology(BaseMorphology):
    """
    Hexapod insect skeleton: segmented Head (+ 2 antennae), Thorax (root),
    2-segment Abdomen, and 6 articulated legs (`Front`/`Mid`/`Hind` x `Left`/`Right`).
    """

    def __init__(self) -> None:
        super().__init__(name="insect", root_joint="Thorax")

    def _initialize_topology(self) -> None:
        joints = {
            "Thorax": [0.0, 0.28, 0.02],
            "Head": [0.0, 0.30, 0.26],
            "LeftAntenna": [-0.10, 0.40, 0.44],
            "RightAntenna": [0.10, 0.40, 0.44],
            "Abdomen_Mid": [0.0, 0.29, -0.24],
            "Abdomen_Tip": [0.0, 0.24, -0.52],
            # Front Leg Pair
            "FrontLeft_Coxa": [-0.09, 0.26, 0.14],
            "FrontLeft_Knee": [-0.24, 0.30, 0.24],
            "FrontLeft_Foot": [-0.34, 0.02, 0.30],
            "FrontRight_Coxa": [0.09, 0.26, 0.14],
            "FrontRight_Knee": [0.24, 0.30, 0.24],
            "FrontRight_Foot": [0.34, 0.02, 0.30],
            # Middle Leg Pair
            "MidLeft_Coxa": [-0.10, 0.25, 0.00],
            "MidLeft_Knee": [-0.28, 0.31, -0.02],
            "MidLeft_Foot": [-0.39, 0.02, -0.04],
            "MidRight_Coxa": [0.10, 0.25, 0.00],
            "MidRight_Knee": [0.28, 0.31, -0.02],
            "MidRight_Foot": [0.39, 0.02, -0.04],
            # Hind Leg Pair
            "HindLeft_Coxa": [-0.09, 0.25, -0.14],
            "HindLeft_Knee": [-0.26, 0.36, -0.30],
            "HindLeft_Foot": [-0.36, 0.02, -0.44],
            "HindRight_Coxa": [0.09, 0.25, -0.14],
            "HindRight_Knee": [0.26, 0.36, -0.30],
            "HindRight_Foot": [0.36, 0.02, -0.44],
        }

        for name, pos in joints.items():
            self.add_joint(name, np.array(pos, dtype=np.float32))

        self.add_bone("Bone_Thorax_Head", "Thorax", "Head")
        self.add_bone("Bone_Head_LAnt", "Head", "LeftAntenna")
        self.add_bone("Bone_Head_RAnt", "Head", "RightAntenna")
        self.add_bone("Bone_Thorax_AbdMid", "Thorax", "Abdomen_Mid")
        self.add_bone("Bone_AbdMid_AbdTip", "Abdomen_Mid", "Abdomen_Tip")

        for prefix in ("Front", "Mid", "Hind"):
            for side in ("Left", "Right"):
                c = f"{prefix}{side}_Coxa"
                k = f"{prefix}{side}_Knee"
                f = f"{prefix}{side}_Foot"
                self.add_bone(f"Bone_Thorax_{c}", "Thorax", c)
                self.add_bone(f"Bone_{c}_{k}", c, k)
                self.add_bone(f"Bone_{k}_{f}", k, f)
