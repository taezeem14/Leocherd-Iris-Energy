"""
Aquatic swimming creature morphology plugin (fish, sharks, dolphins, whales).
"""

from __future__ import annotations

import numpy as np

from iris.morphology.base import BaseMorphology


class AquaticMorphology(BaseMorphology):
    """
    Hydrodynamic aquatic skeleton: Snout, Head, Body_Core (root), Spine_1,
    Spine_2, Tail_Peduncle, dorsal & pelvic fins, bilateral pectoral fins,
    and forked caudal fluke lobes.
    """

    def __init__(self) -> None:
        super().__init__(name="aquatic", root_joint="Body_Core")

    def _initialize_topology(self) -> None:
        joints = {
            "Body_Core": [0.0, 0.65, 0.10],
            "Head": [0.0, 0.65, 0.42],
            "Snout": [0.0, 0.63, 0.68],
            "Spine_1": [0.0, 0.65, -0.20],
            "Spine_2": [0.0, 0.64, -0.50],
            "Tail_Peduncle": [0.0, 0.64, -0.78],
            "Tail_Fluke_Top": [0.0, 0.88, -1.04],
            "Tail_Fluke_Bot": [0.0, 0.42, -1.00],
            "Dorsal_Fin": [0.0, 0.96, -0.02],
            "Pelvic_Fin": [0.0, 0.44, -0.18],
            "LeftPectoral_Base": [-0.15, 0.56, 0.24],
            "LeftPectoral_Tip": [-0.46, 0.44, 0.02],
            "RightPectoral_Base": [0.15, 0.56, 0.24],
            "RightPectoral_Tip": [0.46, 0.44, 0.02],
        }

        for name, pos in joints.items():
            self.add_joint(name, np.array(pos, dtype=np.float32))

        self.add_bone("Bone_Core_Head", "Body_Core", "Head")
        self.add_bone("Bone_Head_Snout", "Head", "Snout")
        self.add_bone("Bone_Core_Spine1", "Body_Core", "Spine_1")
        self.add_bone("Bone_Spine1_Spine2", "Spine_1", "Spine_2")
        self.add_bone("Bone_Spine2_Peduncle", "Spine_2", "Tail_Peduncle")
        self.add_bone("Bone_Peduncle_FlukeTop", "Tail_Peduncle", "Tail_Fluke_Top")
        self.add_bone("Bone_Peduncle_FlukeBot", "Tail_Peduncle", "Tail_Fluke_Bot")
        self.add_bone("Bone_Core_Dorsal", "Body_Core", "Dorsal_Fin")
        self.add_bone("Bone_Spine1_Pelvic", "Spine_1", "Pelvic_Fin")
        self.add_bone("Bone_Core_LPecBase", "Body_Core", "LeftPectoral_Base")
        self.add_bone("Bone_LPecBase_Tip", "LeftPectoral_Base", "LeftPectoral_Tip")
        self.add_bone("Bone_Core_RPecBase", "Body_Core", "RightPectoral_Base")
        self.add_bone("Bone_RPecBase_Tip", "RightPectoral_Base", "RightPectoral_Tip")
