"""
Customer Rig-Finalization Workflow (`iris.rigging.finalizer`).

Allows users to inspect, validate, and deterministically adjust a generated 3D skeletal rig
(height scaling, bilateral X-symmetry snapping, shoulder/hip/limb proportions, per-joint
offsets with optional child propagation, and ground-plane snapping) before motion transfer
and production export baking.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

from iris.rigging.joints import BoneEdge, JointNode
from iris.rigging.skeleton import Skeleton


BILATERAL_PAIRS: List[Tuple[str, str]] = [
    ("LeftShoulder", "RightShoulder"),
    ("LeftArm", "RightArm"),
    ("LeftForeArm", "RightForeArm"),
    ("LeftHand", "RightHand"),
    ("LeftUpLeg", "RightUpLeg"),
    ("LeftLeg", "RightLeg"),
    ("LeftFoot", "RightFoot"),
    ("LeftThigh", "RightThigh"),
    ("LeftKnee", "RightKnee"),
    ("LeftWing_Base", "RightWing_Base"),
    ("LeftWing_Mid", "RightWing_Mid"),
    ("LeftWing_Tip", "RightWing_Tip"),
    ("FrontLeft_Scapula", "FrontRight_Scapula"),
    ("FrontLeft_Knee", "FrontRight_Knee"),
    ("FrontLeft_Ankle", "FrontRight_Ankle"),
    ("FrontLeft_Paw", "FrontRight_Paw"),
    ("BackLeft_Hip", "BackRight_Hip"),
    ("BackLeft_Knee", "BackRight_Knee"),
    ("BackLeft_Hock", "BackRight_Hock"),
    ("BackLeft_Paw", "BackRight_Paw"),
]


class RigAdjustmentSpec(BaseModel):
    """Declarative adjustment specification applied to finalize a generated rig."""

    target_height_m: Optional[float] = Field(default=None, gt=0.2, lt=10.0)
    ground_snap: bool = True
    ground_y: float = 0.0
    enforce_symmetry: bool = False
    shoulder_width_scale: float = Field(default=1.0, gt=0.25, lt=3.0)
    hip_width_scale: float = Field(default=1.0, gt=0.25, lt=3.0)
    arm_length_scale: float = Field(default=1.0, gt=0.25, lt=3.0)
    leg_length_scale: float = Field(default=1.0, gt=0.25, lt=3.0)
    joint_offsets: Dict[str, List[float]] = Field(
        default_factory=dict,
        description="Per-joint [dx, dy, dz] offset in meters.",
    )
    propagate_children: bool = True


class RigFinalizer:
    """Inspects, adjusts, validates, and persists finalized character skeletons."""

    @staticmethod
    def load_rig(rig_json_path: str | Path) -> Skeleton:
        """Loads a Skeleton DAG cleanly from `_rig_data.json`."""
        data = json.loads(Path(rig_json_path).read_text(encoding="utf-8"))
        skel = Skeleton(name=data.get("name", "FinalizedRig"), root_name=data.get("root_name", "Hips"))
        for j_name, jd in data["joints"].items():
            parent = jd.get("parent", jd.get("parent_name"))
            children = jd.get("children", jd.get("children_names", []))
            rest = np.array(jd["rest_world_pos"], dtype=np.float32)
            loc = np.array(jd.get("local_pos", [0.0, 0.0, 0.0]), dtype=np.float32)
            skel.joints[j_name] = JointNode(
                name=j_name,
                parent_name=parent,
                children_names=list(children),
                rest_world_pos=rest.copy(),
                world_pos=rest.copy(),
                local_pos=loc.copy(),
            )
        for b_info in data.get("bones", []):
            skel.bones[b_info["name"]] = BoneEdge(
                name=b_info["name"],
                parent_joint=b_info["parent"],
                child_joint=b_info["child"],
                rest_length=float(b_info.get("rest_length", 0.1)),
            )
        skel.reset_to_rest()
        skel.validate()
        return skel

    @staticmethod
    def save_rig(skeleton: Skeleton, rig_json_path: str | Path) -> Path:
        out = Path(rig_json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(skeleton.to_dict(), indent=2), encoding="utf-8")
        return out

    @staticmethod
    def inspect(skeleton: Skeleton) -> Dict[str, Any]:
        """Generates a structured customer inspection report for any Skeleton."""
        pts = {jn: node.rest_world_pos.astype(np.float64) for jn, node in skeleton.joints.items()}
        coords = np.array(list(pts.values()), dtype=np.float64)
        min_xyz = coords.min(axis=0)
        max_xyz = coords.max(axis=0)
        height_m = float(max_xyz[1] - min_xyz[1])

        def dist(a: str, b: str) -> Optional[float]:
            if a in pts and b in pts:
                return round(float(np.linalg.norm(pts[a] - pts[b])), 4)
            return None

        sym_deltas: Dict[str, float] = {}
        for jl, jr in BILATERAL_PAIRS:
            if jl in pts and jr in pts:
                mirrored_r = np.array([-pts[jr][0], pts[jr][1], pts[jr][2]], dtype=np.float64)
                sym_deltas[f"{jl}/{jr}"] = round(float(np.linalg.norm(pts[jl] - mirrored_r)), 5)

        max_sym_delta = max(sym_deltas.values()) if sym_deltas else 0.0
        ground_min_y = float(min_xyz[1])

        warnings: List[str] = []
        if abs(ground_min_y) > 0.15:
            warnings.append(
                f"Lowest joint rests at y={ground_min_y:.3f}m (>15cm away from ground plane y=0.0)."
            )
        if max_sym_delta > 0.025:
            warnings.append(
                f"Bilateral asymmetry exceeds 2.5cm (max={max_sym_delta:.3f}m); consider enforce_symmetry=True."
            )
        bone_lengths = {}
        for bname, b in skeleton.bones.items():
            length = float(np.linalg.norm(pts[b.child_joint] - pts[b.parent_joint]))
            bone_lengths[bname] = round(length, 4)
            if length < 0.01:
                warnings.append(f"Degenerate short bone '{bname}' ({length:.4f}m).")

        return {
            "rig_name": skeleton.name,
            "root_joint": skeleton.root_name,
            "joint_count": len(skeleton.joints),
            "bone_count": len(skeleton.bones),
            "bounds_min_m": [round(float(v), 4) for v in min_xyz],
            "bounds_max_m": [round(float(v), 4) for v in max_xyz],
            "joint_height_span_m": round(height_m, 4),
            "ground_min_y_m": round(ground_min_y, 4),
            "shoulder_span_m": dist("LeftArm", "RightArm"),
            "hip_span_m": dist("LeftUpLeg", "RightUpLeg"),
            "arm_span_m": dist("LeftHand", "RightHand"),
            "max_bilateral_asymmetry_m": round(max_sym_delta, 5),
            "symmetry_pair_deltas_m": sym_deltas,
            "bone_lengths_m": bone_lengths,
            "warnings": warnings,
            "joints": {
                jn: {
                    "parent": skeleton.joints[jn].parent_name,
                    "rest_world_pos": [round(float(v), 5) for v in pts[jn]],
                }
                for jn in skeleton.joints
            },
        }

    @staticmethod
    def _shift_subtree(skel: Skeleton, root_joint: str, delta: np.ndarray) -> None:
        skel.joints[root_joint].rest_world_pos = (skel.joints[root_joint].rest_world_pos + delta).astype(np.float32)
        for ch in skel.joints[root_joint].children_names:
            RigFinalizer._shift_subtree(skel, ch, delta)

    @staticmethod
    def _scale_limb_chain(skel: Skeleton, chain: List[str], factor: float) -> None:
        if len(chain) < 2 or abs(factor - 1.0) < 1e-6 or not all(j in skel.joints for j in chain):
            return
        anchor = skel.joints[chain[0]].rest_world_pos.copy()
        new_pos = [anchor]
        for i in range(1, len(chain)):
            seg = skel.joints[chain[i]].rest_world_pos - skel.joints[chain[i - 1]].rest_world_pos
            new_pos.append(new_pos[-1] + seg * float(factor))
        for jn, p in zip(chain[1:], new_pos[1:]):
            skel.joints[jn].rest_world_pos = p.astype(np.float32)

    @classmethod
    def finalize(
        cls,
        skeleton: Skeleton,
        spec: Optional[RigAdjustmentSpec] = None,
    ) -> Tuple[Skeleton, Dict[str, Any]]:
        """
        Applies non-destructive adjustments onto a cloned skeleton, recomputes hierarchy offsets
        and bone rest lengths, validates the tree, and returns `(finalized_skel, diff_report)`.
        """
        adj = spec or RigAdjustmentSpec()
        before_report = cls.inspect(skeleton)

        final_skel = copy.deepcopy(skeleton)

        # 1. Bilateral X-symmetry enforcement (before scaling so symmetry is exact)
        if adj.enforce_symmetry:
            for j_mid in ("Hips", "Spine", "Chest", "Neck", "Head"):
                if j_mid in final_skel.joints:
                    p = final_skel.joints[j_mid].rest_world_pos
                    p[0] = 0.0
            for jl, jr in BILATERAL_PAIRS:
                if jl in final_skel.joints and jr in final_skel.joints:
                    pl = final_skel.joints[jl].rest_world_pos
                    pr = final_skel.joints[jr].rest_world_pos
                    avg_abs_x = 0.5 * (abs(float(pl[0])) + abs(float(pr[0])))
                    avg_y = 0.5 * (float(pl[1]) + float(pr[1]))
                    avg_z = 0.5 * (float(pl[2]) + float(pr[2]))
                    sign_l = -1.0 if pl[0] <= 0.0 else 1.0
                    final_skel.joints[jl].rest_world_pos = np.array([sign_l * avg_abs_x, avg_y, avg_z], dtype=np.float32)
                    final_skel.joints[jr].rest_world_pos = np.array([-sign_l * avg_abs_x, avg_y, avg_z], dtype=np.float32)

        # 2. Shoulder & hip width proportion adjustments (propagate down limb chains)
        if abs(adj.shoulder_width_scale - 1.0) > 1e-6:
            for jn in ("LeftShoulder", "RightShoulder"):
                if jn in final_skel.joints:
                    old_x = float(final_skel.joints[jn].rest_world_pos[0])
                    new_x = old_x * float(adj.shoulder_width_scale)
                    cls._shift_subtree(final_skel, jn, np.array([new_x - old_x, 0.0, 0.0], dtype=np.float32))

        if abs(adj.hip_width_scale - 1.0) > 1e-6:
            for jn in ("LeftUpLeg", "RightUpLeg"):
                if jn in final_skel.joints:
                    old_x = float(final_skel.joints[jn].rest_world_pos[0])
                    new_x = old_x * float(adj.hip_width_scale)
                    cls._shift_subtree(final_skel, jn, np.array([new_x - old_x, 0.0, 0.0], dtype=np.float32))

        # 3. Limb length proportion adjustments
        for side in ("Left", "Right"):
            cls._scale_limb_chain(final_skel, [f"{side}Arm", f"{side}ForeArm", f"{side}Hand"], adj.arm_length_scale)
            cls._scale_limb_chain(final_skel, [f"{side}UpLeg", f"{side}Leg", f"{side}Foot"], adj.leg_length_scale)

        # 4. Uniform height scaling relative to lowest joint
        if adj.target_height_m is not None:
            pts_arr = np.array([j.rest_world_pos for j in final_skel.joints.values()], dtype=np.float64)
            cur_min_y = float(pts_arr[:, 1].min())
            cur_h = max(1e-3, float(pts_arr[:, 1].max() - cur_min_y))
            ratio = float(adj.target_height_m) / cur_h
            for node in final_skel.joints.values():
                p = node.rest_world_pos.astype(np.float64)
                node.rest_world_pos = np.array([p[0] * ratio, cur_min_y + (p[1] - cur_min_y) * ratio, p[2] * ratio], dtype=np.float32)

        # 5. Per-joint manual offsets
        for j_name, off in adj.joint_offsets.items():
            if j_name not in final_skel.joints or len(off) != 3:
                continue
            delta = np.array([float(off[0]), float(off[1]), float(off[2])], dtype=np.float32)
            if adj.propagate_children:
                cls._shift_subtree(final_skel, j_name, delta)
            else:
                final_skel.joints[j_name].rest_world_pos = (final_skel.joints[j_name].rest_world_pos + delta).astype(np.float32)

        # 6. Ground-plane snap
        if adj.ground_snap:
            min_y = min(float(j.rest_world_pos[1]) for j in final_skel.joints.values())
            shift_y = float(adj.ground_y) - min_y
            if abs(shift_y) > 1e-6:
                for node in final_skel.joints.values():
                    node.rest_world_pos[1] += shift_y

        # 7. Recompute rest bone lengths, local_pos offsets, and validate DAG
        for bone in final_skel.bones.values():
            p0 = final_skel.joints[bone.parent_joint].rest_world_pos
            p1 = final_skel.joints[bone.child_joint].rest_world_pos
            bone.rest_length = max(float(np.linalg.norm(p1 - p0)), 0.01)

        final_skel.reset_to_rest()
        final_skel.validate()

        after_report = cls.inspect(final_skel)
        return final_skel, {
            "status": "FINALIZED",
            "adjustments_applied": adj.model_dump(),
            "before": before_report,
            "after": after_report,
        }
