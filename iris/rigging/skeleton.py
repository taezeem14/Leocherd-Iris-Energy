"""
Graph-based 3D skeleton architecture, forward kinematics, and kinematic regularization.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set
import numpy as np

from iris.core.exceptions import SkeletonError
from iris.morphology.base import BaseMorphology
from iris.pose.base import PoseFrame
from iris.rigging.joints import BoneEdge, JointNode
from iris.rigging.orientation import QuaternionMath


class Skeleton:
    """Directed acyclic tree representing an articulated 3D character rig."""

    def __init__(self, name: str, root_name: str) -> None:
        self.name = name
        self.root_name = root_name
        self.joints: Dict[str, JointNode] = {}
        self.bones: Dict[str, BoneEdge] = {}
        self.symmetry_plane: Optional[Tuple[np.ndarray, float]] = None
        self.symmetry_pairs: Dict[str, str] = {}
        self.symmetry_bone_pairs: Dict[str, str] = {}
        self.midline_joints: List[str] = []
        self.midline_bones: List[str] = []

    @classmethod
    def from_morphology(cls, morphology: BaseMorphology) -> "Skeleton":
        skel = cls(name=morphology.name, root_name=morphology.root_joint)

        # 1. Create JointNodes
        for j_name in morphology.joints:
            parent = morphology.get_parent(j_name)
            children = morphology.get_children(j_name)
            rest_pos = morphology.rest_pose.get(j_name, np.zeros(3, dtype=np.float32))

            node = JointNode(
                name=j_name,
                parent_name=parent,
                children_names=children,
                rest_world_pos=rest_pos.copy(),
                world_pos=rest_pos.copy(),
                local_pos=rest_pos.copy() if parent is None else (rest_pos - morphology.rest_pose[parent]),
            )
            skel.joints[j_name] = node

        # 2. Create BoneEdges
        for b_name, b_def in morphology.bones.items():
            edge = BoneEdge(
                name=b_name,
                parent_joint=b_def.parent,
                child_joint=b_def.child,
                rest_length=b_def.rest_length,
            )
            skel.bones[b_name] = edge

        skel.validate()
        return skel

    def validate(self) -> None:
        if self.root_name not in self.joints:
            raise SkeletonError(f"Root joint '{self.root_name}' does not exist in skeleton joints.")

        # Check for cycles
        visited = set()
        stack = set()

        def dfs(name: str) -> None:
            visited.add(name)
            stack.add(name)
            node = self.joints[name]
            for child in node.children_names:
                if child not in visited:
                    dfs(child)
                elif child in stack:
                    raise SkeletonError(f"Cycle detected in skeleton hierarchy at joint '{child}'.")
            stack.remove(name)

        dfs(self.root_name)

        # Check zero-length rest bones
        for b in self.bones.values():
            if b.rest_length <= 1e-6:
                raise SkeletonError(f"Bone '{b.name}' has zero or invalid rest length ({b.rest_length}).")

    def validate_hierarchy(self) -> None:
        """Validates acyclic tree structure, root connectivity, and bone lengths."""
        self.validate()

    def update_from_pose(self, pose: PoseFrame, enforce_bone_lengths: bool = True) -> None:
        """
        Applies observed world positions from a PoseFrame, regularizes bone lengths,
        and computes local quaternions.
        """
        # 1. Set raw world positions for matching joints
        for j_name, node in self.joints.items():
            if j_name in pose.joints:
                node.world_pos = pose.joints[j_name].to_numpy()

        # 2. Kinematic bone length enforcement (top-down traversal from root)
        if enforce_bone_lengths:
            self._enforce_lengths_recursive(self.root_name)

        # 3. Compute bone orientations and hierarchical local rotations
        self._compute_rotations()

    def _enforce_lengths_recursive(self, current_joint: str) -> None:
        node = self.joints[current_joint]
        for child_name in node.children_names:
            child_node = self.joints[child_name]

            # Find connecting bone
            bone = None
            for b in self.bones.values():
                if b.parent_joint == current_joint and b.child_joint == child_name:
                    bone = b
                    break

            if bone:
                cur_vec = child_node.world_pos - node.world_pos
                cur_norm = np.linalg.norm(cur_vec)
                if cur_norm > 1e-6:
                    unit_dir = cur_vec / cur_norm
                else:
                    # Fallback to rest direction
                    rest_vec = child_node.rest_world_pos - node.rest_world_pos
                    unit_dir = QuaternionMath.normalize_vector(rest_vec)

                # Clamp child position strictly to anatomical rest length
                child_node.world_pos = node.world_pos + unit_dir * bone.rest_length

            self._enforce_lengths_recursive(child_name)

    def _compute_rotations(self) -> None:
        """Calculates world and local rotations for all joints."""
        # Top-down calculation
        self._compute_joint_rotation_recursive(self.root_name)

    def _compute_generalized_root_orientation(self) -> Optional[np.ndarray]:
        """
        Computes a generalized orthonormal 3-axis basis (v_up, v_fwd, v_lat)
        for arbitrary creature roots (horizontal quadrupeds, linear serpentines,
        radial tentaculars, unlabelled discovered skeletons) without roll/twist ambiguity.
        """
        node = self.joints[self.root_name]
        if not node.children_names:
            return QuaternionMath.identity()

        # 1. Determine primary longitudinal child
        long_child = None
        trunk_keywords = ["spine", "lumbar", "thoracic", "chest", "neck", "vert", "trunk", "body", "head"]
        for c in node.children_names:
            c_low = c.lower()
            if any(kw in c_low for kw in trunk_keywords):
                long_child = c
                break

        if long_child is None:
            # Pick child with deepest subtree
            def _get_depth(j_name: str) -> int:
                j = self.joints[j_name]
                if not j.children_names:
                    return 1
                return 1 + max(_get_depth(ch) for ch in j.children_names)

            depths = {c: _get_depth(c) for c in node.children_names}
            max_depth = max(depths.values())
            deep_children = [c for c, d in depths.items() if d == max_depth]
            if len(deep_children) == 1:
                long_child = deep_children[0]
            else:
                # Tie-breaker: largest rest distance from root
                long_child = max(
                    deep_children,
                    key=lambda c: float(np.linalg.norm(self.joints[c].rest_world_pos - node.rest_world_pos)),
                )

        child_node = self.joints[long_child]
        v_long_rest = child_node.rest_world_pos - node.rest_world_pos
        v_long_cur = child_node.world_pos - node.world_pos
        if np.linalg.norm(v_long_rest) < 1e-6 or np.linalg.norm(v_long_cur) < 1e-6:
            return None

        # 2. Determine secondary lateral axis
        v_lat_rest = None
        v_lat_cur = None

        # 2a. Check symmetry pairs among children of root
        if hasattr(self, "symmetry_pairs") and self.symmetry_pairs:
            for c in node.children_names:
                partner = self.symmetry_pairs.get(c)
                if partner in node.children_names and partner != c:
                    if self.joints[partner].rest_world_pos[0] > self.joints[c].rest_world_pos[0]:
                        cL, cR = c, partner
                    else:
                        cL, cR = partner, c
                    v_lat_rest = self.joints[cR].rest_world_pos - self.joints[cL].rest_world_pos
                    v_lat_cur = self.joints[cR].world_pos - self.joints[cL].world_pos
                    break

        # 2b. Check name pattern among children of root (e.g. BackLeft_Hip and BackRight_Hip)
        if v_lat_rest is None:
            left_candidates = [c for c in node.children_names if "left" in c.lower() or c.startswith("FL") or c.startswith("BL")]
            right_candidates = [c for c in node.children_names if "right" in c.lower() or c.startswith("FR") or c.startswith("BR")]
            if left_candidates and right_candidates:
                cL, cR = left_candidates[0], right_candidates[0]
                v_lat_rest = self.joints[cR].rest_world_pos - self.joints[cL].rest_world_pos
                v_lat_cur = self.joints[cR].world_pos - self.joints[cL].world_pos

        # 2c. Check symmetry pairs anywhere in the skeleton
        if v_lat_rest is None and hasattr(self, "symmetry_pairs") and self.symmetry_pairs:
            valid_pairs = []
            for jL, jR in self.symmetry_pairs.items():
                if jL in self.joints and jR in self.joints and jL != jR:
                    sep = float(np.linalg.norm(self.joints[jR].rest_world_pos - self.joints[jL].rest_world_pos))
                    valid_pairs.append((sep, jL, jR))
            if valid_pairs:
                valid_pairs.sort(key=lambda item: item[0], reverse=True)
                _, jL, jR = valid_pairs[0]
                if self.joints[jR].rest_world_pos[0] < self.joints[jL].rest_world_pos[0]:
                    jL, jR = jR, jL
                v_lat_rest = self.joints[jR].rest_world_pos - self.joints[jL].rest_world_pos
                v_lat_cur = self.joints[jR].world_pos - self.joints[jL].world_pos

        # 2d. Horizontal spine/serpentine root: lock dorsal UP axis to world +Y (avoids 180° S-wave inflection flips)
        if v_lat_rest is None and child_node.children_names:
            up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            u_long_r = v_long_rest / (float(np.linalg.norm(v_long_rest)) + 1e-8)
            u_long_c = v_long_cur / (float(np.linalg.norm(v_long_cur)) + 1e-8)
            if abs(float(np.dot(u_long_r, up_world))) < 0.92 and abs(float(np.dot(u_long_c, up_world))) < 0.92:
                v_lat_rest = np.cross(up_world, v_long_rest)
                v_lat_cur = np.cross(up_world, v_long_cur)

        # 2e. Check radial children (e.g. Tentacular hub with multiple branches)
        if v_lat_rest is None and len(node.children_names) >= 2:
            other_children = [c for c in node.children_names if c != long_child]
            other_node = self.joints[other_children[0]]
            v_other_rest = other_node.rest_world_pos - node.rest_world_pos
            v_other_cur = other_node.world_pos - node.world_pos
            u_long_rest = v_long_rest / np.linalg.norm(v_long_rest)
            u_long_cur = v_long_cur / np.linalg.norm(v_long_cur)
            v_lat_rest = v_other_rest - np.dot(v_other_rest, u_long_rest) * u_long_rest
            v_lat_cur = v_other_cur - np.dot(v_other_cur, u_long_cur) * u_long_cur

        # 2f. Ultimate fallback for lateral
        if v_lat_rest is None or np.linalg.norm(v_lat_rest) < 1e-6 or v_lat_cur is None or np.linalg.norm(v_lat_cur) < 1e-6:
            v_lat_rest = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            v_lat_cur = np.array([1.0, 0.0, 0.0], dtype=np.float32)

        # 3. Determine Upright vs Horizontal Posture
        v_long_unit = v_long_rest / (np.linalg.norm(v_long_rest) + 1e-8)
        is_upright = abs(float(v_long_unit[1])) > 0.7071

        if is_upright:
            y_rest = v_long_rest
            z_rest = np.cross(v_lat_rest, y_rest)
            b_rest = QuaternionMath.build_orthonormal_basis(y_rest, z_rest)

            y_cur = v_long_cur
            z_cur = np.cross(v_lat_cur, y_cur)
            b_cur = QuaternionMath.build_orthonormal_basis(y_cur, z_cur)
        else:
            z_rest = v_long_rest
            y_rest = np.cross(z_rest, v_lat_rest)
            b_rest = QuaternionMath.build_orthonormal_basis(y_rest, z_rest)

            z_cur = v_long_cur
            y_cur = np.cross(z_cur, v_lat_cur)
            b_cur = QuaternionMath.build_orthonormal_basis(y_cur, z_cur)

        return QuaternionMath.rotation_between_bases(b_rest, b_cur)

    def _compute_joint_rotation_recursive(self, joint_name: str) -> None:
        node = self.joints[joint_name]
        q_world = None
        name_lower = joint_name.lower()

        # Specialized anatomical basis calculation for major segments to prevent roll/twist distortion
        if name_lower == "hips" and "Spine" in self.joints and "LeftUpLeg" in self.joints and "RightUpLeg" in self.joints:
            p_spine = self.joints["Spine"]
            p_l = self.joints["LeftUpLeg"]
            p_r = self.joints["RightUpLeg"]
            y_rest = p_spine.rest_world_pos - node.rest_world_pos
            lat_rest = p_r.rest_world_pos - p_l.rest_world_pos  # Lateral pointing strictly Right (+X)
            z_rest = np.cross(lat_rest, y_rest)                 # Right x Up = Forward (+Z)
            b_rest = QuaternionMath.build_orthonormal_basis(y_rest, z_rest)

            y_cur = p_spine.world_pos - node.world_pos
            lat_cur = p_r.world_pos - p_l.world_pos
            z_cur = np.cross(lat_cur, y_cur)
            b_cur = QuaternionMath.build_orthonormal_basis(y_cur, z_cur)
            q_world = QuaternionMath.rotation_between_bases(b_rest, b_cur)

        elif joint_name == self.root_name:
            q_world = self._compute_generalized_root_orientation()

        elif name_lower == "spine" and "Hips" in self.joints and "Chest" in self.joints:
            p_hips = self.joints["Hips"]
            p_chest = self.joints["Chest"]
            y_rest = p_chest.rest_world_pos - node.rest_world_pos
            y_cur = p_chest.world_pos - node.world_pos
            lat_rest = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            lat_hips = lat_rest
            if "LeftUpLeg" in self.joints and "RightUpLeg" in self.joints:
                lat_rest = self.joints["RightUpLeg"].rest_world_pos - self.joints["LeftUpLeg"].rest_world_pos
                lat_hips = QuaternionMath.normalize_vector(
                    self.joints["RightUpLeg"].world_pos - self.joints["LeftUpLeg"].world_pos
                )
            lat_cur = lat_hips
            if "LeftShoulder" in self.joints and "RightShoulder" in self.joints:
                raw_sh = self.joints["RightShoulder"].world_pos - self.joints["LeftShoulder"].world_pos
                if float(np.linalg.norm(raw_sh)) > 0.04:
                    sh_u = QuaternionMath.normalize_vector(raw_sh)
                    if float(np.dot(sh_u, lat_hips)) >= -0.35:
                        lat_cur = QuaternionMath.normalize_vector(0.5 * lat_hips + 0.5 * sh_u)
            z_rest = np.cross(lat_rest, y_rest)
            b_rest = QuaternionMath.build_orthonormal_basis(y_rest, z_rest)
            z_cur = np.cross(lat_cur, y_cur)
            b_cur = QuaternionMath.build_orthonormal_basis(y_cur, z_cur)
            q_world = QuaternionMath.rotation_between_bases(b_rest, b_cur)

        elif name_lower == "chest" and "Neck" in self.joints and "LeftShoulder" in self.joints and "RightShoulder" in self.joints:
            p_neck = self.joints["Neck"]
            p_l = self.joints["LeftShoulder"]
            p_r = self.joints["RightShoulder"]
            y_rest = p_neck.rest_world_pos - node.rest_world_pos
            lat_rest = p_r.rest_world_pos - p_l.rest_world_pos  # Right (+X)
            z_rest = np.cross(lat_rest, y_rest)                 # Forward (+Z)
            b_rest = QuaternionMath.build_orthonormal_basis(y_rest, z_rest)

            parent_up = QuaternionMath.rotate_vector(
                self.joints[node.parent_name].world_rotation, np.array([0.0, 1.0, 0.0], dtype=np.float32)
            ) if node.parent_name else np.array([0.0, 1.0, 0.0], dtype=np.float32)
            parent_right = QuaternionMath.rotate_vector(
                self.joints[node.parent_name].world_rotation, np.array([1.0, 0.0, 0.0], dtype=np.float32)
            ) if node.parent_name else np.array([1.0, 0.0, 0.0], dtype=np.float32)

            y_raw = p_neck.world_pos - node.world_pos
            if float(np.linalg.norm(y_raw)) < 0.04 or float(np.dot(QuaternionMath.normalize_vector(y_raw), parent_up)) < 0.15:
                y_cur = parent_up
            else:
                y_cur = y_raw

            lat_raw = p_r.world_pos - p_l.world_pos
            if float(np.linalg.norm(lat_raw)) < 0.04 or float(np.dot(QuaternionMath.normalize_vector(lat_raw), parent_right)) < -0.5:
                lat_cur = parent_right
            else:
                lat_cur = lat_raw
            z_cur = np.cross(lat_cur, y_cur)
            b_cur = QuaternionMath.build_orthonormal_basis(y_cur, z_cur)
            q_world = QuaternionMath.rotation_between_bases(b_rest, b_cur)

        elif name_lower == "spine_thoracic" and "Neck" in self.joints and "FrontLeft_Scapula" in self.joints and "FrontRight_Scapula" in self.joints:
            p_neck = self.joints["Neck"]
            p_l = self.joints["FrontLeft_Scapula"]
            p_r = self.joints["FrontRight_Scapula"]
            z_rest = p_neck.rest_world_pos - node.rest_world_pos
            lat_rest = p_r.rest_world_pos - p_l.rest_world_pos
            y_rest = np.cross(z_rest, lat_rest)
            b_rest = QuaternionMath.build_orthonormal_basis(y_rest, z_rest)

            z_cur = p_neck.world_pos - node.world_pos
            lat_cur = p_r.world_pos - p_l.world_pos
            y_cur = np.cross(z_cur, lat_cur)
            b_cur = QuaternionMath.build_orthonormal_basis(y_cur, z_cur)
            q_world = QuaternionMath.rotation_between_bases(b_rest, b_cur)

        elif name_lower == "spine_lumbar" and "Spine_Thoracic" in self.joints and "BackLeft_Hip" in self.joints and "BackRight_Hip" in self.joints:
            p_thor = self.joints["Spine_Thoracic"]
            p_l = self.joints["BackLeft_Hip"]
            p_r = self.joints["BackRight_Hip"]
            z_rest = p_thor.rest_world_pos - node.rest_world_pos
            lat_rest = p_r.rest_world_pos - p_l.rest_world_pos
            y_rest = np.cross(z_rest, lat_rest)
            b_rest = QuaternionMath.build_orthonormal_basis(y_rest, z_rest)

            z_cur = p_thor.world_pos - node.world_pos
            lat_cur = p_r.world_pos - p_l.world_pos
            y_cur = np.cross(z_cur, lat_cur)
            b_cur = QuaternionMath.build_orthonormal_basis(y_cur, z_cur)
            q_world = QuaternionMath.rotation_between_bases(b_rest, b_cur)

        elif name_lower == "neck" and "Head" in self.joints and "FrontLeft_Scapula" in self.joints and "FrontRight_Scapula" in self.joints:
            # Quadruped neck aims forward (+Z) along Neck -> Head (never snapped to humanoid +Y parent_up!)
            p_head = self.joints["Head"]
            z_rest = p_head.rest_world_pos - node.rest_world_pos
            z_cur_raw = p_head.world_pos - node.world_pos
            parent_rot = self.joints[node.parent_name].world_rotation if node.parent_name else QuaternionMath.identity()
            parent_fwd = QuaternionMath.rotate_vector(parent_rot, np.array([0.0, 0.0, 1.0], dtype=np.float32))
            z_cur = parent_fwd if float(np.linalg.norm(z_cur_raw)) < 0.04 else z_cur_raw
            lat_rest = self.joints["FrontRight_Scapula"].rest_world_pos - self.joints["FrontLeft_Scapula"].rest_world_pos
            lat_cur = self.joints["FrontRight_Scapula"].world_pos - self.joints["FrontLeft_Scapula"].world_pos
            # Dorsal up = cross(z, lat) for right-handed X-right, Y-up, Z-forward
            y_rest = np.cross(z_rest, lat_rest)
            y_cur = np.cross(z_cur, lat_cur)
            if float(np.linalg.norm(y_cur)) < 1e-4:
                y_cur = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            b_rest = QuaternionMath.build_orthonormal_basis(y_rest, z_rest)
            b_cur = QuaternionMath.build_orthonormal_basis(y_cur, z_cur)
            q_world = QuaternionMath.rotation_between_bases(b_rest, b_cur)

        elif name_lower == "neck" and "Head" in self.joints and "LeftWing_Base" not in self.joints:
            p_head = self.joints["Head"]
            y_rest = p_head.rest_world_pos - node.rest_world_pos
            parent_rot = self.joints[node.parent_name].world_rotation if node.parent_name else QuaternionMath.identity()
            parent_up = QuaternionMath.rotate_vector(parent_rot, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            parent_right = QuaternionMath.rotate_vector(parent_rot, np.array([1.0, 0.0, 0.0], dtype=np.float32))

            if "LeftShoulder" in self.joints and "RightShoulder" in self.joints:
                lat_rest = self.joints["RightShoulder"].rest_world_pos - self.joints["LeftShoulder"].rest_world_pos
                lat_raw = self.joints["RightShoulder"].world_pos - self.joints["LeftShoulder"].world_pos
                lat_cur = parent_right if (float(np.linalg.norm(lat_raw)) < 0.04 or float(np.dot(QuaternionMath.normalize_vector(lat_raw), parent_right)) < -0.5) else lat_raw
            else:
                lat_rest = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                lat_cur = parent_right

            z_rest = np.cross(lat_rest, y_rest)
            b_rest = QuaternionMath.build_orthonormal_basis(y_rest, z_rest)

            y_raw = p_head.world_pos - node.world_pos
            y_cur = parent_up if (float(np.linalg.norm(y_raw)) < 0.04 or float(np.dot(QuaternionMath.normalize_vector(y_raw), parent_up)) < 0.15) else y_raw
            z_cur = np.cross(lat_cur, y_cur)
            b_cur = QuaternionMath.build_orthonormal_basis(y_cur, z_cur)
            q_world = QuaternionMath.rotation_between_bases(b_rest, b_cur)

        elif name_lower == "head" and "Neck" in self.joints and "FrontLeft_Scapula" in self.joints and "FrontRight_Scapula" in self.joints:
            # Quadruped head aims forward (+Z) along Neck -> Head without humanoid vertical snapping
            p_neck = self.joints["Neck"]
            z_rest = node.rest_world_pos - p_neck.rest_world_pos
            z_cur_raw = node.world_pos - p_neck.world_pos
            parent_rot = self.joints[node.parent_name].world_rotation if node.parent_name else QuaternionMath.identity()
            parent_fwd = QuaternionMath.rotate_vector(parent_rot, np.array([0.0, 0.0, 1.0], dtype=np.float32))
            z_cur = parent_fwd if float(np.linalg.norm(z_cur_raw)) < 0.04 else z_cur_raw
            lat_rest = self.joints["FrontRight_Scapula"].rest_world_pos - self.joints["FrontLeft_Scapula"].rest_world_pos
            lat_cur = self.joints["FrontRight_Scapula"].world_pos - self.joints["FrontLeft_Scapula"].world_pos
            y_rest = np.cross(z_rest, lat_rest)
            y_cur = np.cross(z_cur, lat_cur)
            if float(np.linalg.norm(y_cur)) < 1e-4:
                y_cur = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            b_rest = QuaternionMath.build_orthonormal_basis(y_rest, z_rest)
            b_cur = QuaternionMath.build_orthonormal_basis(y_cur, z_cur)
            q_world = QuaternionMath.rotation_between_bases(b_rest, b_cur)

        elif name_lower == "head" and "Neck" in self.joints and "LeftWing_Base" not in self.joints:
            p_neck = self.joints["Neck"]
            y_rest = node.rest_world_pos - p_neck.rest_world_pos
            parent_rot = self.joints[node.parent_name].world_rotation if node.parent_name else QuaternionMath.identity()
            parent_up = QuaternionMath.rotate_vector(parent_rot, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            parent_right = QuaternionMath.rotate_vector(parent_rot, np.array([1.0, 0.0, 0.0], dtype=np.float32))

            if "LeftShoulder" in self.joints and "RightShoulder" in self.joints:
                lat_rest = self.joints["RightShoulder"].rest_world_pos - self.joints["LeftShoulder"].rest_world_pos
                lat_raw = self.joints["RightShoulder"].world_pos - self.joints["LeftShoulder"].world_pos
                lat_cur = parent_right if (float(np.linalg.norm(lat_raw)) < 0.04 or float(np.dot(QuaternionMath.normalize_vector(lat_raw), parent_right)) < -0.5) else lat_raw
            elif "FrontLeft_Scapula" in self.joints and "FrontRight_Scapula" in self.joints:
                lat_rest = self.joints["FrontRight_Scapula"].rest_world_pos - self.joints["FrontLeft_Scapula"].rest_world_pos
                lat_cur = self.joints["FrontRight_Scapula"].world_pos - self.joints["FrontLeft_Scapula"].world_pos
            else:
                lat_rest = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                lat_cur = parent_right

            z_rest = np.cross(lat_rest, y_rest)
            b_rest = QuaternionMath.build_orthonormal_basis(y_rest, z_rest)

            y_raw = node.world_pos - p_neck.world_pos
            y_cur = parent_up if (float(np.linalg.norm(y_raw)) < 0.04 or float(np.dot(QuaternionMath.normalize_vector(y_raw), parent_up)) < 0.15) else y_raw
            z_cur = np.cross(lat_cur, y_cur)
            b_cur = QuaternionMath.build_orthonormal_basis(y_cur, z_cur)
            q_world = QuaternionMath.rotation_between_bases(b_rest, b_cur)

        if q_world is not None:
            node.world_rotation = q_world
        elif node.children_names:
            primary_child = self.joints[node.children_names[0]]
            v_aim_rest = primary_child.rest_world_pos - node.rest_world_pos
            v_aim_cur = primary_child.world_pos - node.world_pos

            # Humanoid Thighs: anterior knee pole locked to Hips forward +Z (eliminates 180-deg backwards knee twist)
            if name_lower in ("leftupleg", "rightupleg") and "Hips" in self.joints:
                hips_rot = self.joints["Hips"].world_rotation
                hips_fwd = QuaternionMath.rotate_vector(hips_rot, np.array([0.0, 0.0, 1.0], dtype=np.float32))
                v_sec_rest = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                v_sec_cur = hips_fwd
                side_pfx = "Left" if name_lower.startswith("left") else "Right"
                up_n, knee_n, foot_n = f"{side_pfx}UpLeg", f"{side_pfx}Leg", f"{side_pfx}Foot"
                if up_n in self.joints and knee_n in self.joints and foot_n in self.joints:
                    p_up = self.joints[up_n].world_pos
                    p_kn = self.joints[knee_n].world_pos
                    p_ft = self.joints[foot_n].world_pos
                    k_hint = p_kn - 0.5 * (p_up + p_ft)
                    if float(np.linalg.norm(k_hint)) > 0.03:
                        k_u = QuaternionMath.normalize_vector(k_hint)
                        if float(np.dot(k_u, hips_fwd)) > 0.15:
                            v_sec_cur = QuaternionMath.normalize_vector(0.65 * hips_fwd + 0.35 * k_u)
                b_rest = QuaternionMath.build_orthonormal_basis(v_aim_rest, v_sec_rest)
                b_cur = QuaternionMath.build_orthonormal_basis(v_aim_cur, v_sec_cur)
                node.world_rotation = QuaternionMath.rotation_between_bases(b_rest, b_cur)

            # Humanoid Shins & Forearms: exact singularity-free hinge delta from parent orientation
            elif name_lower in ("leftleg", "rightleg", "leftforearm", "rightforearm") and node.parent_name:
                parent_rot = self.joints[node.parent_name].world_rotation
                u_rest = QuaternionMath.normalize_vector(v_aim_rest)
                u_cur = QuaternionMath.normalize_vector(v_aim_cur)
                u_expected = QuaternionMath.rotate_vector(parent_rot, u_rest)
                q_hinge = QuaternionMath.rotation_between_vectors(u_expected, u_cur)
                node.world_rotation = QuaternionMath.multiply(q_hinge, parent_rot)

            # Humanoid Clavicles & Upper Arms: Chest-frame continuous transport (zero cross-body 180-deg flip)
            elif name_lower in ("leftshoulder", "rightshoulder", "leftarm", "rightarm") and "Chest" in self.joints:
                q_chest = self.joints["Chest"].world_rotation
                q_chest_inv = QuaternionMath.conjugate(q_chest)
                if name_lower in ("leftshoulder", "rightshoulder"):
                    v_sec_rest = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                    v_sec_cur = QuaternionMath.rotate_vector(q_chest, v_sec_rest)
                else:
                    v_sec_rest = np.array([0.0, 0.0, -1.0], dtype=np.float32)
                    v_aim_in_chest = QuaternionMath.rotate_vector(q_chest_inv, v_aim_cur)
                    u_rest = QuaternionMath.normalize_vector(v_aim_rest)
                    u_chest_aim = QuaternionMath.normalize_vector(v_aim_in_chest)
                    # Guard antipodal cross-chest (-v_aim_rest) singularity using vertical +Y/+Z waypoint
                    if float(np.dot(u_rest, u_chest_aim)) < -0.95:
                        mid_dir = QuaternionMath.normalize_vector(np.array([0.0, -0.7, 0.7], dtype=np.float32))
                        q1 = QuaternionMath.rotation_between_vectors(u_rest, mid_dir)
                        q2 = QuaternionMath.rotation_between_vectors(mid_dir, u_chest_aim)
                        q_swing_local = QuaternionMath.multiply(q2, q1)
                    else:
                        q_swing_local = QuaternionMath.rotation_between_vectors(u_rest, u_chest_aim)
                    v_sec_local = QuaternionMath.rotate_vector(q_swing_local, v_sec_rest)
                    v_sec_cur = QuaternionMath.rotate_vector(q_chest, v_sec_local)
                b_rest = QuaternionMath.build_orthonormal_basis(v_aim_rest, v_sec_rest)
                b_cur = QuaternionMath.build_orthonormal_basis(v_aim_cur, v_sec_cur)
                node.world_rotation = QuaternionMath.rotation_between_bases(b_rest, b_cur)

            # Horizontal spine / tail / serpentine chains: dorsal world-UP lock (no wave inflection 180-deg twists!)
            elif any(tok in name_lower for tok in ("vertebra", "tail", "spine_1", "spine_2", "abdomen")):
                up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                u_r = QuaternionMath.normalize_vector(v_aim_rest)
                u_c = QuaternionMath.normalize_vector(v_aim_cur)
                if abs(float(np.dot(u_r, up_ref))) > 0.92 or abs(float(np.dot(u_c, up_ref))) > 0.92:
                    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                b_rest = QuaternionMath.build_orthonormal_basis(v_aim_rest, up_ref)
                b_cur = QuaternionMath.build_orthonormal_basis(v_aim_cur, up_ref)
                node.world_rotation = QuaternionMath.rotation_between_bases(b_rest, b_cur)

            # Avian wings: Chest/dorsal-UP continuous basis (prevents wing flip when unfolding from folded walk to flapping flight!)
            elif "wing_" in name_lower:
                up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                if "Chest" in self.joints:
                    up_ref = QuaternionMath.rotate_vector(self.joints["Chest"].world_rotation, up_ref)
                u_r = QuaternionMath.normalize_vector(v_aim_rest)
                u_c = QuaternionMath.normalize_vector(v_aim_cur)
                if abs(float(np.dot(u_r, up_ref))) > 0.90 or abs(float(np.dot(u_c, up_ref))) > 0.90:
                    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                b_rest = QuaternionMath.build_orthonormal_basis(v_aim_rest, up_ref)
                b_cur = QuaternionMath.build_orthonormal_basis(v_aim_cur, up_ref)
                node.world_rotation = QuaternionMath.rotation_between_bases(b_rest, b_cur)

            # Avian digitigrade legs (Thigh/Knee/Ankle) use forward +Z pole lock; horizontal Foot->Toes (+Z) uses dorsal +Y lock
            elif ("LeftWing_Base" in self.joints) and name_lower in (
                "leftthigh", "rightthigh", "leftknee", "rightknee", "leftankle", "rightankle", "leftfoot", "rightfoot",
                "spine", "chest", "neck", "head",
            ):
                if name_lower in ("spine", "chest", "neck", "head", "leftfoot", "rightfoot"):
                    ref_v = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                    u_r = QuaternionMath.normalize_vector(v_aim_rest)
                    u_c = QuaternionMath.normalize_vector(v_aim_cur)
                    if abs(float(np.dot(u_r, ref_v))) > 0.90 or abs(float(np.dot(u_c, ref_v))) > 0.90:
                        ref_v = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                else:
                    ref_v = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                    if "Hips" in self.joints:
                        ref_v = QuaternionMath.rotate_vector(self.joints["Hips"].world_rotation, ref_v)
                b_rest = QuaternionMath.build_orthonormal_basis(v_aim_rest, ref_v)
                b_cur = QuaternionMath.build_orthonormal_basis(v_aim_cur, ref_v)
                node.world_rotation = QuaternionMath.rotation_between_bases(b_rest, b_cur)

            else:
                # Generic creatures/tentacles: tri-axial aim + pole vector basis
                v_sec_rest = None
                v_sec_cur = None

                if primary_child.children_names:
                    grandchild = self.joints[primary_child.children_names[0]]
                    g_rest = grandchild.rest_world_pos - primary_child.rest_world_pos
                    g_cur = grandchild.world_pos - primary_child.world_pos
                    if np.linalg.norm(np.cross(v_aim_cur, g_cur)) > 1e-4 and np.linalg.norm(np.cross(v_aim_rest, g_rest)) > 1e-4:
                        # Prevent opposite-hemisphere binormal flip when child bends cleanly past collinear
                        n_r = QuaternionMath.normalize_vector(np.cross(v_aim_rest, g_rest))
                        n_c = QuaternionMath.normalize_vector(np.cross(v_aim_cur, g_cur))
                        if float(np.dot(n_r, n_c)) > -0.35:
                            v_sec_rest = g_rest
                            v_sec_cur = g_cur

                if v_sec_rest is None and node.parent_name:
                    parent_node = self.joints[node.parent_name]
                    p_rest = node.rest_world_pos - parent_node.rest_world_pos
                    p_cur = node.world_pos - parent_node.world_pos
                    if np.linalg.norm(np.cross(v_aim_cur, p_cur)) > 1e-4 and np.linalg.norm(np.cross(v_aim_rest, p_rest)) > 1e-4:
                        n_r = QuaternionMath.normalize_vector(np.cross(v_aim_rest, p_rest))
                        n_c = QuaternionMath.normalize_vector(np.cross(v_aim_cur, p_cur))
                        if float(np.dot(n_r, n_c)) > -0.35:
                            v_sec_rest = p_rest
                            v_sec_cur = p_cur

                if v_sec_rest is not None and v_sec_cur is not None:
                    b_rest = QuaternionMath.build_orthonormal_basis(v_aim_rest, v_sec_rest)
                    b_cur = QuaternionMath.build_orthonormal_basis(v_aim_cur, v_sec_cur)
                    node.world_rotation = QuaternionMath.rotation_between_bases(b_rest, b_cur)
                else:
                    rest_dir = QuaternionMath.normalize_vector(v_aim_rest)
                    cur_dir = QuaternionMath.normalize_vector(v_aim_cur)
                    node.world_rotation = QuaternionMath.rotation_between_vectors(rest_dir, cur_dir)
        else:
            # End effector inherits parent world rotation
            if node.parent_name:
                node.world_rotation = self.joints[node.parent_name].world_rotation.copy()
            else:
                node.world_rotation = QuaternionMath.identity()

        # Compute local rotation: q_local = q_parent^-1 * q_world
        if node.parent_name:
            parent_node = self.joints[node.parent_name]
            q_parent_inv = QuaternionMath.conjugate(parent_node.world_rotation)
            node.local_rotation = QuaternionMath.multiply(q_parent_inv, node.world_rotation)
            node.local_pos = node.world_pos - parent_node.world_pos

            # Anatomical biomechanical limits (loosened on avian rigs so full ground pecking is possible!)
            is_avian = "LeftWing_Base" in self.joints
            if name_lower == "neck":
                max_neck = 1.90 if is_avian else 0.85  # avian ~109 deg for ground pecking; human ~48 deg
                node.local_rotation = QuaternionMath.clamp_rotation_angle(node.local_rotation, max_neck)
                node.world_rotation = QuaternionMath.multiply(parent_node.world_rotation, node.local_rotation)
            elif name_lower == "head":
                max_head = 1.55 if is_avian else 0.75  # avian ~89 deg for full downward peck; human ~43 deg
                node.local_rotation = QuaternionMath.clamp_rotation_angle(node.local_rotation, max_head)
                node.world_rotation = QuaternionMath.multiply(parent_node.world_rotation, node.local_rotation)
            elif name_lower in ("leftshoulder", "rightshoulder"):
                node.local_rotation = QuaternionMath.clamp_rotation_angle(node.local_rotation, 0.30)  # ~17 deg clavicle excursion
                node.world_rotation = QuaternionMath.multiply(parent_node.world_rotation, node.local_rotation)
            elif name_lower == "chest":
                node.local_rotation = QuaternionMath.clamp_rotation_angle(node.local_rotation, 0.85)  # ~48 deg thoracic flexion/twist
                node.world_rotation = QuaternionMath.multiply(parent_node.world_rotation, node.local_rotation)
            elif "spine" in name_lower:
                node.local_rotation = QuaternionMath.clamp_rotation_angle(node.local_rotation, 0.75)  # ~43 deg spine flexion
                node.world_rotation = QuaternionMath.multiply(parent_node.world_rotation, node.local_rotation)
        else:
            node.local_rotation = node.world_rotation.copy()
            node.local_pos = node.world_pos.copy()

        # Recurse
        for child_name in node.children_names:
            self._compute_joint_rotation_recursive(child_name)

    def reset_to_rest(self) -> None:
        """Resets all joints to their canonical rest positions, orientations, and local offsets."""
        for node in self.joints.values():
            node.world_pos = node.rest_world_pos.copy()
            if node.parent_name is not None:
                parent_rest = self.joints[node.parent_name].rest_world_pos
                node.local_pos = (node.rest_world_pos - parent_rest).copy()
            else:
                node.local_pos = node.rest_world_pos.copy()
            node.world_rotation = QuaternionMath.identity()
            node.local_rotation = QuaternionMath.identity()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "root_name": self.root_name,
            "joints": {
                name: {
                    "parent": node.parent_name,
                    "children": node.children_names,
                    "rest_world_pos": node.rest_world_pos.tolist(),
                    "world_pos": node.world_pos.tolist(),
                    "local_pos": node.local_pos.tolist(),
                    "world_rotation": node.world_rotation.tolist(),  # [w, x, y, z]
                    "local_rotation": node.local_rotation.tolist(),  # [w, x, y, z]
                }
                for name, node in self.joints.items()
            },
            "bones": [
                {
                    "name": b.name,
                    "parent": b.parent_joint,
                    "child": b.child_joint,
                    "rest_length": float(b.rest_length),
                }
                for b in self.bones.values()
            ],
        }
