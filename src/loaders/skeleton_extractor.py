"""
Extract skeleton data from GLTF files - joint positions and hierarchy.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Joint:
    """Represents a skeleton joint."""

    def __init__(
        self,
        index: int,
        name: str,
        position: np.ndarray,
        rotation: Optional[np.ndarray] = None,
        scale: Optional[np.ndarray] = None,
        parent_index: Optional[int] = None
    ):
        self.index = index
        self.name = name
        self.position = position
        self.rotation = rotation if rotation is not None else np.array([0, 0, 0, 1])
        self.scale = scale if scale is not None else np.array([1, 1, 1])
        self.parent_index = parent_index
        self.children_indices: List[int] = []

    def __repr__(self) -> str:
        return f"Joint({self.name}, pos={self.position}, parent={self.parent_index})"


class Skeleton:
    """Skeleton with joints and hierarchy."""

    def __init__(self, joints: List[Joint]):
        self.joints = joints
        self._build_hierarchy()

    def _build_hierarchy(self):
        """Build parent-child relationships."""
        for joint in self.joints:
            if joint.parent_index is not None:
                parent = self.joints[joint.parent_index]
                parent.children_indices.append(joint.index)

    def get_joint_by_name(self, name: str) -> Optional[Joint]:
        """Find joint by name (case-insensitive)."""
        name_lower = name.lower()
        for joint in self.joints:
            if joint.name.lower() == name_lower:
                return joint
        return None

    def get_joint_by_index(self, index: int) -> Optional[Joint]:
        """Find joint by index."""
        if 0 <= index < len(self.joints):
            return self.joints[index]
        return None

    def find_joints_fuzzy(self, name_pattern: str) -> List[Joint]:
        """Find joints with names containing the pattern (case-insensitive)."""
        pattern_lower = name_pattern.lower()
        return [j for j in self.joints if pattern_lower in j.name.lower()]

    def get_world_positions(self) -> Dict[str, np.ndarray]:
        """
        Get world-space positions for all joints.

        Returns:
            Dictionary mapping joint names to world positions
        """
        world_positions = {}

        for joint in self.joints:
            if joint.parent_index is None:
                # Root joint
                world_positions[joint.name] = joint.position.copy()
            else:
                # Transform by parent
                parent = self.joints[joint.parent_index]
                parent_world_pos = world_positions[parent.name]
                world_positions[joint.name] = parent_world_pos + joint.position

        return world_positions


def extract_skeleton(skeleton_data: Dict[str, Any]) -> Optional[Skeleton]:
    """
    Extract skeleton from GLTF data.

    Args:
        skeleton_data: Skeleton data from glb_loader

    Returns:
        Skeleton object or None if extraction fails
    """
    if not skeleton_data.get("has_skins"):
        return None

    try:
        gltf = skeleton_data.get("gltf")
        if not gltf:
            return None

        joints = []

        # Get nodes that are joints
        if not gltf.skins or len(gltf.skins) == 0:
            return None

        # Use first skin
        skin = gltf.skins[0]
        joint_indices = skin.joints

        # Extract joint data from nodes
        for joint_idx, node_idx in enumerate(joint_indices):
            if node_idx >= len(gltf.nodes):
                continue

            node = gltf.nodes[node_idx]

            # Get joint name
            name = node.name if node.name else f"joint_{joint_idx}"

            # Get translation (position)
            if node.translation is not None:
                position = np.array(node.translation, dtype=np.float32)
            else:
                position = np.array([0.0, 0.0, 0.0], dtype=np.float32)

            # Get rotation (quaternion)
            if node.rotation is not None:
                rotation = np.array(node.rotation, dtype=np.float32)
            else:
                rotation = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

            # Get scale
            if node.scale is not None:
                scale = np.array(node.scale, dtype=np.float32)
            else:
                scale = np.array([1.0, 1.0, 1.0], dtype=np.float32)

            # Find parent (look for parent in joint hierarchy)
            parent_index = None
            for other_idx, other_node_idx in enumerate(joint_indices):
                if other_idx == joint_idx:
                    continue
                other_node = gltf.nodes[other_node_idx]
                if other_node.children and node_idx in other_node.children:
                    parent_index = other_idx
                    break

            joint = Joint(
                index=joint_idx,
                name=name,
                position=position,
                rotation=rotation,
                scale=scale,
                parent_index=parent_index
            )
            joints.append(joint)

        if not joints:
            return None

        skeleton = Skeleton(joints)
        logger.info(f"Extracted skeleton with {len(joints)} joints")

        return skeleton

    except Exception as e:
        logger.error(f"Failed to extract skeleton: {e}")
        return None


def get_skeleton_info(skeleton: Skeleton) -> Dict[str, Any]:
    """
    Get summary information about the skeleton.

    Args:
        skeleton: Skeleton object

    Returns:
        Dictionary with skeleton information
    """
    joint_names = [j.name for j in skeleton.joints]
    root_joints = [j for j in skeleton.joints if j.parent_index is None]

    return {
        "joint_count": len(skeleton.joints),
        "joint_names": joint_names,
        "root_joints": [j.name for j in root_joints],
        "has_hierarchy": any(j.parent_index is not None for j in skeleton.joints),
    }
