"""
Map skeleton joints to MediaPipe landmarks using fuzzy matching.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

from ..loaders.skeleton_extractor import Skeleton, Joint
from ..utils.config import JOINT_NAME_MAPPING, MediaPipeLandmark, LANDMARK_NAMES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LandmarkMapper:
    """Maps skeleton joints to MediaPipe landmarks."""

    def __init__(self):
        self.landmark_mapping = JOINT_NAME_MAPPING

    def map_skeleton_to_landmarks(
        self,
        skeleton: Skeleton
    ) -> Tuple[Dict[int, np.ndarray], float]:
        """
        Map skeleton joints to MediaPipe landmark positions.

        Args:
            skeleton: Skeleton with joints

        Returns:
            Tuple of (landmark_dict, confidence):
                - landmark_dict: Maps landmark ID to 3D position
                - confidence: Overall mapping confidence (0-1)
        """
        world_positions = skeleton.get_world_positions()
        landmark_positions = {}
        matched_count = 0

        # Try to match each MediaPipe landmark
        for lm_id, lm_name in LANDMARK_NAMES.items():
            position = self._find_landmark_position(lm_name, skeleton, world_positions)

            if position is not None:
                landmark_positions[lm_id] = position
                matched_count += 1
                logger.debug(f"Mapped {lm_name} (ID {lm_id})")
            else:
                # Try interpolation for missing landmarks
                interpolated = self._interpolate_landmark(lm_id, landmark_positions, skeleton)
                if interpolated is not None:
                    landmark_positions[lm_id] = interpolated
                    logger.debug(f"Interpolated {lm_name} (ID {lm_id})")
                else:
                    logger.debug(f"Could not find or interpolate {lm_name} (ID {lm_id})")

        # Calculate confidence based on coverage
        total_landmarks = len(LANDMARK_NAMES)
        confidence = len(landmark_positions) / total_landmarks

        logger.info(
            f"Mapped {len(landmark_positions)}/{total_landmarks} landmarks "
            f"(confidence: {confidence:.2f})"
        )

        return landmark_positions, confidence

    def _find_landmark_position(
        self,
        landmark_name: str,
        skeleton: Skeleton,
        world_positions: Dict[str, np.ndarray]
    ) -> Optional[np.ndarray]:
        """
        Find position for a specific landmark.

        Args:
            landmark_name: MediaPipe landmark name
            skeleton: Skeleton object
            world_positions: Joint world positions

        Returns:
            3D position or None if not found
        """
        # Get possible joint names for this landmark
        possible_names = self.landmark_mapping.get(landmark_name, [])

        # Try exact match first
        for joint_name in possible_names:
            if joint_name in world_positions:
                return world_positions[joint_name]

        # Try fuzzy match (case-insensitive, partial matching)
        for joint_name in possible_names:
            matching_joints = skeleton.find_joints_fuzzy(joint_name)
            if matching_joints:
                # Use first match
                return world_positions.get(matching_joints[0].name)

        # Try finding by common patterns
        for joint_name, position in world_positions.items():
            joint_lower = joint_name.lower()
            for pattern in possible_names:
                pattern_lower = pattern.lower()
                if pattern_lower in joint_lower or joint_lower in pattern_lower:
                    return position

        return None

    def _interpolate_landmark(
        self,
        landmark_id: int,
        landmark_positions: Dict[int, np.ndarray],
        skeleton: Skeleton
    ) -> Optional[np.ndarray]:
        """
        Interpolate missing landmark from nearby landmarks.

        Args:
            landmark_id: MediaPipe landmark ID to interpolate
            landmark_positions: Already mapped landmarks
            skeleton: Skeleton object

        Returns:
            Interpolated 3D position or None
        """
        lm = MediaPipeLandmark

        # Define interpolation rules
        interpolation_rules = {
            # Face landmarks (nose, eyes, ears)
            lm.NOSE: [(lm.LEFT_EYE, lm.RIGHT_EYE)],  # Midpoint of eyes
            lm.LEFT_EYE_INNER: [(lm.NOSE, lm.LEFT_EYE)],
            lm.LEFT_EYE_OUTER: [(lm.LEFT_EYE, lm.LEFT_EAR)],
            lm.RIGHT_EYE_INNER: [(lm.NOSE, lm.RIGHT_EYE)],
            lm.RIGHT_EYE_OUTER: [(lm.RIGHT_EYE, lm.RIGHT_EAR)],
            lm.MOUTH_LEFT: [(lm.NOSE, lm.LEFT_EAR)],
            lm.MOUTH_RIGHT: [(lm.NOSE, lm.RIGHT_EAR)],

            # Hand landmarks (estimate from wrist)
            lm.LEFT_PINKY: [(lm.LEFT_WRIST,)],  # Same as wrist
            lm.LEFT_INDEX: [(lm.LEFT_WRIST,)],
            lm.LEFT_THUMB: [(lm.LEFT_WRIST,)],
            lm.RIGHT_PINKY: [(lm.RIGHT_WRIST,)],
            lm.RIGHT_INDEX: [(lm.RIGHT_WRIST,)],
            lm.RIGHT_THUMB: [(lm.RIGHT_WRIST,)],

            # Foot landmarks (estimate from ankle)
            lm.LEFT_HEEL: [(lm.LEFT_ANKLE,)],
            lm.LEFT_FOOT_INDEX: [(lm.LEFT_ANKLE,)],
            lm.RIGHT_HEEL: [(lm.RIGHT_ANKLE,)],
            lm.RIGHT_FOOT_INDEX: [(lm.RIGHT_ANKLE,)],
        }

        if landmark_id not in interpolation_rules:
            return None

        rules = interpolation_rules[landmark_id]

        for rule in rules:
            # Check if all required landmarks are available
            if all(lm_id in landmark_positions for lm_id in rule):
                if len(rule) == 1:
                    # Use same position
                    return landmark_positions[rule[0]].copy()
                elif len(rule) == 2:
                    # Midpoint
                    pos1 = landmark_positions[rule[0]]
                    pos2 = landmark_positions[rule[1]]
                    return (pos1 + pos2) / 2.0
                elif len(rule) == 3:
                    # Average of three points
                    pos1 = landmark_positions[rule[0]]
                    pos2 = landmark_positions[rule[1]]
                    pos3 = landmark_positions[rule[2]]
                    return (pos1 + pos2 + pos3) / 3.0

        return None

    def get_mapping_report(self, skeleton: Skeleton) -> str:
        """
        Generate a report of joint to landmark mapping.

        Args:
            skeleton: Skeleton object

        Returns:
            Human-readable mapping report
        """
        world_positions = skeleton.get_world_positions()
        report_lines = ["Skeleton to MediaPipe Landmark Mapping:", ""]

        for lm_id, lm_name in LANDMARK_NAMES.items():
            position = self._find_landmark_position(lm_name, skeleton, world_positions)

            if position is not None:
                # Find which joint was matched
                for joint_name, joint_pos in world_positions.items():
                    if np.allclose(position, joint_pos):
                        report_lines.append(f"  {lm_name:20s} -> {joint_name}")
                        break
            else:
                report_lines.append(f"  {lm_name:20s} -> NOT FOUND")

        return "\n".join(report_lines)
