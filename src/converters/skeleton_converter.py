"""
Fallback conversion method: Direct skeleton to MediaPipe mapping.
"""

import numpy as np
from typing import Optional, Dict
import logging

from ..loaders.glb_loader import GLBData
from ..loaders.skeleton_extractor import extract_skeleton, Skeleton
from ..mappers.landmark_mapper import LandmarkMapper
from ..converters.render_converter import PoseResult, PoseLandmark
from ..utils.config import LANDMARK_NAMES, CONFIDENCE_THRESHOLDS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SkeletonConverter:
    """Convert GLB to pose using direct skeleton mapping."""

    def __init__(self):
        self.mapper = LandmarkMapper()

    def convert(self, glb_data: GLBData) -> Optional[PoseResult]:
        """
        Convert GLB to pose using skeleton method.

        Args:
            glb_data: Loaded GLB data with skeleton

        Returns:
            PoseResult or None if conversion fails
        """
        if not glb_data.has_skeleton:
            logger.warning("No skeleton data available for skeleton-based conversion")
            return None

        logger.info("Converting using skeleton method")

        # Extract skeleton
        skeleton = extract_skeleton(glb_data.skeleton_data)

        if not skeleton:
            logger.error("Failed to extract skeleton")
            return None

        # Map skeleton joints to landmarks
        landmark_positions, confidence = self.mapper.map_skeleton_to_landmarks(skeleton)

        if confidence < CONFIDENCE_THRESHOLDS["skeleton_method_min"]:
            logger.warning(
                f"Skeleton mapping confidence too low: {confidence:.2f} < "
                f"{CONFIDENCE_THRESHOLDS['skeleton_method_min']}"
            )
            return None

        # Convert to normalized coordinates
        landmarks = self._create_landmarks(landmark_positions, glb_data)

        # Create world landmarks (in meters)
        world_landmarks = self._create_world_landmarks(landmark_positions, glb_data)

        result = PoseResult(
            landmarks=landmarks,
            world_landmarks=world_landmarks,
            confidence=confidence,
            method="skeleton"
        )

        logger.info(f"Skeleton conversion successful with confidence {confidence:.2f}")

        return result

    def _create_landmarks(
        self,
        landmark_positions: Dict[int, np.ndarray],
        glb_data: GLBData
    ) -> list[PoseLandmark]:
        """
        Create normalized landmarks from skeleton positions.

        Args:
            landmark_positions: Mapped landmark positions
            glb_data: GLB data for bounds

        Returns:
            List of PoseLandmark objects
        """
        landmarks = []

        # Get mesh bounds for normalization
        bounds = glb_data.bounds
        min_bound = bounds[0]
        max_bound = bounds[1]
        extent = max_bound - min_bound

        # Normalize to [0, 1]
        for lm_id in range(len(LANDMARK_NAMES)):
            if lm_id in landmark_positions:
                pos = landmark_positions[lm_id]

                # Normalize coordinates
                normalized = (pos - min_bound) / extent

                # Clamp to [0, 1]
                normalized = np.clip(normalized, 0.0, 1.0)

                landmark = PoseLandmark(
                    id=lm_id,
                    name=LANDMARK_NAMES[lm_id],
                    x=normalized[0],
                    y=normalized[1],
                    z=normalized[2],
                    visibility=1.0,  # Skeleton data is always visible
                    presence=1.0
                )
            else:
                # Missing landmark - set to center with low visibility
                landmark = PoseLandmark(
                    id=lm_id,
                    name=LANDMARK_NAMES[lm_id],
                    x=0.5,
                    y=0.5,
                    z=0.5,
                    visibility=0.0,
                    presence=0.0
                )

            landmarks.append(landmark)

        return landmarks

    def _create_world_landmarks(
        self,
        landmark_positions: Dict[int, np.ndarray],
        glb_data: GLBData
    ) -> list[PoseLandmark]:
        """
        Create world landmarks in meters.

        Args:
            landmark_positions: Mapped landmark positions
            glb_data: GLB data

        Returns:
            List of world landmarks
        """
        world_landmarks = []

        # Use hip center as origin
        hip_center = self._get_hip_center(landmark_positions)

        # Convert to meters (assume mesh is in reasonable units)
        # Scale factor: assume average human height is 1.7m
        scale_factor = self._estimate_scale_factor(landmark_positions)

        for lm_id in range(len(LANDMARK_NAMES)):
            if lm_id in landmark_positions:
                pos = landmark_positions[lm_id]

                # Relative to hip center and scaled to meters
                world_pos = (pos - hip_center) * scale_factor

                landmark = PoseLandmark(
                    id=lm_id,
                    name=LANDMARK_NAMES[lm_id],
                    x=world_pos[0],
                    y=world_pos[1],
                    z=world_pos[2],
                    visibility=1.0,
                    presence=1.0
                )
            else:
                # Missing landmark
                landmark = PoseLandmark(
                    id=lm_id,
                    name=LANDMARK_NAMES[lm_id],
                    x=0.0,
                    y=0.0,
                    z=0.0,
                    visibility=0.0,
                    presence=0.0
                )

            world_landmarks.append(landmark)

        return world_landmarks

    def _get_hip_center(self, landmark_positions: Dict[int, np.ndarray]) -> np.ndarray:
        """Get hip center position."""
        from ..utils.config import MediaPipeLandmark

        left_hip = landmark_positions.get(MediaPipeLandmark.LEFT_HIP)
        right_hip = landmark_positions.get(MediaPipeLandmark.RIGHT_HIP)

        if left_hip is not None and right_hip is not None:
            return (left_hip + right_hip) / 2.0
        elif left_hip is not None:
            return left_hip
        elif right_hip is not None:
            return right_hip
        else:
            # Fallback to origin
            return np.array([0.0, 0.0, 0.0])

    def _estimate_scale_factor(self, landmark_positions: Dict[int, np.ndarray]) -> float:
        """
        Estimate scale factor to convert to meters.

        Assumes average human height of 1.7m.

        Args:
            landmark_positions: Mapped landmark positions

        Returns:
            Scale factor
        """
        from ..utils.config import MediaPipeLandmark

        # Try to estimate body height
        nose = landmark_positions.get(MediaPipeLandmark.NOSE)
        left_ankle = landmark_positions.get(MediaPipeLandmark.LEFT_ANKLE)
        right_ankle = landmark_positions.get(MediaPipeLandmark.RIGHT_ANKLE)

        if nose is not None and (left_ankle is not None or right_ankle is not None):
            ankle = left_ankle if left_ankle is not None else right_ankle
            body_height = np.linalg.norm(nose - ankle)

            if body_height > 0:
                # Scale to 1.7m average human height
                return 1.7 / body_height

        # Fallback: assume reasonable scale
        return 1.0

    def can_convert(self, glb_data: GLBData) -> bool:
        """
        Check if skeleton conversion is possible.

        Args:
            glb_data: GLB data to check

        Returns:
            True if skeleton conversion is possible
        """
        if not glb_data.has_skeleton:
            return False

        skeleton = extract_skeleton(glb_data.skeleton_data)
        if not skeleton:
            return False

        # Quick check: do we have enough joints?
        return len(skeleton.joints) >= 10  # Minimum reasonable joint count
