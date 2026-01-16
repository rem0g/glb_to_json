"""
Coordinate transformation utilities for converting between
GLB world space and MediaPipe coordinate systems.
"""

import numpy as np
from typing import List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CoordinateTransformer:
    """Transform coordinates between different coordinate systems."""

    def __init__(self):
        pass

    def glb_to_normalized(
        self,
        positions: np.ndarray,
        bounds: np.ndarray
    ) -> np.ndarray:
        """
        Convert GLB world coordinates to MediaPipe normalized [0,1] space.

        Args:
            positions: Array of 3D positions (N, 3)
            bounds: Bounding box [[min_x, min_y, min_z], [max_x, max_y, max_z]]

        Returns:
            Normalized positions in [0,1] range
        """
        min_bound = bounds[0]
        max_bound = bounds[1]
        extent = max_bound - min_bound

        # Avoid division by zero
        extent = np.where(extent == 0, 1.0, extent)

        # Normalize to [0, 1]
        normalized = (positions - min_bound) / extent

        # Clamp to [0, 1]
        normalized = np.clip(normalized, 0.0, 1.0)

        return normalized

    def glb_to_world_landmarks(
        self,
        positions: np.ndarray,
        origin: np.ndarray,
        scale_factor: float = 1.0
    ) -> np.ndarray:
        """
        Convert GLB coordinates to MediaPipe world landmarks (meters).

        Args:
            positions: Array of 3D positions (N, 3)
            origin: Origin point (typically hip center)
            scale_factor: Scale factor to convert to meters

        Returns:
            World landmark positions in meters
        """
        # Make relative to origin
        relative = positions - origin

        # Scale to meters
        world = relative * scale_factor

        return world

    def estimate_depth_from_hip(
        self,
        positions: np.ndarray,
        hip_position: np.ndarray
    ) -> np.ndarray:
        """
        Compute relative depth (z-coordinate) from hip center.

        Args:
            positions: Array of 3D positions (N, 3)
            hip_position: Hip center position

        Returns:
            Relative depth values
        """
        return positions[:, 2] - hip_position[2]

    def convert_coordinate_system(
        self,
        positions: np.ndarray,
        from_system: str = "y_up",
        to_system: str = "y_up"
    ) -> np.ndarray:
        """
        Convert between different coordinate system conventions.

        Args:
            positions: Array of 3D positions (N, 3)
            from_system: Source coordinate system ("y_up" or "z_up")
            to_system: Target coordinate system ("y_up" or "z_up")

        Returns:
            Converted positions
        """
        if from_system == to_system:
            return positions.copy()

        converted = positions.copy()

        if from_system == "z_up" and to_system == "y_up":
            # Z-up to Y-up: swap Y and Z, negate new Z
            converted[:, [1, 2]] = converted[:, [2, 1]]
            converted[:, 2] = -converted[:, 2]

        elif from_system == "y_up" and to_system == "z_up":
            # Y-up to Z-up: swap Y and Z, negate new Y
            converted[:, [1, 2]] = converted[:, [2, 1]]
            converted[:, 1] = -converted[:, 1]

        return converted

    def normalize_skeleton_scale(
        self,
        positions: np.ndarray,
        reference_height: float = 1.7
    ) -> Tuple[np.ndarray, float]:
        """
        Normalize skeleton to standard scale based on body height.

        Args:
            positions: Array of 3D positions (N, 3)
            reference_height: Target height in meters (default 1.7m)

        Returns:
            Tuple of (normalized_positions, scale_factor)
        """
        # Estimate body height (max Y extent)
        min_y = np.min(positions[:, 1])
        max_y = np.max(positions[:, 1])
        body_height = max_y - min_y

        if body_height <= 0:
            logger.warning("Invalid body height, using scale factor 1.0")
            return positions.copy(), 1.0

        # Calculate scale factor
        scale_factor = reference_height / body_height

        # Apply scaling
        normalized = positions * scale_factor

        return normalized, scale_factor

    def apply_transform_matrix(
        self,
        positions: np.ndarray,
        matrix: np.ndarray
    ) -> np.ndarray:
        """
        Apply a 4x4 transformation matrix to positions.

        Args:
            positions: Array of 3D positions (N, 3)
            matrix: 4x4 transformation matrix

        Returns:
            Transformed positions
        """
        # Convert to homogeneous coordinates
        ones = np.ones((positions.shape[0], 1))
        homogeneous = np.hstack([positions, ones])

        # Apply transformation
        transformed = (matrix @ homogeneous.T).T

        # Convert back to 3D
        return transformed[:, :3]

    def compute_hip_center(
        self,
        left_hip: Optional[np.ndarray],
        right_hip: Optional[np.ndarray]
    ) -> np.ndarray:
        """
        Compute hip center from left and right hip positions.

        Args:
            left_hip: Left hip position (3,)
            right_hip: Right hip position (3,)

        Returns:
            Hip center position
        """
        if left_hip is not None and right_hip is not None:
            return (left_hip + right_hip) / 2.0
        elif left_hip is not None:
            return left_hip
        elif right_hip is not None:
            return right_hip
        else:
            return np.array([0.0, 0.0, 0.0])


def transform_pose_to_mediapipe(
    landmark_positions: List[np.ndarray],
    bounds: np.ndarray
) -> List[np.ndarray]:
    """
    Transform a list of landmark positions to MediaPipe format.

    Args:
        landmark_positions: List of 3D positions
        bounds: Mesh bounding box

    Returns:
        List of normalized positions
    """
    transformer = CoordinateTransformer()

    positions_array = np.array(landmark_positions)
    normalized = transformer.glb_to_normalized(positions_array, bounds)

    return [normalized[i] for i in range(len(normalized))]


def estimate_scale_to_meters(
    landmark_positions: List[np.ndarray],
    nose_idx: int = 0,
    ankle_idx: int = 27,
    reference_height: float = 1.7
) -> float:
    """
    Estimate scale factor to convert to meters.

    Args:
        landmark_positions: List of 3D positions
        nose_idx: Index of nose landmark
        ankle_idx: Index of ankle landmark
        reference_height: Reference human height in meters

    Returns:
        Scale factor
    """
    if len(landmark_positions) <= max(nose_idx, ankle_idx):
        return 1.0

    nose = landmark_positions[nose_idx]
    ankle = landmark_positions[ankle_idx]

    body_height = np.linalg.norm(nose - ankle)

    if body_height > 0:
        return reference_height / body_height

    return 1.0
