"""
Export pose results to MediaPipe JSON format.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import logging

from ..converters.render_converter import PoseResult
from ..validators.pose_validator import ValidationResult

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class JSONExporter:
    """Export pose results to JSON format."""

    def __init__(self):
        pass

    def export(
        self,
        pose_result: PoseResult,
        output_path: str,
        source_file: Optional[str] = None,
        validation_result: Optional[ValidationResult] = None,
        include_metadata: bool = True,
        frame_index: Optional[int] = None,
        frame_time: Optional[float] = None
    ):
        """
        Export pose result to JSON file.

        Args:
            pose_result: Pose conversion result
            output_path: Output JSON file path
            source_file: Source GLB file path
            validation_result: Optional validation result
            include_metadata: Whether to include metadata section
            frame_index: Optional animation frame index
            frame_time: Optional animation frame time in seconds
        """
        # Build JSON structure
        data = self._build_json_structure(
            pose_result,
            source_file,
            validation_result,
            include_metadata,
            frame_index,
            frame_time
        )

        # Write to file
        output_path_obj = Path(output_path)
        output_path_obj.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"Exported pose to: {output_path}")

    def export_string(
        self,
        pose_result: PoseResult,
        source_file: Optional[str] = None,
        validation_result: Optional[ValidationResult] = None,
        include_metadata: bool = True
    ) -> str:
        """
        Export pose result to JSON string.

        Args:
            pose_result: Pose conversion result
            source_file: Source GLB file path
            validation_result: Optional validation result
            include_metadata: Whether to include metadata section

        Returns:
            JSON string
        """
        data = self._build_json_structure(
            pose_result,
            source_file,
            validation_result,
            include_metadata
        )

        return json.dumps(data, indent=2)

    def _build_json_structure(
        self,
        pose_result: PoseResult,
        source_file: Optional[str],
        validation_result: Optional[ValidationResult],
        include_metadata: bool,
        frame_index: Optional[int] = None,
        frame_time: Optional[float] = None
    ) -> Dict[str, Any]:
        """Build the JSON data structure."""
        data = {
            "pose_landmarks": [lm.to_dict() for lm in pose_result.landmarks],
        }

        # Add world landmarks if available
        if pose_result.world_landmarks:
            data["pose_world_landmarks"] = [
                lm.to_dict() for lm in pose_result.world_landmarks
            ]

        # Add hand landmarks if detected
        if pose_result.left_hand_landmarks:
            data["left_hand_landmarks"] = [lm.to_dict() for lm in pose_result.left_hand_landmarks]
            if pose_result.left_hand_world_landmarks:
                data["left_hand_world_landmarks"] = [lm.to_dict() for lm in pose_result.left_hand_world_landmarks]

        if pose_result.right_hand_landmarks:
            data["right_hand_landmarks"] = [lm.to_dict() for lm in pose_result.right_hand_landmarks]
            if pose_result.right_hand_world_landmarks:
                data["right_hand_world_landmarks"] = [lm.to_dict() for lm in pose_result.right_hand_world_landmarks]

        # Add metadata
        if include_metadata:
            metadata = {
                "method": pose_result.method,
                "confidence": float(pose_result.confidence),
                "timestamp": datetime.now().isoformat(),
            }

            if source_file:
                metadata["source_file"] = str(source_file)

            # Add animation frame metadata
            if frame_index is not None:
                metadata["frame_index"] = frame_index
            if frame_time is not None:
                metadata["frame_time"] = float(frame_time)

            # Add hand detection metadata
            if pose_result.left_hand_landmarks or pose_result.right_hand_landmarks:
                metadata["has_left_hand"] = bool(pose_result.left_hand_landmarks)
                metadata["has_right_hand"] = bool(pose_result.right_hand_landmarks)

                if pose_result.left_hand_landmarks:
                    metadata["left_hand_confidence"] = float(pose_result.left_hand_confidence)

                if pose_result.right_hand_landmarks:
                    metadata["right_hand_confidence"] = float(pose_result.right_hand_confidence)

            if validation_result:
                metadata["validation"] = validation_result.to_dict()

            data["metadata"] = metadata

        return data


def export_pose(
    pose_result: PoseResult,
    output_path: str,
    source_file: Optional[str] = None,
    validation_result: Optional[ValidationResult] = None
):
    """
    Convenience function to export pose result.

    Args:
        pose_result: Pose conversion result
        output_path: Output JSON file path
        source_file: Source GLB file path
        validation_result: Optional validation result
    """
    exporter = JSONExporter()
    exporter.export(
        pose_result,
        output_path,
        source_file=source_file,
        validation_result=validation_result
    )


def export_pose_string(
    pose_result: PoseResult,
    source_file: Optional[str] = None,
    validation_result: Optional[ValidationResult] = None
) -> str:
    """
    Convenience function to export pose result to string.

    Args:
        pose_result: Pose conversion result
        source_file: Source GLB file path
        validation_result: Optional validation result

    Returns:
        JSON string
    """
    exporter = JSONExporter()
    return exporter.export_string(
        pose_result,
        source_file=source_file,
        validation_result=validation_result
    )
