"""
Pose quality validation - anatomical constraints and quality checks.
"""

import numpy as np
from typing import List, Dict, Tuple, Any
import logging

from ..converters.render_converter import PoseResult, PoseLandmark
from ..utils.config import (
    BILATERAL_PAIRS,
    BONE_LENGTH_CONSTRAINTS,
    MediaPipeLandmark,
    CONFIDENCE_THRESHOLDS
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ValidationResult:
    """Container for validation results."""

    def __init__(
        self,
        is_valid: bool,
        confidence: float,
        issues: List[str],
        warnings: List[str]
    ):
        self.is_valid = is_valid
        self.confidence = confidence
        self.issues = issues
        self.warnings = warnings

    def __repr__(self) -> str:
        status = "VALID" if self.is_valid else "INVALID"
        return f"ValidationResult({status}, confidence={self.confidence:.2f}, issues={len(self.issues)})"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "is_valid": bool(self.is_valid),
            "confidence": float(self.confidence),
            "issues": list(self.issues),
            "warnings": list(self.warnings),
        }


class PoseValidator:
    """Validates pose quality and anatomical plausibility."""

    def __init__(self):
        pass

    def validate(self, pose_result: PoseResult) -> ValidationResult:
        """
        Validate pose result for quality and anatomical plausibility.

        Args:
            pose_result: Pose conversion result

        Returns:
            ValidationResult with issues and confidence
        """
        issues = []
        warnings = []

        # Check landmark completeness
        completeness_score = self._check_completeness(pose_result.landmarks)
        if completeness_score < 0.8:
            issues.append(
                f"Incomplete landmarks: only {completeness_score*100:.1f}% present"
            )

        # Check visibility scores
        visibility_score = self._check_visibility(pose_result.landmarks)
        if visibility_score < CONFIDENCE_THRESHOLDS["landmark_visibility_min"]:
            warnings.append(
                f"Low average visibility: {visibility_score:.2f}"
            )

        # Check bilateral symmetry
        symmetry_score, symmetry_issues = self._check_symmetry(pose_result.landmarks)
        if symmetry_score < 0.7:
            warnings.append(f"Bilateral asymmetry detected (score: {symmetry_score:.2f})")
            warnings.extend(symmetry_issues)

        # Check anatomical constraints (bone lengths)
        if pose_result.world_landmarks:
            anatomy_score, anatomy_issues = self._check_anatomy(pose_result.world_landmarks)
            if anatomy_score < 0.7:
                warnings.append(f"Anatomical constraint violations (score: {anatomy_score:.2f})")
                warnings.extend(anatomy_issues)

        # Check joint angle plausibility
        angle_score, angle_issues = self._check_joint_angles(pose_result.landmarks)
        if angle_score < 0.8:
            warnings.append(f"Implausible joint angles detected (score: {angle_score:.2f})")
            warnings.extend(angle_issues)

        # Calculate overall confidence
        scores = [completeness_score, visibility_score, symmetry_score]
        if pose_result.world_landmarks:
            scores.append(anatomy_score)
        scores.append(angle_score)

        overall_confidence = np.mean(scores)

        # Determine validity
        is_valid = (
            len(issues) == 0 and
            overall_confidence >= CONFIDENCE_THRESHOLDS["pose_validation_min"]
        )

        return ValidationResult(
            is_valid=is_valid,
            confidence=overall_confidence,
            issues=issues,
            warnings=warnings
        )

    def _check_completeness(self, landmarks: List[PoseLandmark]) -> float:
        """Check what percentage of landmarks are present."""
        present_count = sum(1 for lm in landmarks if lm.presence > 0.5)
        return present_count / len(landmarks)

    def _check_visibility(self, landmarks: List[PoseLandmark]) -> float:
        """Check average visibility score."""
        visible_landmarks = [lm for lm in landmarks if lm.presence > 0.5]
        if not visible_landmarks:
            return 0.0

        avg_visibility = np.mean([lm.visibility for lm in visible_landmarks])
        return avg_visibility

    def _check_symmetry(
        self,
        landmarks: List[PoseLandmark]
    ) -> Tuple[float, List[str]]:
        """
        Check bilateral symmetry (left/right limb similarity).

        Returns:
            Tuple of (symmetry_score, issues)
        """
        issues = []
        distances = []

        for left_idx, right_idx in BILATERAL_PAIRS:
            left = landmarks[left_idx]
            right = landmarks[right_idx]

            # Skip if either landmark is not present
            if left.presence < 0.5 or right.presence < 0.5:
                continue

            # Calculate distance from body center (x=0.5)
            left_dist = abs(left.x - 0.5)
            right_dist = abs(right.x - 0.5)

            # Check symmetry
            if max(left_dist, right_dist) > 0:
                ratio = min(left_dist, right_dist) / max(left_dist, right_dist)
                distances.append(ratio)

                if ratio < 0.7:
                    issues.append(
                        f"Asymmetry: {left.name} vs {right.name} (ratio: {ratio:.2f})"
                    )

        if not distances:
            return 1.0, issues

        symmetry_score = np.mean(distances)
        return symmetry_score, issues

    def _check_anatomy(
        self,
        world_landmarks: List[PoseLandmark]
    ) -> Tuple[float, List[str]]:
        """
        Check anatomical constraints (bone length ratios).

        Returns:
            Tuple of (anatomy_score, issues)
        """
        issues = []
        valid_ratios = []

        # Estimate body height
        body_height = self._estimate_body_height(world_landmarks)
        if body_height <= 0:
            return 0.5, ["Could not estimate body height"]

        for joint1_idx, joint2_idx, min_ratio, max_ratio in BONE_LENGTH_CONSTRAINTS:
            lm1 = world_landmarks[joint1_idx]
            lm2 = world_landmarks[joint2_idx]

            # Skip if either landmark is not present
            if lm1.presence < 0.5 or lm2.presence < 0.5:
                continue

            # Calculate bone length
            bone_length = np.sqrt(
                (lm1.x - lm2.x)**2 +
                (lm1.y - lm2.y)**2 +
                (lm1.z - lm2.z)**2
            )

            # Calculate ratio to body height
            ratio = bone_length / body_height

            # Check constraints
            if min_ratio <= ratio <= max_ratio:
                valid_ratios.append(1.0)
            else:
                valid_ratios.append(0.0)
                issues.append(
                    f"Bone length issue: {lm1.name}-{lm2.name} "
                    f"(ratio: {ratio:.3f}, expected: {min_ratio:.3f}-{max_ratio:.3f})"
                )

        if not valid_ratios:
            return 1.0, issues

        anatomy_score = np.mean(valid_ratios)
        return anatomy_score, issues

    def _check_joint_angles(
        self,
        landmarks: List[PoseLandmark]
    ) -> Tuple[float, List[str]]:
        """
        Check if joint angles are physically plausible.

        Returns:
            Tuple of (angle_score, issues)
        """
        issues = []
        valid_angles = []

        # Define joint angle constraints (joint, parent, child, min_angle, max_angle)
        angle_constraints = [
            # Elbow angles (should not be inverted)
            (MediaPipeLandmark.LEFT_ELBOW, MediaPipeLandmark.LEFT_SHOULDER,
             MediaPipeLandmark.LEFT_WRIST, 0, 180),
            (MediaPipeLandmark.RIGHT_ELBOW, MediaPipeLandmark.RIGHT_SHOULDER,
             MediaPipeLandmark.RIGHT_WRIST, 0, 180),
            # Knee angles
            (MediaPipeLandmark.LEFT_KNEE, MediaPipeLandmark.LEFT_HIP,
             MediaPipeLandmark.LEFT_ANKLE, 0, 180),
            (MediaPipeLandmark.RIGHT_KNEE, MediaPipeLandmark.RIGHT_HIP,
             MediaPipeLandmark.RIGHT_ANKLE, 0, 180),
        ]

        for joint_idx, parent_idx, child_idx, min_angle, max_angle in angle_constraints:
            joint = landmarks[joint_idx]
            parent = landmarks[parent_idx]
            child = landmarks[child_idx]

            # Skip if any landmark is not present
            if (joint.presence < 0.5 or parent.presence < 0.5 or child.presence < 0.5):
                continue

            # Calculate angle
            angle = self._calculate_angle(
                np.array([parent.x, parent.y, parent.z]),
                np.array([joint.x, joint.y, joint.z]),
                np.array([child.x, child.y, child.z])
            )

            # Check constraints
            if min_angle <= angle <= max_angle:
                valid_angles.append(1.0)
            else:
                valid_angles.append(0.0)
                issues.append(
                    f"Implausible angle at {joint.name}: {angle:.1f}° "
                    f"(expected: {min_angle}-{max_angle}°)"
                )

        if not valid_angles:
            return 1.0, issues

        angle_score = np.mean(valid_angles)
        return angle_score, issues

    def _estimate_body_height(self, world_landmarks: List[PoseLandmark]) -> float:
        """Estimate body height from world landmarks."""
        nose = world_landmarks[MediaPipeLandmark.NOSE]
        left_ankle = world_landmarks[MediaPipeLandmark.LEFT_ANKLE]
        right_ankle = world_landmarks[MediaPipeLandmark.RIGHT_ANKLE]

        if nose.presence < 0.5:
            return 0.0

        # Use whichever ankle is present
        ankle = None
        if left_ankle.presence >= 0.5:
            ankle = left_ankle
        elif right_ankle.presence >= 0.5:
            ankle = right_ankle

        if ankle is None:
            return 0.0

        # Calculate distance
        height = np.sqrt(
            (nose.x - ankle.x)**2 +
            (nose.y - ankle.y)**2 +
            (nose.z - ankle.z)**2
        )

        return height

    def _calculate_angle(
        self,
        p1: np.ndarray,
        p2: np.ndarray,
        p3: np.ndarray
    ) -> float:
        """
        Calculate angle at p2 formed by p1-p2-p3.

        Returns:
            Angle in degrees
        """
        v1 = p1 - p2
        v2 = p3 - p2

        # Normalize
        v1_norm = np.linalg.norm(v1)
        v2_norm = np.linalg.norm(v2)

        if v1_norm == 0 or v2_norm == 0:
            return 0.0

        v1 = v1 / v1_norm
        v2 = v2 / v2_norm

        # Calculate angle
        cos_angle = np.clip(np.dot(v1, v2), -1.0, 1.0)
        angle = np.degrees(np.arccos(cos_angle))

        return angle


def validate_pose(pose_result: PoseResult) -> ValidationResult:
    """
    Convenience function to validate a pose result.

    Args:
        pose_result: Pose conversion result

    Returns:
        ValidationResult
    """
    validator = PoseValidator()
    return validator.validate(pose_result)
