"""
Primary conversion method: Rendering + MediaPipe Pose Detection.
"""

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from typing import List, Tuple, Dict, Optional, Any
import logging
import tempfile
import os
from PIL import Image

from ..renderers.mesh_renderer import MeshRenderer
from ..loaders.glb_loader import GLBData
from ..utils.config import LANDMARK_NAMES, HAND_LANDMARK_NAMES, CONFIDENCE_THRESHOLDS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PoseLandmark:
    """Represents a single pose landmark."""

    def __init__(
        self,
        id: int,
        name: str,
        x: float,
        y: float,
        z: float,
        visibility: float = 1.0,
        presence: float = 1.0
    ):
        self.id = id
        self.name = name
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility
        self.presence = presence

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON export."""
        return {
            "id": self.id,
            "name": self.name,
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "visibility": float(self.visibility),
            "presence": float(self.presence),
        }


class HandLandmark:
    """Represents a single hand landmark."""

    def __init__(
        self,
        id: int,
        name: str,
        x: float,
        y: float,
        z: float,
        visibility: float = 1.0,
        presence: float = 1.0
    ):
        self.id = id
        self.name = name
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility
        self.presence = presence

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON export."""
        return {
            "id": self.id,
            "name": self.name,
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "visibility": float(self.visibility),
            "presence": float(self.presence),
        }


class PoseResult:
    """Container for pose detection results."""

    def __init__(
        self,
        landmarks: List[PoseLandmark],
        world_landmarks: Optional[List[PoseLandmark]] = None,
        confidence: float = 0.0,
        method: str = "render",
        left_hand_landmarks: Optional[List[HandLandmark]] = None,
        left_hand_world_landmarks: Optional[List[HandLandmark]] = None,
        right_hand_landmarks: Optional[List[HandLandmark]] = None,
        right_hand_world_landmarks: Optional[List[HandLandmark]] = None,
        left_hand_confidence: float = 0.0,
        right_hand_confidence: float = 0.0
    ):
        self.landmarks = landmarks
        self.world_landmarks = world_landmarks or []
        self.confidence = confidence
        self.method = method
        self.left_hand_landmarks = left_hand_landmarks or []
        self.left_hand_world_landmarks = left_hand_world_landmarks or []
        self.right_hand_landmarks = right_hand_landmarks or []
        self.right_hand_world_landmarks = right_hand_world_landmarks or []
        self.left_hand_confidence = left_hand_confidence
        self.right_hand_confidence = right_hand_confidence

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON export."""
        result = {
            "pose_landmarks": [lm.to_dict() for lm in self.landmarks],
            "pose_world_landmarks": [lm.to_dict() for lm in self.world_landmarks],
            "confidence": float(self.confidence),
            "method": self.method,
        }

        # Add hand landmarks if detected
        if self.left_hand_landmarks:
            result["left_hand_landmarks"] = [lm.to_dict() for lm in self.left_hand_landmarks]
            result["left_hand_world_landmarks"] = [lm.to_dict() for lm in self.left_hand_world_landmarks]
            result["left_hand_confidence"] = float(self.left_hand_confidence)

        if self.right_hand_landmarks:
            result["right_hand_landmarks"] = [lm.to_dict() for lm in self.right_hand_landmarks]
            result["right_hand_world_landmarks"] = [lm.to_dict() for lm in self.right_hand_world_landmarks]
            result["right_hand_confidence"] = float(self.right_hand_confidence)

        return result


class RenderConverter:
    """Convert GLB to pose using rendering + MediaPipe detection."""

    def __init__(self):
        # Initialize MediaPipe Pose Landmarker
        pose_model_path = self._get_pose_model_path()

        pose_base_options = python.BaseOptions(model_asset_path=pose_model_path)
        pose_options = vision.PoseLandmarkerOptions(
            base_options=pose_base_options,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.pose_detector = vision.PoseLandmarker.create_from_options(pose_options)

        # Initialize MediaPipe Hand Landmarker
        hand_model_path = self._get_hand_model_path()

        hand_base_options = python.BaseOptions(model_asset_path=hand_model_path)
        hand_options = vision.HandLandmarkerOptions(
            base_options=hand_base_options,
            num_hands=2,  # Detect up to 2 hands
            min_hand_detection_confidence=CONFIDENCE_THRESHOLDS["hand_detection_min"],
            min_hand_presence_confidence=CONFIDENCE_THRESHOLDS["hand_detection_min"],
            min_tracking_confidence=CONFIDENCE_THRESHOLDS["hand_detection_min"]
        )
        self.hand_detector = vision.HandLandmarker.create_from_options(hand_options)

        self.renderer = MeshRenderer()

    def _get_pose_model_path(self) -> str:
        """Get or download the pose landmarker model."""
        # Check if model exists in current directory
        model_name = "pose_landmarker_heavy.task"
        if os.path.exists(model_name):
            return model_name

        # Try common locations
        possible_paths = [
            f"/tmp/{model_name}",
            f"models/{model_name}",
        ]

        for path in possible_paths:
            if os.path.exists(path):
                return path

        # Download from MediaPipe
        logger.info("Downloading pose landmarker model...")
        import urllib.request
        url = f"https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/{model_name}"
        download_path = f"/tmp/{model_name}"

        try:
            urllib.request.urlretrieve(url, download_path)
            logger.info(f"Model downloaded to {download_path}")
            return download_path
        except Exception as e:
            logger.error(f"Failed to download model: {e}")
            raise RuntimeError(f"Could not find or download pose landmarker model: {e}")

    def _get_hand_model_path(self) -> str:
        """Get or download the hand landmarker model."""
        model_name = "hand_landmarker.task"
        if os.path.exists(model_name):
            return model_name

        # Try common locations
        possible_paths = [
            f"/tmp/{model_name}",
            f"models/{model_name}",
        ]

        for path in possible_paths:
            if os.path.exists(path):
                return path

        # Download from MediaPipe
        logger.info("Downloading hand landmarker model...")
        import urllib.request
        url = f"https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/{model_name}"
        download_path = f"/tmp/{model_name}"

        try:
            urllib.request.urlretrieve(url, download_path)
            logger.info(f"Model downloaded to {download_path}")
            return download_path
        except Exception as e:
            logger.error(f"Failed to download model: {e}")
            raise RuntimeError(f"Could not find or download hand landmarker model: {e}")

    def convert(self, glb_data: GLBData) -> Optional[PoseResult]:
        """
        Convert GLB to pose using rendering method.

        Args:
            glb_data: Loaded GLB data

        Returns:
            PoseResult or None if conversion fails
        """
        logger.info("Converting using rendering method")

        # Render mesh from multiple views
        renders = self.renderer.render_multi_view(glb_data.mesh)

        if not renders:
            logger.error("Failed to render mesh")
            return None

        # Detect pose and hands in each view
        view_results = []
        for image, view_name in renders:
            # Detect pose
            pose_result = self._detect_pose(image, view_name)
            if not pose_result:
                continue

            # Detect hands (best effort, may not find any)
            hand_result = self._detect_hands(image, view_name)

            # Combine results
            combined_result = {**pose_result}
            if hand_result:
                combined_result.update(hand_result)

            view_results.append(combined_result)

        if not view_results:
            logger.error("No pose detected in any view")
            return None

        # Aggregate results from multiple views
        aggregated = self._aggregate_views(view_results)

        logger.info(f"Pose conversion successful with confidence {aggregated.confidence:.2f}")
        if aggregated.left_hand_landmarks:
            logger.info(f"Left hand detected with confidence {aggregated.left_hand_confidence:.2f}")
        if aggregated.right_hand_landmarks:
            logger.info(f"Right hand detected with confidence {aggregated.right_hand_confidence:.2f}")

        return aggregated

    def _detect_pose(
        self,
        image: np.ndarray,
        view_name: str
    ) -> Optional[Dict[str, Any]]:
        """
        Detect pose landmarks in a rendered image.

        Args:
            image: RGB image array
            view_name: Name of the view

        Returns:
            Dictionary with detection results or None
        """
        try:
            # Convert numpy array to MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)

            # Detect pose
            results = self.pose_detector.detect(mp_image)

            if not results.pose_landmarks or len(results.pose_landmarks) == 0:
                logger.debug(f"No pose detected in {view_name} view")
                return None

            # Extract landmarks (use first detected pose)
            pose_landmarks = results.pose_landmarks[0]
            landmarks = []
            for idx, landmark in enumerate(pose_landmarks):
                landmarks.append({
                    "id": idx,
                    "name": LANDMARK_NAMES[idx],
                    "x": landmark.x,
                    "y": landmark.y,
                    "z": landmark.z,
                    "visibility": landmark.visibility if hasattr(landmark, 'visibility') else 1.0,
                })

            # Extract world landmarks if available
            world_landmarks = []
            if results.pose_world_landmarks and len(results.pose_world_landmarks) > 0:
                pose_world_landmarks = results.pose_world_landmarks[0]
                for idx, landmark in enumerate(pose_world_landmarks):
                    world_landmarks.append({
                        "id": idx,
                        "name": LANDMARK_NAMES[idx],
                        "x": landmark.x,
                        "y": landmark.y,
                        "z": landmark.z,
                        "visibility": landmark.visibility if hasattr(landmark, 'visibility') else 1.0,
                    })

            # Calculate confidence (average visibility)
            avg_visibility = np.mean([lm["visibility"] for lm in landmarks])

            logger.debug(f"Detected pose in {view_name} with confidence {avg_visibility:.2f}")

            return {
                "view_name": view_name,
                "landmarks": landmarks,
                "world_landmarks": world_landmarks,
                "confidence": avg_visibility,
            }

        except Exception as e:
            logger.warning(f"Error detecting pose in {view_name}: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return None

    def _detect_hands(
        self,
        image: np.ndarray,
        view_name: str
    ) -> Optional[Dict[str, Any]]:
        """
        Detect hand landmarks in a rendered image.

        Args:
            image: RGB image array
            view_name: Name of the view

        Returns:
            Dictionary with hand detection results or None
        """
        try:
            # Convert numpy array to MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)

            # Detect hands
            results = self.hand_detector.detect(mp_image)

            if not results.hand_landmarks or len(results.hand_landmarks) == 0:
                logger.debug(f"No hands detected in {view_name} view")
                return None

            hand_result = {}

            # Process detected hands (up to 2)
            for hand_idx, hand_landmarks in enumerate(results.hand_landmarks):
                # Determine if left or right hand
                # MediaPipe returns handedness info
                handedness = "left" if hand_idx == 0 else "right"
                if results.handedness and len(results.handedness) > hand_idx:
                    # Get actual handedness from results
                    hand_label = results.handedness[hand_idx][0]
                    if hasattr(hand_label, 'category_name'):
                        handedness = hand_label.category_name.lower()
                    elif hasattr(hand_label, 'label'):
                        handedness = hand_label.label.lower()

                # Extract landmarks
                landmarks = []
                for idx, landmark in enumerate(hand_landmarks):
                    landmarks.append({
                        "id": idx,
                        "name": HAND_LANDMARK_NAMES[idx],
                        "x": landmark.x,
                        "y": landmark.y,
                        "z": landmark.z,
                        "visibility": landmark.visibility if hasattr(landmark, 'visibility') else 1.0,
                    })

                # Extract world landmarks if available
                world_landmarks = []
                if results.hand_world_landmarks and len(results.hand_world_landmarks) > hand_idx:
                    hand_world_landmarks = results.hand_world_landmarks[hand_idx]
                    for idx, landmark in enumerate(hand_world_landmarks):
                        world_landmarks.append({
                            "id": idx,
                            "name": HAND_LANDMARK_NAMES[idx],
                            "x": landmark.x,
                            "y": landmark.y,
                            "z": landmark.z,
                            "visibility": landmark.visibility if hasattr(landmark, 'visibility') else 1.0,
                        })

                # Calculate confidence (average visibility)
                avg_visibility = np.mean([lm["visibility"] for lm in landmarks])

                # Store based on handedness
                hand_result[f"{handedness}_hand_landmarks"] = landmarks
                hand_result[f"{handedness}_hand_world_landmarks"] = world_landmarks
                hand_result[f"{handedness}_hand_confidence"] = avg_visibility

                logger.debug(f"Detected {handedness} hand in {view_name} with confidence {avg_visibility:.2f}")

            return hand_result

        except Exception as e:
            logger.debug(f"Error detecting hands in {view_name}: {e}")
            return None

    def _aggregate_views(
        self,
        view_results: List[Dict[str, Any]]
    ) -> PoseResult:
        """
        Aggregate pose landmarks from multiple views.

        Uses weighted average based on confidence scores.

        Args:
            view_results: List of detection results from different views

        Returns:
            Aggregated PoseResult
        """
        if len(view_results) == 1:
            # Only one view, use it directly
            result = view_results[0]
            landmarks = [
                PoseLandmark(
                    id=lm["id"],
                    name=lm["name"],
                    x=lm["x"],
                    y=lm["y"],
                    z=lm["z"],
                    visibility=lm["visibility"],
                    presence=lm["visibility"]  # Use visibility as presence
                )
                for lm in result["landmarks"]
            ]
            world_landmarks = [
                PoseLandmark(
                    id=lm["id"],
                    name=lm["name"],
                    x=lm["x"],
                    y=lm["y"],
                    z=lm["z"],
                    visibility=lm["visibility"],
                    presence=lm["visibility"]
                )
                for lm in result.get("world_landmarks", [])
            ]

            # Extract hand landmarks if present
            left_hand_landmarks = [
                HandLandmark(
                    id=lm["id"],
                    name=lm["name"],
                    x=lm["x"],
                    y=lm["y"],
                    z=lm["z"],
                    visibility=lm["visibility"],
                    presence=lm["visibility"]
                )
                for lm in result.get("left_hand_landmarks", [])
            ]
            left_hand_world_landmarks = [
                HandLandmark(
                    id=lm["id"],
                    name=lm["name"],
                    x=lm["x"],
                    y=lm["y"],
                    z=lm["z"],
                    visibility=lm["visibility"],
                    presence=lm["visibility"]
                )
                for lm in result.get("left_hand_world_landmarks", [])
            ]
            right_hand_landmarks = [
                HandLandmark(
                    id=lm["id"],
                    name=lm["name"],
                    x=lm["x"],
                    y=lm["y"],
                    z=lm["z"],
                    visibility=lm["visibility"],
                    presence=lm["visibility"]
                )
                for lm in result.get("right_hand_landmarks", [])
            ]
            right_hand_world_landmarks = [
                HandLandmark(
                    id=lm["id"],
                    name=lm["name"],
                    x=lm["x"],
                    y=lm["y"],
                    z=lm["z"],
                    visibility=lm["visibility"],
                    presence=lm["visibility"]
                )
                for lm in result.get("right_hand_world_landmarks", [])
            ]

            return PoseResult(
                landmarks=landmarks,
                world_landmarks=world_landmarks,
                confidence=result["confidence"],
                method="render",
                left_hand_landmarks=left_hand_landmarks if left_hand_landmarks else None,
                left_hand_world_landmarks=left_hand_world_landmarks if left_hand_world_landmarks else None,
                right_hand_landmarks=right_hand_landmarks if right_hand_landmarks else None,
                right_hand_world_landmarks=right_hand_world_landmarks if right_hand_world_landmarks else None,
                left_hand_confidence=result.get("left_hand_confidence", 0.0),
                right_hand_confidence=result.get("right_hand_confidence", 0.0)
            )

        # Multiple views: weighted average
        confidences = [r["confidence"] for r in view_results]
        weights = np.array(confidences) / np.sum(confidences)

        num_landmarks = len(view_results[0]["landmarks"])
        aggregated_landmarks = []

        for lm_idx in range(num_landmarks):
            # Weighted average of coordinates
            x = sum(w * r["landmarks"][lm_idx]["x"] for w, r in zip(weights, view_results))
            y = sum(w * r["landmarks"][lm_idx]["y"] for w, r in zip(weights, view_results))
            z = sum(w * r["landmarks"][lm_idx]["z"] for w, r in zip(weights, view_results))
            visibility = sum(w * r["landmarks"][lm_idx]["visibility"] for w, r in zip(weights, view_results))

            aggregated_landmarks.append(
                PoseLandmark(
                    id=lm_idx,
                    name=LANDMARK_NAMES[lm_idx],
                    x=x,
                    y=y,
                    z=z,
                    visibility=visibility,
                    presence=visibility
                )
            )

        # Aggregate world landmarks if available
        world_landmarks = []
        if view_results[0].get("world_landmarks"):
            for lm_idx in range(num_landmarks):
                x = sum(w * r["world_landmarks"][lm_idx]["x"] for w, r in zip(weights, view_results))
                y = sum(w * r["world_landmarks"][lm_idx]["y"] for w, r in zip(weights, view_results))
                z = sum(w * r["world_landmarks"][lm_idx]["z"] for w, r in zip(weights, view_results))
                visibility = sum(w * r["world_landmarks"][lm_idx]["visibility"] for w, r in zip(weights, view_results))

                world_landmarks.append(
                    PoseLandmark(
                        id=lm_idx,
                        name=LANDMARK_NAMES[lm_idx],
                        x=x,
                        y=y,
                        z=z,
                        visibility=visibility,
                        presence=visibility
                    )
                )

        avg_confidence = np.mean(confidences)

        # Aggregate hand landmarks if present in any view
        def aggregate_hand(hand_key, world_key):
            """Helper to aggregate hand landmarks from multiple views."""
            # Find views with this hand
            views_with_hand = [r for r in view_results if hand_key in r]
            if not views_with_hand:
                return None, None, 0.0

            # Get confidences for views with this hand
            hand_confidences = [r.get(f"{hand_key.replace('_landmarks', '_confidence')}", 0.5) for r in views_with_hand]
            hand_weights = np.array(hand_confidences) / np.sum(hand_confidences)

            num_hand_landmarks = len(views_with_hand[0][hand_key])
            aggregated_hand_landmarks = []

            for lm_idx in range(num_hand_landmarks):
                x = sum(w * r[hand_key][lm_idx]["x"] for w, r in zip(hand_weights, views_with_hand))
                y = sum(w * r[hand_key][lm_idx]["y"] for w, r in zip(hand_weights, views_with_hand))
                z = sum(w * r[hand_key][lm_idx]["z"] for w, r in zip(hand_weights, views_with_hand))
                visibility = sum(w * r[hand_key][lm_idx]["visibility"] for w, r in zip(hand_weights, views_with_hand))

                aggregated_hand_landmarks.append(
                    HandLandmark(
                        id=lm_idx,
                        name=HAND_LANDMARK_NAMES[lm_idx],
                        x=x,
                        y=y,
                        z=z,
                        visibility=visibility,
                        presence=visibility
                    )
                )

            # Aggregate world landmarks
            aggregated_hand_world = []
            if world_key in views_with_hand[0]:
                for lm_idx in range(num_hand_landmarks):
                    x = sum(w * r[world_key][lm_idx]["x"] for w, r in zip(hand_weights, views_with_hand))
                    y = sum(w * r[world_key][lm_idx]["y"] for w, r in zip(hand_weights, views_with_hand))
                    z = sum(w * r[world_key][lm_idx]["z"] for w, r in zip(hand_weights, views_with_hand))
                    visibility = sum(w * r[world_key][lm_idx]["visibility"] for w, r in zip(hand_weights, views_with_hand))

                    aggregated_hand_world.append(
                        HandLandmark(
                            id=lm_idx,
                            name=HAND_LANDMARK_NAMES[lm_idx],
                            x=x,
                            y=y,
                            z=z,
                            visibility=visibility,
                            presence=visibility
                        )
                    )

            avg_hand_confidence = np.mean(hand_confidences)
            return aggregated_hand_landmarks, aggregated_hand_world, avg_hand_confidence

        left_hand_lm, left_hand_world_lm, left_conf = aggregate_hand("left_hand_landmarks", "left_hand_world_landmarks")
        right_hand_lm, right_hand_world_lm, right_conf = aggregate_hand("right_hand_landmarks", "right_hand_world_landmarks")

        return PoseResult(
            landmarks=aggregated_landmarks,
            world_landmarks=world_landmarks,
            confidence=avg_confidence,
            method="render",
            left_hand_landmarks=left_hand_lm,
            left_hand_world_landmarks=left_hand_world_lm,
            right_hand_landmarks=right_hand_lm,
            right_hand_world_landmarks=right_hand_world_lm,
            left_hand_confidence=left_conf,
            right_hand_confidence=right_conf
        )

    def __del__(self):
        """Cleanup MediaPipe resources."""
        if hasattr(self, 'pose_detector'):
            self.pose_detector.close()
        if hasattr(self, 'hand_detector'):
            self.hand_detector.close()
