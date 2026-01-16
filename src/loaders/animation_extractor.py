"""
Animation frame extraction from GLB files.

Extracts individual animation frames from GLTF animation data,
including keyframe times, joint transforms, and world positions.
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
import logging
from scipy.spatial.transform import Rotation, Slerp

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class AnimationFrame:
    """Single animation frame data."""
    frame_index: int
    time: float  # Time in seconds
    joint_transforms: Dict[int, Dict[str, np.ndarray]]  # joint_id -> {translation, rotation, scale}
    world_positions: Optional[Dict[int, np.ndarray]] = None  # joint_id -> world position


@dataclass
class AnimationSequence:
    """Complete animation with all frames."""
    frames: List[AnimationFrame]
    duration: float  # Total duration in seconds
    fps: float  # Frames per second
    frame_count: int
    animation_name: Optional[str] = None


class AnimationExtractor:
    """Extracts animation frames from GLTF data."""

    def __init__(self, gltf_path: str):
        """
        Initialize the animation extractor.

        Args:
            gltf_path: Path to the GLB/GLTF file
        """
        self.gltf_path = Path(gltf_path)
        self.gltf = None
        self._load_gltf()

    def _load_gltf(self):
        """Load GLTF data using pygltflib."""
        try:
            from pygltflib import GLTF2
            self.gltf = GLTF2().load(str(self.gltf_path))
        except ImportError:
            raise ImportError("pygltflib is required for animation extraction")
        except Exception as e:
            raise ValueError(f"Failed to load GLTF file: {e}")

    def has_animations(self) -> bool:
        """Check if the GLTF file contains animations."""
        return self.gltf.animations is not None and len(self.gltf.animations) > 0

    def get_animation_count(self) -> int:
        """Get the number of animations in the file."""
        if not self.has_animations():
            return 0
        return len(self.gltf.animations)

    def get_animation_info(self, animation_index: int = 0) -> Dict[str, Any]:
        """
        Get information about an animation.

        Args:
            animation_index: Index of the animation (default: 0)

        Returns:
            Dictionary with animation metadata
        """
        if not self.has_animations():
            return {"error": "No animations found"}

        if animation_index >= len(self.gltf.animations):
            return {"error": f"Animation index {animation_index} out of range"}

        animation = self.gltf.animations[animation_index]

        # Get keyframe times for duration calculation
        keyframe_times = self._get_keyframe_times(animation_index)
        duration = keyframe_times[-1] if len(keyframe_times) > 0 else 0.0
        frame_count = len(keyframe_times)
        fps = frame_count / duration if duration > 0 else 0

        return {
            "index": animation_index,
            "name": animation.name if hasattr(animation, 'name') else None,
            "frame_count": frame_count,
            "duration": duration,
            "fps": fps,
            "channel_count": len(animation.channels) if animation.channels else 0,
            "sampler_count": len(animation.samplers) if animation.samplers else 0
        }

    def _get_keyframe_times(self, animation_index: int = 0) -> np.ndarray:
        """
        Extract all unique keyframe times from an animation.

        Args:
            animation_index: Index of the animation

        Returns:
            Array of unique keyframe times sorted
        """
        if not self.has_animations():
            return np.array([])

        animation = self.gltf.animations[animation_index]
        all_times = []

        # Iterate through all samplers to get input times
        for sampler in animation.samplers:
            input_accessor_index = sampler.input
            times = self._read_accessor(input_accessor_index)
            all_times.extend(times.tolist())

        # Get unique times and sort
        unique_times = np.unique(all_times)
        return unique_times

    def _read_accessor(self, accessor_index: int) -> np.ndarray:
        """
        Read data from a GLTF accessor.

        Args:
            accessor_index: Index of the accessor

        Returns:
            NumPy array with the accessor data
        """
        accessor = self.gltf.accessors[accessor_index]
        buffer_view = self.gltf.bufferViews[accessor.bufferView]
        buffer = self.gltf.buffers[buffer_view.buffer]

        # Get binary data
        if hasattr(buffer, 'uri') and buffer.uri:
            # External buffer (not common for GLB)
            raise NotImplementedError("External buffer references not supported")
        else:
            # Embedded buffer (GLB format)
            binary_data = self.gltf.binary_blob()

        # Calculate offset
        offset = buffer_view.byteOffset or 0
        if accessor.byteOffset:
            offset += accessor.byteOffset

        # Determine data type
        component_type_map = {
            5120: np.int8,
            5121: np.uint8,
            5122: np.int16,
            5123: np.uint16,
            5125: np.uint32,
            5126: np.float32
        }
        dtype = component_type_map.get(accessor.componentType)
        if dtype is None:
            raise ValueError(f"Unsupported component type: {accessor.componentType}")

        # Determine component count per element
        type_component_count = {
            "SCALAR": 1,
            "VEC2": 2,
            "VEC3": 3,
            "VEC4": 4,
            "MAT2": 4,
            "MAT3": 9,
            "MAT4": 16
        }
        components = type_component_count.get(accessor.type, 1)

        # Read data
        count = accessor.count
        total_components = count * components
        data = np.frombuffer(
            binary_data[offset:offset + total_components * dtype().itemsize],
            dtype=dtype,
            count=total_components
        )

        # Reshape if needed
        if components > 1:
            data = data.reshape((count, components))

        return data

    def _interpolate_value(
        self,
        times: np.ndarray,
        values: np.ndarray,
        target_time: float,
        interpolation: str = "LINEAR",
        is_rotation: bool = False
    ) -> np.ndarray:
        """
        Interpolate a value at a specific time.

        Args:
            times: Array of keyframe times
            values: Array of keyframe values
            target_time: Time to interpolate at
            interpolation: Interpolation method (LINEAR, STEP, CUBICSPLINE)
            is_rotation: Whether values are quaternions (use SLERP)

        Returns:
            Interpolated value
        """
        # Handle edge cases
        if target_time <= times[0]:
            return values[0]
        if target_time >= times[-1]:
            return values[-1]

        # Find surrounding keyframes
        idx = np.searchsorted(times, target_time)
        if idx == 0:
            return values[0]
        if idx >= len(times):
            return values[-1]

        t0, t1 = times[idx - 1], times[idx]
        v0, v1 = values[idx - 1], values[idx]

        # Calculate interpolation factor
        alpha = (target_time - t0) / (t1 - t0)

        # Perform interpolation
        if interpolation == "STEP":
            return v0
        elif is_rotation:
            # Use SLERP for quaternions
            try:
                rot0 = Rotation.from_quat(v0)
                rot1 = Rotation.from_quat(v1)
                slerp = Slerp([0, 1], Rotation.concatenate([rot0, rot1]))
                return slerp([alpha])[0].as_quat()
            except Exception as e:
                logger.warning(f"SLERP failed, using linear interpolation: {e}")
                return v0 * (1 - alpha) + v1 * alpha
        else:
            # Linear interpolation
            return v0 * (1 - alpha) + v1 * alpha

    def get_pose_at_time(
        self,
        time: float,
        animation_index: int = 0
    ) -> Dict[int, Dict[str, np.ndarray]]:
        """
        Get joint transforms at a specific time.

        Args:
            time: Time in seconds
            animation_index: Index of the animation

        Returns:
            Dictionary mapping joint_id to {translation, rotation, scale}
        """
        if not self.has_animations():
            return {}

        animation = self.gltf.animations[animation_index]
        joint_transforms = {}

        # Process each animation channel
        for channel in animation.channels:
            sampler = animation.samplers[channel.sampler]
            target_node = channel.target.node
            target_path = channel.target.path  # "translation", "rotation", or "scale"

            # Read sampler data
            input_times = self._read_accessor(sampler.input)
            output_values = self._read_accessor(sampler.output)

            # Determine interpolation method
            interpolation = sampler.interpolation if hasattr(sampler, 'interpolation') else "LINEAR"
            is_rotation = (target_path == "rotation")

            # Interpolate value at target time
            value = self._interpolate_value(
                input_times,
                output_values,
                time,
                interpolation,
                is_rotation
            )

            # Store in joint transforms
            if target_node not in joint_transforms:
                joint_transforms[target_node] = {}

            joint_transforms[target_node][target_path] = value

        return joint_transforms

    def extract_frame(
        self,
        frame_index: int,
        animation_index: int = 0
    ) -> Optional[AnimationFrame]:
        """
        Extract a specific animation frame.

        Args:
            frame_index: Index of the frame
            animation_index: Index of the animation

        Returns:
            AnimationFrame object or None if frame doesn't exist
        """
        keyframe_times = self._get_keyframe_times(animation_index)

        if frame_index < 0 or frame_index >= len(keyframe_times):
            logger.warning(f"Frame index {frame_index} out of range (0-{len(keyframe_times)-1})")
            return None

        time = keyframe_times[frame_index]
        joint_transforms = self.get_pose_at_time(time, animation_index)

        return AnimationFrame(
            frame_index=frame_index,
            time=float(time),
            joint_transforms=joint_transforms,
            world_positions=None  # Will be computed if needed
        )

    def extract_all_frames(
        self,
        animation_index: int = 0
    ) -> AnimationSequence:
        """
        Extract all frames from an animation.

        Args:
            animation_index: Index of the animation

        Returns:
            AnimationSequence with all frames
        """
        if not self.has_animations():
            logger.warning("No animations found in file")
            return AnimationSequence(
                frames=[],
                duration=0.0,
                fps=0.0,
                frame_count=0
            )

        info = self.get_animation_info(animation_index)
        keyframe_times = self._get_keyframe_times(animation_index)

        frames = []
        for i in range(len(keyframe_times)):
            frame = self.extract_frame(i, animation_index)
            if frame:
                frames.append(frame)

        return AnimationSequence(
            frames=frames,
            duration=info['duration'],
            fps=info['fps'],
            frame_count=len(frames),
            animation_name=info['name']
        )

    def compute_world_positions(
        self,
        joint_transforms: Dict[int, Dict[str, np.ndarray]],
        parent_map: Optional[Dict[int, int]] = None
    ) -> Dict[int, np.ndarray]:
        """
        Compute world positions for joints by walking the skeleton hierarchy.

        Args:
            joint_transforms: Local transforms for each joint
            parent_map: Map of joint_id -> parent_joint_id

        Returns:
            Dictionary mapping joint_id to world position (3D vector)
        """
        if parent_map is None:
            parent_map = self._build_parent_map()

        world_positions = {}
        world_transforms = {}  # Store full transform matrices

        def get_transform_matrix(joint_id: int) -> np.ndarray:
            """Get 4x4 transform matrix for a joint."""
            if joint_id in world_transforms:
                return world_transforms[joint_id]

            # Get local transform
            local_transform = joint_transforms.get(joint_id, {})
            translation = local_transform.get("translation", np.array([0, 0, 0]))
            rotation = local_transform.get("rotation", np.array([0, 0, 0, 1]))  # identity quat
            scale = local_transform.get("scale", np.array([1, 1, 1]))

            # Build local transform matrix
            mat = np.eye(4)
            mat[:3, :3] = Rotation.from_quat(rotation).as_matrix() * scale
            mat[:3, 3] = translation

            # Get parent transform
            parent_id = parent_map.get(joint_id)
            if parent_id is not None:
                parent_mat = get_transform_matrix(parent_id)
                mat = parent_mat @ mat

            world_transforms[joint_id] = mat
            return mat

        # Compute world position for each joint
        for joint_id in joint_transforms.keys():
            mat = get_transform_matrix(joint_id)
            world_positions[joint_id] = mat[:3, 3]

        return world_positions

    def _build_parent_map(self) -> Dict[int, int]:
        """
        Build a map of joint parent relationships from the GLTF node hierarchy.

        Returns:
            Dictionary mapping joint_id to parent_joint_id
        """
        parent_map = {}

        if self.gltf.nodes:
            for i, node in enumerate(self.gltf.nodes):
                if hasattr(node, 'children') and node.children:
                    for child_id in node.children:
                        parent_map[child_id] = i

        return parent_map
