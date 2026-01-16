"""
Visualize MediaPipe pose landmarks as images and animated GIFs.
"""

import numpy as np
import json
from PIL import Image, ImageDraw, ImageFont
from typing import List, Tuple, Dict, Any, Optional
import logging
from ..utils.config import POSE_CONNECTIONS, HAND_CONNECTIONS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PoseVisualizer:
    """Visualize MediaPipe pose landmarks."""

    def __init__(
        self,
        image_size: Tuple[int, int] = (800, 800),
        point_radius: int = 8,
        line_width: int = 3,
        background_color: Tuple[int, int, int] = (255, 255, 255),
        point_color: Tuple[int, int, int] = (255, 0, 0),
        line_color: Tuple[int, int, int] = (0, 255, 0),
        hand_point_color: Tuple[int, int, int] = (0, 0, 255),
        hand_line_color: Tuple[int, int, int] = (255, 165, 0)
    ):
        self.image_size = image_size
        self.point_radius = point_radius
        self.line_width = line_width
        self.background_color = background_color
        self.point_color = point_color
        self.line_color = line_color
        self.hand_point_color = hand_point_color
        self.hand_line_color = hand_line_color

    def load_pose_json(self, json_path: str) -> Dict[str, Any]:
        """Load pose data from JSON file."""
        with open(json_path, 'r') as f:
            return json.load(f)

    def draw_pose_2d(
        self,
        landmarks: List[Dict[str, Any]],
        show_labels: bool = False
    ) -> Image.Image:
        """
        Draw 2D pose using normalized landmarks.

        Args:
            landmarks: List of landmark dictionaries
            show_labels: Whether to show landmark names

        Returns:
            PIL Image with drawn pose
        """
        img = Image.new('RGB', self.image_size, self.background_color)
        draw = ImageDraw.Draw(img)

        # Convert normalized coordinates to image coordinates
        points = []
        for lm in landmarks:
            x = int(lm['x'] * self.image_size[0])
            y = int(lm['y'] * self.image_size[1])
            visibility = lm.get('visibility', 1.0)
            points.append((x, y, visibility))

        # Draw connections first (so they appear behind points)
        for connection in POSE_CONNECTIONS:
            idx1, idx2 = connection
            if idx1 >= len(points) or idx2 >= len(points):
                continue

            x1, y1, vis1 = points[idx1]
            x2, y2, vis2 = points[idx2]

            # Only draw if both points are visible
            if vis1 > 0.5 and vis2 > 0.5:
                # Vary opacity based on visibility
                alpha = int(min(vis1, vis2) * 255)
                draw.line(
                    [(x1, y1), (x2, y2)],
                    fill=self.line_color,
                    width=self.line_width
                )

        # Draw points
        for idx, (x, y, visibility) in enumerate(points):
            if visibility > 0.5:
                # Draw point
                bbox = [
                    x - self.point_radius,
                    y - self.point_radius,
                    x + self.point_radius,
                    y + self.point_radius
                ]
                draw.ellipse(bbox, fill=self.point_color, outline=(0, 0, 0), width=2)

                # Draw label if requested
                if show_labels and idx < len(landmarks):
                    name = landmarks[idx].get('name', str(idx))
                    draw.text(
                        (x + self.point_radius + 2, y - self.point_radius),
                        name,
                        fill=(0, 0, 0)
                    )

        return img

    def draw_hand_2d(
        self,
        image: Image.Image,
        hand_landmarks: List[Dict[str, Any]],
        show_labels: bool = False
    ) -> Image.Image:
        """
        Draw hand landmarks on an existing image.

        Args:
            image: PIL Image to draw on
            hand_landmarks: List of hand landmark dictionaries (21 landmarks)
            show_labels: Whether to show landmark names

        Returns:
            PIL Image with drawn hand
        """
        draw = ImageDraw.Draw(image)

        # Convert normalized coordinates to image coordinates
        points = []
        for lm in hand_landmarks:
            x = int(lm['x'] * self.image_size[0])
            y = int(lm['y'] * self.image_size[1])
            visibility = lm.get('visibility', 1.0)
            points.append((x, y, visibility))

        # Draw hand connections
        for connection in HAND_CONNECTIONS:
            idx1, idx2 = connection
            if idx1 >= len(points) or idx2 >= len(points):
                continue

            x1, y1, vis1 = points[idx1]
            x2, y2, vis2 = points[idx2]

            # Only draw if both points are visible
            if vis1 > 0.5 and vis2 > 0.5:
                draw.line(
                    [(x1, y1), (x2, y2)],
                    fill=self.hand_line_color,
                    width=self.line_width - 1  # Slightly thinner than pose lines
                )

        # Draw hand points
        hand_radius = self.point_radius - 2  # Slightly smaller than pose points
        for idx, (x, y, visibility) in enumerate(points):
            if visibility > 0.5:
                bbox = [
                    x - hand_radius,
                    y - hand_radius,
                    x + hand_radius,
                    y + hand_radius
                ]
                draw.ellipse(bbox, fill=self.hand_point_color, outline=(0, 0, 0), width=1)

                # Draw label if requested
                if show_labels and idx < len(hand_landmarks):
                    name = hand_landmarks[idx].get('name', str(idx))
                    draw.text(
                        (x + hand_radius + 2, y - hand_radius),
                        name,
                        fill=(0, 0, 0),
                        font_size=8
                    )

        return image

    def draw_pose_with_hands(
        self,
        landmarks: List[Dict[str, Any]],
        left_hand_landmarks: Optional[List[Dict[str, Any]]] = None,
        right_hand_landmarks: Optional[List[Dict[str, Any]]] = None,
        show_labels: bool = False
    ) -> Image.Image:
        """
        Draw pose with hands.

        Args:
            landmarks: Pose landmarks (33)
            left_hand_landmarks: Optional left hand landmarks (21)
            right_hand_landmarks: Optional right hand landmarks (21)
            show_labels: Whether to show landmark names

        Returns:
            PIL Image with pose and hands
        """
        # First draw the pose
        img = self.draw_pose_2d(landmarks, show_labels=show_labels)

        # Then draw hands on top
        if left_hand_landmarks:
            img = self.draw_hand_2d(img, left_hand_landmarks, show_labels=show_labels)

        if right_hand_landmarks:
            img = self.draw_hand_2d(img, right_hand_landmarks, show_labels=show_labels)

        return img

    def draw_pose_3d_projection(
        self,
        world_landmarks: List[Dict[str, Any]],
        azimuth: float = 45,
        elevation: float = 20,
        show_labels: bool = False
    ) -> Image.Image:
        """
        Draw 3D pose projected to 2D using world landmarks.

        Args:
            world_landmarks: List of world landmark dictionaries
            azimuth: Rotation angle around Y axis (degrees)
            elevation: Rotation angle for elevation (degrees)
            show_labels: Whether to show landmark names

        Returns:
            PIL Image with projected pose
        """
        img = Image.new('RGB', self.image_size, self.background_color)
        draw = ImageDraw.Draw(img)

        # Extract 3D coordinates
        points_3d = []
        for lm in world_landmarks:
            x = lm['x']
            y = lm['y']
            z = lm['z']
            visibility = lm.get('visibility', 1.0)
            points_3d.append((x, y, z, visibility))

        # Apply rotation
        azimuth_rad = np.radians(azimuth)
        elevation_rad = np.radians(elevation)

        # Rotation matrices
        rot_y = np.array([
            [np.cos(azimuth_rad), 0, np.sin(azimuth_rad)],
            [0, 1, 0],
            [-np.sin(azimuth_rad), 0, np.cos(azimuth_rad)]
        ])

        rot_x = np.array([
            [1, 0, 0],
            [0, np.cos(elevation_rad), -np.sin(elevation_rad)],
            [0, np.sin(elevation_rad), np.cos(elevation_rad)]
        ])

        # Project to 2D
        points_2d = []
        for x, y, z, vis in points_3d:
            # Apply rotations
            point = np.array([x, y, z])
            point = rot_y @ point
            point = rot_x @ point

            # Orthographic projection (ignore Z for now)
            # Scale and center
            scale = min(self.image_size) * 0.4
            x_2d = int(point[0] * scale + self.image_size[0] / 2)
            y_2d = int(-point[1] * scale + self.image_size[1] / 2)  # Flip Y

            points_2d.append((x_2d, y_2d, point[2], vis))

        # Draw connections (with depth-based ordering)
        for connection in POSE_CONNECTIONS:
            idx1, idx2 = connection
            if idx1 >= len(points_2d) or idx2 >= len(points_2d):
                continue

            x1, y1, z1, vis1 = points_2d[idx1]
            x2, y2, z2, vis2 = points_2d[idx2]

            if vis1 > 0.5 and vis2 > 0.5:
                # Depth-based color (darker = further away)
                avg_z = (z1 + z2) / 2
                depth_factor = max(0.3, 1.0 - (avg_z + 1.0) / 4.0)  # Normalize
                color = tuple(int(c * depth_factor) for c in self.line_color)

                draw.line(
                    [(x1, y1), (x2, y2)],
                    fill=color,
                    width=self.line_width
                )

        # Draw points
        for idx, (x, y, z, visibility) in enumerate(points_2d):
            if visibility > 0.5:
                # Depth-based size (smaller = further away)
                depth_factor = max(0.3, 1.0 - (z + 1.0) / 4.0)
                radius = int(self.point_radius * depth_factor)

                bbox = [x - radius, y - radius, x + radius, y + radius]
                color = tuple(int(c * depth_factor) for c in self.point_color)
                draw.ellipse(bbox, fill=color, outline=(0, 0, 0), width=2)

                if show_labels and idx < len(world_landmarks):
                    name = world_landmarks[idx].get('name', str(idx))
                    draw.text(
                        (x + radius + 2, y - radius),
                        name,
                        fill=(0, 0, 0)
                    )

        return img

    def create_rotating_gif(
        self,
        world_landmarks: List[Dict[str, Any]],
        output_path: str,
        num_frames: int = 36,
        duration: int = 100,
        elevation: float = 20
    ):
        """
        Create animated GIF with rotating 3D pose.

        Args:
            world_landmarks: List of world landmark dictionaries
            output_path: Path to save GIF
            num_frames: Number of frames in rotation
            duration: Duration per frame in milliseconds
            elevation: Fixed elevation angle
        """
        frames = []

        logger.info(f"Generating {num_frames} frames for rotating GIF...")

        for i in range(num_frames):
            azimuth = (360 / num_frames) * i
            frame = self.draw_pose_3d_projection(
                world_landmarks,
                azimuth=azimuth,
                elevation=elevation
            )
            frames.append(frame)

        # Save as GIF
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration,
            loop=0
        )

        logger.info(f"Saved rotating GIF to: {output_path}")

    def create_multi_view_gif(
        self,
        world_landmarks: List[Dict[str, Any]],
        output_path: str,
        views: Optional[List[Tuple[float, float]]] = None,
        duration: int = 500
    ):
        """
        Create GIF showing multiple static views.

        Args:
            world_landmarks: List of world landmark dictionaries
            output_path: Path to save GIF
            views: List of (azimuth, elevation) tuples
            duration: Duration per frame in milliseconds
        """
        if views is None:
            views = [
                (0, 0),      # Front
                (90, 0),     # Left side
                (180, 0),    # Back
                (270, 0),    # Right side
                (45, 20),    # Angled view
            ]

        frames = []

        logger.info(f"Generating {len(views)} views for GIF...")

        for azimuth, elevation in views:
            frame = self.draw_pose_3d_projection(
                world_landmarks,
                azimuth=azimuth,
                elevation=elevation
            )
            frames.append(frame)

        # Save as GIF
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration,
            loop=0
        )

        logger.info(f"Saved multi-view GIF to: {output_path}")

    def create_frame_grid(
        self,
        frames_data: List[Dict[str, Any]],
        output_path: str,
        cols: Optional[int] = None,
        cell_size: Tuple[int, int] = (200, 200),
        padding: int = 10,
        show_labels: bool = True
    ):
        """
        Create a sprite sheet grid from multiple animation frames.

        Args:
            frames_data: List of pose JSON data dictionaries (one per frame)
            output_path: Path to save grid image
            cols: Number of columns (auto-calculated if None)
            cell_size: Size of each cell in pixels
            padding: Padding between cells in pixels
            show_labels: Whether to show frame labels
        """
        num_frames = len(frames_data)
        if num_frames == 0:
            logger.warning("No frames to visualize")
            return

        # Calculate grid dimensions
        if cols is None:
            cols = int(np.ceil(np.sqrt(num_frames)))
        rows = int(np.ceil(num_frames / cols))

        logger.info(f"Creating {rows}x{cols} grid for {num_frames} frames...")

        # Create output image
        grid_width = cols * (cell_size[0] + padding) + padding
        grid_height = rows * (cell_size[1] + padding) + padding
        grid_img = Image.new('RGB', (grid_width, grid_height), (240, 240, 240))

        # Create temporary visualizer for frame rendering
        frame_viz = PoseVisualizer(
            image_size=cell_size,
            point_radius=4,
            line_width=2,
            background_color=self.background_color,
            point_color=self.point_color,
            line_color=self.line_color,
            hand_point_color=self.hand_point_color,
            hand_line_color=self.hand_line_color
        )

        # Draw each frame
        for idx, frame_data in enumerate(frames_data):
            row = idx // cols
            col = idx % cols

            # Get landmarks
            landmarks = frame_data.get('pose_landmarks', [])
            left_hand = frame_data.get('left_hand_landmarks')
            right_hand = frame_data.get('right_hand_landmarks')

            # Draw frame
            frame_img = frame_viz.draw_pose_with_hands(
                landmarks,
                left_hand_landmarks=left_hand,
                right_hand_landmarks=right_hand,
                show_labels=False
            )

            # Add frame label if requested
            if show_labels:
                draw = ImageDraw.Draw(frame_img)
                metadata = frame_data.get('metadata', {})
                frame_idx = metadata.get('frame_index', idx)
                frame_time = metadata.get('frame_time', 0.0)
                label = f"Frame {frame_idx}\n{frame_time:.3f}s"
                draw.text((5, 5), label, fill=(0, 0, 0))

            # Paste into grid
            x = col * (cell_size[0] + padding) + padding
            y = row * (cell_size[1] + padding) + padding
            grid_img.paste(frame_img, (x, y))

        # Save grid
        grid_img.save(output_path)
        logger.info(f"Saved {num_frames}-frame grid to: {output_path}")

    def create_frame_strip(
        self,
        frames_data: List[Dict[str, Any]],
        output_path: str,
        orientation: str = 'horizontal',
        cell_size: Tuple[int, int] = (200, 200),
        padding: int = 5,
        show_labels: bool = True
    ):
        """
        Create a horizontal or vertical strip from animation frames.

        Args:
            frames_data: List of pose JSON data dictionaries
            output_path: Path to save strip image
            orientation: 'horizontal' or 'vertical'
            cell_size: Size of each cell
            padding: Padding between cells
            show_labels: Whether to show frame labels
        """
        num_frames = len(frames_data)
        if num_frames == 0:
            logger.warning("No frames to visualize")
            return

        # Calculate strip dimensions
        if orientation == 'horizontal':
            strip_width = num_frames * (cell_size[0] + padding) + padding
            strip_height = cell_size[1] + 2 * padding
        else:  # vertical
            strip_width = cell_size[0] + 2 * padding
            strip_height = num_frames * (cell_size[1] + padding) + padding

        strip_img = Image.new('RGB', (strip_width, strip_height), (240, 240, 240))

        # Create visualizer for frames
        frame_viz = PoseVisualizer(
            image_size=cell_size,
            point_radius=4,
            line_width=2,
            background_color=self.background_color,
            point_color=self.point_color,
            line_color=self.line_color,
            hand_point_color=self.hand_point_color,
            hand_line_color=self.hand_line_color
        )

        # Draw each frame
        for idx, frame_data in enumerate(frames_data):
            landmarks = frame_data.get('pose_landmarks', [])
            left_hand = frame_data.get('left_hand_landmarks')
            right_hand = frame_data.get('right_hand_landmarks')

            frame_img = frame_viz.draw_pose_with_hands(
                landmarks,
                left_hand_landmarks=left_hand,
                right_hand_landmarks=right_hand,
                show_labels=False
            )

            # Add label
            if show_labels:
                draw = ImageDraw.Draw(frame_img)
                metadata = frame_data.get('metadata', {})
                frame_idx = metadata.get('frame_index', idx)
                label = f"F{frame_idx}"
                draw.text((5, 5), label, fill=(0, 0, 0))

            # Paste into strip
            if orientation == 'horizontal':
                x = idx * (cell_size[0] + padding) + padding
                y = padding
            else:
                x = padding
                y = idx * (cell_size[1] + padding) + padding

            strip_img.paste(frame_img, (x, y))

        strip_img.save(output_path)
        logger.info(f"Saved {num_frames}-frame {orientation} strip to: {output_path}")

    def visualize_from_json(
        self,
        json_path: str,
        output_path: str,
        mode: str = 'rotating',
        **kwargs
    ):
        """
        Create visualization from pose JSON file.

        Args:
            json_path: Path to pose JSON file
            output_path: Path to save output image/GIF
            mode: 'static_2d', 'static_3d', 'rotating', or 'multi_view'
            **kwargs: Additional arguments for specific modes
        """
        data = self.load_pose_json(json_path)

        if mode == 'static_2d':
            landmarks = data.get('pose_landmarks', [])
            left_hand = data.get('left_hand_landmarks')
            right_hand = data.get('right_hand_landmarks')
            img = self.draw_pose_with_hands(
                landmarks,
                left_hand_landmarks=left_hand,
                right_hand_landmarks=right_hand,
                **kwargs
            )
            img.save(output_path)
            logger.info(f"Saved 2D pose to: {output_path}")

        elif mode == 'static_3d':
            world_landmarks = data.get('pose_world_landmarks', [])
            img = self.draw_pose_3d_projection(world_landmarks, **kwargs)
            img.save(output_path)
            logger.info(f"Saved 3D pose to: {output_path}")

        elif mode == 'rotating':
            world_landmarks = data.get('pose_world_landmarks', [])
            self.create_rotating_gif(world_landmarks, output_path, **kwargs)

        elif mode == 'multi_view':
            world_landmarks = data.get('pose_world_landmarks', [])
            self.create_multi_view_gif(world_landmarks, output_path, **kwargs)

        else:
            raise ValueError(f"Unknown mode: {mode}")


def visualize_pose(
    json_path: str,
    output_path: str,
    mode: str = 'rotating',
    **kwargs
):
    """
    Convenience function to visualize pose from JSON.

    Args:
        json_path: Path to pose JSON file
        output_path: Path to save output
        mode: Visualization mode
        **kwargs: Additional arguments
    """
    visualizer = PoseVisualizer()
    visualizer.visualize_from_json(json_path, output_path, mode=mode, **kwargs)
