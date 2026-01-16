"""
Multi-view mesh rendering using pyrender for MediaPipe pose detection.
"""

import numpy as np
import trimesh
import pyrender
from PIL import Image
from typing import List, Dict, Tuple, Optional
import logging
import os

from ..utils.config import RENDER_CONFIG

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MeshRenderer:
    """Renders meshes from multiple viewpoints."""

    def __init__(
        self,
        resolution: Tuple[int, int] = None,
        background_color: List[float] = None
    ):
        self.resolution = resolution or RENDER_CONFIG["resolution"]
        self.background_color = background_color or RENDER_CONFIG["background_color"]

        # Set environment variable for offscreen rendering
        os.environ['PYOPENGL_PLATFORM'] = 'egl'

    def render_multi_view(
        self,
        mesh: trimesh.Trimesh,
        camera_angles: Optional[List[Dict]] = None
    ) -> List[Tuple[np.ndarray, str]]:
        """
        Render mesh from multiple viewpoints.

        Args:
            mesh: Trimesh mesh to render
            camera_angles: List of camera angle dicts with azimuth, elevation, name

        Returns:
            List of (image_array, view_name) tuples
        """
        if camera_angles is None:
            camera_angles = RENDER_CONFIG["camera_angles"]

        renders = []

        for angle in camera_angles:
            try:
                image = self._render_view(
                    mesh,
                    azimuth=angle["azimuth"],
                    elevation=angle["elevation"]
                )
                renders.append((image, angle["name"]))
                logger.debug(f"Rendered view: {angle['name']}")
            except Exception as e:
                logger.warning(f"Failed to render view {angle['name']}: {e}")

        return renders

    def _render_view(
        self,
        mesh: trimesh.Trimesh,
        azimuth: float,
        elevation: float
    ) -> np.ndarray:
        """
        Render mesh from a specific camera angle.

        Args:
            mesh: Trimesh mesh to render
            azimuth: Horizontal rotation in degrees
            elevation: Vertical rotation in degrees

        Returns:
            RGB image as numpy array (H, W, 3)
        """
        # Create scene
        scene = pyrender.Scene(
            bg_color=self.background_color,
            ambient_light=np.array([1.0, 1.0, 1.0]) * RENDER_CONFIG["ambient_light_intensity"]
        )

        # Add mesh to scene
        mesh_node = self._create_mesh_node(mesh)
        scene.add_node(mesh_node)

        # Add directional light
        light = pyrender.DirectionalLight(
            color=np.ones(3),
            intensity=RENDER_CONFIG["directional_light_intensity"]
        )
        scene.add(light, pose=self._get_light_pose(azimuth, elevation))

        # Create camera
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
        camera_pose = self._compute_camera_pose(mesh, azimuth, elevation)
        scene.add(camera, pose=camera_pose)

        # Render
        renderer = pyrender.OffscreenRenderer(*self.resolution)
        color, depth = renderer.render(scene)
        renderer.delete()

        return color

    def _create_mesh_node(self, mesh: trimesh.Trimesh) -> pyrender.Node:
        """Create a pyrender mesh node from trimesh."""
        # Center the mesh
        centered_mesh = mesh.copy()
        centered_mesh.vertices -= mesh.centroid

        # Create material with good contrast against white background
        material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.0,
            roughnessFactor=0.6,
            baseColorFactor=[0.4, 0.4, 0.4, 1.0]  # Darker for contrast
        )

        # Create pyrender mesh
        pr_mesh = pyrender.Mesh.from_trimesh(centered_mesh, material=material)

        return pyrender.Node(mesh=pr_mesh)

    def _compute_camera_pose(
        self,
        mesh: trimesh.Trimesh,
        azimuth: float,
        elevation: float
    ) -> np.ndarray:
        """
        Compute camera pose to frame the mesh properly.

        Args:
            mesh: Trimesh mesh
            azimuth: Horizontal rotation in degrees
            elevation: Vertical rotation in degrees

        Returns:
            4x4 camera pose matrix
        """
        # Calculate distance to fit mesh in view
        mesh_size = np.max(mesh.extents)
        distance = mesh_size * 1.3  # Closer camera to fill more of frame

        # Convert angles to radians
        azimuth_rad = np.radians(azimuth)
        elevation_rad = np.radians(elevation)

        # Calculate camera position
        x = distance * np.cos(elevation_rad) * np.sin(azimuth_rad)
        y = distance * np.sin(elevation_rad)
        z = distance * np.cos(elevation_rad) * np.cos(azimuth_rad)

        camera_position = np.array([x, y, z])

        # Look at origin (mesh center)
        target = np.array([0, 0, 0])

        # Compute camera pose matrix
        pose = self._look_at(camera_position, target, np.array([0, 1, 0]))

        return pose

    def _look_at(
        self,
        eye: np.ndarray,
        target: np.ndarray,
        up: np.ndarray
    ) -> np.ndarray:
        """
        Create a camera pose matrix looking at a target.

        Args:
            eye: Camera position
            target: Point to look at
            up: Up vector

        Returns:
            4x4 pose matrix
        """
        z = eye - target
        z = z / np.linalg.norm(z)

        x = np.cross(up, z)
        x = x / np.linalg.norm(x)

        y = np.cross(z, x)

        pose = np.eye(4)
        pose[:3, 0] = x
        pose[:3, 1] = y
        pose[:3, 2] = z
        pose[:3, 3] = eye

        return pose

    def _get_light_pose(self, azimuth: float, elevation: float) -> np.ndarray:
        """
        Get light pose based on camera angle.

        Args:
            azimuth: Camera azimuth
            elevation: Camera elevation

        Returns:
            4x4 light pose matrix
        """
        # Place light similar to camera but slightly offset
        azimuth_rad = np.radians(azimuth + 45)
        elevation_rad = np.radians(elevation + 30)

        distance = 5.0

        x = distance * np.cos(elevation_rad) * np.sin(azimuth_rad)
        y = distance * np.sin(elevation_rad)
        z = distance * np.cos(elevation_rad) * np.cos(azimuth_rad)

        light_pos = np.array([x, y, z])
        target = np.array([0, 0, 0])

        return self._look_at(light_pos, target, np.array([0, 1, 0]))

    def save_renders(
        self,
        renders: List[Tuple[np.ndarray, str]],
        output_dir: str,
        prefix: str = "render"
    ):
        """
        Save rendered images to disk.

        Args:
            renders: List of (image_array, view_name) tuples
            output_dir: Directory to save images
            prefix: Filename prefix
        """
        os.makedirs(output_dir, exist_ok=True)

        for image, view_name in renders:
            filename = f"{prefix}_{view_name}.png"
            filepath = os.path.join(output_dir, filename)

            # Convert to PIL Image and save
            img = Image.fromarray(image)
            img.save(filepath)
            logger.info(f"Saved render: {filepath}")


def render_mesh(mesh: trimesh.Trimesh) -> List[Tuple[np.ndarray, str]]:
    """
    Convenience function to render mesh with default settings.

    Args:
        mesh: Trimesh mesh to render

    Returns:
        List of (image_array, view_name) tuples
    """
    renderer = MeshRenderer()
    return renderer.render_multi_view(mesh)
