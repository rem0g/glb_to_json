"""
Core GLB file loading with trimesh and skeleton detection.
"""

import trimesh
import numpy as np
from typing import Dict, Any, Optional, Tuple
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GLBData:
    """Container for loaded GLB data."""

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        scene: trimesh.Scene,
        file_path: Path,
        has_skeleton: bool = False,
        skeleton_data: Optional[Dict[str, Any]] = None,
        has_animation: bool = False,
        animation_data: Optional[Dict[str, Any]] = None
    ):
        self.mesh = mesh
        self.scene = scene
        self.file_path = file_path
        self.has_skeleton = has_skeleton
        self.skeleton_data = skeleton_data or {}
        self.has_animation = has_animation
        self.animation_data = animation_data or {}
        self._animation_extractor = None

    @property
    def bounds(self) -> np.ndarray:
        """Get mesh bounding box."""
        return self.mesh.bounds

    @property
    def center(self) -> np.ndarray:
        """Get mesh center point."""
        return self.mesh.centroid

    @property
    def extents(self) -> np.ndarray:
        """Get mesh size along each axis."""
        return self.mesh.extents

    @property
    def vertices(self) -> np.ndarray:
        """Get mesh vertices."""
        return self.mesh.vertices

    @property
    def faces(self) -> np.ndarray:
        """Get mesh faces."""
        return self.mesh.faces

    def get_animation_extractor(self):
        """Get or create an AnimationExtractor for this GLB file."""
        if self._animation_extractor is None and self.has_animation:
            from .animation_extractor import AnimationExtractor
            self._animation_extractor = AnimationExtractor(str(self.file_path))
        return self._animation_extractor

    def info(self) -> Dict[str, Any]:
        """Get summary information about the GLB file."""
        info = {
            "file_path": str(self.file_path),
            "vertex_count": len(self.vertices),
            "face_count": len(self.faces),
            "bounds": self.bounds.tolist(),
            "center": self.center.tolist(),
            "extents": self.extents.tolist(),
            "has_skeleton": self.has_skeleton,
            "skeleton_joints": len(self.skeleton_data.get("joints", [])) if self.has_skeleton else 0,
            "has_animation": self.has_animation,
        }

        # Add animation info if available
        if self.has_animation and self.animation_data:
            info.update({
                "animation_count": self.animation_data.get("animation_count", 0),
                "frame_count": self.animation_data.get("frame_count", 0),
                "duration": self.animation_data.get("duration", 0.0),
                "fps": self.animation_data.get("fps", 0.0),
                "animation_name": self.animation_data.get("animation_name"),
            })

        return info


def load_glb(file_path: str) -> GLBData:
    """
    Load a GLB file and detect skeleton data.

    Args:
        file_path: Path to the GLB file

    Returns:
        GLBData object containing mesh and skeleton information

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file can't be loaded
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"GLB file not found: {file_path}")

    if not path.suffix.lower() in ['.glb', '.gltf']:
        raise ValueError(f"File must be GLB or GLTF format: {file_path}")

    logger.info(f"Loading GLB file: {file_path}")

    try:
        # Load with trimesh (preserves scene and mesh data)
        scene = trimesh.load(str(path), force='scene')

        # Get the mesh (combine if multiple meshes)
        if isinstance(scene, trimesh.Scene):
            mesh = scene.dump(concatenate=True)
        else:
            mesh = scene

        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError("Could not extract mesh from GLB file")

        logger.info(f"Loaded mesh with {len(mesh.vertices)} vertices and {len(mesh.faces)} faces")

        # Check for skeleton data using pygltflib
        has_skeleton, skeleton_data = _detect_skeleton(path)

        if has_skeleton:
            logger.info(f"Detected skeleton with {len(skeleton_data.get('joints', []))} joints")
        else:
            logger.info("No skeleton data detected")

        # Check for animation data
        has_animation, animation_data = _detect_animation(path)

        if has_animation:
            logger.info(f"Detected animation with {animation_data.get('frame_count', 0)} frames")
        else:
            logger.info("No animation data detected")

        return GLBData(
            mesh=mesh,
            scene=scene,
            file_path=path,
            has_skeleton=has_skeleton,
            skeleton_data=skeleton_data,
            has_animation=has_animation,
            animation_data=animation_data
        )

    except Exception as e:
        logger.error(f"Failed to load GLB file: {e}")
        raise ValueError(f"Failed to load GLB file: {e}")


def _detect_skeleton(file_path: Path) -> Tuple[bool, Dict[str, Any]]:
    """
    Detect if the GLB file contains skeleton/armature data.

    Args:
        file_path: Path to the GLB file

    Returns:
        Tuple of (has_skeleton, skeleton_data dict)
    """
    try:
        from pygltflib import GLTF2

        gltf = GLTF2().load(str(file_path))

        # Check if file has skins (indicates skeleton)
        has_skins = gltf.skins is not None and len(gltf.skins) > 0

        skeleton_data = {}

        if has_skins:
            # Store raw GLTF data for skeleton extraction
            skeleton_data = {
                "gltf": gltf,
                "has_skins": True,
                "skin_count": len(gltf.skins),
                "joints": []  # Will be populated by skeleton_extractor
            }

            # Quick check for joint count
            for skin in gltf.skins:
                if skin.joints:
                    skeleton_data["joints"].extend(skin.joints)

            return True, skeleton_data

        return False, {}

    except ImportError:
        logger.warning("pygltflib not available, skeleton detection disabled")
        return False, {}
    except Exception as e:
        logger.warning(f"Error detecting skeleton: {e}")
        return False, {}


def _detect_animation(file_path: Path) -> Tuple[bool, Dict[str, Any]]:
    """
    Detect if the GLB file contains animation data.

    Args:
        file_path: Path to the GLB file

    Returns:
        Tuple of (has_animation, animation_data dict)
    """
    try:
        from .animation_extractor import AnimationExtractor

        extractor = AnimationExtractor(str(file_path))

        if not extractor.has_animations():
            return False, {}

        # Get info about the first animation
        info = extractor.get_animation_info(0)

        animation_data = {
            "animation_count": extractor.get_animation_count(),
            "frame_count": info.get("frame_count", 0),
            "duration": info.get("duration", 0.0),
            "fps": info.get("fps", 0.0),
            "animation_name": info.get("name"),
        }

        return True, animation_data

    except ImportError:
        logger.warning("Animation extraction not available (missing dependencies)")
        return False, {}
    except Exception as e:
        logger.warning(f"Error detecting animation: {e}")
        return False, {}


def get_mesh_info(file_path: str) -> Dict[str, Any]:
    """
    Get information about a GLB file without full loading.

    Args:
        file_path: Path to the GLB file

    Returns:
        Dictionary with file information
    """
    try:
        glb_data = load_glb(file_path)
        return glb_data.info()
    except Exception as e:
        return {
            "error": str(e),
            "file_path": file_path
        }
