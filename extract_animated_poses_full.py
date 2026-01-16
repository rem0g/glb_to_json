#!/usr/bin/env python3
"""
FULL IMPLEMENTATION: Extract actual animated poses from each frame.
Applies proper skeletal skinning to deform mesh vertices per frame.
"""

import json
import logging
import numpy as np
from pathlib import Path
from tqdm import tqdm
import click
import trimesh
from pygltflib import GLTF2
from scipy.spatial.transform import Rotation

from src.loaders.glb_loader import load_glb, GLBData
from src.converters.render_converter import RenderConverter
from src.exporters.json_exporter import JSONExporter
from src.renderers.mesh_renderer import MeshRenderer
from src.visualizers.pose_visualizer import PoseVisualizer

logging.basicConfig(level=logging.WARNING)  # Reduce noise
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def read_accessor_data(gltf, accessor_index):
    """Read data from GLTF accessor."""
    accessor = gltf.accessors[accessor_index]
    buffer_view = gltf.bufferViews[accessor.bufferView]
    buffer = gltf.buffers[buffer_view.buffer]

    binary_data = gltf.binary_blob()
    offset = buffer_view.byteOffset or 0
    if accessor.byteOffset:
        offset += accessor.byteOffset

    component_type_map = {
        5120: np.int8, 5121: np.uint8, 5122: np.int16,
        5123: np.uint16, 5125: np.uint32, 5126: np.float32
    }
    dtype = component_type_map.get(accessor.componentType)

    type_component_count = {
        "SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
        "MAT2": 4, "MAT3": 9, "MAT4": 16
    }
    components = type_component_count.get(accessor.type, 1)

    count = accessor.count
    total_components = count * components
    data = np.frombuffer(
        binary_data[offset:offset + total_components * dtype().itemsize],
        dtype=dtype,
        count=total_components
    )

    if components > 1:
        data = data.reshape((count, components))

    return data


def get_skinning_data(gltf_path):
    """Extract skinning data from GLTF."""
    gltf = GLTF2().load(str(gltf_path))

    if not gltf.skins or len(gltf.skins) == 0:
        return None

    skin = gltf.skins[0]

    # Get inverse bind matrices
    if skin.inverseBindMatrices is not None:
        ibm_data = read_accessor_data(gltf, skin.inverseBindMatrices)
        inverse_bind_matrices = ibm_data.reshape((-1, 4, 4))
    else:
        # Identity matrices if not specified
        inverse_bind_matrices = np.array([np.eye(4) for _ in range(len(skin.joints))])

    # Find mesh with skin
    skinned_mesh_node = None
    for node_idx, node in enumerate(gltf.nodes):
        if hasattr(node, 'mesh') and node.mesh is not None:
            if hasattr(node, 'skin') and node.skin == 0:
                skinned_mesh_node = node_idx
                break

    if skinned_mesh_node is None:
        return None

    # Get mesh data
    node = gltf.nodes[skinned_mesh_node]
    mesh = gltf.meshes[node.mesh]
    primitive = mesh.primitives[0]

    # Get vertex positions
    positions = read_accessor_data(gltf, primitive.attributes.POSITION)

    # Get joint indices and weights
    joint_indices = read_accessor_data(gltf, primitive.attributes.JOINTS_0).astype(np.int32)
    joint_weights = read_accessor_data(gltf, primitive.attributes.WEIGHTS_0)

    # Normalize weights
    weight_sums = joint_weights.sum(axis=1, keepdims=True)
    joint_weights = joint_weights / weight_sums

    # Get faces for this mesh
    if primitive.indices is not None:
        faces = read_accessor_data(gltf, primitive.indices).reshape((-1, 3))
    else:
        # Generate faces if not specified
        num_vertices = len(positions)
        faces = np.arange(num_vertices).reshape((-1, 3))

    return {
        'positions': positions,
        'faces': faces,
        'joint_indices': joint_indices,
        'joint_weights': joint_weights,
        'inverse_bind_matrices': inverse_bind_matrices,
        'joints': skin.joints,
        'gltf': gltf
    }


def build_joint_matrices(joint_transforms, joints, gltf):
    """Build joint transformation matrices with hierarchy."""
    joint_matrices = {}

    def get_matrix(joint_id):
        if joint_id in joint_matrices:
            return joint_matrices[joint_id]

        # Get local transform
        transform = joint_transforms.get(joint_id, {})
        translation = transform.get('translation', np.array([0, 0, 0]))
        rotation_quat = transform.get('rotation', np.array([0, 0, 0, 1]))
        scale = transform.get('scale', np.array([1, 1, 1]))

        # Build local matrix
        rot_matrix = Rotation.from_quat(rotation_quat).as_matrix()
        local_matrix = np.eye(4)
        local_matrix[:3, :3] = rot_matrix * scale
        local_matrix[:3, 3] = translation

        # Get parent transform
        node = gltf.nodes[joint_id]
        parent_matrix = np.eye(4)

        # Find parent in hierarchy
        for parent_idx, parent_node in enumerate(gltf.nodes):
            if hasattr(parent_node, 'children') and joint_id in parent_node.children:
                parent_matrix = get_matrix(parent_idx)
                break

        # Combine with parent
        world_matrix = parent_matrix @ local_matrix
        joint_matrices[joint_id] = world_matrix
        return world_matrix

    # Build matrices for all joints
    for joint_id in joints:
        get_matrix(joint_id)

    return joint_matrices


def apply_skinning(skin_data, joint_transforms):
    """Apply skeletal skinning to vertices."""
    positions = skin_data['positions']
    joint_indices = skin_data['joint_indices']
    joint_weights = skin_data['joint_weights']
    inverse_bind_matrices = skin_data['inverse_bind_matrices']
    joints = skin_data['joints']
    gltf = skin_data['gltf']

    # Build joint matrices for this frame
    joint_matrices = build_joint_matrices(joint_transforms, joints, gltf)

    # Apply skinning
    skinned_positions = np.zeros_like(positions)

    for vertex_idx in range(len(positions)):
        vertex_pos = np.append(positions[vertex_idx], 1.0)  # Homogeneous
        skinned_pos = np.zeros(4)

        for weight_idx in range(4):  # 4 influences per vertex
            joint_idx = joint_indices[vertex_idx, weight_idx]
            weight = joint_weights[vertex_idx, weight_idx]

            if weight > 0:
                joint_id = joints[joint_idx]
                ibm = inverse_bind_matrices[joint_idx]
                joint_matrix = joint_matrices[joint_id]

                # Skinning formula: vertex' = sum(weight * joint_matrix * ibm * vertex)
                skinned_pos += weight * (joint_matrix @ ibm @ vertex_pos)

        skinned_positions[vertex_idx] = skinned_pos[:3]

    return skinned_positions


@click.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--output-dir', '-o', default='animated_poses_full', help='Output directory')
@click.option('--max-frames', default=None, type=int, help='Max frames to process (default: all)')
@click.option('--skip-visualization', is_flag=True, help='Skip creating GIF/grid')
def main(input_file, output_dir, max_frames, skip_visualization):
    """Extract animated poses with proper skeletal deformation."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("FULL ANIMATED POSE EXTRACTION WITH SKELETAL SKINNING")
    print("="*70)
    print(f"Input: {input_file}")
    print(f"Output: {output_dir}\n")

    # Load GLB
    print("Loading GLB...")
    glb_data = load_glb(input_file)

    if not glb_data.has_animation:
        print("ERROR: No animation found")
        return

    # Get skinning data
    print("Extracting skinning data...")
    skin_data = get_skinning_data(glb_data.file_path)

    if not skin_data:
        print("ERROR: No skinning data found in GLB")
        print("This GLB may not have proper skin weights for skeletal animation.")
        return

    print(f"✓ Found {len(skin_data['positions'])} vertices with skinning data")
    print(f"✓ {len(skin_data['joints'])} joints in skeleton\n")

    # Get animation frames
    extractor = glb_data.get_animation_extractor()
    animation_sequence = extractor.extract_all_frames()

    print(f"Animation: {animation_sequence.animation_name}")
    print(f"Frames: {animation_sequence.frame_count}")
    print(f"Duration: {animation_sequence.duration:.2f}s\n")

    frames_to_process = animation_sequence.frames
    if max_frames:
        frames_to_process = frames_to_process[:max_frames]
        print(f"Processing first {max_frames} frames\n")

    # Initialize detector
    print("Initializing pose/hand detector...")
    converter = RenderConverter()
    renderer = MeshRenderer()
    exporter = JSONExporter()

    # Get faces from skinned mesh
    skinned_faces = skin_data['faces']

    print(f"\nProcessing {len(frames_to_process)} frames...")
    print("This will take a while (skinning + rendering + detection per frame)\n")

    frame_files = []
    successful_frames = 0

    for frame in tqdm(frames_to_process, desc="Processing"):
        try:
            # Apply skeletal skinning for this frame
            skinned_vertices = apply_skinning(skin_data, frame.joint_transforms)

            # Create deformed mesh
            deformed_mesh = trimesh.Trimesh(
                vertices=skinned_vertices,
                faces=skinned_faces,
                process=False
            )

            # Create temporary GLBData
            temp_glb = GLBData(
                mesh=deformed_mesh,
                scene=None,
                file_path=glb_data.file_path,
                has_skeleton=False,
                skeleton_data={}
            )

            # Detect pose on this frame
            pose_result = converter.convert(temp_glb)

            if pose_result:
                # Export
                frame_file = output_path / f"{Path(input_file).stem}_frame_{frame.frame_index:04d}.json"
                exporter.export(
                    pose_result,
                    str(frame_file),
                    source_file=input_file,
                    frame_index=frame.frame_index,
                    frame_time=frame.time
                )
                frame_files.append(frame_file)
                successful_frames += 1

        except Exception as e:
            logger.warning(f"Frame {frame.frame_index} failed: {e}")

    print(f"\n✓ Successfully processed {successful_frames}/{len(frames_to_process)} frames")
    print(f"✓ Exported to: {output_path}\n")

    # Create visualizations
    if not skip_visualization and frame_files:
        print("Creating visualizations...")

        frames_data = []
        for f in frame_files:
            with open(f) as fp:
                frames_data.append(json.load(fp))

        visualizer = PoseVisualizer()

        # GIF
        from PIL import Image, ImageDraw
        gif_frames = []

        for frame_data in tqdm(frames_data, desc="Creating GIF"):
            img = visualizer.draw_pose_with_hands(
                frame_data.get('pose_landmarks', []),
                frame_data.get('left_hand_landmarks'),
                frame_data.get('right_hand_landmarks'),
                show_labels=False
            )
            draw = ImageDraw.Draw(img)
            meta = frame_data.get('metadata', {})
            label = f"Frame {meta.get('frame_index', 0):03d}"
            draw.text((10, 10), label, fill=(0, 0, 0))
            gif_frames.append(img)

        gif_file = output_path / f"{Path(input_file).stem}_animated.gif"
        gif_frames[0].save(
            str(gif_file),
            save_all=True,
            append_images=gif_frames[1:],
            duration=42,
            loop=0
        )
        print(f"✓ GIF: {gif_file}")

        # Grid
        grid_file = output_path / f"{Path(input_file).stem}_grid.png"
        visualizer.create_frame_grid(
            frames_data,
            str(grid_file),
            cols=10,
            cell_size=(100, 100),
            padding=4,
            show_labels=True
        )
        print(f"✓ Grid: {grid_file}\n")

    print("="*70)
    print("EXTRACTION COMPLETE!")
    print("="*70)
    print(f"Each frame now has UNIQUE pose coordinates based on skeletal animation.")
    print(f"Inspect the GIF to see the animated poses!")


if __name__ == '__main__':
    main()
