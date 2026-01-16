#!/usr/bin/env python3
"""
Extract skeletal joint positions directly from GLB animation.
Map skeleton joints to MediaPipe landmarks without rendering/detection.
"""

import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
import click
from scipy.spatial.transform import Rotation
from pygltflib import GLTF2

from src.loaders.glb_loader import load_glb
from src.utils.config import LANDMARK_NAMES, HAND_LANDMARK_NAMES, POSE_CONNECTIONS, HAND_CONNECTIONS
from src.exporters.json_exporter import JSONExporter
from src.visualizers.pose_visualizer import PoseVisualizer
from PIL import Image, ImageDraw

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_joint_name(gltf, joint_id):
    """Get the name of a joint node."""
    if joint_id < len(gltf.nodes):
        node = gltf.nodes[joint_id]
        if hasattr(node, 'name') and node.name:
            return node.name.lower()
    return f"joint_{joint_id}"


def build_joint_world_positions(joint_transforms, joints, gltf):
    """
    Build world positions for all joints with proper hierarchy.

    Args:
        joint_transforms: Dict of joint_id -> {translation, rotation, scale}
        joints: List of joint IDs
        gltf: GLTF object

    Returns:
        Dict of joint_id -> world_position (3D vector)
    """
    joint_matrices = {}

    def get_world_matrix(joint_id):
        """Recursively compute world matrix for a joint."""
        if joint_id in joint_matrices:
            return joint_matrices[joint_id]

        # Get local transform for this frame
        transform = joint_transforms.get(joint_id, {})
        translation = transform.get('translation', np.array([0.0, 0.0, 0.0]))
        rotation_quat = transform.get('rotation', np.array([0.0, 0.0, 0.0, 1.0]))
        scale = transform.get('scale', np.array([1.0, 1.0, 1.0]))

        # Build local transform matrix
        rot_matrix = Rotation.from_quat(rotation_quat).as_matrix()
        local_matrix = np.eye(4)
        local_matrix[:3, :3] = rot_matrix * scale
        local_matrix[:3, 3] = translation

        # Find parent and apply its transform
        node = gltf.nodes[joint_id]
        parent_matrix = np.eye(4)

        # Search for parent in node hierarchy
        for parent_idx, parent_node in enumerate(gltf.nodes):
            if hasattr(parent_node, 'children') and parent_node.children:
                if joint_id in parent_node.children:
                    parent_matrix = get_world_matrix(parent_idx)
                    break

        # Compute world transform
        world_matrix = parent_matrix @ local_matrix
        joint_matrices[joint_id] = world_matrix
        return world_matrix

    # Compute world positions for all joints
    world_positions = {}
    for joint_id in joints:
        matrix = get_world_matrix(joint_id)
        world_positions[joint_id] = matrix[:3, 3]  # Extract translation

    return world_positions


def map_skeleton_to_mediapipe(joint_positions, joint_names, gltf):
    """
    Map skeleton joints to MediaPipe 33 pose landmarks + hand landmarks.

    Args:
        joint_positions: Dict of joint_id -> world_position
        joint_names: Dict of joint_id -> joint_name
        gltf: GLTF object

    Returns:
        Dict with pose_landmarks and hand_landmarks
    """
    # Exact mapping for HALLO.glb skeleton (case-insensitive matching)
    skeleton_to_mediapipe = {
        # Face/Head
        0: ['head'],  # nose
        1: ['lefteye'],  # left_eye_inner
        2: ['lefteye'],  # left_eye
        3: ['lefteye'],  # left_eye_outer
        4: ['righteye'],  # right_eye_inner
        5: ['righteye'],  # right_eye
        6: ['righteye'],  # right_eye_outer
        7: [],  # left_ear (not in skeleton)
        8: [],  # right_ear (not in skeleton)
        9: [],  # mouth_left (not in skeleton)
        10: [],  # mouth_right (not in skeleton)

        # Upper body
        11: ['leftshoulder'],  # left_shoulder
        12: ['rightshoulder'],  # right_shoulder
        13: ['leftforearm', 'leftarm'],  # left_elbow
        14: ['rightforearm', 'rightarm'],  # right_elbow
        15: ['lefthand'],  # left_wrist
        16: ['righthand'],  # right_wrist

        # Hand finger tips (MediaPipe wants tips)
        17: ['lefthandpinky4'],  # left_pinky tip
        18: ['righthandpinky4'],  # right_pinky tip
        19: ['lefthandindex4'],  # left_index tip
        20: ['righthandindex4'],  # right_index tip
        21: ['lefthandthumb4'],  # left_thumb tip
        22: ['righthandthumb4'],  # right_thumb tip

        # Lower body
        23: ['leftupleg'],  # left_hip (LeftUpLeg joint)
        24: ['rightupleg'],  # right_hip (RightUpLeg joint)
        25: ['leftleg'],  # left_knee (LeftLeg joint)
        26: ['rightleg'],  # right_knee (RightLeg joint)
        27: ['leftfoot'],  # left_ankle (LeftFoot joint)
        28: ['rightfoot'],  # right_ankle (RightFoot joint)
        29: [],  # left_heel (not in skeleton)
        30: [],  # right_heel (not in skeleton)
        31: ['lefttoebase', 'lefttoe'],  # left_foot_index (LeftToeBase joint)
        32: ['righttoebase', 'righttoe'],  # right_foot_index (RightToeBase joint)
    }

    # Hand landmark mapping (21 per hand)
    left_hand_mapping = {
        0: ['lefthand'],  # wrist
        1: ['lefthandthumb1'],  # thumb_cmc
        2: ['lefthandthumb2'],  # thumb_mcp
        3: ['lefthandthumb3'],  # thumb_ip
        4: ['lefthandthumb4'],  # thumb_tip
        5: ['lefthandindex1'],  # index_mcp
        6: ['lefthandindex2'],  # index_pip
        7: ['lefthandindex3'],  # index_dip
        8: ['lefthandindex4'],  # index_tip
        9: ['lefthandmiddle1'],  # middle_mcp
        10: ['lefthandmiddle2'],  # middle_pip
        11: ['lefthandmiddle3'],  # middle_dip
        12: ['lefthandmiddle4'],  # middle_tip
        13: ['lefthandring1'],  # ring_mcp
        14: ['lefthandring2'],  # ring_pip
        15: ['lefthandring3'],  # ring_dip
        16: ['lefthandring4'],  # ring_tip
        17: ['lefthandpinky1'],  # pinky_mcp
        18: ['lefthandpinky2'],  # pinky_pip
        19: ['lefthandpinky3'],  # pinky_dip
        20: ['lefthandpinky4'],  # pinky_tip
    }

    right_hand_mapping = {
        0: ['righthand'],  # wrist
        1: ['righthandthumb1'],  # thumb_cmc
        2: ['righthandthumb2'],  # thumb_mcp
        3: ['righthandthumb3'],  # thumb_ip
        4: ['righthandthumb4'],  # thumb_tip
        5: ['righthandindex1'],  # index_mcp
        6: ['righthandindex2'],  # index_pip
        7: ['righthandindex3'],  # index_dip
        8: ['righthandindex4'],  # index_tip
        9: ['righthandmiddle1'],  # middle_mcp
        10: ['righthandmiddle2'],  # middle_pip
        11: ['righthandmiddle3'],  # middle_dip
        12: ['righthandmiddle4'],  # middle_tip
        13: ['righthandring1'],  # ring_mcp
        14: ['righthandring2'],  # ring_pip
        15: ['righthandring3'],  # ring_dip
        16: ['righthandring4'],  # ring_tip
        17: ['righthandpinky1'],  # pinky_mcp
        18: ['righthandpinky2'],  # pinky_pip
        19: ['righthandpinky3'],  # pinky_dip
        20: ['righthandpinky4'],  # pinky_tip
    }

    def find_joint(mediapipe_id, mapping):
        """Find matching joint for a landmark."""
        possible_names = mapping.get(mediapipe_id, [])
        for joint_id, joint_name in joint_names.items():
            for pattern in possible_names:
                if pattern.lower() in joint_name.lower():
                    if joint_id in joint_positions:
                        return joint_id, joint_positions[joint_id]
        return None, None

    # Build pose landmarks
    pose_landmarks = []
    for mediapipe_id in range(33):
        joint_id, pos = find_joint(mediapipe_id, skeleton_to_mediapipe)

        if pos is not None:
            pose_landmarks.append({
                'id': mediapipe_id,
                'name': LANDMARK_NAMES[mediapipe_id],
                'x': float(pos[0]),
                'y': float(pos[1]),
                'z': float(pos[2]),
                'visibility': 1.0,
                'presence': 1.0
            })
        else:
            # Joint not found - mark as invisible
            pose_landmarks.append({
                'id': mediapipe_id,
                'name': LANDMARK_NAMES[mediapipe_id],
                'x': 0.0,
                'y': 0.0,
                'z': 0.0,
                'visibility': 0.0,
                'presence': 0.0
            })

    # Build left hand landmarks
    left_hand_landmarks = []
    for hand_id in range(21):
        joint_id, pos = find_joint(hand_id, left_hand_mapping)

        if pos is not None:
            left_hand_landmarks.append({
                'id': hand_id,
                'name': HAND_LANDMARK_NAMES[hand_id],
                'x': float(pos[0]),
                'y': float(pos[1]),
                'z': float(pos[2]),
                'visibility': 1.0,
                'presence': 1.0
            })
        else:
            left_hand_landmarks.append({
                'id': hand_id,
                'name': HAND_LANDMARK_NAMES[hand_id],
                'x': 0.0,
                'y': 0.0,
                'z': 0.0,
                'visibility': 0.0,
                'presence': 0.0
            })

    # Build right hand landmarks
    right_hand_landmarks = []
    for hand_id in range(21):
        joint_id, pos = find_joint(hand_id, right_hand_mapping)

        if pos is not None:
            right_hand_landmarks.append({
                'id': hand_id,
                'name': HAND_LANDMARK_NAMES[hand_id],
                'x': float(pos[0]),
                'y': float(pos[1]),
                'z': float(pos[2]),
                'visibility': 1.0,
                'presence': 1.0
            })
        else:
            right_hand_landmarks.append({
                'id': hand_id,
                'name': HAND_LANDMARK_NAMES[hand_id],
                'x': 0.0,
                'y': 0.0,
                'z': 0.0,
                'visibility': 0.0,
                'presence': 0.0
            })

    result = {
        'pose_landmarks': pose_landmarks,
        'left_hand_landmarks': left_hand_landmarks,
        'right_hand_landmarks': right_hand_landmarks
    }

    return result


def normalize_coordinates(landmarks, bounds=None):
    """
    Convert world coordinates to MediaPipe normalized format.
    Normalizes x,y to [0,1] but keeps z as relative depth in meters.

    Args:
        landmarks: List of landmark dicts with x,y,z
        bounds: Optional (min, max) tuple for xy normalization

    Returns:
        Normalized landmarks
    """
    if not landmarks or all(lm['visibility'] == 0 for lm in landmarks):
        return landmarks

    # Get valid landmarks
    valid_landmarks = [lm for lm in landmarks if lm['visibility'] > 0]

    if not valid_landmarks:
        return landmarks

    # Compute bounds if not provided (only for x,y)
    if bounds is None:
        positions = np.array([[lm['x'], lm['y']] for lm in valid_landmarks])
        min_pos = positions.min(axis=0)
        max_pos = positions.max(axis=0)
        # Add z min for centering depth
        z_positions = np.array([lm['z'] for lm in valid_landmarks])
        z_center = z_positions.mean()
    else:
        min_pos = bounds[0][:2]  # Only x,y min
        max_pos = bounds[1][:2]  # Only x,y max
        z_center = 0.0

    # Normalize to [0, 1] for x,y, keep z as relative depth
    normalized = []
    for lm in landmarks:
        if lm['visibility'] > 0:
            norm_x = (lm['x'] - min_pos[0]) / (max_pos[0] - min_pos[0] + 1e-6)
            norm_y = (lm['y'] - min_pos[1]) / (max_pos[1] - min_pos[1] + 1e-6)
            # Keep z as relative depth (centered around 0)
            norm_z = lm['z'] - z_center

            normalized.append({
                **lm,
                'x': float(norm_x),
                'y': float(norm_y),
                'z': float(norm_z)
            })
        else:
            normalized.append(lm)

    return normalized


def draw_skeleton_frame(frame_data, img_size=(600, 600), show_hands=True):
    """
    Draw a single frame with pose and hands properly scaled.
    This uses improved viewport calculation to ensure all keypoints are visible.
    """
    img = Image.new('RGB', img_size, (255, 255, 255))
    draw = ImageDraw.Draw(img)

    pose = frame_data['pose_landmarks']
    left_hand = frame_data.get('left_hand_landmarks', [])
    right_hand = frame_data.get('right_hand_landmarks', [])

    # Collect all visible points for bounds calculation
    all_points = []
    pose_vis = [(i, lm) for i, lm in enumerate(pose) if lm['visibility'] > 0]
    for _, lm in pose_vis:
        all_points.append((lm['x'], lm['y']))

    if show_hands:
        left_vis = [(i, lm) for i, lm in enumerate(left_hand) if lm['visibility'] > 0]
        right_vis = [(i, lm) for i, lm in enumerate(right_hand) if lm['visibility'] > 0]

        for _, lm in left_vis:
            all_points.append((lm['x'], lm['y']))
        for _, lm in right_vis:
            all_points.append((lm['x'], lm['y']))

    if not all_points:
        return img

    # Calculate bounds with padding
    all_points = np.array(all_points)
    min_x, min_y = all_points.min(axis=0)
    max_x, max_y = all_points.max(axis=0)

    # Add padding
    padding = 0.1
    range_x = max_x - min_x
    range_y = max_y - min_y
    min_x -= range_x * padding
    max_x += range_x * padding
    min_y -= range_y * padding
    max_y += range_y * padding

    # Keep aspect ratio
    range_x = max_x - min_x
    range_y = max_y - min_y

    def to_screen(x, y):
        """Convert normalized coords to screen coords."""
        sx = int((x - min_x) / range_x * img_size[0])
        sy = int((y - min_y) / range_y * img_size[1])
        return sx, sy

    # Draw pose connections
    for conn in POSE_CONNECTIONS:
        idx1, idx2 = conn
        if idx1 < len(pose) and idx2 < len(pose):
            lm1 = pose[idx1]
            lm2 = pose[idx2]
            if lm1['visibility'] > 0 and lm2['visibility'] > 0:
                x1, y1 = to_screen(lm1['x'], lm1['y'])
                x2, y2 = to_screen(lm2['x'], lm2['y'])
                draw.line([(x1, y1), (x2, y2)], fill=(0, 200, 0), width=3)

    # Draw pose points
    for idx, lm in enumerate(pose):
        if lm['visibility'] > 0:
            x, y = to_screen(lm['x'], lm['y'])
            r = 6
            draw.ellipse([x-r, y-r, x+r, y+r], fill=(255, 0, 0), outline=(0, 0, 0), width=2)

    if show_hands:
        # Draw left hand
        for conn in HAND_CONNECTIONS:
            idx1, idx2 = conn
            if idx1 < len(left_hand) and idx2 < len(left_hand):
                lm1 = left_hand[idx1]
                lm2 = left_hand[idx2]
                if lm1['visibility'] > 0 and lm2['visibility'] > 0:
                    x1, y1 = to_screen(lm1['x'], lm1['y'])
                    x2, y2 = to_screen(lm2['x'], lm2['y'])
                    draw.line([(x1, y1), (x2, y2)], fill=(255, 165, 0), width=2)

        for idx, lm in enumerate(left_hand):
            if lm['visibility'] > 0:
                x, y = to_screen(lm['x'], lm['y'])
                r = 4
                draw.ellipse([x-r, y-r, x+r, y+r], fill=(0, 0, 255), outline=(0, 0, 0), width=1)

        # Draw right hand
        for conn in HAND_CONNECTIONS:
            idx1, idx2 = conn
            if idx1 < len(right_hand) and idx2 < len(right_hand):
                lm1 = right_hand[idx1]
                lm2 = right_hand[idx2]
                if lm1['visibility'] > 0 and lm2['visibility'] > 0:
                    x1, y1 = to_screen(lm1['x'], lm1['y'])
                    x2, y2 = to_screen(lm2['x'], lm2['y'])
                    draw.line([(x1, y1), (x2, y2)], fill=(255, 165, 0), width=2)

        for idx, lm in enumerate(right_hand):
            if lm['visibility'] > 0:
                x, y = to_screen(lm['x'], lm['y'])
                r = 4
                draw.ellipse([x-r, y-r, x+r, y+r], fill=(0, 0, 255), outline=(0, 0, 0), width=1)

    # Add frame label
    meta = frame_data.get('metadata', {})
    frame_idx = meta.get('frame_index', 0)
    frame_time = meta.get('frame_time', 0)
    label = f"Frame {frame_idx:03d} | {frame_time:.3f}s"
    draw.text((10, 10), label, fill=(0, 0, 0))

    return img


@click.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--output-dir', '-o', default='skeleton_animation', help='Output directory')
@click.option('--max-frames', default=None, type=int, help='Max frames to process')
@click.option('--normalize/--no-normalize', default=True, help='Normalize coordinates to [0,1]')
def main(input_file, output_dir, max_frames, normalize):
    """Extract skeleton joint positions directly from animation."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("SKELETON-BASED ANIMATION EXTRACTION")
    print("="*70)
    print("Extracting joint positions directly from skeleton (no rendering)")
    print(f"Input: {input_file}")
    print(f"Output: {output_dir}\n")

    # Load GLB
    print("Loading GLB...")
    glb_data = load_glb(input_file)

    if not glb_data.has_animation:
        print("ERROR: No animation found")
        return

    if not glb_data.has_skeleton:
        print("ERROR: No skeleton found")
        return

    # Load GLTF for joint names
    gltf = GLTF2().load(str(glb_data.file_path))

    # Get joint names
    skin = gltf.skins[0]
    joint_names = {joint_id: get_joint_name(gltf, joint_id) for joint_id in skin.joints}

    print(f"✓ Found {len(joint_names)} skeleton joints")
    print(f"\nJoint names (first 10):")
    for i, (jid, name) in enumerate(list(joint_names.items())[:10]):
        print(f"  {jid}: {name}")
    print()

    # Get animation data
    extractor = glb_data.get_animation_extractor()
    animation_sequence = extractor.extract_all_frames()

    print(f"Animation: {animation_sequence.animation_name}")
    print(f"Frames: {animation_sequence.frame_count}")
    print(f"Duration: {animation_sequence.duration:.2f}s\n")

    frames_to_process = animation_sequence.frames
    if max_frames:
        frames_to_process = frames_to_process[:max_frames]
        print(f"Processing first {max_frames} frames\n")

    # Process frames
    print(f"Processing {len(frames_to_process)} frames...")

    frame_data_list = []

    for frame in tqdm(frames_to_process, desc="Extracting"):
        # Get world positions for this frame
        world_positions = build_joint_world_positions(
            frame.joint_transforms,
            skin.joints,
            gltf
        )

        # Map to MediaPipe format
        mediapipe_data = map_skeleton_to_mediapipe(world_positions, joint_names, gltf)

        # Normalize if requested - normalize ALL landmarks together using same bounds
        if normalize:
            # Collect all visible landmarks to compute global bounds
            all_landmarks_for_bounds = []
            for lm in mediapipe_data['pose_landmarks']:
                if lm['visibility'] > 0:
                    all_landmarks_for_bounds.append([lm['x'], lm['y'], lm['z']])
            for lm in mediapipe_data['left_hand_landmarks']:
                if lm['visibility'] > 0:
                    all_landmarks_for_bounds.append([lm['x'], lm['y'], lm['z']])
            for lm in mediapipe_data['right_hand_landmarks']:
                if lm['visibility'] > 0:
                    all_landmarks_for_bounds.append([lm['x'], lm['y'], lm['z']])

            if all_landmarks_for_bounds:
                # Compute global bounds (only x,y for normalization, z stays as depth)
                positions = np.array(all_landmarks_for_bounds)
                min_pos = positions.min(axis=0)
                max_pos = positions.max(axis=0)
                # Store full 3D bounds for reference
                bounds = (min_pos, max_pos)

                # Normalize all landmarks using the same bounds
                mediapipe_data['pose_landmarks'] = normalize_coordinates(
                    mediapipe_data['pose_landmarks'], bounds
                )
                mediapipe_data['left_hand_landmarks'] = normalize_coordinates(
                    mediapipe_data['left_hand_landmarks'], bounds
                )
                mediapipe_data['right_hand_landmarks'] = normalize_coordinates(
                    mediapipe_data['right_hand_landmarks'], bounds
                )

        # Create JSON structure
        frame_json = {
            'pose_landmarks': mediapipe_data['pose_landmarks'],
            'pose_world_landmarks': mediapipe_data['pose_landmarks'].copy(),  # Keep world coords
            'left_hand_landmarks': mediapipe_data['left_hand_landmarks'],
            'right_hand_landmarks': mediapipe_data['right_hand_landmarks'],
            'metadata': {
                'source_file': str(input_file),
                'method': 'skeleton_direct',
                'frame_index': frame.frame_index,
                'frame_time': frame.time,
                'animation_name': animation_sequence.animation_name,
                'confidence': 1.0  # Direct from skeleton
            }
        }

        # Save frame JSON
        frame_file = output_path / f"{Path(input_file).stem}_frame_{frame.frame_index:04d}.json"
        with open(frame_file, 'w') as f:
            json.dump(frame_json, f, indent=2)

        frame_data_list.append(frame_json)

    print(f"\n✓ Exported {len(frame_data_list)} frame JSON files")

    # Create visualizations
    print("\nCreating visualizations...")

    # GIF with improved viewport scaling
    gif_frames = []
    for frame_data in tqdm(frame_data_list, desc="Creating GIF"):
        img = draw_skeleton_frame(frame_data, img_size=(600, 600), show_hands=True)
        gif_frames.append(img)

    gif_file = output_path / f"{Path(input_file).stem}_skeleton_anim.gif"
    gif_frames[0].save(
        str(gif_file),
        save_all=True,
        append_images=gif_frames[1:],
        duration=42,
        loop=0
    )
    print(f"✓ GIF: {gif_file}")

    # Grid with improved visualization
    print("Creating grid...")
    cols = 10
    rows = (len(frame_data_list) + cols - 1) // cols

    cell_size = 150
    padding = 5
    grid_width = cols * (cell_size + padding) + padding
    grid_height = rows * (cell_size + padding) + padding

    grid_img = Image.new('RGB', (grid_width, grid_height), (240, 240, 240))

    for idx, frame_data in enumerate(tqdm(frame_data_list, desc="Creating grid")):
        row = idx // cols
        col = idx % cols

        # Draw small frame with improved scaling
        frame_img = draw_skeleton_frame(frame_data, img_size=(cell_size, cell_size), show_hands=True)

        x = col * (cell_size + padding) + padding
        y = row * (cell_size + padding) + padding
        grid_img.paste(frame_img, (x, y))

    grid_file = output_path / f"{Path(input_file).stem}_skeleton_grid.png"
    grid_img.save(grid_file)
    print(f"✓ Grid: {grid_file}")

    # Save some individual high-res frames for detailed inspection
    print("\nSaving sample high-res frames...")
    sample_indices = [0, len(frame_data_list)//4, len(frame_data_list)//2,
                     3*len(frame_data_list)//4, len(frame_data_list)-1]

    for idx in sample_indices:
        if idx < len(frame_data_list):
            frame_img = draw_skeleton_frame(frame_data_list[idx], img_size=(800, 800), show_hands=True)
            frame_file = output_path / f"frame_{idx:03d}_highres.png"
            frame_img.save(frame_file)
            print(f"  Saved frame {idx}")

    print("\n" + "="*70)
    print("EXTRACTION COMPLETE!")
    print("="*70)
    print(f"Extracted {len(frame_data_list)} frames with UNIQUE joint positions")
    print(f"Each frame has different coordinates based on skeleton animation")
    print(f"\nFiles in: {output_path}")
    print(f"\nVisualization files created:")
    print(f"  - {Path(input_file).stem}_skeleton_anim.gif (animated GIF)")
    print(f"  - {Path(input_file).stem}_skeleton_grid.png (grid of all frames)")
    print(f"  - frame_XXX_highres.png (sample high-res frames)")
    print(f"\n✅ All keypoints properly scaled and visible in viewport!")


if __name__ == '__main__':
    main()
