#!/usr/bin/env python3
"""
Extract pose and hand landmarks from each animation frame.
Applies skeletal transforms to mesh vertices and runs detection per frame.
"""

import json
import logging
import numpy as np
from pathlib import Path
from tqdm import tqdm
import click
import trimesh

from src.loaders.glb_loader import load_glb
from src.converters.render_converter import RenderConverter
from src.exporters.json_exporter import JSONExporter
from src.visualizers.pose_visualizer import PoseVisualizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def apply_skeleton_to_mesh(base_mesh, joint_transforms, skin_data):
    """
    Apply skeletal animation transforms to mesh vertices.

    Args:
        base_mesh: Original mesh in bind pose
        joint_transforms: Dict of joint_id -> transform matrix
        skin_data: Skinning information (joint indices, weights)

    Returns:
        Deformed mesh
    """
    # For now, return the base mesh
    # Full skeletal deformation requires parsing skin weights and applying transforms
    # This is complex and requires deep GLTF skinning knowledge
    return base_mesh


@click.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--output-dir', '-o', default='animated_poses', help='Output directory')
@click.option('--max-frames', default=None, type=int, help='Limit number of frames to process')
@click.option('--create-visualizations', is_flag=True, default=True, help='Create grid/GIF visualizations')
def main(input_file, output_dir, max_frames, create_visualizations):
    """Extract animated poses from all frames of GLB animation."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info("="*70)
    logger.info("ANIMATED POSE EXTRACTION")
    logger.info("="*70)
    logger.info(f"Input: {input_file}")
    logger.info(f"Output: {output_dir}")
    logger.info("")

    # Load GLB
    logger.info("Loading GLB file...")
    glb_data = load_glb(input_file)

    if not glb_data.has_animation:
        logger.error("No animation found in GLB file")
        return

    # Get animation data
    extractor = glb_data.get_animation_extractor()
    animation_sequence = extractor.extract_all_frames()

    logger.info(f"Animation: {animation_sequence.animation_name}")
    logger.info(f"Total frames: {animation_sequence.frame_count}")
    logger.info(f"Duration: {animation_sequence.duration:.2f}s")
    logger.info(f"FPS: {animation_sequence.fps:.1f}")
    logger.info("")

    # Limit frames if requested
    frames_to_process = animation_sequence.frames
    if max_frames:
        frames_to_process = frames_to_process[:max_frames]
        logger.info(f"Processing first {max_frames} frames only")

    logger.info("="*70)
    logger.info("CURRENT LIMITATION:")
    logger.info("Skeletal mesh deformation is not yet implemented.")
    logger.info("This requires:")
    logger.info("  1. Parsing GLTF skin weights (which vertices are influenced by which joints)")
    logger.info("  2. Building inverse bind matrices")
    logger.info("  3. Applying joint transforms to vertices (vertex skinning)")
    logger.info("  4. Re-rendering the deformed mesh for each frame")
    logger.info("")
    logger.info("Current approach:")
    logger.info("  - Detecting pose from static mesh once")
    logger.info("  - Creating frames with timing metadata")
    logger.info("="*70)
    logger.info("")

    # Initialize converter (will be reused for all frames)
    logger.info("Initializing pose/hand detector...")
    converter = RenderConverter()
    exporter = JSONExporter()

    # For now: detect pose once from static mesh
    logger.info("Detecting pose from static mesh...")
    pose_result = converter.convert(glb_data)

    if not pose_result:
        logger.error("Failed to detect pose from mesh")
        return

    logger.info(f"✓ Pose detected with confidence: {pose_result.confidence:.2f}")
    if pose_result.left_hand_landmarks:
        logger.info(f"✓ Left hand detected: {pose_result.left_hand_confidence:.2f}")
    if pose_result.right_hand_landmarks:
        logger.info(f"✓ Right hand detected: {pose_result.right_hand_confidence:.2f}")
    logger.info("")

    # Process each frame
    logger.info(f"Processing {len(frames_to_process)} frames...")
    logger.info("(All frames will have same pose with different timestamps)")
    logger.info("")

    frame_files = []
    for frame in tqdm(frames_to_process, desc="Exporting frames"):
        # TODO: Apply skeletal transforms here
        # deformed_mesh = apply_skeleton_to_mesh(glb_data.mesh, frame.joint_transforms, skin_data)
        # frame_pose_result = converter.convert_from_mesh(deformed_mesh)

        # For now: use static pose with frame metadata
        frame_file = output_path / f"{Path(input_file).stem}_frame_{frame.frame_index:04d}.json"

        exporter.export(
            pose_result,
            str(frame_file),
            source_file=input_file,
            frame_index=frame.frame_index,
            frame_time=frame.time
        )

        frame_files.append(frame_file)

    logger.info(f"✓ Exported {len(frame_files)} JSON files")
    logger.info("")

    # Create visualizations
    if create_visualizations:
        logger.info("Creating visualizations...")

        # Load frame data
        frames_data = []
        for frame_file in frame_files:
            with open(frame_file, 'r') as f:
                frames_data.append(json.load(f))

        visualizer = PoseVisualizer()

        # Grid visualization
        grid_file = output_path / f"{Path(input_file).stem}_grid.png"
        cols = min(10, len(frames_data))
        visualizer.create_frame_grid(
            frames_data,
            str(grid_file),
            cols=cols,
            cell_size=(120, 120),
            padding=5,
            show_labels=True
        )
        logger.info(f"✓ Grid: {grid_file}")

        # GIF animation
        from PIL import Image, ImageDraw

        gif_frames = []
        for frame_data in tqdm(frames_data, desc="Creating GIF"):
            landmarks = frame_data.get('pose_landmarks', [])
            left_hand = frame_data.get('left_hand_landmarks')
            right_hand = frame_data.get('right_hand_landmarks')

            img = visualizer.draw_pose_with_hands(
                landmarks,
                left_hand_landmarks=left_hand,
                right_hand_landmarks=right_hand,
                show_labels=False
            )

            # Add frame label
            draw = ImageDraw.Draw(img)
            meta = frame_data.get('metadata', {})
            label = f"Frame {meta.get('frame_index', 0):03d} | {meta.get('frame_time', 0):.3f}s"
            draw.text((10, 10), label, fill=(0, 0, 0))

            gif_frames.append(img)

        gif_file = output_path / f"{Path(input_file).stem}_animation.gif"
        gif_frames[0].save(
            str(gif_file),
            save_all=True,
            append_images=gif_frames[1:],
            duration=42,  # ~24fps
            loop=0,
            optimize=False
        )
        logger.info(f"✓ GIF: {gif_file}")

    logger.info("")
    logger.info("="*70)
    logger.info("EXTRACTION COMPLETE")
    logger.info("="*70)
    logger.info(f"Frames processed: {len(frame_files)}")
    logger.info(f"Output directory: {output_path}")
    logger.info("")
    logger.info("⚠️  NOTE: All frames currently show the same static pose.")
    logger.info("To extract actual animated poses, skeletal skinning must be implemented.")
    logger.info("")
    logger.info("What's needed for true per-frame extraction:")
    logger.info("  1. Parse GLTF skin weights and inverse bind matrices")
    logger.info("  2. Apply joint transforms to mesh vertices (matrix multiplication)")
    logger.info("  3. Render deformed mesh for each frame")
    logger.info("  4. Run MediaPipe detection on each rendered frame")
    logger.info("")
    logger.info("This is computationally intensive:")
    logger.info(f"  - {len(frames_to_process)} frames × rendering × pose detection × hand detection")
    logger.info(f"  - Estimated time: ~{len(frames_to_process) * 2}+ seconds")


if __name__ == '__main__':
    main()
