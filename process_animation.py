#!/usr/bin/env python3
"""
Process all animation frames from a GLB file.
Extract pose + hand landmarks for each frame and create visualizations.
"""

import json
import logging
from pathlib import Path
from tqdm import tqdm
import click

from src.loaders.glb_loader import load_glb
from src.converters.render_converter import RenderConverter
from src.exporters.json_exporter import JSONExporter
from src.visualizers.pose_visualizer import PoseVisualizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@click.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--output-dir', '-o', default='animation_frames', help='Output directory')
@click.option('--create-grid', is_flag=True, default=True, help='Create grid visualization')
@click.option('--grid-cols', default=None, type=int, help='Number of columns in grid')
def main(input_file, output_dir, create_grid, grid_cols):
    """Process all animation frames from GLB file."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading GLB: {input_file}")
    glb_data = load_glb(input_file)

    if not glb_data.has_animation:
        logger.error("No animation data found in GLB file")
        return

    # Get animation info
    extractor = glb_data.get_animation_extractor()
    anim_info = extractor.get_animation_info(0)

    logger.info(f"Animation: {anim_info['name']}")
    logger.info(f"Frames: {anim_info['frame_count']}")
    logger.info(f"Duration: {anim_info['duration']:.2f}s")
    logger.info(f"FPS: {anim_info['fps']:.1f}")

    # Note: Currently we can only detect pose from the static mesh
    # To detect pose per animation frame, we would need to:
    # 1. Apply skeletal transforms to mesh vertices for each frame
    # 2. Re-render the transformed mesh
    # 3. Run pose detection on each render

    # For now, we'll extract pose from static mesh and replicate with frame metadata
    logger.info("Converting pose from static mesh...")
    logger.info("Note: Skeletal animation transforms not yet applied to mesh")
    logger.info("All frames will show the same pose with different frame indices")

    # Initialize converter
    converter = RenderConverter()

    # Get pose from static mesh (frame 0 equivalent)
    pose_result = converter.convert(glb_data)

    if not pose_result:
        logger.error("Failed to detect pose")
        return

    logger.info(f"Pose detected with confidence: {pose_result.confidence:.2f}")
    if pose_result.left_hand_landmarks:
        logger.info(f"Left hand detected with confidence: {pose_result.left_hand_confidence:.2f}")
    if pose_result.right_hand_landmarks:
        logger.info(f"Right hand detected with confidence: {pose_result.right_hand_confidence:.2f}")

    # Extract all frames
    animation_sequence = extractor.extract_all_frames()

    # Export each frame's pose data with frame metadata
    logger.info(f"Exporting {len(animation_sequence.frames)} frames...")
    exporter = JSONExporter()

    frame_files = []
    for frame in tqdm(animation_sequence.frames, desc="Exporting frames"):
        frame_file = output_path / f"{Path(input_file).stem}_frame_{frame.frame_index:04d}.json"

        # Export with frame metadata
        exporter.export(
            pose_result,
            str(frame_file),
            source_file=input_file,
            validation_result=None,
            include_metadata=True,
            frame_index=frame.frame_index,
            frame_time=frame.time
        )

        frame_files.append(frame_file)

    logger.info(f"Exported {len(frame_files)} frame JSON files to {output_path}")

    # Create grid visualization if requested
    if create_grid:
        logger.info("Creating grid visualization...")

        # Load all frame JSONs
        frames_data = []
        for frame_file in frame_files:
            with open(frame_file, 'r') as f:
                frames_data.append(json.load(f))

        # Create visualizer
        visualizer = PoseVisualizer()

        # Create grid
        grid_file = output_path / f"{Path(input_file).stem}_animation_grid.png"
        visualizer.create_frame_grid(
            frames_data,
            str(grid_file),
            cols=grid_cols,
            cell_size=(150, 150),
            padding=5,
            show_labels=True
        )

        logger.info(f"Grid visualization saved to: {grid_file}")

        # Also create a strip for easier viewing
        strip_file = output_path / f"{Path(input_file).stem}_animation_strip.png"
        visualizer.create_frame_strip(
            frames_data[:min(20, len(frames_data))],  # First 20 frames
            str(strip_file),
            orientation='horizontal',
            cell_size=(100, 100),
            padding=3,
            show_labels=True
        )

        logger.info(f"Strip visualization (first 20 frames) saved to: {strip_file}")

    logger.info("Processing complete!")
    logger.info(f"\nNote: Currently showing static pose with frame metadata.")
    logger.info("To see actual animated poses, skeletal transforms need to be applied to mesh vertices.")


if __name__ == '__main__':
    main()
