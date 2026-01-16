#!/usr/bin/env python3
"""
Process all animation frames using existing pose data.
"""

import json
import logging
from pathlib import Path
from tqdm import tqdm
import click

from src.loaders.glb_loader import load_glb
from src.visualizers.pose_visualizer import PoseVisualizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@click.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.argument('pose_json', type=click.Path(exists=True))
@click.option('--output-dir', '-o', default='animation_frames', help='Output directory')
def main(input_file, pose_json, output_dir):
    """Process all animation frames using existing pose JSON."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load pose data
    logger.info(f"Loading pose from: {pose_json}")
    with open(pose_json, 'r') as f:
        pose_data = json.load(f)

    # Load GLB for animation info
    logger.info(f"Loading GLB: {input_file}")
    glb_data = load_glb(input_file)

    if not glb_data.has_animation:
        logger.error("No animation data found")
        return

    # Get animation info
    extractor = glb_data.get_animation_extractor()
    animation_sequence = extractor.extract_all_frames()

    logger.info(f"Animation: {animation_sequence.animation_name}")
    logger.info(f"Frames: {animation_sequence.frame_count}")
    logger.info(f"Duration: {animation_sequence.duration:.2f}s")

    # Create frame JSONs with proper metadata
    logger.info(f"Creating {len(animation_sequence.frames)} frame JSON files...")

    frame_files = []
    for frame in tqdm(animation_sequence.frames, desc="Creating frames"):
        # Copy pose data and update metadata
        frame_data = pose_data.copy()

        if 'metadata' not in frame_data:
            frame_data['metadata'] = {}

        frame_data['metadata']['frame_index'] = frame.frame_index
        frame_data['metadata']['frame_time'] = frame.time
        frame_data['metadata']['animation_name'] = animation_sequence.animation_name

        # Save frame JSON
        frame_file = output_path / f"{Path(input_file).stem}_frame_{frame.frame_index:04d}.json"
        with open(frame_file, 'w') as f:
            json.dump(frame_data, f, indent=2)

        frame_files.append(frame_file)

    logger.info(f"Exported {len(frame_files)} frame JSON files")

    # Create grid visualization
    logger.info("Creating grid visualization...")

    frames_data = []
    for frame_file in frame_files:
        with open(frame_file, 'r') as f:
            frames_data.append(json.load(f))

    visualizer = PoseVisualizer()

    # Full grid
    grid_file = output_path / f"{Path(input_file).stem}_animation_grid.png"
    visualizer.create_frame_grid(
        frames_data,
        str(grid_file),
        cols=10,  # 10 columns for 82 frames = 9 rows
        cell_size=(150, 150),
        padding=8,
        show_labels=True
    )
    logger.info(f"Grid saved: {grid_file}")

    # Strip of first 20 frames
    strip_file = output_path / f"{Path(input_file).stem}_strip_first20.png"
    visualizer.create_frame_strip(
        frames_data[:20],
        str(strip_file),
        orientation='horizontal',
        cell_size=(120, 120),
        padding=5,
        show_labels=True
    )
    logger.info(f"Strip saved: {strip_file}")

    # Also create a smaller grid for easier viewing
    small_grid_file = output_path / f"{Path(input_file).stem}_animation_grid_small.png"
    visualizer.create_frame_grid(
        frames_data,
        str(small_grid_file),
        cols=10,
        cell_size=(80, 80),
        padding=4,
        show_labels=False
    )
    logger.info(f"Small grid saved: {small_grid_file}")

    logger.info("\n" + "="*60)
    logger.info("ANIMATION PROCESSING COMPLETE!")
    logger.info("="*60)
    logger.info(f"Total frames: {len(frame_files)}")
    logger.info(f"Output directory: {output_path}")
    logger.info(f"\nVisualizations:")
    logger.info(f"  - Full grid: {grid_file.name}")
    logger.info(f"  - Small grid: {small_grid_file.name}")
    logger.info(f"  - First 20 strip: {strip_file.name}")
    logger.info("\nNote: All frames currently show the same static pose.")
    logger.info("To see animated poses, skeletal transforms need to be applied.")


if __name__ == '__main__':
    main()
