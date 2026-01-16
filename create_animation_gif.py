#!/usr/bin/env python3
"""
Create an animated GIF from all animation frames.
"""

import json
import logging
from pathlib import Path
from PIL import Image, ImageDraw
import click

from src.visualizers.pose_visualizer import PoseVisualizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@click.command()
@click.argument('frames_dir', type=click.Path(exists=True))
@click.option('--output', '-o', default='animation.gif', help='Output GIF file')
@click.option('--duration', '-d', default=42, help='Duration per frame in ms (default: 42ms = ~24fps)')
@click.option('--size', default=400, help='Frame size in pixels')
def main(frames_dir, output, duration, size):
    """Create animated GIF from frame JSON files."""

    frames_path = Path(frames_dir)

    # Find all frame JSON files
    frame_files = sorted(frames_path.glob('*_frame_*.json'))

    if not frame_files:
        logger.error(f"No frame files found in {frames_dir}")
        return

    logger.info(f"Found {len(frame_files)} frames")
    logger.info(f"Creating animated GIF: {output}")

    # Create visualizer
    visualizer = PoseVisualizer(
        image_size=(size, size),
        point_radius=5,
        line_width=2,
        background_color=(255, 255, 255),
        point_color=(255, 0, 0),
        line_color=(0, 255, 0),
        hand_point_color=(0, 0, 255),
        hand_line_color=(255, 165, 0)
    )

    # Generate frames
    gif_frames = []
    logger.info("Rendering frames...")

    for idx, frame_file in enumerate(frame_files):
        with open(frame_file, 'r') as f:
            frame_data = json.load(f)

        # Get landmarks
        landmarks = frame_data.get('pose_landmarks', [])
        left_hand = frame_data.get('left_hand_landmarks')
        right_hand = frame_data.get('right_hand_landmarks')

        # Draw frame
        frame_img = visualizer.draw_pose_with_hands(
            landmarks,
            left_hand_landmarks=left_hand,
            right_hand_landmarks=right_hand,
            show_labels=False
        )

        # Add frame info
        draw = ImageDraw.Draw(frame_img)
        metadata = frame_data.get('metadata', {})
        frame_idx = metadata.get('frame_index', idx)
        frame_time = metadata.get('frame_time', 0.0)

        # Frame label
        label = f"Frame {frame_idx:03d} | {frame_time:.3f}s"
        draw.text((10, 10), label, fill=(0, 0, 0))

        gif_frames.append(frame_img)

        if (idx + 1) % 10 == 0:
            logger.info(f"  Processed {idx + 1}/{len(frame_files)} frames")

    # Save as animated GIF
    logger.info(f"Saving GIF with {len(gif_frames)} frames...")

    gif_frames[0].save(
        output,
        save_all=True,
        append_images=gif_frames[1:],
        duration=duration,
        loop=0,
        optimize=False
    )

    logger.info(f"✓ Animated GIF saved: {output}")
    logger.info(f"  Frames: {len(gif_frames)}")
    logger.info(f"  Duration per frame: {duration}ms")
    logger.info(f"  Total duration: {len(gif_frames) * duration / 1000:.2f}s")
    logger.info(f"  FPS: {1000 / duration:.1f}")


if __name__ == '__main__':
    main()
