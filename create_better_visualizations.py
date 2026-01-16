#!/usr/bin/env python3
"""
Create better visualizations with proper scaling for skeleton animation.
"""

import json
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
import click

from src.utils.config import POSE_CONNECTIONS, HAND_CONNECTIONS


def draw_skeleton_frame(frame_data, img_size=(600, 600), show_hands=True):
    """Draw a single frame with pose and hands properly scaled."""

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
@click.argument('frames_dir', type=click.Path(exists=True))
@click.option('--output-dir', '-o', default='final_visualizations', help='Output directory')
@click.option('--frame-size', default=600, help='Frame size in pixels')
def main(frames_dir, output_dir, frame_size):
    """Create better visualizations from skeleton animation frames."""

    frames_path = Path(frames_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Find all frame files
    frame_files = sorted(frames_path.glob('*_frame_*.json'))

    if not frame_files:
        print(f"No frame files found in {frames_dir}")
        return

    print(f"Creating visualizations for {len(frame_files)} frames...")
    print(f"Frame size: {frame_size}x{frame_size}px\n")

    # Load all frames
    frames_data = []
    for f in frame_files:
        with open(f) as fp:
            frames_data.append(json.load(fp))

    # Create animated GIF
    print("Creating animated GIF...")
    gif_frames = []

    for frame_data in tqdm(frames_data, desc="Rendering frames"):
        img = draw_skeleton_frame(frame_data, img_size=(frame_size, frame_size), show_hands=True)
        gif_frames.append(img)

    gif_file = output_path / "animation_with_hands.gif"
    gif_frames[0].save(
        str(gif_file),
        save_all=True,
        append_images=gif_frames[1:],
        duration=42,
        loop=0,
        optimize=False
    )
    print(f"✓ Saved: {gif_file} ({len(gif_frames)} frames)\n")

    # Create grid visualization
    print("Creating grid...")
    cols = 10
    rows = (len(frames_data) + cols - 1) // cols

    cell_size = 150
    padding = 5
    grid_width = cols * (cell_size + padding) + padding
    grid_height = rows * (cell_size + padding) + padding

    grid_img = Image.new('RGB', (grid_width, grid_height), (240, 240, 240))

    for idx, frame_data in enumerate(tqdm(frames_data, desc="Creating grid")):
        row = idx // cols
        col = idx % cols

        # Draw small frame
        frame_img = draw_skeleton_frame(frame_data, img_size=(cell_size, cell_size), show_hands=True)

        x = col * (cell_size + padding) + padding
        y = row * (cell_size + padding) + padding
        grid_img.paste(frame_img, (x, y))

    grid_file = output_path / "animation_grid.png"
    grid_img.save(grid_file)
    print(f"✓ Saved: {grid_file}\n")

    # Save some individual high-res frames
    print("Saving sample high-res frames...")
    sample_indices = [0, len(frames_data)//4, len(frames_data)//2, 3*len(frames_data)//4, len(frames_data)-1]

    for idx in sample_indices:
        if idx < len(frames_data):
            frame_img = draw_skeleton_frame(frames_data[idx], img_size=(800, 800), show_hands=True)
            frame_file = output_path / f"frame_{idx:03d}_highres.png"
            frame_img.save(frame_file)
            print(f"  Saved frame {idx}")

    print(f"\n{'='*70}")
    print("VISUALIZATION COMPLETE!")
    print(f"{'='*70}")
    print(f"Output directory: {output_path}")
    print(f"\nFiles created:")
    print(f"  - animation_with_hands.gif (animated)")
    print(f"  - animation_grid.png (all frames)")
    print(f"  - frame_XXX_highres.png (sample frames)")


if __name__ == '__main__':
    main()
