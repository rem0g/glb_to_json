#!/usr/bin/env python3
"""
Deploy the web viewer to Apache web server directory.
"""

import shutil
import json
from pathlib import Path
import click


@click.command()
@click.argument('frames_dir', type=click.Path(exists=True))
@click.argument('web_dir', type=click.Path())
@click.option('--name', default='animation', help='Name for the deployment')
def deploy(frames_dir, web_dir, name):
    """
    Deploy viewer and frames to Apache web directory.

    Args:
        frames_dir: Directory containing frame JSON files
        web_dir: Apache web server directory (e.g., /var/www/html/pose_viewer)
        name: Name for this animation deployment
    """
    frames_path = Path(frames_dir)
    web_path = Path(web_dir)

    print("="*70)
    print("DEPLOYING WEB VIEWER")
    print("="*70)
    print(f"Source: {frames_path}")
    print(f"Target: {web_path}")
    print(f"Name: {name}\n")

    # Create web directory
    web_path.mkdir(parents=True, exist_ok=True)

    # Create subdirectory for this animation
    anim_path = web_path / name
    anim_path.mkdir(parents=True, exist_ok=True)

    # Copy 3D viewer HTML
    viewer_3d_src = Path(__file__).parent / 'viewer_3d.html'
    viewer_3d_dst = web_path / 'index.html'

    shutil.copy(viewer_3d_src, viewer_3d_dst)
    print(f"✓ Copied 3D viewer to {viewer_3d_dst}")

    # Also copy 2D viewer as backup
    viewer_2d_src = Path(__file__).parent / 'viewer_server.html'
    viewer_2d_dst = web_path / 'viewer_2d.html'

    shutil.copy(viewer_2d_src, viewer_2d_dst)
    print(f"✓ Copied 2D viewer to {viewer_2d_dst}")

    # Copy favicon if it doesn't exist
    favicon_src = Path(__file__).parent / 'favicon.svg'
    favicon_dst = web_path / 'favicon.svg'
    if favicon_src.exists() and not favicon_dst.exists():
        shutil.copy(favicon_src, favicon_dst)
        print(f"✓ Copied favicon to {favicon_dst}")

    # Copy JSON files
    frame_files = sorted(frames_path.glob('*_frame_*.json'))

    if not frame_files:
        print(f"ERROR: No frame files found in {frames_dir}")
        return

    print(f"\nCopying {len(frame_files)} frame files...")

    # Extract the file prefix from the first file
    first_file = frame_files[0].name
    file_prefix = first_file.split('_frame_')[0]
    print(f"Detected file prefix: {file_prefix}")

    for frame_file in frame_files:
        shutil.copy(frame_file, anim_path / frame_file.name)

    print(f"✓ Copied {len(frame_files)} files to {anim_path}")

    # Create index file listing all animations
    animations = []
    for anim_dir in web_path.iterdir():
        if anim_dir.is_dir() and not anim_dir.name.startswith('.'):
            # Find frame files and get prefix
            anim_frame_files = sorted(anim_dir.glob('*_frame_*.json'))
            if anim_frame_files:
                first_file = anim_frame_files[0].name
                anim_prefix = first_file.split('_frame_')[0]

                animations.append({
                    'name': anim_dir.name,
                    'path': anim_dir.name,
                    'frames': len(anim_frame_files),
                    'prefix': anim_prefix
                })

    index_file = web_path / 'animations.json'
    with open(index_file, 'w') as f:
        json.dump(animations, f, indent=2)

    print(f"✓ Created index at {index_file}")

    print("\n" + "="*70)
    print("DEPLOYMENT COMPLETE!")
    print("="*70)
    print(f"\nViewer URL: http://localhost/{web_path.name}/")
    print(f"Animation folder: {name}/")
    print(f"\nTo view:")
    print(f"1. Open the viewer in your browser")
    print(f"2. Click 'Load Animation Data' and select the {name} folder")
    print(f"3. Use the controls to play/pause and scrub through frames")


if __name__ == '__main__':
    deploy()
