#!/usr/bin/env python3
"""
Export frame JSON files as a downloadable archive.
"""

import zipfile
from pathlib import Path
import click


@click.command()
@click.argument('frames_dir', type=click.Path(exists=True))
@click.argument('output_file', type=click.Path())
def export(frames_dir, output_file):
    """
    Export frame JSON files as a ZIP archive.

    Args:
        frames_dir: Directory containing frame JSON files
        output_file: Output ZIP file path
    """
    frames_path = Path(frames_dir)
    output_path = Path(output_file)

    print("="*70)
    print("EXPORTING FRAME FILES")
    print("="*70)
    print(f"Source: {frames_path}")
    print(f"Output: {output_path}\n")

    # Find all frame files
    frame_files = sorted(frames_path.glob('*_frame_*.json'))

    if not frame_files:
        print(f"ERROR: No frame files found in {frames_dir}")
        return

    print(f"Found {len(frame_files)} frame files")

    # Create ZIP archive
    with zipfile.ZipFile(output_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for frame_file in frame_files:
            zipf.write(frame_file, frame_file.name)
            print(f"  Added: {frame_file.name}")

    file_size = output_path.stat().st_size / 1024 / 1024  # MB

    print("\n" + "="*70)
    print("EXPORT COMPLETE!")
    print("="*70)
    print(f"Archive: {output_path}")
    print(f"Size: {file_size:.2f} MB")
    print(f"Frames: {len(frame_files)}")


if __name__ == '__main__':
    export()
