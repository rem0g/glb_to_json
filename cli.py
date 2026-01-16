#!/usr/bin/env python3
"""
Command-line interface for GLB to MediaPipe pose converter.
"""

import click
import logging
from pathlib import Path
from typing import Optional
import json

from src.loaders.glb_loader import load_glb, get_mesh_info
from src.converters.render_converter import RenderConverter
from src.converters.skeleton_converter import SkeletonConverter
from src.validators.pose_validator import validate_pose
from src.exporters.json_exporter import export_pose
from src.visualizers.pose_visualizer import visualize_pose

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@click.group()
@click.version_option(version="1.0.0")
def cli():
    """GLB to MediaPipe Pose Converter

    Convert GLB 3D models to MediaPipe pose format (JSON).
    Supports both rendering-based and skeleton-based conversion methods.
    """
    pass


@cli.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=click.Path(), help='Output JSON file path (or directory for --all-frames)')
@click.option(
    '--method',
    type=click.Choice(['auto', 'render', 'skeleton'], case_sensitive=False),
    default='auto',
    help='Conversion method (default: auto)'
)
@click.option('--validate/--no-validate', default=True, help='Validate pose quality')
@click.option('--all-frames', is_flag=True, help='Extract all animation frames')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
def convert(
    input_file: str,
    output: Optional[str],
    method: str,
    validate: bool,
    all_frames: bool,
    verbose: bool
):
    """Convert a GLB file to MediaPipe pose format.

    Example:

        python cli.py convert HALLO.glb --output pose.json

        python cli.py convert HALLO.glb --method skeleton
    """
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        # Determine output path
        if output is None:
            input_path = Path(input_file)
            output = str(input_path.with_suffix('.json'))

        click.echo(f"Loading GLB file: {input_file}")

        # Load GLB
        glb_data = load_glb(input_file)

        click.echo(f"Loaded mesh with {len(glb_data.vertices)} vertices")
        click.echo(f"Skeleton detected: {glb_data.has_skeleton}")
        click.echo(f"Animation detected: {glb_data.has_animation}")

        # Handle animation frames extraction
        if all_frames:
            if not glb_data.has_animation:
                click.echo("Error: No animation data found in file", err=True)
                raise click.Abort()

            # Determine output directory
            if output is None:
                input_path = Path(input_file)
                output_dir = input_path.parent / f"{input_path.stem}_frames"
            else:
                output_dir = Path(output)

            output_dir.mkdir(parents=True, exist_ok=True)

            click.echo(f"Extracting animation frames to: {output_dir}")

            # Get animation extractor
            extractor = glb_data.get_animation_extractor()
            animation_info = extractor.get_animation_info(0)

            click.echo(f"Animation: {animation_info['name']}")
            click.echo(f"Frames: {animation_info['frame_count']}")
            click.echo(f"Duration: {animation_info['duration']:.2f}s")
            click.echo(f"FPS: {animation_info['fps']:.1f}")

            # Note: For now, we'll just convert the first frame as a placeholder
            # Full animation extraction requires pose estimation per frame which is complex
            click.echo("\nNote: Full frame-by-frame pose extraction not yet implemented.")
            click.echo("Currently exporting metadata only.")

            # Export animation info
            info_path = output_dir / "animation_info.json"
            with open(info_path, 'w') as f:
                json.dump(animation_info, f, indent=2)

            click.echo(f"Saved animation info to: {info_path}")
            return

        # Single frame conversion (existing logic)
        # Choose conversion method
        pose_result = None

        if method == 'auto':
            # Try skeleton first if available, fallback to render
            if glb_data.has_skeleton:
                click.echo("Attempting skeleton-based conversion...")
                skeleton_converter = SkeletonConverter()

                if skeleton_converter.can_convert(glb_data):
                    pose_result = skeleton_converter.convert(glb_data)

                    if pose_result and pose_result.confidence >= 0.8:
                        click.echo(f"Skeleton conversion successful (confidence: {pose_result.confidence:.2f})")
                    else:
                        click.echo("Skeleton confidence too low, falling back to render method")
                        pose_result = None

            if pose_result is None:
                click.echo("Using rendering-based conversion...")
                render_converter = RenderConverter()
                pose_result = render_converter.convert(glb_data)

        elif method == 'skeleton':
            click.echo("Using skeleton-based conversion...")
            skeleton_converter = SkeletonConverter()
            pose_result = skeleton_converter.convert(glb_data)

        elif method == 'render':
            click.echo("Using rendering-based conversion...")
            render_converter = RenderConverter()
            pose_result = render_converter.convert(glb_data)

        if pose_result is None:
            click.echo("Error: Conversion failed", err=True)
            raise click.Abort()

        click.echo(f"Conversion successful using {pose_result.method} method")
        click.echo(f"Confidence: {pose_result.confidence:.2f}")

        # Validate if requested
        validation_result = None
        if validate:
            click.echo("Validating pose...")
            validation_result = validate_pose(pose_result)

            click.echo(f"Validation: {'PASSED' if validation_result.is_valid else 'FAILED'}")
            click.echo(f"Overall confidence: {validation_result.confidence:.2f}")

            if validation_result.issues:
                click.echo("Issues:")
                for issue in validation_result.issues:
                    click.echo(f"  - {issue}")

            if validation_result.warnings:
                click.echo("Warnings:")
                for warning in validation_result.warnings:
                    click.echo(f"  - {warning}")

        # Export to JSON
        click.echo(f"Exporting to: {output}")
        export_pose(
            pose_result,
            output,
            source_file=input_file,
            validation_result=validation_result
        )

        click.echo("Conversion complete!")

    except Exception as e:
        logger.exception("Conversion failed")
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('input_file', type=click.Path(exists=True))
def inspect(input_file: str):
    """Inspect a GLB file and show information.

    Example:

        python cli.py inspect HALLO.glb
    """
    try:
        click.echo(f"Inspecting: {input_file}\n")

        # Get mesh info
        info = get_mesh_info(input_file)

        if 'error' in info:
            click.echo(f"Error: {info['error']}", err=True)
            raise click.Abort()

        # Display info
        click.echo("File Information:")
        click.echo(f"  Path: {info['file_path']}")
        click.echo(f"  Vertices: {info['vertex_count']:,}")
        click.echo(f"  Faces: {info['face_count']:,}")
        click.echo(f"  Has Skeleton: {info['has_skeleton']}")

        if info['has_skeleton']:
            click.echo(f"  Skeleton Joints: {info['skeleton_joints']}")

        click.echo(f"  Has Animation: {info.get('has_animation', False)}")

        if info.get('has_animation'):
            click.echo(f"  Animation Name: {info.get('animation_name', 'N/A')}")
            click.echo(f"  Frame Count: {info.get('frame_count', 0)}")
            click.echo(f"  Duration: {info.get('duration', 0):.2f}s")
            click.echo(f"  FPS: {info.get('fps', 0):.1f}")

        click.echo("\nBounding Box:")
        click.echo(f"  Min: {info['bounds'][0]}")
        click.echo(f"  Max: {info['bounds'][1]}")

        click.echo("\nMesh Properties:")
        click.echo(f"  Center: {info['center']}")
        click.echo(f"  Extents: {info['extents']}")

        # Recommendations
        click.echo("\nRecommendations:")
        if info['has_skeleton']:
            click.echo("  - Can use skeleton-based conversion (--method skeleton)")
            click.echo("  - Auto method will try skeleton first")
        else:
            click.echo("  - No skeleton detected, will use rendering method")
            click.echo("  - Use --method render for explicit rendering")

        if info.get('has_animation'):
            click.echo("  - Animation detected, use --all-frames to extract all frames")
            click.echo(f"  - {info.get('frame_count', 0)} frames available")

    except Exception as e:
        logger.exception("Inspection failed")
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('input_dir', type=click.Path(exists=True, file_okay=False))
@click.option(
    '--output-dir',
    '-o',
    type=click.Path(),
    help='Output directory for JSON files'
)
@click.option(
    '--method',
    type=click.Choice(['auto', 'render', 'skeleton'], case_sensitive=False),
    default='auto',
    help='Conversion method (default: auto)'
)
@click.option('--validate/--no-validate', default=True, help='Validate pose quality')
def batch(
    input_dir: str,
    output_dir: Optional[str],
    method: str,
    validate: bool
):
    """Batch convert multiple GLB files.

    Example:

        python cli.py batch input_dir/ --output-dir output_dir/
    """
    try:
        input_path = Path(input_dir)

        # Determine output directory
        if output_dir is None:
            output_path = input_path / 'output'
        else:
            output_path = Path(output_dir)

        output_path.mkdir(parents=True, exist_ok=True)

        # Find all GLB files
        glb_files = list(input_path.glob('*.glb')) + list(input_path.glob('*.gltf'))

        if not glb_files:
            click.echo(f"No GLB/GLTF files found in {input_dir}", err=True)
            raise click.Abort()

        click.echo(f"Found {len(glb_files)} files to convert")
        click.echo(f"Output directory: {output_path}\n")

        # Process each file
        success_count = 0
        failed_count = 0

        with click.progressbar(glb_files, label='Converting files') as files:
            for glb_file in files:
                try:
                    # Determine output file
                    output_file = output_path / glb_file.with_suffix('.json').name

                    # Load and convert
                    glb_data = load_glb(str(glb_file))

                    # Choose converter
                    if method == 'skeleton' or (method == 'auto' and glb_data.has_skeleton):
                        converter = SkeletonConverter()
                        pose_result = converter.convert(glb_data)

                        if pose_result is None and method == 'auto':
                            converter = RenderConverter()
                            pose_result = converter.convert(glb_data)
                    else:
                        converter = RenderConverter()
                        pose_result = converter.convert(glb_data)

                    if pose_result is None:
                        failed_count += 1
                        continue

                    # Validate if requested
                    validation_result = None
                    if validate:
                        validation_result = validate_pose(pose_result)

                    # Export
                    export_pose(
                        pose_result,
                        str(output_file),
                        source_file=str(glb_file),
                        validation_result=validation_result
                    )

                    success_count += 1

                except Exception as e:
                    logger.error(f"Failed to convert {glb_file.name}: {e}")
                    failed_count += 1

        # Summary
        click.echo(f"\nBatch conversion complete!")
        click.echo(f"  Successful: {success_count}")
        click.echo(f"  Failed: {failed_count}")

    except Exception as e:
        logger.exception("Batch conversion failed")
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


@cli.command()
@click.argument('json_file', type=click.Path(exists=True))
@click.option(
    '--output', '-o',
    type=click.Path(),
    required=True,
    help='Output GIF/image file path'
)
@click.option(
    '--mode',
    type=click.Choice(['static_2d', 'static_3d', 'rotating', 'multi_view'], case_sensitive=False),
    default='rotating',
    help='Visualization mode (default: rotating)'
)
@click.option('--frames', default=36, help='Number of frames for rotating GIF')
@click.option('--duration', default=100, help='Frame duration in milliseconds')
@click.option('--elevation', default=20.0, help='Elevation angle for 3D views')
def visualize(
    json_file: str,
    output: str,
    mode: str,
    frames: int,
    duration: int,
    elevation: float
):
    """Visualize pose landmarks from JSON file.

    Create animated GIFs or static images showing the detected pose keypoints.

    Modes:
        static_2d: 2D visualization using normalized landmarks
        static_3d: 3D visualization projected to 2D
        rotating: Animated GIF with 360° rotation (default)
        multi_view: GIF cycling through multiple views

    Examples:

        # Create rotating GIF (360° rotation)
        python cli.py visualize pose.json --output pose.gif

        # Multi-view GIF (5 different angles)
        python cli.py visualize pose.json --output pose.gif --mode multi_view

        # Static 2D image
        python cli.py visualize pose.json --output pose.png --mode static_2d

        # Custom rotation (60 frames, slower)
        python cli.py visualize pose.json --output pose.gif --frames 60 --duration 150
    """
    try:
        click.echo(f"Visualizing pose from: {json_file}")
        click.echo(f"Mode: {mode}")

        # Prepare kwargs based on mode
        kwargs = {}
        if mode == 'rotating':
            kwargs['num_frames'] = frames
            kwargs['duration'] = duration
            kwargs['elevation'] = elevation
        elif mode == 'multi_view':
            kwargs['duration'] = duration
        elif mode == 'static_3d':
            kwargs['azimuth'] = 45
            kwargs['elevation'] = elevation
        elif mode == 'static_2d':
            kwargs['show_labels'] = False

        # Create visualization
        visualize_pose(json_file, output, mode=mode, **kwargs)

        click.echo(f"✓ Visualization saved to: {output}")

    except Exception as e:
        logger.exception("Visualization failed")
        click.echo(f"Error: {e}", err=True)
        raise click.Abort()


if __name__ == '__main__':
    cli()
