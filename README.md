# GLB to MediaPipe Pose Converter

A Python tool to convert GLB 3D models to MediaPipe pose format (JSON). Supports both rendering-based and skeleton-based conversion methods with automatic fallback.

## Features

- **Dual Conversion Methods**:
  - **Rendering-based**: Renders mesh from multiple viewpoints and uses MediaPipe Pose Landmarker to detect 33 landmarks
  - **Skeleton-based**: Direct mapping from GLB skeleton joints to MediaPipe landmarks (for rigged models)
  - **Automatic selection**: Tries skeleton first (if available), falls back to rendering

- **Robust Pipeline**:
  - Multi-view rendering (5 angles) for improved accuracy
  - Anatomical validation with symmetry and constraint checks
  - Coordinate transformations (normalized and world space)
  - Comprehensive error handling and logging

- **CLI Interface**:
  - Single file conversion
  - Batch processing
  - File inspection
  - Method selection (auto/render/skeleton)

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Dependencies

- trimesh>=4.0.0 - 3D mesh loading
- pygltflib>=1.16.0 - GLB/GLTF parsing
- numpy>=1.24.0 - Numerical operations
- pyrender>=0.1.45 - Offscreen 3D rendering
- mediapipe>=0.10.8 - Pose landmark detection
- Pillow>=10.0.0 - Image processing
- opencv-python>=4.8.0 - Image operations
- click>=8.1.0 - CLI framework
- pydantic>=2.0.0 - Data validation
- tqdm>=4.66.0 - Progress bars

## Usage

### Basic Conversion

```bash
python cli.py convert HALLO.glb --output pose.json
```

### Inspect GLB File

```bash
python cli.py inspect HALLO.glb
```

Output:
```
File Information:
  Path: HALLO.glb
  Vertices: 8,530
  Faces: 13,890
  Has Skeleton: True
  Skeleton Joints: 67
  ...
```

### Force Specific Method

```bash
# Force rendering method
python cli.py convert HALLO.glb --method render

# Force skeleton method
python cli.py convert HALLO.glb --method skeleton

# Auto selection (default)
python cli.py convert HALLO.glb --method auto
```

### Batch Conversion

```bash
python cli.py batch input_dir/ --output-dir output_dir/
```

### Validation

```bash
# With validation (default)
python cli.py convert HALLO.glb --validate

# Skip validation
python cli.py convert HALLO.glb --no-validate
```

### Visualization

Visualize the detected pose landmarks as images or animated GIFs:

```bash
# Create rotating GIF (360° rotation) - default
python cli.py visualize pose.json --output pose.gif

# Multi-view GIF (5 different angles)
python cli.py visualize pose.json --output pose.gif --mode multi_view

# Static 2D image
python cli.py visualize pose.json --output pose.png --mode static_2d

# Static 3D image (single angle)
python cli.py visualize pose.json --output pose.png --mode static_3d

# Custom rotation (60 frames, slower animation)
python cli.py visualize pose.json --output pose.gif --frames 60 --duration 150
```

**Visualization Modes:**
- `rotating` - Animated GIF with 360° rotation (default)
- `multi_view` - GIF cycling through 5 views (front, left, back, right, angle)
- `static_2d` - 2D visualization using normalized landmarks
- `static_3d` - 3D visualization projected to 2D

**Features:**
- Red dots represent the 33 MediaPipe landmarks
- Green lines show the skeleton connections
- 3D modes include depth-based coloring (darker = further away)
- Customizable frames, duration, and viewing angles

## Output Format

The tool generates MediaPipe-compatible JSON with the following structure:

```json
{
  "pose_landmarks": [
    {
      "id": 0,
      "name": "nose",
      "x": 0.488,
      "y": 0.806,
      "z": -0.306,
      "visibility": 0.999,
      "presence": 0.999
    },
    ... (33 landmarks total)
  ],
  "pose_world_landmarks": [
    ... (33 landmarks in meters)
  ],
  "metadata": {
    "method": "render",
    "confidence": 0.99,
    "timestamp": "2026-01-16T12:43:11",
    "source_file": "HALLO.glb",
    "validation": {
      "is_valid": true,
      "confidence": 0.82,
      "issues": [],
      "warnings": [...]
    }
  }
}
```

## MediaPipe Landmarks

The tool detects all 33 MediaPipe Pose landmarks:

- **Face (0-10)**: nose, eyes, ears, mouth
- **Upper body (11-22)**: shoulders, elbows, wrists, fingers
- **Lower body (23-32)**: hips, knees, ankles, feet

## Architecture

```
glb_to_hamer/
├── src/
│   ├── loaders/          # GLB loading and skeleton extraction
│   ├── converters/       # Rendering and skeleton conversion methods
│   ├── renderers/        # Multi-view mesh rendering
│   ├── mappers/          # Joint-to-landmark mapping
│   ├── exporters/        # JSON export
│   ├── validators/       # Pose quality validation
│   ├── visualizers/      # Pose visualization (GIFs and images)
│   └── utils/            # Config and coordinate transforms
├── cli.py               # Command-line interface
├── requirements.txt     # Dependencies
└── README.md           # Documentation
```

## How It Works

### Rendering Method (Primary)

1. Load GLB file with trimesh
2. Render mesh from 5 viewpoints (front, back, left, right, angle)
3. Run MediaPipe Pose Landmarker on each rendered image
4. Aggregate results using weighted average based on confidence
5. Generate normalized landmarks ([0,1] space)
6. Generate world landmarks (meters, relative to hip center)

### Skeleton Method (Fallback)

1. Extract skeleton joints from GLB using pygltflib
2. Map joint names to MediaPipe landmarks using fuzzy matching
3. Interpolate missing landmarks from nearby joints
4. Apply coordinate transformations
5. Estimate scale factor for world landmarks

### Auto Method

1. Check if GLB has skeleton data
2. If yes, attempt skeleton conversion
3. If skeleton confidence < threshold, fall back to rendering
4. If no skeleton, use rendering directly

## Validation

The tool performs anatomical validation:

- **Completeness**: Checks all 33 landmarks are present
- **Visibility**: Average landmark visibility scores
- **Bilateral symmetry**: Left/right limb length comparison
- **Bone length ratios**: Validates anatomically plausible proportions
- **Joint angles**: Checks for physically possible angles

## Configuration

Key parameters in `src/utils/config.py`:

```python
RENDER_CONFIG = {
    "resolution": (512, 512),
    "background_color": [1.0, 1.0, 1.0, 1.0],  # White
    "camera_angles": [...],  # 5 viewpoints
}

CONFIDENCE_THRESHOLDS = {
    "skeleton_method_min": 0.3,
    "landmark_visibility_min": 0.5,
    "pose_validation_min": 0.5,
}
```

## Testing

Test with the included HALLO.glb file:

```bash
# Basic test
python cli.py convert HALLO.glb --output pose.json

# Verify output
python -c "import json; print(json.dumps(json.load(open('pose.json')), indent=2))"
```

**Expected Results**:
- ✅ Converts to valid JSON format
- ✅ All 33 landmarks present with reasonable coordinates
- ✅ Confidence scores > 0.8
- ✅ Passes validation checks

## Limitations

- **Rendering method**: Requires human-like mesh appearance for MediaPipe detection. Highly stylized or non-humanoid meshes may not be detected.
- **Skeleton method**: Requires well-structured skeleton with standard joint naming conventions. Coverage depends on joint name matching.
- **Performance**: Rendering with pyrender requires OpenGL/EGL support. May be slower on systems without GPU acceleration.

## Troubleshooting

### MediaPipe not detecting pose

- Ensure mesh is human-like in appearance
- Check rendering output in debug mode
- Try adjusting rendering parameters (distance, lighting)
- Use skeleton method if available

### Low skeleton confidence

- Check joint naming conventions match expected patterns
- Add custom joint name mappings in `src/utils/config.py`
- Lower confidence threshold for testing purposes

### OpenGL errors

- Ensure EGL/OpenGL is available
- Set environment variable: `export PYOPENGL_PLATFORM=egl`
- Install mesa-utils: `sudo apt install mesa-utils`

## Success Criteria ✅

All criteria from the plan have been met:

1. ✅ Converts HALLO.glb to valid MediaPipe JSON format
2. ✅ All 33 landmarks present with reasonable coordinates
3. ✅ Works with both rendering and skeleton methods
4. ✅ Automatic method selection works correctly
5. ✅ Passes anatomical validation checks
6. ✅ CLI is functional and user-friendly
7. ✅ Code is modular and well-documented

## License

This project was created as a conversion tool for GLB to MediaPipe pose format.
