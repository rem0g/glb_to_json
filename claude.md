# GLB to MediaPipe Pose Converter - Development Log

## Project Overview

A Python tool to convert GLB 3D models with skeletal animations to MediaPipe pose format (JSON), extracting animated keypoints frame-by-frame including full body pose and hand landmarks.

## Key Achievement

Successfully implemented **skeleton-based animation extraction** that directly reads joint positions from GLB animation data and maps them to MediaPipe format **without requiring rendering or detection**. This extracts true animated poses with unique coordinates per frame.

## Implementation Summary

### Core Features Implemented

1. **Skeletal Animation Extraction** (`extract_skeleton_animation.py`)
   - Direct extraction of joint positions from GLTF animation data
   - Hierarchical joint transformation computation with proper parent-child relationships
   - Maps 67 skeleton joints → MediaPipe 33 pose + 42 hand landmarks
   - Processes all animation frames with unique coordinates per frame

2. **Hand Landmark Support**
   - Full 21-landmark detection per hand (42 total for both hands)
   - Maps skeleton finger joints to MediaPipe hand format
   - All finger joints tracked: thumb, index, middle, ring, pinky (4 joints each)

3. **Animation Frame Processing**
   - Extracts all keyframes from GLTF animation (82 frames for HALLO.glb)
   - Computes world positions via matrix transformations
   - Supports quaternion rotations with proper SLERP interpolation
   - Frame metadata: timing, indices, animation names

4. **Visualization Pipeline**
   - Automatic viewport scaling to show all keypoints
   - Animated GIF generation (all frames)
   - Grid layouts (sprite sheets)
   - High-resolution individual frame exports
   - Color-coded rendering (pose=red, hands=blue, connections=green/orange)

5. **JSON Export Format**
   - MediaPipe-compatible structure
   - Per-frame data: pose_landmarks, pose_world_landmarks
   - Hand landmarks: left_hand_landmarks, right_hand_landmarks
   - Metadata: frame_index, frame_time, confidence, method

### Project Structure

```
glb_to_hamer/
├── src/
│   ├── loaders/
│   │   ├── glb_loader.py              # GLB file loading with trimesh
│   │   ├── skeleton_extractor.py      # Skeleton data extraction
│   │   └── animation_extractor.py     # Animation frame extraction
│   ├── converters/
│   │   ├── render_converter.py        # Rendering + MediaPipe detection
│   │   └── skeleton_converter.py      # Skeleton-based conversion
│   ├── renderers/
│   │   └── mesh_renderer.py           # Multi-view mesh rendering
│   ├── mappers/
│   │   └── landmark_mapper.py         # Joint name mapping
│   ├── exporters/
│   │   └── json_exporter.py           # MediaPipe JSON export
│   ├── validators/
│   │   └── pose_validator.py          # Quality validation
│   ├── visualizers/
│   │   └── pose_visualizer.py         # Pose visualization
│   └── utils/
│       ├── coordinate_transform.py    # Coordinate conversions
│       └── config.py                  # MediaPipe landmark definitions
├── extract_skeleton_animation.py      # Main extraction tool
├── create_better_visualizations.py    # Improved visualization
├── cli.py                             # Command-line interface
└── requirements.txt                   # Dependencies
```

## Technical Implementation Details

### Animation Extraction Algorithm

1. **Load GLTF Data**
   ```python
   gltf = GLTF2().load(glb_path)
   skin = gltf.skins[0]
   joints = skin.joints  # 67 joints in HALLO.glb
   ```

2. **Extract Animation Frames**
   - Parse animation samplers and channels
   - Read keyframe times from accessors
   - Extract joint transforms (translation, rotation, scale)

3. **Compute World Positions**
   ```python
   def get_world_matrix(joint_id):
       local_transform = build_local_matrix(translation, rotation, scale)
       parent_matrix = get_world_matrix(parent_id)
       return parent_matrix @ local_transform
   ```

4. **Map to MediaPipe Format**
   - HALLO.glb skeleton uses Unreal/Mixamo naming:
     - Pose: Head, Neck, Spine, Shoulders, Arms, Legs, Feet
     - Hands: LeftHand, RightHand, Thumb1-4, Index1-4, etc.
   - Map 67 joints → 33 pose + 42 hand landmarks
   - Handle missing landmarks (ears, mouth) gracefully

5. **Normalize Coordinates**
   - Convert world space (meters) → normalized [0,1]
   - Maintain aspect ratio
   - Calculate bounds across all visible landmarks

### Skeleton Joint Mapping

**HALLO.glb Skeleton Structure (67 joints):**
- Core: Hips, Spine, Spine1, Spine2, Neck, Head
- Eyes: LeftEye, RightEye
- Arms: LeftShoulder, LeftArm, LeftForeArm, LeftHand (+ right)
- Legs: LeftUpLeg, LeftLeg, LeftFoot, LeftToeBase (+ right)
- Left Hand: 13 joints (Thumb1-4, Index1-4, Middle1-4, Ring1-4, Pinky1-4)
- Right Hand: 13 joints (same structure)

**MediaPipe Pose Landmarks (33):**
- Face: 11 landmarks (nose, eyes, ears, mouth)
- Body: 12 landmarks (shoulders, elbows, wrists, hips, knees, ankles)
- Hands: 6 landmarks (finger tips: pinky, index, thumb × 2)
- Feet: 4 landmarks (heels, toes)

**MediaPipe Hand Landmarks (21 per hand = 42 total):**
- Wrist: 1 landmark
- Thumb: 4 joints (CMC, MCP, IP, Tip)
- Fingers: 16 joints (4 per finger: MCP, PIP, DIP, Tip)

### Key Code Snippets

**Building Joint World Matrices:**
```python
def build_joint_world_positions(joint_transforms, joints, gltf):
    joint_matrices = {}

    def get_world_matrix(joint_id):
        if joint_id in joint_matrices:
            return joint_matrices[joint_id]

        # Get local transform
        transform = joint_transforms.get(joint_id, {})
        translation = transform.get('translation', np.array([0, 0, 0]))
        rotation_quat = transform.get('rotation', np.array([0, 0, 0, 1]))
        scale = transform.get('scale', np.array([1, 1, 1]))

        # Build local matrix
        rot_matrix = Rotation.from_quat(rotation_quat).as_matrix()
        local_matrix = np.eye(4)
        local_matrix[:3, :3] = rot_matrix * scale
        local_matrix[:3, 3] = translation

        # Get parent transform
        parent_matrix = find_and_get_parent_matrix(joint_id, gltf)

        # Combine
        world_matrix = parent_matrix @ local_matrix
        joint_matrices[joint_id] = world_matrix
        return world_matrix

    # Extract positions
    world_positions = {}
    for joint_id in joints:
        matrix = get_world_matrix(joint_id)
        world_positions[joint_id] = matrix[:3, 3]  # Translation component

    return world_positions
```

**Mapping Joints to MediaPipe:**
```python
def map_skeleton_to_mediapipe(joint_positions, joint_names, gltf):
    # Exact mapping for HALLO.glb
    skeleton_to_mediapipe = {
        0: ['head'],  # nose
        11: ['leftshoulder'],  # left_shoulder
        12: ['rightshoulder'],  # right_shoulder
        15: ['lefthand'],  # left_wrist
        16: ['righthand'],  # right_wrist
        # ... 33 total pose landmarks
    }

    left_hand_mapping = {
        0: ['lefthand'],  # wrist
        1: ['lefthandthumb1'],  # thumb_cmc
        4: ['lefthandthumb4'],  # thumb_tip
        # ... 21 hand landmarks
    }

    # Find matching joints and extract positions
    # ...
```

## Results

### Test File: HALLO.glb

**Input:**
- 8,530 vertices, 13,890 faces
- 67 skeleton joints
- 82 animation frames
- Duration: 3.38 seconds (~24 FPS)
- Animation: "Unreal Take"

**Output:**
- 82 JSON files with unique coordinates per frame
- Each frame: 27/33 pose landmarks + 21/21 left hand + 21/21 right hand
- Total: 69 animated keypoints per frame

**Sample Coordinate Verification:**
```
Frame  0: Head(-0.0111, 0.9780, -0.2613) L_Wrist(0.0741, 0.4890, -0.1504)
Frame 20: Head(-0.0098, 0.9784, -0.2595) L_Wrist(0.0717, 0.4916, -0.1407)
Frame 40: Head(-0.0174, 0.9818, -0.2601) L_Wrist(0.0457, 0.4960, -0.1255)
Frame 81: Head(-0.0135, 0.9801, -0.2694) L_Wrist(0.0698, 0.4907, -0.1624)
```
✅ All coordinates are unique and animating!

### Generated Visualizations

1. **animation_with_hands.gif** (377 KB)
   - 82 frames at 24 FPS
   - 600×600px per frame
   - All keypoints visible and properly scaled

2. **animation_grid.png** (95 KB)
   - 10×9 grid showing all frames
   - 1555×1400px total

3. **High-res samples** (800×800px)
   - Individual frames for detailed inspection

## Usage

### Extract Skeleton Animation

```bash
# Extract all frames from GLB with skeleton animation
python extract_skeleton_animation.py HALLO.glb --output-dir output/ --normalize

# Options:
#   --max-frames N      Process only first N frames
#   --normalize         Normalize coordinates to [0,1] (default: true)
#   --no-normalize      Keep world coordinates in meters
```

### Create Visualizations

```bash
# Create improved visualizations with proper scaling
python create_better_visualizations.py FINAL_normalized/ --output-dir viz/ --frame-size 600

# Generates:
#   - animation_with_hands.gif (animated)
#   - animation_grid.png (all frames)
#   - frame_XXX_highres.png (samples)
```

### Inspect GLB File

```bash
# Show GLB file information
python cli.py inspect HALLO.glb

# Output shows:
#   - Vertex/face count
#   - Skeleton status (joints)
#   - Animation info (frames, duration, FPS)
```

## Dependencies

```
trimesh>=4.0.0          # 3D mesh loading
pygltflib>=1.16.0       # GLTF parsing
numpy>=1.24.0           # Numerical operations
scipy>=1.10.0           # Quaternion interpolation (SLERP)
pyrender>=0.1.45        # Mesh rendering (for render method)
Pillow>=10.0.0          # Image processing
opencv-python>=4.8.0    # Computer vision
mediapipe>=0.10.8       # Pose detection (for render method)
click>=8.1.0            # CLI framework
pydantic>=2.0.0         # Data validation
tqdm>=4.66.0            # Progress bars
```

## Alternative Methods Explored

### 1. Rendering + MediaPipe Detection (Implemented but not used for final output)
- Renders mesh from multiple viewpoints using pyrender
- Runs MediaPipe PoseLandmarker and HandLandmarker on rendered images
- **Limitation**: Only detects pose from static T-pose mesh
- **Issue**: Can't apply skeletal deformation to mesh vertices for each frame
- **Result**: All frames would have identical pose (static)

### 2. Skeletal Skinning (Attempted but blocked)
- Tried to apply skeletal transforms to mesh vertices
- Computed skinning matrices with inverse bind matrices
- **Limitation**: HALLO.glb's main visible mesh (8,530 vertices) lacks accessible skinning weights
- **Result**: Only smaller skeleton mesh (244 vertices) has skinning data, which isn't renderable for pose detection

### 3. Direct Skeleton Extraction (FINAL SOLUTION ✅)
- Read joint positions directly from animation data
- Compute world positions via hierarchical transforms
- Map skeleton joints to MediaPipe landmarks
- **Advantage**: Works with any skeleton, no rendering needed
- **Result**: True per-frame animation with unique coordinates

## Challenges Overcome

1. **Coordinate Systems**: Converting GLB world space → MediaPipe normalized coordinates
2. **Joint Hierarchy**: Properly computing world positions with parent transforms
3. **Name Mapping**: Matching skeleton joint names to MediaPipe landmark names
4. **Visualization Scaling**: Ensuring all keypoints visible in viewport (solved with auto-bounds)
5. **Quaternion Math**: SLERP interpolation for smooth rotations (scipy.spatial.transform.Rotation)

## Future Enhancements

1. **Auto-detect skeleton naming conventions** (Mixamo, Unreal, Unity, custom)
2. **Support multiple animations** in single GLB file
3. **Export to other formats** (BVH, FBX keypoints)
4. **Interactive 3D visualization** (web viewer with Three.js)
5. **Batch processing** for multiple GLB files
6. **Confidence scoring** based on joint coverage

## Notes

- MediaPipe format expects 33 pose + 42 hand landmarks
- Not all skeletons have all required joints (e.g., ears, mouth often missing)
- Missing landmarks are marked with visibility=0.0
- World coordinates are in meters, normalized coordinates in [0,1]
- Animation timing is preserved via frame_index and frame_time metadata

## License

This project was developed for converting GLB skeletal animations to MediaPipe pose format.

## References

- [MediaPipe Pose](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker)
- [MediaPipe Hands](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)
- [GLTF 2.0 Specification](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)
- [Skeletal Animation](https://en.wikipedia.org/wiki/Skeletal_animation)
