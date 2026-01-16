# Web-Based Keypoint Viewer

Interactive web viewer for inspecting GLB skeleton animation keypoints dynamically.

## Features

- **Interactive Playback**: Play/pause animation with adjustable FPS
- **Frame Scrubbing**: Seek to any frame using the slider
- **Toggle Visibility**: Show/hide pose, left hand, right hand, connections, and labels
- **Export Frames**: Save current frame as PNG image
- **Real-time Info**: View animation metadata and landmark counts
- **Responsive Design**: Works on desktop and mobile

## Quick Setup

### Option 1: Simple Apache Deployment

1. **Deploy the viewer:**
   ```bash
   python deploy_viewer.py AAP /var/www/html/pose_viewer --name aap_animation
   ```

2. **Open in browser:**
   ```
   http://localhost/pose_viewer/
   ```

3. **Load animation:**
   - Click "Load Animation Data"
   - Select the `aap_animation` folder
   - Animation will load and you can start playing!

### Option 2: Manual Setup

1. **Copy viewer to web directory:**
   ```bash
   sudo cp viewer.html /var/www/html/pose_viewer/index.html
   ```

2. **Copy your JSON frames:**
   ```bash
   sudo cp -r AAP /var/www/html/pose_viewer/aap_animation
   ```

3. **Set permissions:**
   ```bash
   sudo chmod -R 755 /var/www/html/pose_viewer
   ```

4. **Open in browser:**
   ```
   http://localhost/pose_viewer/
   ```

### Option 3: Local File System (No Server)

You can also open `viewer.html` directly in your browser:

1. Open `viewer.html` in Chrome/Edge (Firefox may have restrictions)
2. Click "Load Animation Data"
3. Select your frames folder
4. Start viewing!

**Note**: Some browsers block local folder access. Use the Apache deployment for best results.

## Usage

### Loading Animation

1. Click **"Load Animation Data"** button
2. Select the folder containing your `*_frame_*.json` files
3. Files will be loaded and sorted automatically

### Playback Controls

- **▶ Play**: Start animation playback
- **⏸ Pause**: Pause playback
- **⏮ Prev**: Go to previous frame
- **⏭ Next**: Go to next frame
- **Frame Scrubber**: Drag slider to any frame
- **FPS Control**: Adjust playback speed (1-60 FPS)

### Display Options

- **Show Pose**: Toggle pose landmarks (red dots)
- **Show Left/Right Hand**: Toggle hand landmarks (blue dots)
- **Show Connections**: Toggle skeleton connections (green/orange lines)
- **Show Labels**: Display landmark index numbers

### Export

- **Export Current Frame**: Download current frame as PNG image

## File Structure

```
/var/www/html/pose_viewer/
├── index.html              # Main viewer (viewer.html)
├── animations.json         # Index of available animations
├── aap_animation/         # Your animation frames
│   ├── AAP_frame_0000.json
│   ├── AAP_frame_0001.json
│   └── ...
└── another_animation/     # Another animation (optional)
    └── ...
```

## Keyboard Shortcuts (Future)

Currently not implemented, but could add:
- `Space`: Play/Pause
- `←/→`: Previous/Next frame
- `Home/End`: First/Last frame

## Troubleshooting

### Frames not loading

- **Check file names**: Must end with `.json`
- **Check file format**: Must be valid JSON with `pose_landmarks`, `left_hand_landmarks`, `right_hand_landmarks`
- **Browser console**: Press F12 to see error messages

### Animation not playing smoothly

- Lower the FPS in the control panel
- Check frame count (animations with 100+ frames may be slower)
- Use a modern browser (Chrome, Firefox, Edge)

### "No visible landmarks" message

- Check that your JSON files have `visibility > 0` for landmarks
- Verify coordinates are in valid range (typically 0-1 for normalized)

## Color Coding

- **Red dots**: Pose landmarks (body keypoints)
- **Blue dots**: Hand landmarks (finger joints)
- **Green lines**: Pose skeleton connections
- **Orange lines**: Hand skeleton connections

## Browser Compatibility

- ✅ Chrome/Edge (Recommended)
- ✅ Firefox
- ✅ Safari (may have folder selection limitations)
- ❌ Internet Explorer (not supported)

## Performance

- Tested with up to 500 frames
- Smooth playback at 24-30 FPS
- Canvas size: 800x800px (adjustable)

## Advanced Usage

### Hosting on Network

To make the viewer accessible on your local network:

1. Find your IP address:
   ```bash
   ip addr show | grep inet
   ```

2. Update Apache config to allow network access (if needed)

3. Access from other devices:
   ```
   http://YOUR_IP/pose_viewer/
   ```

### Multiple Animations

Deploy multiple animations to the same viewer:

```bash
python deploy_viewer.py AAP /var/www/html/pose_viewer --name aap
python deploy_viewer.py HALLO /var/www/html/pose_viewer --name hallo
python deploy_viewer.py dance /var/www/html/pose_viewer --name dance
```

All will be accessible from the same viewer interface.

## Data Format

Expected JSON structure per frame:

```json
{
  "pose_landmarks": [
    {"id": 0, "name": "nose", "x": 0.5, "y": 0.3, "z": 0.1, "visibility": 1.0},
    ...
  ],
  "left_hand_landmarks": [...],
  "right_hand_landmarks": [...],
  "metadata": {
    "frame_index": 0,
    "frame_time": 0.0,
    "source_file": "model.glb",
    "method": "skeleton_direct"
  }
}
```

## License

Part of the GLB to MediaPipe Pose Converter project.
