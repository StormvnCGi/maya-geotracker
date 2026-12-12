# Maya GeoTracker

A model-based 3D object & face tracker for **Autodesk Maya 2025 / 2026** (Python 3.11 + PySide6 + Viewport 2.0 + OpenCV + SciPy), inspired by KeenTools GeoTracker.

## Features
- **1-Click Footage & Auto-Camera Setup**: Load an image sequence to automatically create a tracking camera, match aspect ratio & render resolution, detect frame range, sync the Maya timeline, and switch the active viewport.
- **Built-in 3D Presets**: Spawn ready-to-track **Human Head**, **Front-Only Face Mask**, **Hand**, **Car**, **Plane**, **Box**, or **Cylinder** meshes right in front of the camera (powered by Maya's Sculpting Base Meshes).
- **Clean Tracking Wireframe Display**: Hide back-facing wireframes (`backfaceCulling = Full`) and dim/tint the front wireframe so footage remains crystal clear in Wireframe mode (`4`).
- **Interactive Viewport 2.0 Pinning**: Click directly on the 3D mesh to place pins and drag in 2D to solve 6-DoF pose in real time (supports 1, 2, 3, and 4+ pins, non-uniformly scaled meshes, and optional **Focal Length Estimation**).
- **Persistent 3D Pins Across Frames**: Pins ride along with the 3D mesh as you scrub the timeline; drag any pin on a new frame to instantly create a new Pin Keyframe.
- **Feature-Guided Optical Flow Auto-Tracking**: Detects sharp image corners (CLAHE + Shi-Tomasi + `cornerSubPix`) inside the projected mesh silhouette, raycasts them onto the 3D mesh, and tracks with 4-level Bidirectional Pyramidal Lucas-Kanade + `solvePnPRansac` + Robust Soft-L1 Levenberg-Marquardt.
- **Bidirectional Zero-Drift Refine**: Tracks forward & backward between every pair of Pin Keyframes and blends with Quaternion SLERP to eliminate cumulative drift.
- **Temporal Curve Smoothing**: Savitzky-Golay smoothing that preserves exact Pin Keyframes.

---
[![Maya GeoTracker Demo](https://img.youtube.com/vi/eXpCySAJITo/maxresdefault.jpg)](https://youtu.be/eXpCySAJITo)

## Installation (1-Click Drag & Drop)

1. Download or clone this repository and unzip it to any folder (e.g. `D:\AI Tools\maya_geotracker`).
2. Open **Autodesk Maya 2025 / 2026**.
3. **Drag and drop `drag_drop_install.py` directly into the Maya Viewport.**
4. Click **Install** when prompted — it automatically installs `opencv-python` and `scipy` into the local `vendor/` folder (without touching Maya's built-in NumPy), creates a **GeoTracker** button on your active Shelf, and opens the tool.

### Manual Launch (Script Editor - Python)
```python
import sys
sys.path.insert(0, r"PATH/TO/maya_geotracker")
import maya_geotracker
maya_geotracker.show()
```

---

## Quick Workflow

1. **Load Footage**: Click **Load Footage Sequence & Auto-Create Camera...** and pick any frame of your `.png`/`.jpg` sequence.
2. **Pick or Create Mesh**: Select your own mesh (**From Selection**) or choose **Face Mask (Human Front)** / **Head (Human Base)** → **Create Mesh**.
3. **Clean Wireframe**: Press `4` in the viewport, then adjust **Wire Dim / Opacity** (30%–50%).
4. **Align with Pins**: Click **Activate Pin Tool** (green button), then:
   - `LMB` on mesh & drag: place a pin and align it to the footage.
   - `LMB` on existing pin & drag: refine pin position.
   - `Shift + LMB` on pin: delete pin.
   - `Alt + Drag`: orbit/pan/zoom camera as usual.
5. **Auto-Track**: Click **Track Fwd >>**, **<< Track Back**, or **+1 > / < -1**.
6. **Eliminate Drift**: Fix a few frames with pins, then click **Refine Between Pin Keys (Bidirectional Zero-Drift)** and **Smooth Track (Keep Pin Keys)**.

## Requirements
- Autodesk Maya 2025 or 2026 (Python 3.11, PySide6, NumPy 1.26)
- `opencv-python<4.12` and `scipy<1.15` (auto-installed by `drag_drop_install.py`)

## License
MIT License — see [LICENSE](LICENSE).
