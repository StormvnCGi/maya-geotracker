




# Maya GeoTracker

A model-based 3D rigid object, face, and camera tracker for **Autodesk Maya 2022 – 2026** (`PySide2` / `PySide6` + Viewport 2.0 + OpenCV + SciPy + ONNX Runtime), inspired by KeenTools GeoTracker. Runs 100% locally inside Maya with zero external apps or CUDA required.

---

## Demos

https://github.com/user-attachments/assets/738256ed-fc1c-435d-b0b9-1685db962a61

<iframe width="560" height="315" src="https://www.youtube.com/embed/4nFsFUn9LHE?si=e2fgpn9m7K4-AMwQ" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>

[![Maya GeoTracker Demo](https://img.youtube.com/vi/eXpCySAJITo/maxresdefault.jpg)](https://youtu.be/eXpCySAJITo)

https://github.com/user-attachments/assets/178c4bd6-aa47-4588-8dc8-8bf60e7a346f

https://github.com/user-attachments/assets/9c501306-c5e1-4a98-b095-c56efb312dc2

---

## Features

### 1. Rigid Object & Camera Tracking (`1. Track`)
- **4 Selectable Tracking Engines**:
  - **Hybrid Neural (`XFeat + LK — Anti-Drift`):** Combines Apache-2.0 **XFeat ONNX** (`assets/xfeat.onnx`) with sub-pixel Bidirectional Pyramidal Lucas-Kanade Optical Flow, a **Keyframe Anchor Bank** (re-matches keyframes within 42° to stop cumulative drift), and EPnP cold-start recovery for fast swings and motion blur (with automatic OpenCV AKAZE fallback if `onnxruntime` is absent).
  - **Silhouette / Contour (`SRT3D — Textureless`):** KIT H2T **SRT3D-style** 3D RGB Foreground/Background Region Model + reference-calibrated 1D contour optimization for shiny, metallic, or featureless objects — and snaps directly to your Tab 2 **`Smart Select (AI)`** mask when **`Invert Mask`** is enabled.
  - **Hybrid Full (`XFeat + Silhouette — All-Round`):** Jointly optimizes XFeat/LK features, Keyframe Anchors, and Silhouette contour edges inside a single Soft-L1 Levenberg-Marquardt 6-DoF solver.
  - **Optical Flow (`Fast LK — Classic`):** Lightweight CLAHE + Shi-Tomasi 3D raycast corner tracker.
- **1-Click Video & Image Sequence Auto-Camera**: Load `.mp4`/`.mov`/`.avi`/`.mkv` or image sequences to automatically extract frames, match FPS (`24 / 25 / 29.97 / 30 / 50 / 60 fps`, default `25 fps`) without shifting keys, sync Camera Film Gate & Render Resolution (`Gate OK / Sync Gate!`), and set the timeline.
- **Track Object & Track Camera Modes**: Animate the 3D mesh in front of a static camera (`Track Object`), or lock the mesh in world space and solve 6-DoF camera motion (`Track Camera`).
- **Interactive Viewport 2.0 Pinning**: Click directly on the mesh to place 3D pins and drag in 2D to solve 6-DoF pose in real time (Progressive Pinning, 1–4+ pins, non-uniform scale support, optional **Est. Focal**, `Undo/Redo`, clickable `[F1] [F60]` pills, and gold Time Slider Pin Keyframe ticks).
- **Bidirectional Zero-Drift Refine & Smoothing**: Eliminate drift between Pin Keyframes with Forward + Backward Quaternion SLERP **`Refine Between Pin Keys`**, smooth curves with Savitzky-Golay filtering (preserving Pin Keys), and jump to weak frames via **`Jump Worst Frame`**.
- **4K & Heavy Mesh Acceleration**: Selectable **Track Res** (`Auto 1080p`, `Full Native`, `720p`), RAM **Pre-Cache Shot**, cached mesh topology, vectorized backface culling, BVH `autoUniformGridParams()` raycasting, and automatic Maya `.ma`/`.mb` scene persistence.

### 2. Smart Select (AI) Masking, Auto-Roto & Occlusions (`2. Masks`)

<img width="2246" height="1326" alt="Maya GeoTracker Smart Select & Mask Painter" src="https://github.com/user-attachments/assets/b2d22958-2bd5-4ad8-905f-f8fb65546033" />

![Maya GeoTracker Smart Select AI & Interactive Auto-Roto](docs/smart_select_roto_v094.jpg)

- **`Smart Select (AI)` (MobileSAM ONNX)**: Left-click **`+`** to include any object, right-click **`-`** to exclude unwanted regions, or drag a **Box** — segments crisp edges in ~30 ms/click (with `Auto-Fit` canvas, real-time `Expand (px)`, soft **`Feather (px)`** matte export, `+ Add Object` multi-target baking, Brush/Eraser, and `Ctrl+Z`).
- **Live Visual Mask Tracking, `Refine Mask Keys` & Playback**: Preview tracked masks and `+`/`-` pins live frame-by-frame during **`Track Back` / `Track Fwd` / `Track All`**, hit **`Stop`** anytime to refine and resume, mark 2+ keyframes with **`Mark Key`** and run bidirectional **`Refine Mask Keys`** (Forward/Backward Optical Flow + SDF + AI blend), or scrub and loop playback (`Space`) right inside Mask Painter.
- **5-Mode Batch Auto-Roto**: 1-click **`Hands / Skin (Fast)`**, **`AI Person (PP-HumanSeg)`**, **`AI Foreground Object (U2-Net)`**, **`Green Screen (Chroma)`**, and **`Blue Screen (Chroma)`** (<10 ms/frame, auto-absorbs tracking markers).
- **Surface Masks, 3D Blockers & Axis Locks**: Exclude moving mesh faces (`Exclude Selected Faces`), load external B&W/Alpha mask sequences (with **`Invert Mask`** to isolate a target object for `Silhouette` tracking), add **3D Occlusion Blocker** meshes, and lock individual `TX/TY/TZ/RX/RY/RZ` axes.

### 3. Optics & Lens Calibration (`3. Optics`)
- **Zoom Tracking**: Enable **Track Variable Focal Length** to solve per-frame focal length changes alongside 6-DoF pose.
- **Radial Lens Distortion (`k1`, `k2`)**: Apply wide-angle / action-cam presets or estimate radial distortion directly from viewport pins.

### 4. 3D FaceBuilder Reshape & BlendShape FaceTrack (`4. FaceTrack`)
- **VFX Head/Face Presets & Custom Mesh Library**: Spawn hand-cleaned all-quad **Head (VFX Clean)** (`6,954` quads, hollow eyes/mouth/nostrils/ears) or **Face Mask (VFX Front)** (`4,496` quads) from USC-ICT **ICT-FaceKit** (MIT) with clean UVs, **17 FACS BlendShapes**, and **30 PCA Identity Modes** — plus **Hand**, **Car**, **Plane**, **Box**, **Cylinder**, or **`+Custom`** (`.obj`/`.fbx`/`.ma`/`.mb`).
- **1-Click Neural `Auto-Face` & FaceBuilder `Auto-Reshape`**: Align the head/face mesh onto 3/4 or low-light shots in 1 click via **YuNet** 5-point PnP, and fit actor anatomy in 1 click via **`256×256` MediaPipe Face Landmarker V2 (`478` dense landmarks, Apache-2.0)** + **Symmetric 3DMM PCA** + **Dynamic Sliding Occluding Contour** + **Symmetric Local Elastic Gaussian-RBF Deformation** (**`Lock Symmetry`**, optional **`Est. Focal`**, **`Fit Expressions`**, **Live Reshape on Pin Drag**, **Rigidity**, and **Reset Shape**).
- **Deformable BlendShape Expression Tracking**: Track facial expressions (`jawOpen`, smiles, frowns, pucker, brow lift/frown, eye blinks, cheek squint) over rigid head motion, or generate 13 anatomical FACS BlendShapes in 1 click.

### 5. Clean Viewport Display (`5. Display`)
- **Front-Only Tracking Wireframe**: Automatically enables `backfaceCulling = Full` with adjustable wireframe opacity and color presets so underlying footage stays crystal clear in Wireframe (`4`) mode.

### 6. Clean-Plate Texture Builder & VFX Export (`6. Export`)
- **UV Texture Builder**: Project and blend multi-angle footage onto target mesh UVs (`1K / 2K / 4K`) with 2D mask filtering, UV seam padding, and automatic **`RedshiftStandardMaterial`** assignment.
- **3D Pin Locators & Studio Export**: Bake **Live or World-Space 3D Locators** at any pin, and export 1-click to **Alembic (`.abc`)**, **FBX (`.fbx`)**, **Nuke (`.chan`)**, and **After Effects (`.ma + null_*` with `1x / 10x / 50x / 100x` World Scale)**.

---

## Installation (1-Click Drag & Drop)

1. Download the latest release `.zip` from the [**Releases page**](https://github.com/StormvnCGi/maya-geotracker/releases).
2. Extract it to a permanent folder (e.g. `D:\AI Tools\maya-geotracker`) — **do not delete this folder after installing**.
3. Open **Autodesk Maya 2022 – 2026** and select the Shelf tab where you want the button (e.g. `Custom`).
4. **Drag and drop `drag_drop_install.py` directly into the Maya Viewport.**
5. Click **Install** when prompted — it automatically installs `opencv-python`, `scipy`, `onnxruntime`, and `flatbuffers` into the local `vendor/` folder (leaving Maya's built-in NumPy untouched), adds a **GeoTracker** Shelf button, and opens the tool.

### Manual Launch (Script Editor — Python)
```python
import sys
sys.path.insert(0, r"D:\AI Tools\maya-geotracker")
import maya_geotracker
maya_geotracker.show()
```

---

## Quick Workflow

1. **Load Footage**: Choose your **FPS**, then click **Load Video (.mp4/.mov) or Image Sequence & Auto-Create Camera...** to set up the camera, image plane, and timeline.
2. **Pick Mode & Mesh**: Choose **Track Object** or **Track Camera**, then pick your mesh (**From Selection**) or spawn a preset (**Head**, **Face Mask**, **Box**, **Car**, **+Custom**). For faces, click **Auto-Face** and **Auto-Reshape** (`4. FaceTrack`).
3. **Clean Wireframe**: Press `4` in the viewport and adjust opacity/color in **`5. Display`**.
4. **Align with Pins**: Enable **Activate Pin Tool**:
   - `LMB` on mesh & drag: place a pin and align to footage.
   - `LMB` on existing pin & drag: refine alignment (creates a gold Pin Keyframe).
   - `Shift + LMB` on pin: delete pin.
   - `Alt + Drag`: orbit/pan/zoom camera as usual.
5. **Mask Occlusions or Target Silhouette (Optional — `2. Masks`)**: Open **Paint 2D Mask & Auto-Roto...**, select occluders (hands/mics) with **`Smart Select (AI)`** or **`Auto-Roto`**, and track across the shot. *(Tip: enable **Invert Mask** to isolate a textureless object for `Silhouette` tracking.)*
6. **Choose Engine & Track (`1. Track`)**: Select **`Hybrid Neural (XFeat + LK)`** (general/anti-drift/motion blur), **`Silhouette (SRT3D)`** (textureless/glossy objects), or **`Hybrid Full`**, then click **Track Fwd** / **Track Back**. Fix any drifted frame with pins, run **Refine Between Pin Keys**, and apply **Smooth Track**.
7. **Export (`6. Export`)**: Bake clean-plate textures or export `.abc`, `.fbx`, `.chan`, or After Effects `.ma`.

---

## Requirements & Licenses

- **Autodesk Maya 2022 – 2026** (`PySide2` / `PySide6`, built-in `numpy`).
- **Python packages** (auto-installed into `vendor/` by `drag_drop_install.py`): `opencv-python<4.12`, `scipy<1.15`, `onnxruntime<1.21`, `flatbuffers`.
- **Bundled Open-Source Models (`assets/`)**: ICT-FaceKit (MIT), YuNet (MIT), MediaPipe Face Landmarker V2 (`478` pts, Apache-2.0), PFLD fallback (`OPENCV_ZOO_LICENSE.txt`), PP-HumanSeg (Apache-2.0), U2-Net-P (Apache-2.0), MobileSAM (Apache-2.0), XFeat (`DavideCatto/XFeat-ONNX` / `verlab/accelerated_features`, Apache-2.0), and SRT3D algorithm reference (MIT). See [AUTO_ROTO_LICENSES.txt](assets/AUTO_ROTO_LICENSES.txt) and [LICENSE](LICENSE).
