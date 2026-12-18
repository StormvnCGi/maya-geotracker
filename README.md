<img width="2246" height="1326" alt="image" src="https://github.com/user-attachments/assets/4956968d-07d0-4aa5-9f12-defe20746d03" /># Maya GeoTracker

A model-based 3D object, face, and camera tracker for **Autodesk Maya 2022 – 2026** (PySide2 / PySide6 + Viewport 2.0 + OpenCV + SciPy), inspired by KeenTools GeoTracker.

[![Maya GeoTracker Demo](https://img.youtube.com/vi/4nFsFUn9LHE/maxresdefault.jpg)](https://youtu.be/4nFsFUn9LHE)

[![Maya GeoTracker Demo](https://img.youtube.com/vi/eXpCySAJITo/maxresdefault.jpg)](https://youtu.be/eXpCySAJITo)

https://github.com/user-attachments/assets/178c4bd6-aa47-4588-8dc8-8bf60e7a346f

---

## Open-Source 3D Rigid Object Tracking Suite (`v0.9.5`)

Track **textured, fast-moving, AND textureless/glossy rigid 3D objects** directly inside Maya with 4 selectable engines under **`1. Track` → `Engine`** (running 100% locally via `onnxruntime` CPU + OpenCV + SciPy — zero external processes or CUDA required):
- **`Hybrid Neural (XFeat + LK — Anti-Drift)`:** Uses Apache-2.0 **XFeat ONNX** (`assets/xfeat.onnx`) + Bidirectional LK + a **Keyframe Anchor Bank** (matches back to keyframes within 42° to eliminate cumulative drift) + EPnP recovery for motion blur & rapid swings.
- **`Silhouette / Contour (SRT3D — Textureless)`:** KIT H2T **SRT3D-style** 3D RGB Region Model + 1D contour normal optimization for shiny/featureless objects (vehicles, helmets, bottles, props) — and snaps cleanly to your Tab 2 **`Smart Select (AI)`** foreground mask when **`Invert Mask`** is enabled.
- **`Hybrid Full (XFeat + Silhouette — All-Round)`:** Jointly optimizes XFeat/LK features, Keyframe Anchors, and Silhouette contour edges in one Soft-L1 6-DoF solver.
- **`Optical Flow (Fast LK — Classic)`:** Lightweight corner-based LK tracker.

---

## Interactive Smart Select (AI) & Visual Auto-Roto Mask (`v0.9.4`)
<img width="2246" height="1326" alt="Screenshot 2026-12-17 210950" src="https://github.com/user-attachments/assets/b2d22958-2bd5-4ad8-905f-f8fb65546033" />

![Maya GeoTracker Smart Select AI & Interactive Auto-Roto](docs/smart_select_roto_v094.jpg)

Isolate foreground actors, hands, phones, props, or studio green/blue screens **directly inside Maya** — zero external rotoscoping software required:
- **Click-to-Select (`Smart Select (AI)` — MobileSAM ONNX):** Left-click **`+`** to include any object, right-click **`-`** to exclude unwanted areas, or drag a **Box** — AI cuts razor-sharp edges in **~30 ms/click** (with automatic `Auto-Fit` canvas, `Expand (px)`, and `+ Add Object` multi-target baking).
- **Live Visual Tracking (`Track Back` / `Track Fwd` / `Track All`):** Watch the tracked mask and `+`/`-` pins update **live frame-by-frame**; hit **`Stop`** anytime on any frame to refine and resume tracking forward/backward, protected by anti-overflow & zero-dilation-creep stability guards.
- **Built-in Mask Playback (`Space`) & 5-Mode Auto-Roto:** Scrub or loop playback right inside the Mask Painter, or run 1-click batch Auto-Roto across the shot with **`Hands / Skin`**, **`AI Person (PP-HumanSeg)`**, **`AI Foreground Object (U2-Net)`**, **`Green Screen (Chroma)`**, and **`Blue Screen (Chroma)`** (`<10 ms/frame`, auto-absorbs backdrop `+` markers).

---

## Features
- **Scene FPS & Gate Sync**: Built-in FPS selector (`24 / 25 / 29.97 / 30 / 50 / 60 fps`, default **25 fps**) that never shifts existing keyframes, plus a **Gate OK / Sync Gate!** checker to keep Camera Film Aperture & Render Resolution matched 1:1 to footage.
- **1-Click Video (`.mp4`/`.mov`) or Image Sequence Auto-Camera**: Load a video file or image sequence to automatically extract frames (if video), match FPS & resolution, create a tracking camera, sync the timeline, and switch the active viewport.
- **Track Object & Track Camera Modes**: Move the 3D mesh in front of a static camera (`Track Object`), or keep the 3D mesh fixed in world space and solve 6-DoF camera motion (`Track Camera`).
- **Scene Pin Persistence**: All 3D pins, per-frame targets, and settings are automatically saved inside your Maya `.ma`/`.mb` scene and restored on reopen.
- **Built-in VFX Head/Face Presets & Custom Mesh Library (`v0.9.1 – v0.9.2`)**: Spawn a hand-cleaned all-quad **Head (VFX Clean)** (`6,954` quads, hollow eyes/mouth/nostrils/ears) or smooth-trimmed **Face Mask (VFX Front)** (`4,496` quads) from USC-ICT **ICT-FaceKit** (MIT License) with clean UVs, **17 Light-Stage FACS BlendShapes**, **30 PCA Identity Modes**, and **68 neural landmarks**, plus **Hand**, **Car**, **Plane**, **Box**, **Cylinder**, or click **`+Custom`** to add your own `.obj`/`.fbx`/`.ma`/`.mb` meshes into `assets/custom/`.
- **Clean Tracking Wireframe Display**: Hide back-facing wireframes (`backfaceCulling = Full`) and dim/tint the front wireframe so footage stays crystal clear in Wireframe mode (`4`).
- **Interactive Viewport 2.0 Pinning**: Click directly on the 3D mesh to place pins and drag in 2D to solve 6-DoF pose in real time (supports 1–4+ pins, non-uniformly scaled meshes, and optional **Focal Length Estimation**).
- **Persistent 3D Pins & Visual Pin Keyframes**: Pins ride along on the 3D mesh across frames; clickable `[F0] [F86] [F147]` pills in the UI and gold special ticks on Maya's Time Slider highlight every Pin Keyframe.
- **1-Click Neural `Auto-Reshape Face` & FaceBuilder 3DMM (`v0.9.2 – v0.9.3` — `4. FaceTrack` Tab)**: Click **`Auto-Reshape (This Frame)`** or **`Auto-Reshape (Multi-Frame)`** to automatically detect 68 facial landmarks via **PFLD + YuNet** and jointly fit **Head (VFX Clean)** or **Face Mask (VFX Front)** across **30 static Identity modes + 17 FACS Expressions (`Fit Expressions`: open mouth, smile, blink)** in 1 click (or refine further with **Live Reshape on Pin Drag**, **Multi-Angle Pin Reshape**, **Rigidity**, and **Reset Shape** while keeping `Orig` anatomy clean).
- **Deformable BlendShape Face Tracking (`v0.9` — `4. FaceTrack` Tab)**: Track facial expressions (`jawOpen`, smiles, frowns, pucker, brow lift/frown, eye blinks, cheek squint) over rigid head motion using Optical Flow + Soft-L1 BlendShape solver, or generate 13 anatomical FACS BlendShapes on `Head` / `Face Mask` in 1 click.
- **SynthEyes-Style `Smart Select (AI)`, Live Mask Playback & 5-Mode Auto-Roto (`v0.9.4` — `2. Masks` Tab)**: Isolate any object in real time (`LMB +` / `RMB -` / `Box`, ~30 ms/click) via **MobileSAM ONNX**, adjust **`Expand (px)`**, preview with **Auto-Fit** + **`Play / Pause (Space)` + Timeline Scrubber**, run live visual **`Track Back` / `Track Fwd` / `Track All`** (with instant `Stop`-and-resume & anti-overflow guards), or use 1-click **`Hands / Skin`, `AI Person (PP-HumanSeg)`, `AI Foreground Object (U2-Net)`, and `Green / Blue Screen (Chroma)`**.
- **4K & Heavy Mesh (>20k Polys) Acceleration (`v0.9`)**: Selectable **Track Res** (`Auto 1080p (Fast 4K)`, `Full Native`, `720p`), cached mesh topology, vectorized 3D backface culling, and native BVH `autoUniformGridParams()` raycast acceleration.
- **After Effects World Scale (`v0.9` — `6. Export` Tab)**: Export `.ma + null_*` scenes scaled by `1x / 10x / 50x / 100x` for compact After Effects 3D setups.
- **Track Diagnostics & 3D Pin Locators (`v0.8`)**: Click **Jump Worst Frame** to locate the lowest-confidence tracked frame immediately, and generate **Live or World-Space Baked 3D Locators** at every Pin for FX/props/Nuke.
- **Clean-Plate Texture Builder & VFX Export (`v0.7–v0.9` — Tab 6)**: Project & blend multi-angle footage onto Target Mesh UVs (1K / 2K / 4K) with 2D Occlusion Mask filtering, UV seam padding + auto **RedshiftStandardMaterial** assignment, plus 1-click export to **Alembic (`.abc`)**, **FBX (`.fbx`)**, **Nuke (`.chan`)**, and **After Effects (`.ma + null_*`)**.
- **1-Click Neural `Auto-Face` (`v0.9.1`)**: Uses OpenCV **YuNet** (`face_detection_yunet_2023mar.onnx`) 5-landmark 6-DoF PnP (with Haar frontal & left/right profile fallback) to snap `Head` / `Face Mask` cleanly onto the actor's face in 1 click—even on 3/4 views and dark lighting.
- **Analyze Shot (Fast Pyramid Cache) & Optics (`v0.6`)**: Pre-build 4-level Optical Flow pyramids in memory for rapid `Track` & `Refine`, track **Zoom shots (Variable Focal Length)** per frame, and calibrate/compensate **Radial Lens Distortion (`k1`, `k2`)** for wide-angle lenses.
- **Surface Mask, 2D Roto Mask & 3D Occlusion Blockers**: Exclude blinking eyes/talking mouth faces directly on the mesh (`Exclude Selected Faces`), load a 2D B&W mask image/sequence (with `Invert`), or add 3D blocker meshes (hands, mics, glasses) to reject occluded features automatically.
- **KeenTools-Style Utilities**: 1-click **Center Geo**, **Lock Axis** (`TX/TY/TZ/RX/RY/RZ`), **Undo/Redo** (`Ctrl+Z` / `Ctrl+Y`) for pins & pose, and quick **Del Key** to remove a Pin Keyframe.
- **Feature-Guided Optical Flow & Open-Source 3D Rigid Tracking (`v0.9.5`)**: Selectable **Engine** (`Hybrid Neural XFeat+LK`, `Hybrid Full`, `Silhouette SRT3D`, `Optical Flow LK`) with Keyframe Anchor anti-drift, EPnP fast-motion recovery, SRT3D region contour tracking for textureless meshes, Bidirectional SLERP Refine between Pin Keyframes, and Savitzky-Golay curve smoothing.

---

## Installation (1-Click Drag & Drop)

1. Download the latest release `.zip` from the [**Releases page**](https://github.com/StormvnCGi/maya-geotracker/releases).
2. Unzip it to a permanent folder (e.g. `D:\MayaTools\maya-geotracker`) — **do not delete this folder after installing**.
3. Open **Autodesk Maya 2022 – 2026** and select the Shelf tab where you want the button (e.g. `Custom`).
4. **Drag and drop `drag_drop_install.py` directly into the Maya Viewport.**
5. Click **Install** when prompted — it installs `opencv-python`, `scipy`, `onnxruntime`, and `flatbuffers` into the local `vendor/` folder (without touching Maya's built-in NumPy), adds a **GeoTracker** Shelf button, and launches the tool.

### Manual Launch (Script Editor — Python)
```python
import sys
sys.path.insert(0, r"D:\AI Tools\maya-geotracker")
import maya_geotracker
maya_geotracker.show()
```

---

## Quick Workflow

1. **Set Scene FPS & Load Footage**: Choose your `Scene FPS` (default `25 fps`), then click **Load Video (.mp4/.mov) or Image Sequence & Auto-Create Camera...** and pick your video or any frame of an image sequence.
2. **Choose Track Mode**: Select **Track Object (Move Mesh)** or **Track Camera (Move Cam)**.
3. **Pick or Create Mesh**: Select your own mesh (**From Selection**) or spawn **Face Mask (Human Front)** / **Head (Human Base)** via **Create Mesh**.
4. **Clean Wireframe**: Press `4` in the viewport, then adjust **Wire Dim / Opacity** (30%–50%).
5. **Align with Pins**: Click **Activate Pin Tool** (green button):
   - `LMB` on mesh & drag: place a pin and align to footage.
   - `LMB` on existing pin & drag: refine pin position (creates a gold Pin Keyframe).
   - `Shift + LMB` on pin: delete pin.
   - `Alt + Drag`: orbit/pan/zoom camera as usual.
6. **Auto-Track & Refine**: Click **Track Fwd >>** / **<< Track Back**. Fix any drifted frames with pins, then click **Refine Between Pin Keys (Bidirectional Zero-Drift)** and **Smooth Track (Keep Pin Keys)**.

---

## Hướng dẫn cài đặt & sử dụng nhanh (Tiếng Việt)

### Cài đặt 1-click (Maya 2022 – 2026)
1. Vào trang [**Releases**](https://github.com/StormvnCGi/maya-geotracker/releases) tải file **`.zip`** bản mới nhất.
2. Giải nén ra một thư mục cố định (ví dụ `D:\MayaTools\maya-geotracker`) — **không xóa thư mục này sau khi cài**.
3. Mở **Autodesk Maya**, chọn tab **Shelf** muốn đặt nút (ví dụ `Custom`), rồi **kéo file `drag_drop_install.py` thả trực tiếp vào Viewport Maya**.
4. Bấm **`Install`** khi hộp thoại hiện lên (cần có Internet lần đầu để tự cài `opencv-python`, `scipy`, `onnxruntime` vào thư mục `vendor/` cục bộ). Nút **`GeoTracker`** sẽ tự tạo trên Shelf và mở tool ngay!

### Quy trình sử dụng nhanh
1. Chọn **`Scene FPS`** đúng với footage (mặc định `25 fps`) → bấm **`Load Video (.mp4/.mov) or Image Sequence & Auto-Create Camera...`** để nạp video hoặc chuỗi ảnh (tool tự tạo camera, khớp tỷ lệ và đặt timeline).
2. Chọn chế độ **`Track Object`** (di chuyển vật thể) hoặc **`Track Camera`** (di chuyển máy quay).
3. Chọn mesh có sẵn (**`From Selection`**) hoặc tạo nhanh **`Face Mask (Human Front)` / `Head (Human Base)`** bằng nút **`Create Mesh`**.
4. Bấm phím **`4`** (Wireframe), chỉnh thanh **`Wire Dim / Opacity`** khoảng 30%–50% cho dễ nhìn.
5. Bấm **`Activate Pin Tool`** (nút xanh lá) → click kéo 4–6 Pin khớp mặt ở frame đầu → bấm **`Track Fwd >>`**.
6. Nếu đoạn nào bị lệch, dừng ở frame đó kéo Pin chỉnh lại (sẽ hiện nút vàng ở mục `Pinned Frames` và vạch vàng trên Timeline Maya) → bấm **`Refine Between Pin Keys`** → cuối cùng bấm **`Smooth Track (Keep Pin Keys)`**.
7. **Tạo Mask che khuất thông minh (`2. Masks` → `Paint 2D Mask & Auto-Roto...`):** Chọn **`Smart Select (AI)`**, click chuột trái **`+`** lên nhân vật/tay/đồ vật (chuột phải **`-`** để trừ vùng thừa hoặc kéo **Box**), bấm **`Track Fwd`** / **`Track All`** để xem mask tự bám trực tiếp từng frame (có thể bấm **`Stop`** sửa giữa chừng rồi track tiếp), hoặc dùng **`Green / Blue Screen (Chroma)`** để loại bỏ phông xanh trong <10 ms/frame. Bấm **`Space`** để Play kiểm tra rồi đóng về tab Track.

### Lưu ý khi gặp lỗi
- **Báo `No module named 'cv2'`:** Kiểm tra xem thư mục `vendor/` đã nằm bên trong thư mục `maya-geotracker` chưa; nếu chưa, kéo lại `drag_drop_install.py` vào Viewport Maya (có kết nối Internet).

---

## Requirements
- Autodesk Maya 2022 – 2026 (`PySide2` or `PySide6`)
- `opencv-python<4.12`, `scipy<1.15`, `onnxruntime<1.21`, and `flatbuffers` (auto-installed locally into `vendor/` by `drag_drop_install.py`)

## License
MIT License — see [LICENSE](LICENSE).
