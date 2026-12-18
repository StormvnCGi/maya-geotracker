### What's New in v1.0.0
- **Multi-Keyframe Mask Interpolation (`Refine Mask Keys`) & Soft Edge `Feather (px)` (`2. Masks` → Mask Painter):**
  - **`Refine Mask Keys`:** Mark 2 or more **Mask Keyframes** (`Mark Key` / clickable `Mask Keys` pills / `Del Key`) across difficult occlusion transitions and run bidirectional **Forward + Backward Optical Flow + Signed Distance Field (SDF) + MobileSAM AI** interpolation to generate smooth, drift-free intermediate masks (including clean empty-keyframe transitions when an object exits or re-enters frame).
  - **`Feather (px)` (`0–30 px`):** Real-time soft Gaussian edge feathering previewed live on the canvas and baked cleanly into exported PNG mattes for Nuke / After Effects compositing while keeping internal tracking cores razor-sharp.
- **Open-Source 3D Rigid Object & Camera Tracking Suite (`1. Track` → `Engine`):**
  - **4 Selectable Engines:** **`Hybrid Neural (XFeat ONNX + LK)`** (Keyframe Anchor anti-drift + EPnP fast-motion/blur recovery), **`Silhouette / Contour (SRT3D)`** (3D RGB Region Model + reference-calibrated contour tracking for textureless/glossy objects + Tab 2 `Invert Mask` synergy), **`Hybrid Full`**, and **`Optical Flow (Fast LK)`** — with timeline-safe raycasting so existing scene keyframes never interfere with multi-frame passes.
- **Full `v1.0.0` Production Milestone:**
  - 1-click Drag & Drop installer (`opencv-python`, `scipy`, `onnxruntime`, `flatbuffers` isolated in `vendor/` without touching Maya's NumPy), `Track Object` & `Track Camera`, Interactive VP2 Pinning & Bidirectional SLERP Refine, ICT-FaceKit 3DMM `Auto-Face` & `Auto-Reshape` (`Fit Expressions`) + BlendShape FaceTrack, `Smart Select (AI)` + 5-mode Auto-Roto (including Green/Blue Screen Chroma), `RedshiftStandardMaterial` UV Texture Builder, and `.abc` / `.fbx` / `.chan` / After Effects `.ma` export.

### Previous v0.9.4 – v0.9.5 Highlights
- **XFeat ONNX & SRT3D Rigid Tracking (`v0.9.5`):** Added Apache-2.0 XFeat ONNX neural matching, Keyframe Anchor Bank, and SRT3D-style silhouette tracking.
- **Smart Select (AI) & Studio Icons (`v0.9.4`):** Added MobileSAM interactive `LMB (+)` / `RMB (-)` / `Box` masking, live frame-by-frame mask tracking, `Play / Pause (Space)`, 5-mode Auto-Roto, and 2x HiDPI procedural vector icons.
