### What's New in v0.9.5
- **Open-Source 3D Rigid Object Tracking Suite (`1. Track` Tab — `Engine` Selector):**
  - **`Hybrid Neural (XFeat + LK — Anti-Drift)` (Default):** Integrates Apache-2.0 **XFeat ONNX** (`assets/xfeat.onnx`, ~20 ms/frame CPU via `onnxruntime`) with Bidirectional Lucas-Kanade Optical Flow, a **Keyframe Anchor Bank** (matches back against keyframe views within 42° to stop cumulative drift), and EPnP cold-start recovery for fast motion and motion blur (with automatic OpenCV AKAZE fallback if `onnxruntime` is absent).
  - **`Silhouette / Contour (SRT3D — Textureless)`:** Implements KIT H2T **SRT3D-style** 3D RGB Foreground/Background Region Model + vectorized 1D contour normal search for **textureless, glossy, or featureless rigid objects** (cars, helmets, bottles, metallic props) — and automatically snaps to your Tab 2 **`Smart Select (AI)`** / Chroma foreground mask when **`Invert Mask`** is enabled.
  - **`Hybrid Full (XFeat + Silhouette — All-Round)`:** Jointly optimizes 2D XFeat/LK features, Keyframe Anchors, and 1D silhouette contour residuals inside a unified Soft-L1 Levenberg-Marquardt 6-DoF solver.
  - **`Optical Flow (Fast LK — Classic)`:** Preserves the classic fast Shi-Tomasi + Bidirectional LK engine and remains compatible with `Refine Between Pin Keys` (which now chains each selected engine forward & backward cleanly).

### Previous v0.9.4 Highlights
- **Studio HiDPI Vector Icons & Smart Auto-Fit Canvas (`v0.9.4`):** Crisp 2x procedural vector icons (`icons.py`) and automatic `Auto-Fit` canvas in Mask Painter.
- **SynthEyes-Style `Smart Select (AI)` (`MobileSAM ONNX`) & 5-Mode Auto-Roto:** Interactive `LMB (+)` / `RMB (-)` / `Box` segmentation (~30 ms/click), live frame-by-frame `Track Back` / `Track Fwd` / `Track All` with `Stop`-and-resume, built-in `Play / Pause (Space)`, and `<10 ms/frame` Green/Blue Chroma keying.
