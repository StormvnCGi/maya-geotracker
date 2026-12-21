### What's New in v1.4.1 (Corrective Sculpt Layer, Instant Pin Dragging & Live Pin Key Fixes)

- **New Non-Destructive `Corrective Sculpt Layer` (`maya_geotracker/corrective_sculpt.py`, Tab `Mesh Warp`):**
  - Replaces `Mark Warp Key` with a dedicated native Maya `blendShape` (**`geoTrack_correctiveBS`**) evaluated strictly **on top of** `geoTrack_faceBS` and `geoTrack_surfaceWarpBS` — re-tracking `Mesh Warp` never overwrites manual sculpt fixes.
  - **`+ Sculpt Fix`** auto-commits/exits any active sculpt brush (`Grab` / `Smooth` / `Relax`), writes sparse vertex deltas directly into `inputPointsTarget` (**100% Parallel Evaluation safe**, exact `0.0000 cm` overwrite), and creates smooth non-overshooting **`0 → 1 → 0`** auto-crossfade curves between adjacent fixes.
  - Added **`Fade ±`** (`1..30` frames, default `8`), **`Del Fix`**, **`Clear Fixes`**, clickable **`Sculpt Fixes:`** frame pills, live **`Fix Strength`** envelope slider (`0–100%`), and a **`Graph Editor`** shortcut button.
- **Instant Pin Dragging & Live `Pinned Frames` Updates (`ui.py`, `maya_geotracker_plugin.py`):**
  - Cached camera gate checks in `_update_gate_indicator()` (eliminates the `20.98 ms` per-drag bottleneck) and added a drag fast-path (`~0.002 ms`) while keeping the **`Pinned Frames:`** pill bar updating live on every new/deleted pin key.
  - Fixed `doRelease()` to cleanly reset `state.active_pin_id = None` and call `state.notify()`.
  - Updated **`Activate Pin Tool`** button colors for higher visibility: **Blue** (`#225b8c`) when idle and **Red** (`#b82929`) when active.
- **UI Stability Fix (`ui.py`):**
  - Guarded `_refresh_ui()` and `ae_scale_combo` with `shiboken.isValid()`, removed stale listeners cleanly in `show_window()`, and ensured `Export Settings` recreates cleanly if closed/deleted.

### Previous v1.4.0 Highlights (Google GNM Suite, Hidden-Line Display, Streamlined 5-Tab UI & Auto-Updater)

- **Google GNM v4 Parametric Head Suite + `GLR-Small 729` Landmarks (Apache 2.0):**
  - Added 3 new quad mesh presets running alongside `Head (VFX Clean)` (ICT-FaceKit):
    - **`Head (Google GNM)`:** Full `17,821`-vert / `17,662`-quad head with neck, eyeballs, teeth/gums, tongue, `113` head identity PCA modes, and `68` OpenXR FACS blendshapes.
    - **`Head Clean (Google GNM)`:** Exterior `11,460`-vert / `11,314`-quad shell with **no eyeballs, sockets, mouth cavity, teeth, gums, or tongue**, plus **`63` OpenXR facial BlendShapes**.
    - **`Face Mask (Google GNM)`:** Lightweight front-only `4,592`-vert / `4,430`-quad shell (nearly **4× lighter**) with full UVs, symmetry, **`Auto Face`**, **`Auto-Reshape GLR-729`**, **`63` OpenXR BlendShapes**, and **`Mesh Warp`**.
  - Integrated **`GLR-Small` 729-landmark detector** (`assets/gnm/glr_head_small.tflite`) powered by **`ai-edge-litert`** in `vendor/` (added to `drag_drop_install.py`).
  - Filtered dense mapping strictly to **383 outer skin landmarks inside `hockey_mask`**, upgraded `Auto Face` on GNM to 383-pt Iterative+LM PnP, added Pass-1 occlusion gating & out-of-frame masking, `hockey_mask` Y-span (`~17.8 cm`) RBF scaling, IOD-proportional Face Mask presets, and subset-aware `geoTrackSourceVertMap` remapping.
- **KeenTools-Style `Hidden-Line` Wireframe Display (`display_utils.py`):**
  - Uses native Maya **`useBackground`** + `Wireframe on Shaded` so occluded edges behind the nose, cheeks, and lips are cleanly clipped while **100% of the footage stays visible**.
  - Automatically backs up and restores original material & viewport mode without overwriting manually assigned shaders.
- **Streamlined 5-Tab UI, Menu Bar & Export Dialog (`ui.py`):**
  - Reduced from **7 tabs → 5 clean tabs** (`Track`, `Masks`, `Optics`, `FaceTrack`, `Mesh Warp`) so everything fits comfortably on one row without scroll arrows.
  - Merged **Display** controls into a single compact bar directly above a sharper, higher-contrast **`Activate Pin Tool`** button (`#245e78` inactive / `#2e7d32` active).
  - Compacted `Auto-Track & Refine` rows (`Start / End / From Timeline / Res` and `Engine / Enhance`).
  - Added top menu bar **`File` | `Help`**:
    - **`File → Export Settings...` (`Ctrl+E`):** Dedicated dialog containing Texture Builder, `.abc / .fbx / .chan / AE .ma`, AE World Scale, and 3D Attach Locators.
    - **`Help → Check for Updates...`:** Silently checks GitHub Releases on startup, displays a **red unread notification dot** on `Help` when a newer version is available, and provides 1-click **Download & Auto-Install Update** (preserving `vendor/` and `assets/custom/`).
    - **`Help → About Maya GeoTracker...`:** Credits **Stormvn (with AI assistance)** and links to the GitHub repository.
- **Custom Studio Shelf Icon (`assets/geotracker_icon.png`):**
  - Added a crisp `256×256` vector shelf icon (3D face wireframe + emerald tracking pins + viewfinder brackets), wired into `drag_drop_install.py`.

### Previous v1.3.3 Highlights (Native Sculpt Brushes for Warp Keyframes)
- **Sculpt Brush Toolbar (`5. Mesh Warp` → `3. Warp Keyframes & AdjustTrack`):** Added **`Grab Brush`**, **`Smooth Brush`**, **`Relax Brush`**, and **`Exit Brush`** wired to Maya's native `sculptMeshCacheCtx` (`mirror=0`, screen-space sizing) — fluidly drag mouth corners, cheeks, eyelids, or relax crinkles directly with a brush (`B+Drag` resize, `M+Drag` strength, `Shift+Drag` smooth), then click **`Mark Warp Key`**.
- **Clean `polyTweak` Handling (`_zero_mesh_tweaks`):** Automatically zeroes and cleans up `polyTweak` nodes created by Maya's sculpt brushes alongside `.pnts[*]` and `tweak` deformers before capturing exact `AdjustTrack` deltas.

### Previous v1.3.2 Highlights (Non-Destructive AdjustTrack Refine & Depth Continuity)
- **Non-Destructive Mocha-Style Corrective `AdjustTrack` (`5. Mesh Warp` → `Refine Between Warp Keys`):**
  - Preserves the **full shot range (`start_frame..end_frame`)** instead of truncating and freezing frames outside `[keys[0]..keys[-1]]`.
  - Computes smooth **C1 Cubic Hermite corrective deltas** directly on top of your existing tracked `geoTrack_surfaceWarpBS` (excluding temporary `warpKey_*` targets), with `±12`-frame C1 falloff before the first key / after the last key — so frames outside your sculpted zone stay **100% untouched** and every Warp Key hits exact `0.0000 cm` match.
  - Supports **even a single sculpted Warp Key** and multiple incremental refine passes.
- **Depth-Preserving Viewing-Ray Continuity (`_solve_sparse_warp_step`):** Splits viewing-ray damping into a gentle global anchor (`0.04 * j2`) plus strong relative continuity (`0.55 * j2` on `D - D_prev`) so sculpted 3D depth is preserved in the fallback bidirectional optical-flow mode (which also tracks outward to `start_frame` and `end_frame` so no frame is ever frozen).
- **Safer BlendShape Target Index Allocation (`mark_warp_keyframe`):** Uses `max(multiIndices) + 1` instead of `len(existing_tgts)` to avoid overwriting sparse target slots.

### Previous v1.3.1 Highlights (Zero-Blur Anti-Pop Guards for Surface Mesh Warp)
- **Aperture-Sliding & Divergent IC Guard:** Computes exact `2×2` Hessian eigenvalues (`lam_min >= 0.035 * lam_max`, 3% LM ridge) to reject 1D edges (eyelids/lips/jaw/hair lines) that slide sideways, adds per-patch cumulative drift clamping (`max_total_px`), monotone ZNCC acceptance (`zncc >= zncc_init - 0.01`), and tighter ZNCC gates (`0.74` / `0.76` / `0.80`).
- **Pre-Solve Spatial Neighbor Outlier Filter & LK DIS-Agreement Gate:** Rejects LK anchor jumps exceeding `10 px` from DIS flow and runs 2 vectorized 1-ring neighbor consensus passes before Gauss-Newton — reverting isolated rogue jumps to DIS or interpolating cleanly from locked neighbors.
- **Post-Solve Strain/Spike Guard & 1-Frame Temporal Despike:** Suppresses isolated vertex spikes exceeding `0.55×` local rest edge length (zero blur on smooth motion) and removes single-frame temporal pops before bake — protecting `Absolute Lock` even with `bake_smooth_win = 0`.

### Previous v1.3.0 Highlights (Absolute Pixel-Glue Surface Warp & Incremental Paint Brush UX)
- **1. Incremental Paint Brush & Region Editing (`5. Mesh Warp` → `1. Warp Region`):**
  - **`Paint / Edit Brush`** automatically loads your existing active warp region into Maya's Paint Select Brush (`Shift+Drag` to add, `Ctrl+Drag` to erase, `B+Drag` to resize brush) so you never have to repaint from scratch.
  - **`+ Add Region`** merges newly painted/selected areas onto the existing weight map (`max(old, new)`).
  - **`- Erase Region`** subtracts areas incrementally with soft-selection feathering (or 1-ring rigid zeroing for hard selections).
  - **`Set (Replace)`** replaces the entire region; **`Smooth Border`** runs 2-pass Laplacian feathering on the weight boundary; live vertex heatmap preview updates automatically after every edit.
- **2. Absolute Pixel-Glue Surface Mesh Warp Solver (`Absolute Lock` Default):**
  - Added **`Absolute Lock (100% Pixel Glue — Default)`** preset with ultra-low regularization (`lam_lap=0.055`, `lam_temp=0.006`, `relax_iters=0`, `bake_smooth_win=0`) so deformed vertices lock tightly onto footage pixels without lag or shrinkage.
  - Upgraded Photometric IC to **2-stage coarse-to-fine (`11×11 -> 7×7`)** with shared `Scharr` gradients and strong reference-lock confidence (`1.50..2.40`), plus `11×11` `prev -> next` fallback polish for smooth skin.
  - Scaled Gauss-Newton step/total displacement clamps to footage resolution (`max(w, h) / 1280`), raised default GN iterations to `3` with tighter CG (`rtol=5e-4`), switched DIS pre-filter to crisp `(3, 3), 0.6` on zero-relax modes, and balanced MediaPipe 478 weights (`expr=4.5, contour=0.18, other=0.85`).
- **3. 4K Proxy MP478 Scale Fix (`face_tracker.py`):** Rescaled MediaPipe 478 coordinates from full-res BGR to proxy `(img_w, img_h)` in both `track_blendshapes_range` and `track_face_joint_range`.

### Previous v1.2.0 Highlights (Mocha-PowerMesh-Grade Surface Mesh Warp)
- **1. Direct Photometric Inverse Compositional Patch Refinement (`5. Mesh Warp` → `Photometric Patch (Mocha-Style)`):** Aligns warped `7×7` perspective-correct surface intensity patches directly against the Reference Frame (plus `prev -> next` fallback polish on newly visible skin/cloth) using vectorized `cv2.remap` + `2×2` IC Gauss-Newton + ZNCC gating — locks tightly onto smooth skin, fabric, and hands even without facial landmarks.
- **2. Warp Keyframes & Bidirectional Sculpt-and-Refine (`AdjustTrack`):** Sculpt/move vertices directly on the mesh at any frame (e.g. `F37`), click **`Mark Warp Key`** (auto-clears tweaks & adds zero-jump corrective persistence), then click **`Refine Between Warp Keys (Bidirectional)`** to track forward & backward between every keyframe pair with C1 Cubic Hermite blending and exact pinned-key preservation.
- **3. Auto-Adaptive SVD (`<= 0.05 mm`) & Lossless Full-Rank Bake (`0.000 mm`):** Choose between **`Auto-Adaptive SVD`** (`variance >= 99.99%` and `max recon err <= 0.005 cm`, up to `120` modes) or **`Lossless Full-Rank`** (`0.0000 cm` exact, crash-proof, self-contained in `.ma`/`.mb` with zero external cache files) — both support **`Relax Surface`**, **`Smooth Curves`**, live **`Warp Strength (Envelope)`**, and **`.abc`** export.

### Previous v1.1.0 Highlights (3D Surface Mesh Warp & 19-Rate FPS Sync)
- **New `5. Mesh Warp` Tab (`maya_geotracker/mesh_warp.py`):** Paint or soft-select any moving mesh region (cheeks, nose, lips, eyelids, cloth, hands) and deform its vertices directly onto footage pixel motion with near-zero slip — works standalone (with `geoTrack_faceBS.envelope = 0`) or layered cleanly on top of BlendShapes.
- **Interactive Brush & Weight Controls:**
  - **`Paint Brush (Soft Sel)`** (Vertex Mode + Soft Selection + Paint Select Brush), **`Set Region from Selection`** (captures soft-selection weights or auto-feathers hard selections 3 rings), **`Auto Face Skin`** (ICT-FaceKit skin `1.0` with hair/neck pinned at `0.0`), **`Pin Selected Rigid (0)`**, and checkable **`Preview Weights`** (Blue `0` → Yellow `0.5` → Red `1.0` vertex color heatmap).
- **Zero-Slip Hybrid Deform Solver:**
  - **Layer 1:** Tight-ROI Bidirectional **DIS Optical Flow** (`PRESET_MEDIUM`, `finestScale=0`, `varRefIters=5`, leverages `Plate Enhance: Skin Detail`).
  - **Layer 2:** Optional **Ref-Frame Anchor (LK + NCC)** prevents long-shot accumulation drift.
  - **Layer 3:** Optional **MediaPipe 478 Exact Landmark Lock** (barycentric sparse constraints calibrated at Reference Frame) locks eyes, brows, lips, and nostrils tightly.
  - **Layer 4:** Scale-invariant Sparse SPD Gauss-Newton elastic solver (`Elastic Skin`, `Soft Cloth`, `Smooth Low-Jitter`) + Savitzky-Golay polish.
- **Native Maya SVD Baking (`geoTrack_surfaceWarpBS`):** Compresses frame deformations via Truncated SVD (`>= 99.95%` variance) into a native `blendShape` evaluated **after** `geoTrack_faceBS` (no `frontOfChain=True`), with a live **`Warp Strength (Envelope)`** slider (`0–100%`) and seamless **Alembic (`.abc`)** export.
- **Full 19-Rate FPS Support & Exact Timeline Sync (`camera_utils.py`, `ui.py`, `mask_painter.py`):** Expanded from 6 to 19 Maya-verified standard FPS units (`12`, `15`, `16`, `23.976`, `24`, `25`, `29.97`, `29.97 DF`, `30`, `47.952`, `48`, `50`, `59.94`, `60`, `90`, `100`, `119.88`, `120`, `240`), fixed silent `25 fps (PAL)` fallback/overwrite, dynamically displays any custom Maya time unit via `timeUnitChanged`, snaps `currentTime` to exact integer frames on unit switch, and saves `.geotracker_fps.json` sidecar when extracting video frames.

### Previous v1.0.2 Highlights (FaceTrack Expressions v2 & 1-Click Face Masks)
- **Full 53-Target ICT Light-Stage FACS BlendShapes (`assets/ict_vfx_head_facs.npz`):** Expanded from 17 to 53 anatomically accurate FACS shapes including `noseSneer_L/R`, `eyeSquint_L/R`, `eyeWide_L/R`, `mouthUpperUp_L/R`, `mouthLowerDown_L/R`, `mouthShrugUpper/Lower`, `mouthPress_L/R`, `mouthStretch_L/R`, `mouthDimple_L/R`, `mouthRollUpper/Lower`, `cheekPuff_L/R`, and `jawForward/Left/Right` (plus 1-click **`Rebuild Full FACS`** upgrade button that preserves reshaped face geometry).
- **Hybrid FaceTrack Expressions v2 (`face_tracker.py`):**
  - Combines **MediaPipe 478 Dense Landmarks** (neutral-frame static offset calibrated + normal-based 3/4 visibility gating) with **visibility-gated, spatially balanced Optical Flow** and an exact **analytical Jacobian solver** (explicit Pseudo-Huber loss on 2D observations only + strict quadratic L2 temporal/neutral/symmetry regularizers) — eliminating single-frame jitter pops and runaway eye/brow overshoot.
  - **Jacobian-Normalized Damping:** Scales temporal smoothness & neutral sparsity per target by its true pixel Jacobian sensitivity so subtle eyelid/nostril/lip shapes respond cleanly alongside large jaw motions.
  - **Symmetry Coupling (3/4 View), Joint Rigid + Expressions & Auto-Smooth:** Soft L/R coupling keeps occluded far-side expressions natural on 3/4 turns; **`Track Rigid + Expressions`** runs unified zero-slip joint 6-DoF + 53-FACS tracking on ICT-FaceKit meshes with light post-track Savitzky-Golay smoothing and `_suspend_viewport_refresh()` flicker-free playback.
- **`Plate Enhance` Pre-Processing (`1. Track`):** RAM-only **`Standard`**, **`Skin Detail (Blue/Green Boost)`**, and **`Flat Log / Low-Light Boost`** modes pull out micro-texture for Optical Flow & XFeat on smooth skin or flat footage without affecting Viewport color or MediaPipe RGB inference.
- **1-Click Face Surface Mask Presets (`2. Masks`):** Instant **`Hair/Forehead`** (now also excludes back/side hair & lower neck on full `Head` meshes), **`Eyes`**, **`Mouth/Nose`**, and **`Auto Rigid Face`** exclusion presets for ICT-FaceKit `Head` and `Face Mask` meshes.

### Previous v1.0.1 Highlights
- **FaceBuilder-Grade Reshape Face (`4. FaceTrack`):** Upgraded to upright **`256×256` MediaPipe Face Landmarker V2 (`478` dense landmarks, Apache-2.0)** + **Exact Left-Right Symmetric 3DMM PCA** + **Dynamic Sliding Occluding Contour** (3/4 & profile cheek/jaw fitting) + scale-invariant **Symmetric Local Elastic Gaussian-RBF Deformation**.
- **Anti-Drift & Fast-Motion Rigid Tracking (`1. Track`):** Speed-invariant RANSAC LK health gating + coherent-drift Keyframe Anchor protection.
- **`Est. Focal` Collapse Safeguards:** Clamped to realistic `[18–200 mm]` VFX focal bounds, requires `6+` pins with improvement gating, disables single-frame Z-degenerate focal solving during Reshape, and rescales stored pin rays across all pinned frames (plus `[14–250 mm]` Zoom Tracking bounds).
- **Zero-Flicker Viewport 2.0 Tracking & Smooth Refine Preview:** Suspended intermediate `currentTime` redraws during `Track Fwd / Track Back` and Phases 1–2 of `Refine Between Pin Keys`, with clean frame-by-frame live preview during Phase 3 SLERP blending.
- **Clean Scene Lifecycle:** Full GeoTracker state & cache reset on `File -> New Scene`, plus automatic Pin Overlay restoration when reopening saved `.ma`/`.mb` scenes.

### Previous v1.0.0 Highlights
- **Multi-Keyframe Mask Interpolation (`Refine Mask Keys`) & Soft Edge `Feather (px)` (`2. Masks` → Mask Painter):**
  - **`Refine Mask Keys`:** Mark 2 or more **Mask Keyframes** (`Mark Key` / clickable `Mask Keys` pills / `Del Key`) across difficult occlusion transitions and run bidirectional **Forward + Backward Optical Flow + Signed Distance Field (SDF) + MobileSAM AI** interpolation to generate smooth, drift-free intermediate masks (including clean empty-keyframe transitions when an object exits or re-enters frame).
  - **`Feather (px)` (`0–30 px`):** Real-time soft Gaussian edge feathering previewed live on the canvas and baked cleanly into exported PNG mattes for Nuke / After Effects compositing while keeping internal tracking cores razor-sharp.
- **Open-Source 3D Rigid Object & Camera Tracking Suite (`1. Track` → `Engine`):**
  - **4 Selectable Engines:** **`Hybrid Neural (XFeat ONNX + LK)`** (Keyframe Anchor anti-drift + EPnP fast-motion/blur recovery), **`Silhouette / Contour (SRT3D)`** (3D RGB Region Model + reference-calibrated contour tracking for textureless/glossy objects + Tab 2 `Invert Mask` synergy), **`Hybrid Full`**, and **`Optical Flow (Fast LK)`** — with timeline-safe raycasting so existing scene keyframes never interfere with multi-frame passes.
- **Full `v1.0.0` Production Milestone:**
  - **FaceBuilder-Grade Reshape Face (`4. FaceTrack`):** Upgraded to upright **`256×256` MediaPipe Face Landmarker V2 (`478` landmarks, Apache-2.0)** + **Exact Left-Right Symmetric 3DMM PCA** + **Dynamic Sliding Occluding Contour** (3/4 & profile cheek/jaw fitting) + **Symmetric Local Elastic Gaussian-RBF Deformation** + optional **`Est. Focal`** joint lens estimation + clean **`Lock Symmetry`** & **`Fit Expressions`** separation (plus rigid tracker speed-invariant LK health & coherent-drift anchor gating).
  - 1-click Drag & Drop installer (`opencv-python`, `scipy`, `onnxruntime`, `flatbuffers` isolated in `vendor/` without touching Maya's NumPy), `Track Object` & `Track Camera`, Interactive VP2 Pinning & Bidirectional SLERP Refine, BlendShape FaceTrack, `Smart Select (AI)` + 5-mode Auto-Roto (including Green/Blue Screen Chroma), `RedshiftStandardMaterial` UV Texture Builder, and `.abc` / `.fbx` / `.chan` / After Effects `.ma` export.

### Previous v0.9.4 – v0.9.5 Highlights
- **XFeat ONNX & SRT3D Rigid Tracking (`v0.9.5`):** Added Apache-2.0 XFeat ONNX neural matching, Keyframe Anchor Bank, and SRT3D-style silhouette tracking.
- **Smart Select (AI) & Studio Icons (`v0.9.4`):** Added MobileSAM interactive `LMB (+)` / `RMB (-)` / `Box` masking, live frame-by-frame mask tracking, `Play / Pause (Space)`, 5-mode Auto-Roto, and 2x HiDPI procedural vector icons.
