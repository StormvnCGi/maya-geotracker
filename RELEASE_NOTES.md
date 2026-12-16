### What's New in v0.7.0
- **Texture Builder (`Tab 5: Texture & Export`)**: Project color footage from the current frame — or blend all **Pin Keyframes** across multiple angles — directly onto your Target Mesh UVs (1K / 2K / 4K PNG/JPG/TIF) with automatic UV seam padding and 1-click **RedshiftStandardMaterial** assignment.
- **1-Click Auto-Align Face (`Auto-Face` button)**: Uses OpenCV's built-in face & eye detectors to automatically position, size, and tilt `Head (Human Base)` or `Face Mask (Human Front)` onto the actor's face in the current frame.
- **1-Click VFX Pipeline Export (`Tab 5`)**: Export Camera + Tracked Mesh directly to **Alembic (`.abc`)**, **FBX (`.fbx`)**, or **Nuke (`.chan`)** with exact vertical FOV (`vfov`).
- **Zero-Regression Architecture**: All new v0.7.0 features are isolated into dedicated modules (`texture_builder.py`, `face_align.py`, `exporter.py`) with all existing pinning, masking, optics, and tracking features preserved.
