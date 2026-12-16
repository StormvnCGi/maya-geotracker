### What's New in v0.6.0
- **Clean 4-Tab UI Layout**: Reorganized into a compact top bar + 4 dedicated tabs (**1. Pin & Track**, **2. Masks**, **3. Optics & Locks**, **4. Display**) so every feature has clear explanations and room for future updates.
- **Pre-Cache Shot to RAM (Faster Track / Refine)**: Optional 1-click RAM cache (CLAHE grayscale) eliminates repeated disk reads — ideal for 2K/4K or long PNG sequences before running `Track` and bidirectional `Refine` (click `Clear` when done to free RAM).
- **Variable Focal Length (Zoom Shot Tracking)**: Enable **Track Variable Focal Length (Zoom Shots)** to jointly solve and keyframe `cameraShape.focalLength` per frame on zoom-in / zoom-out shots.
- **User-Friendly Lens Distortion (`k1`, `k2`)**: Added Lens Presets (*Standard 35–85mm*, *Slight Wide 24–28mm*, *Wide-Angle 16–20mm*, *Action Cam / GoPro*), plain-language labels (*Barrel / Pincushion*, *Edge Curve*), **Auto-Estimate from 6+ Pins**, and **Reset to 0**.
- **Persistence v3 & Hot-Reload Stability**: Lens distortion (`k1`, `k2`) and zoom tracking settings are automatically saved in the Maya scene's native `network` node (`geoTrackerSessionData`), and dynamic state-module references prevent stale singletons on reload.
- **Automated Release Notes**: GitHub Actions now reads `RELEASE_NOTES.md` directly when publishing releases.
