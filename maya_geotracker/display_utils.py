"""Viewport display helpers for clean, KeenTools-style front-only wireframe tracking."""

from typing import Dict, Tuple
import maya.cmds as cmds


# Store original display attributes per mesh shape so we can always restore cleanly
_ORIGINAL_DISPLAY: Dict[str, dict] = {}

WIRE_COLOR_PRESETS: Dict[str, Tuple[float, float, float]] = {
    "Cyan (KeenTools)": (0.25, 0.85, 0.95),
    "Green": (0.25, 0.95, 0.45),
    "Neutral Gray": (0.75, 0.75, 0.75),
    "Amber": (1.0, 0.72, 0.25),
    "Blue": (0.35, 0.55, 1.0),
}


def _get_mesh_shapes(mesh_transform: str):
    if not mesh_transform or not cmds.objExists(mesh_transform):
        return []
    return cmds.listRelatives(mesh_transform, shapes=True, type="mesh", fullPath=True) or []


def apply_tracking_display(
    mesh_transform: str,
    cull_backfaces: bool = True,
    color_rgb: Tuple[float, float, float] = (0.25, 0.85, 0.95),
    brightness: float = 0.45,
) -> bool:
    """Configure mesh for clean tracking display: hide back-facing wireframe & dim front color.

    Args:
        mesh_transform: Target mesh transform name.
        cull_backfaces: If True, sets backfaceCulling = 3 (Full: culls backfaces in Wire & Shaded).
        color_rgb: Base RGB color (0..1) for wireframe override.
        brightness: Dimming multiplier (0.05..1.0) so front wireframe is subtle over footage.
    """
    shapes = _get_mesh_shapes(mesh_transform)
    if not shapes:
        return False

    b = max(0.05, min(1.0, float(brightness)))
    dimmed = (color_rgb[0] * b, color_rgb[1] * b, color_rgb[2] * b)

    for shape in shapes:
        if shape not in _ORIGINAL_DISPLAY:
            _ORIGINAL_DISPLAY[shape] = {
                "backfaceCulling": cmds.getAttr(f"{shape}.backfaceCulling"),
                "overrideEnabled": cmds.getAttr(f"{shape}.overrideEnabled"),
                "overrideRGBColors": cmds.getAttr(f"{shape}.overrideRGBColors"),
                "overrideColorRGB": cmds.getAttr(f"{shape}.overrideColorRGB")[0],
            }

        # 3 = Full backface culling (hides back-facing wireframe in Mode 4 & back faces in Mode 5)
        cmds.setAttr(f"{shape}.backfaceCulling", 3 if cull_backfaces else 0)
        cmds.setAttr(f"{shape}.overrideEnabled", 1)
        cmds.setAttr(f"{shape}.overrideRGBColors", 1)
        cmds.setAttr(f"{shape}.overrideColorRGB", dimmed[0], dimmed[1], dimmed[2], type="double3")

    return True


def restore_original_display(mesh_transform: str) -> bool:
    """Restore the mesh's original backfaceCulling and wireframe color overrides."""
    shapes = _get_mesh_shapes(mesh_transform)
    if not shapes:
        return False

    restored = False
    for shape in shapes:
        orig = _ORIGINAL_DISPLAY.pop(shape, None)
        if orig is not None:
            cmds.setAttr(f"{shape}.backfaceCulling", orig["backfaceCulling"])
            cmds.setAttr(f"{shape}.overrideEnabled", orig["overrideEnabled"])
            cmds.setAttr(f"{shape}.overrideRGBColors", orig["overrideRGBColors"])
            r, g, b = orig["overrideColorRGB"]
            cmds.setAttr(f"{shape}.overrideColorRGB", r, g, b, type="double3")
            restored = True
        else:
            cmds.setAttr(f"{shape}.backfaceCulling", 0)
            cmds.setAttr(f"{shape}.overrideEnabled", 0)
            restored = True
    return restored
