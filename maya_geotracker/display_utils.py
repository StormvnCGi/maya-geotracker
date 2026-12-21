"""Viewport display helpers for clean, KeenTools-style front-only & hidden-line wireframe tracking."""

from typing import Dict, Optional, Tuple
import maya.cmds as cmds


# Store original display attributes, shading groups, and panel state so we can restore cleanly
_ORIGINAL_DISPLAY: Dict[str, dict] = {}
_ORIGINAL_SHADING: Dict[str, str] = {}
_ORIGINAL_PANEL: Dict[str, dict] = {}

HIDDEN_LINE_NODE_TYPE = "useBackground"
HIDDEN_LINE_SHADER_NAME = "geoTrack_hiddenLineUseBgShd"
HIDDEN_LINE_SG_NAME = "geoTrack_hiddenLineUseBgSG"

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


def is_hidden_line_supported() -> bool:
    """Return True — uses Maya's native built-in useBackground shader."""
    return True


def _ensure_hidden_line_sg() -> Optional[str]:
    """Create (or reuse) a native Maya useBackground holdout shadingEngine for Hidden-Line display."""
    if not cmds.objExists(HIDDEN_LINE_SHADER_NAME):
        shd = cmds.shadingNode(HIDDEN_LINE_NODE_TYPE, asShader=True, name=HIDDEN_LINE_SHADER_NAME)
        cmds.setAttr(f"{shd}.specularColor", 0.0, 0.0, 0.0, type="double3")
        cmds.setAttr(f"{shd}.reflectivity", 0.0)
        cmds.setAttr(f"{shd}.reflectionLimit", 0)
        cmds.setAttr(f"{shd}.shadowMask", 0.0)
        cmds.setAttr(f"{shd}.matteOpacityMode", 2)  # Solid Matte
        cmds.setAttr(f"{shd}.matteOpacity", 0.0)
    else:
        shd = HIDDEN_LINE_SHADER_NAME
    if not cmds.objExists(HIDDEN_LINE_SG_NAME):
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=HIDDEN_LINE_SG_NAME)
    else:
        sg = HIDDEN_LINE_SG_NAME
    if not cmds.isConnected(f"{shd}.outColor", f"{sg}.surfaceShader"):
        cmds.connectAttr(f"{shd}.outColor", f"{sg}.surfaceShader", force=True)
    return sg


def _get_target_model_panel(camera_transform: str = "") -> Optional[str]:
    """Return the modelPanel showing camera_transform, or the active modelPanel."""
    panels = cmds.getPanel(type="modelPanel") or []
    if camera_transform and cmds.objExists(camera_transform):
        cam_short = camera_transform.split("|")[-1]
        for p in panels:
            try:
                p_cam = cmds.modelEditor(p, q=True, camera=True) or ""
                if p_cam.split("|")[-1] == cam_short:
                    return p
            except Exception:
                pass
    focused = cmds.getPanel(withFocus=True)
    if focused in panels:
        return focused
    return panels[0] if panels else None


def _get_assigned_sg(shape: str) -> str:
    sgs = cmds.listConnections(shape, type="shadingEngine") or []
    return sgs[0] if sgs else "initialShadingGroup"


def apply_tracking_display(
    mesh_transform: str,
    cull_backfaces: bool = True,
    color_rgb: Tuple[float, float, float] = (0.25, 0.85, 0.95),
    brightness: float = 0.45,
    hidden_line: bool = False,
    camera_transform: str = "",
) -> bool:
    """Configure mesh for clean tracking display: hide back-facing wireframe, dim color,
    and optionally enable KeenTools-style GPU Hidden-Line depth occlusion.

    Args:
        mesh_transform: Target mesh transform name.
        cull_backfaces: If True, sets backfaceCulling = 3 (Full: culls backfaces in Wire & Shaded).
        color_rgb: Base RGB color (0..1) for wireframe override.
        brightness: Dimming multiplier (0.05..1.0) so front wireframe is subtle over footage.
        hidden_line: If True, assigns depth-only shader & switches viewport to Shaded + Wireframe on Shaded
                     so occluded front-facing lines behind the nose/cheek/lips are cleanly clipped.
        camera_transform: Optional tracking camera name to pick the matching modelPanel.
    """
    shapes = _get_mesh_shapes(mesh_transform)
    if not shapes:
        return False

    b = max(0.05, min(1.0, float(brightness)))
    dimmed = (color_rgb[0] * b, color_rgb[1] * b, color_rgb[2] * b)

    hl_sg = _ensure_hidden_line_sg() if hidden_line else None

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

        if hl_sg:
            cur_sg = _get_assigned_sg(shape)
            if cur_sg != HIDDEN_LINE_SG_NAME:
                _ORIGINAL_SHADING[shape] = cur_sg
                cmds.sets(mesh_transform, edit=True, forceElement=hl_sg)
        elif shape in _ORIGINAL_SHADING:
            orig_sg = _ORIGINAL_SHADING.pop(shape)
            cur_sg = _get_assigned_sg(shape)
            # Only restore if our own Hidden-Line SG is still assigned (never clobber user's manual material)
            if cur_sg == HIDDEN_LINE_SG_NAME and cmds.objExists(orig_sg):
                try:
                    cmds.sets(mesh_transform, edit=True, forceElement=orig_sg)
                except Exception:
                    pass

    panel = _get_target_model_panel(camera_transform)
    if panel:
        if hl_sg:
            if panel not in _ORIGINAL_PANEL:
                try:
                    _ORIGINAL_PANEL[panel] = {
                        "displayAppearance": cmds.modelEditor(panel, q=True, displayAppearance=True),
                        "wireframeOnShaded": cmds.modelEditor(panel, q=True, wireframeOnShaded=True),
                    }
                except Exception:
                    pass
            try:
                cmds.modelEditor(
                    panel,
                    edit=True,
                    displayAppearance="smoothShaded",
                    wireframeOnShaded=True,
                )
            except Exception:
                pass
        elif panel in _ORIGINAL_PANEL:
            orig_p = _ORIGINAL_PANEL.pop(panel)
            try:
                cmds.modelEditor(
                    panel,
                    edit=True,
                    displayAppearance=orig_p["displayAppearance"],
                    wireframeOnShaded=orig_p["wireframeOnShaded"],
                )
            except Exception:
                pass

    return True


def restore_original_display(mesh_transform: str, camera_transform: str = "") -> bool:
    """Restore the mesh's original backfaceCulling, wireframe color overrides, shading group, and panel."""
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

        orig_sg = _ORIGINAL_SHADING.pop(shape, None)
        if orig_sg and cmds.objExists(orig_sg) and _get_assigned_sg(shape) == HIDDEN_LINE_SG_NAME:
            try:
                cmds.sets(mesh_transform, edit=True, forceElement=orig_sg)
                restored = True
            except Exception:
                pass

    panel = _get_target_model_panel(camera_transform)
    if panel and panel in _ORIGINAL_PANEL:
        orig_p = _ORIGINAL_PANEL.pop(panel)
        try:
            cmds.modelEditor(
                panel,
                edit=True,
                displayAppearance=orig_p["displayAppearance"],
                wireframeOnShaded=orig_p["wireframeOnShaded"],
                displayTextures=orig_p.get("displayTextures", False),
            )
            restored = True
        except Exception:
            pass
    return restored
