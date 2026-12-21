"""Maya Python API 2.0 Plugin for Maya GeoTracker.

Registers:
- `geoTrackerOverlay` (MPxLocatorNode + MPxDrawOverride): Viewport 2.0 2D pin & error overlay.
- `geoTrackerPinContext` (MPxContextCommand + MPxContext): Interactive click-to-pin & drag-to-solve tool.
"""

import math
import os
import sys

import numpy as np
import maya.cmds as cmds
import maya.api.OpenMaya as om2
import maya.api.OpenMayaUI as omui2
import maya.api.OpenMayaRender as omr2

# Ensure root package and vendor are on sys.path when loaded directly by Maya
_ROOT_DIR = os.environ.get("MAYA_GEOTRACKER_ROOT", "")
if not _ROOT_DIR and "__file__" in globals():
    _ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VENDOR_DIR = os.path.join(_ROOT_DIR, "vendor") if _ROOT_DIR else ""
for _p in (_ROOT_DIR, _VENDOR_DIR):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import maya_geotracker.state as _state_mod
from maya_geotracker import camera_utils, pnp_solver


def _get_state():
    return _state_mod.GeoTrackerState.instance()


def maya_useNewAPI():
    """Tell Maya this plugin uses Python API 2.0."""
    pass


OVERLAY_NODE_NAME = "geoTrackerOverlay"
OVERLAY_NODE_ID = om2.MTypeId(0x0013F8A1)
OVERLAY_DRAW_CLASSIFICATION = "drawdb/geometry/geoTrackerOverlay"
OVERLAY_DRAW_REGISTRANT_ID = "geoTrackerOverlayRegistrant"
CONTEXT_CMD_NAME = "geoTrackerPinContext"


# ---------------------------------------------------------------------------
# Viewport 2.0 Overlay Node + Draw Override
# ---------------------------------------------------------------------------

class GeoTrackerOverlayNode(omui2.MPxLocatorNode):
    @staticmethod
    def creator():
        return GeoTrackerOverlayNode()

    @staticmethod
    def initialize():
        pass

    def isBounded(self):
        return False


class _OverlayUserData(om2.MUserData):
    def __init__(self):
        super().__init__(False)  # deleteAfterUse = False
        self.pins_draw = []  # List of dicts: pin_id, tx, ty, mx, my, active, hover, err


class GeoTrackerOverlayDrawOverride(omr2.MPxDrawOverride):
    def __init__(self, obj):
        super().__init__(obj, None, True)  # isAlwaysDirty=True so overlay updates on every refresh/drag

    @staticmethod
    def creator(obj):
        return GeoTrackerOverlayDrawOverride(obj)

    def supportedDrawAPIs(self):
        return (
            omr2.MRenderer.kOpenGL
            | omr2.MRenderer.kDirectX11
            | omr2.MRenderer.kOpenGLCoreProfile
        )

    def isBounded(self, objPath, cameraPath):
        return False

    def hasUIDrawables(self):
        return True

    def prepareForDraw(self, objPath, cameraPath, frameContext, oldData):
        data = oldData if isinstance(oldData, _OverlayUserData) else _OverlayUserData()
        data.pins_draw = []

        state = _get_state()
        if not state.pins or not state.mesh_transform or not state.camera_transform:
            return data

        # Pure OpenMaya API 2.0 only inside prepareForDraw (never call maya.cmds here!)
        try:
            target_cam_shape = camera_utils.get_camera_shape_dag(state.camera_transform).fullPathName()
            if cameraPath.fullPathName() != target_cam_shape:
                return data
            # Verify mesh exists via pure OpenMaya
            _ = camera_utils.get_dag_path(state.mesh_transform)
        except Exception:
            return data

        try:
            _ox, _oy, width, height = frameContext.getViewportDimensions()
            if width <= 0 or height <= 0:
                return data
            proj_m = frameContext.getMatrix(omr2.MFrameContext.kProjectionMtx)
            P = camera_utils.mmatrix_to_col_np(proj_m)
            fx = P[0, 0] * width * 0.5
            fy = P[1, 1] * height * 0.5
            cx = (1.0 - P[0, 2]) * width * 0.5
            cy = (1.0 + P[1, 2]) * height * 0.5
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

            R_cv, t_cv = camera_utils.get_object_to_cv_cam(state.mesh_transform, state.camera_transform)
            scale = camera_utils.get_mesh_scale(state.mesh_transform)
            cur_f = state.current_frame()

            for pin in state.pins:
                p_scaled = (np.array(pin.local_pos, dtype=np.float64) * scale).reshape(3, 1)
                p_cv = R_cv @ p_scaled + t_cv
                z = float(p_cv[2, 0])
                mx, my = None, None
                if z > 1e-6:
                    u = float(K[0, 0] * (p_cv[0, 0] / z) + K[0, 2])
                    v = float(K[1, 1] * (p_cv[1, 0] / z) + K[1, 2])
                    mx, my = camera_utils.cv_pixel_to_vp(u, v, height)

                target = state.get_target(pin.pin_id, cur_f)
                if target is not None:
                    tx, ty = camera_utils.ray_to_vp(target[0], target[1], K, height)
                    pinned = True
                elif mx is not None and my is not None:
                    # Riding along on the 3D mesh on an unpinned frame
                    tx, ty = mx, my
                    pinned = False
                else:
                    continue

                data.pins_draw.append({
                    "pin_id": pin.pin_id,
                    "tx": tx,
                    "ty": ty,
                    "mx": mx,
                    "my": my,
                    "pinned": pinned,
                    "active": pin.pin_id == state.active_pin_id,
                    "hover": pin.pin_id == state.hover_pin_id,
                    "err": pin.error_px,
                })
        except Exception:
            pass

        return data

    def addUIDrawables(self, objPath, drawManager, frameContext, data):
        if not isinstance(data, _OverlayUserData) or not data.pins_draw:
            return

        drawManager.beginDrawable()
        try:
            for item in data.pins_draw:
                tx, ty = item["tx"], item["ty"]
                mx, my = item["mx"], item["my"]
                p_target = om2.MPoint(tx, ty, 0.0)

                # Reprojection error line + current 3D mesh projected dot (for pinned frames)
                if item["pinned"] and mx is not None and my is not None:
                    dist = math.hypot(tx - mx, ty - my)
                    if dist > 1.5:
                        p_mesh = om2.MPoint(mx, my, 0.0)
                        drawManager.setColor(om2.MColor((1.0, 0.35, 0.2, 0.9)))
                        drawManager.setLineWidth(1.5)
                        drawManager.line2d(p_mesh, p_target)
                        drawManager.circle2d(p_mesh, 3.0, True)

                # Target Pin marker: solid green when pinned on this frame, hollow cyan ring when riding
                if item["active"]:
                    color = om2.MColor((1.0, 0.78, 0.1, 1.0))  # Gold/Yellow when dragging
                    radius = 6.5
                    filled = True
                elif item["hover"]:
                    color = om2.MColor((0.3, 1.0, 0.95, 1.0))  # Bright cyan on hover
                    radius = 6.0
                    filled = item["pinned"]
                elif item["pinned"]:
                    color = om2.MColor((0.15, 0.9, 0.45, 1.0))  # KeenTools green (locked on this frame)
                    radius = 5.0
                    filled = True
                else:
                    color = om2.MColor((0.35, 0.8, 1.0, 0.85))  # Soft cyan ring (riding on mesh)
                    radius = 5.5
                    filled = False

                if filled:
                    drawManager.setColor(om2.MColor((0.05, 0.05, 0.05, 0.9)))
                    drawManager.circle2d(p_target, radius + 1.5, True)
                    drawManager.setColor(color)
                    drawManager.circle2d(p_target, radius, True)
                else:
                    drawManager.setLineWidth(1.8)
                    drawManager.setColor(color)
                    drawManager.circle2d(p_target, radius, False)
                    drawManager.circle2d(p_target, 2.0, True)

                # Subtle crosshair ticks
                drawManager.setLineWidth(1.2)
                arm_in = radius + 2.5
                arm_out = radius + 7.5
                drawManager.line2d(om2.MPoint(tx - arm_out, ty, 0.0), om2.MPoint(tx - arm_in, ty, 0.0))
                drawManager.line2d(om2.MPoint(tx + arm_in, ty, 0.0), om2.MPoint(tx + arm_out, ty, 0.0))
                drawManager.line2d(om2.MPoint(tx, ty - arm_out, 0.0), om2.MPoint(tx, ty - arm_in, 0.0))
                drawManager.line2d(om2.MPoint(tx, ty + arm_in, 0.0), om2.MPoint(tx, ty + arm_out, 0.0))

                # Pin label
                drawManager.setColor(om2.MColor((1.0, 1.0, 1.0, 0.95)))
                drawManager.setFontSize(11)
                drawManager.text2d(om2.MPoint(tx + 10.0, ty + 6.0, 0.0), f"P{item['pin_id']}")
        finally:
            drawManager.endDrawable()


# ---------------------------------------------------------------------------
# Interactive Pin Context (Click on mesh to place pin, drag to solve PnP)
# ---------------------------------------------------------------------------

def ensure_overlay_node():
    """Ensure a single hidden-from-outliner geoTrackerOverlay locator exists in the scene."""
    existing = cmds.ls(type=OVERLAY_NODE_NAME)
    if existing:
        return existing[0]
    shape = cmds.createNode(OVERLAY_NODE_NAME, name="geoTrackerOverlayShape")
    parent = cmds.listRelatives(shape, parent=True, fullPath=True)
    if parent:
        try:
            cmds.rename(parent[0], "geoTrackerOverlay")
        except Exception:
            pass
    return shape


class GeoTrackerPinContext(omui2.MPxContext):
    PICK_RADIUS_PX = 14.0

    def __init__(self):
        super().__init__()
        self._dragging_pin_id = None

    def toolOnSetup(self, event):
        state = _get_state()
        state.tool_active = True
        self.setTitleString("GeoTracker Pin Tool")
        self.setHelpString("LMB: Place or Drag Pin | Shift+LMB: Delete Pin | Alt+Drag: Orbit Camera")
        self.setCursor(omui2.MCursor.kCrossHairCursor)
        ensure_overlay_node()
        state.last_status = "Pin Tool active: Click on mesh to add pin, drag pin to align."
        state.notify()

    def toolOffCleanup(self):
        state = _get_state()
        state.tool_active = False
        state.active_pin_id = None
        state.hover_pin_id = None
        self._dragging_pin_id = None
        state.last_status = "Pin Tool exited."
        state.notify()

    def _find_nearest_pin(self, vp_x, vp_y, K, height):
        state = _get_state()
        cur_f = state.current_frame()
        best_id = None
        best_dist = self.PICK_RADIUS_PX
        for pin in state.pins:
            target = state.get_target(pin.pin_id, cur_f)
            if target is not None:
                tx, ty = camera_utils.ray_to_vp(target[0], target[1], K, height)
            else:
                proj = camera_utils.project_local_point_to_vp(
                    pin.local_pos, state.mesh_transform, state.camera_transform, K, height
                )
                if proj is None:
                    continue
                tx, ty = proj
            d = math.hypot(vp_x - tx, vp_y - ty)
            if d <= best_dist:
                best_dist = d
                best_id = pin.pin_id
        return best_id

    def _snapshot_riding_pins_to_frame(self, K, height):
        """Pin all currently unpinned 3D pins at their current projected viewport positions on this frame."""
        state = _get_state()
        cur_f = state.current_frame()
        for pin in state.pins:
            if state.get_target(pin.pin_id, cur_f) is None:
                proj = camera_utils.project_local_point_to_vp(
                    pin.local_pos, state.mesh_transform, state.camera_transform, K, height
                )
                if proj is not None:
                    rx, ry = camera_utils.vp_to_ray(proj[0], proj[1], K, height)
                    state.set_target(pin.pin_id, rx, ry, cur_f)

    def _sync_camera_from_view(self, view):
        state = _get_state()
        if not state.camera_transform:
            cam_dag = view.getCamera()
            cam_dag.pop()  # transform
            state.camera_transform = cam_dag.partialPathName()

    def doPress(self, event, drawMgr, context):
        try:
            if event.mouseButton() != omui2.MEvent.kLeftMouse:
                return

            state = _get_state()
            if not state.mesh_transform or not cmds.objExists(state.mesh_transform):
                state.last_status = "Select a Target Mesh in GeoTracker UI first."
                state.notify()
                return

            view = omui2.M3dView.active3dView()
            self._sync_camera_from_view(view)
            K, _w, height = camera_utils.get_viewport_intrinsics(view)
            vp_x, vp_y = event.position

            # 1. Check if clicking an existing pin
            hit_pin_id = self._find_nearest_pin(vp_x, vp_y, K, height)
            if hit_pin_id is not None:
                if event.isModifierShift():
                    state.remove_pin(hit_pin_id)
                    if state.auto_solve and state.pins:
                        pnp_solver.solve_current_state()
                    state.last_status = f"Deleted Pin P{hit_pin_id}."
                    state.notify()
                    view.refresh(False, True)
                    return

                state.push_undo()
                cur_f = state.current_frame()
                if state.get_target(hit_pin_id, cur_f) is None:
                    rx, ry = camera_utils.vp_to_ray(vp_x, vp_y, K, height)
                    state.set_target(hit_pin_id, rx, ry, cur_f)
                self._dragging_pin_id = hit_pin_id
                state.active_pin_id = hit_pin_id
                state.notify()
                view.refresh(False, True)
                return

            # 2. Otherwise raycast onto the target mesh to place a new pin
            local_pos = camera_utils.raycast_mesh_from_viewport(state.mesh_transform, view, vp_x, vp_y)
            if local_pos is None:
                state.last_status = "Missed target mesh. Click directly on the mesh surface."
                state.notify()
                return

            state.push_undo()
            ray_x, ray_y = camera_utils.vp_to_ray(vp_x, vp_y, K, height)
            pin = state.add_pin(local_pos, ray_x, ray_y, record_undo=False)
            self._dragging_pin_id = pin.pin_id
            state.active_pin_id = pin.pin_id
            state.last_status = f"Placed Pin P{pin.pin_id}. Drag to align with footage."
            state.notify()
            view.refresh(False, True)
        except Exception as exc:
            om2.MGlobal.displayError(f"GeoTracker doPress error: {exc}")
            _get_state().last_status = f"Pin error: {exc}"
            _get_state().notify()

    def doDrag(self, event, drawMgr, context):
        try:
            if self._dragging_pin_id is None:
                return

            state = _get_state()
            pin = state.get_pin(self._dragging_pin_id)
            if pin is None:
                return

            view = omui2.M3dView.active3dView()
            K, _w, height = camera_utils.get_viewport_intrinsics(view)
            vp_x, vp_y = event.position

            rx, ry = camera_utils.vp_to_ray(vp_x, vp_y, K, height)
            state.set_target(pin.pin_id, rx, ry)

            if state.auto_solve:
                pnp_solver.solve_current_state()
            else:
                state.notify()

            view.refresh(False, True)
        except Exception as exc:
            om2.MGlobal.displayError(f"GeoTracker doDrag error: {exc}")

    def doRelease(self, event, drawMgr, context):
        try:
            if self._dragging_pin_id is None:
                return
            state = _get_state()
            if state.auto_solve and state.pins:
                pnp_solver.solve_current_state()
            state.save_to_scene()
            self._dragging_pin_id = None
            state.active_pin_id = None
            state.notify()
            omui2.M3dView.active3dView().refresh(False, True)
        except Exception as exc:
            self._dragging_pin_id = None
            try:
                _get_state().active_pin_id = None
            except Exception:
                pass
            om2.MGlobal.displayError(f"GeoTracker doRelease error: {exc}")

    def doPtrMoved(self, event, drawMgr, context):
        try:
            state = _get_state()
            if not state.pins or not state.mesh_transform or not state.camera_transform:
                return
            view = omui2.M3dView.active3dView()
            K, _w, height = camera_utils.get_viewport_intrinsics(view)
            vp_x, vp_y = event.position
            hover_id = self._find_nearest_pin(vp_x, vp_y, K, height)
            if hover_id != state.hover_pin_id:
                state.hover_pin_id = hover_id
                view.refresh(False, True)
        except Exception:
            pass


class GeoTrackerPinContextCmd(omui2.MPxContextCommand):
    def __init__(self):
        super().__init__()

    @staticmethod
    def creator():
        return GeoTrackerPinContextCmd()

    def makeObj(self):
        return GeoTrackerPinContext()


# ---------------------------------------------------------------------------
# Plugin Initialization / Uninitialization
# ---------------------------------------------------------------------------

def initializePlugin(plugin_obj):
    plugin = om2.MFnPlugin(plugin_obj, "MayaGeoTracker", "1.4.1", "Any")

    plugin.registerNode(
        OVERLAY_NODE_NAME,
        OVERLAY_NODE_ID,
        GeoTrackerOverlayNode.creator,
        GeoTrackerOverlayNode.initialize,
        om2.MPxNode.kLocatorNode,
        OVERLAY_DRAW_CLASSIFICATION,
    )
    omr2.MDrawRegistry.registerDrawOverrideCreator(
        OVERLAY_DRAW_CLASSIFICATION,
        OVERLAY_DRAW_REGISTRANT_ID,
        GeoTrackerOverlayDrawOverride.creator,
    )
    plugin.registerContextCommand(
        CONTEXT_CMD_NAME,
        GeoTrackerPinContextCmd.creator,
    )


def uninitializePlugin(plugin_obj):
    plugin = om2.MFnPlugin(plugin_obj)

    plugin.deregisterContextCommand(CONTEXT_CMD_NAME)
    omr2.MDrawRegistry.deregisterDrawOverrideCreator(
        OVERLAY_DRAW_CLASSIFICATION,
        OVERLAY_DRAW_REGISTRANT_ID,
    )
    plugin.deregisterNode(OVERLAY_NODE_ID)
