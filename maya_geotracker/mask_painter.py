"""Interactive 2D Occlusion Mask Painter, SynthEyes-style Smart Select (MobileSAM), & Playback Viewer."""

import math
import os
from typing import List, Optional, Tuple

import numpy as np
import cv2

try:
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError:
    from PySide2 import QtCore, QtGui, QtWidgets

QShortcut = getattr(QtGui, "QShortcut", None) or getattr(QtWidgets, "QShortcut")

import maya.cmds as cmds
import maya.api.OpenMaya as om2

import maya_geotracker.state as state_mod
from maya_geotracker import auto_roto, camera_utils, icons, tracker


def _evt_pos(event) -> QtCore.QPointF:
    """Return mouse event position uniformly across PySide6 (.position()) and PySide2 (.pos())."""
    if hasattr(event, "position"):
        return event.position()
    return QtCore.QPointF(event.pos())


def get_default_mask_dir(camera_transform: str) -> str:
    """Resolve default folder for painted 2D occlusion masks next to footage or in Maya workspace."""
    img_plane = tracker.get_camera_image_plane(camera_transform) if camera_transform else None
    if img_plane and cmds.objExists(img_plane):
        base_img = (cmds.getAttr(f"{img_plane}.imageName") or "").strip()
        if base_img:
            parent_dir = os.path.dirname(base_img)
            if parent_dir and os.path.isdir(parent_dir):
                return os.path.join(parent_dir, "geotracker_masks")
    try:
        ws_root = cmds.workspace(query=True, rootDirectory=True) or ""
        if ws_root:
            return os.path.join(ws_root, "images", "geotracker_masks")
    except Exception:
        pass
    return os.path.join(os.path.expanduser("~"), "geotracker_masks")


def get_mask_file_path(mask_dir: str, frame: int, per_frame: bool) -> str:
    """Return canonical PNG path for a static or per-frame painted mask."""
    if per_frame:
        return os.path.join(mask_dir, f"geoTrack_mask_{int(frame):04d}.png")
    return os.path.join(mask_dir, "geoTrack_mask_static.png")


def apply_mask_feather(mask_u8: np.ndarray, feather_px: int = 0) -> np.ndarray:
    """Apply smooth Gaussian edge feathering to a binary mask for soft Nuke/AE alpha mattes."""
    if mask_u8 is None or mask_u8.size == 0:
        return mask_u8
    core = np.where(mask_u8 > 127, 255, 0).astype(np.uint8)
    r = max(0, min(30, int(feather_px)))
    if r <= 0 or not np.any(core):
        return core
    k = r * 2 + 1
    sigma = max(0.5, float(r) * 0.45)
    return cv2.GaussianBlur(core, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)


def save_painted_mask(mask_u8: np.ndarray, out_path: str, feather_px: int = 0) -> bool:
    """Write an 8-bit PNG occlusion mask (255 = occluded/ignored, 0 = valid, optionally feathered)."""
    if mask_u8 is None or mask_u8.size == 0:
        return False
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    r = max(0, min(30, int(feather_px)))
    clean = apply_mask_feather(mask_u8, feather_px=r) if r > 0 else np.where(mask_u8 > 127, 255, 0).astype(np.uint8)
    return bool(cv2.imwrite(out_path, clean))


def warp_mask_optical_flow(
    gray_src: np.ndarray,
    gray_dst: np.ndarray,
    mask_src: np.ndarray,
    max_dim: int = 640,
) -> np.ndarray:
    """Propagate a 2D mask forward/backward from `gray_src` to `gray_dst` via dense Farneback optical flow."""
    h, w = mask_src.shape[:2]
    if not np.any(mask_src > 127):
        return np.zeros((h, w), dtype=np.uint8)

    cur_max = max(h, w)
    if cur_max > max_dim:
        sc = float(max_dim) / float(cur_max)
        sw = max(16, int(round(w * sc)))
        sh = max(16, int(round(h * sc)))
        g0 = cv2.resize(gray_src, (sw, sh), interpolation=cv2.INTER_AREA)
        g1 = cv2.resize(gray_dst, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sw, sh = w, h
        g0 = gray_src
        g1 = gray_dst

    # Compute backward flow (dst -> src) so cv2.remap samples directly from src for every dst pixel
    flow_dst_to_src = cv2.calcOpticalFlowFarneback(
        g1, g0, None, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )

    if sw != w or sh != h:
        flow_full = cv2.resize(flow_dst_to_src, (w, h), interpolation=cv2.INTER_LINEAR)
        flow_full[:, :, 0] *= float(w) / float(sw)
        flow_full[:, :, 1] *= float(h) / float(sh)
    else:
        flow_full = flow_dst_to_src

    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow_full[:, :, 0].astype(np.float32)
    map_y = grid_y + flow_full[:, :, 1].astype(np.float32)

    warped = cv2.remap(
        mask_src.astype(np.uint8),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.where(warped > 127, 255, 0).astype(np.uint8)


def project_mesh_wireframe_edges(
    mesh_transform: str,
    camera_transform: str,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    """Return projected front-facing 2D wireframe edge segments (E, 2, 2) in image pixel coordinates."""
    if not mesh_transform or not cmds.objExists(mesh_transform) or not camera_transform or not cmds.objExists(camera_transform):
        return np.empty((0, 2, 2), dtype=np.float32)

    mesh_dag = camera_utils.get_mesh_shape_dag(mesh_transform)
    fn_mesh = om2.MFnMesh(mesh_dag)
    pts = fn_mesh.getPoints(om2.MSpace.kObject)
    if len(pts) == 0:
        return np.empty((0, 2, 2), dtype=np.float32)

    scale = camera_utils.get_mesh_scale(mesh_transform)
    R_cv, t_cv = camera_utils.get_object_to_cv_cam(mesh_transform, camera_transform)
    K_img = tracker.get_image_plate_intrinsics(camera_transform, img_w, img_h)

    pts_np = np.asarray(pts, dtype=np.float64)[:, :3] * scale
    pts_cv = (R_cv @ pts_np.T) + t_cv  # (3, N)
    z = pts_cv[2, :]
    valid = z > 1e-4

    tri_idx, _ = tracker._get_cached_mesh_topology(fn_mesh, mesh_dag)
    if len(tri_idx) == 0:
        return np.empty((0, 2, 2), dtype=np.float32)

    tri_valid = valid[tri_idx[:, 0]] & valid[tri_idx[:, 1]] & valid[tri_idx[:, 2]]
    tri_idx = tri_idx[tri_valid]
    if len(tri_idx) == 0:
        return np.empty((0, 2, 2), dtype=np.float32)

    # Cull backfaces so wireframe overlay stays clean
    p0_cv = pts_cv[:, tri_idx[:, 0]].T
    p1_cv = pts_cv[:, tri_idx[:, 1]].T
    p2_cv = pts_cv[:, tri_idx[:, 2]].T
    front = np.sum(np.cross(p1_cv - p0_cv, p2_cv - p0_cv) * (-p0_cv), axis=1) > 0.0
    if int(np.sum(front)) >= max(1, int(0.15 * len(tri_idx))):
        tri_idx = tri_idx[front]

    z_safe = np.where(valid, z, 1.0)
    u = K_img[0, 0] * (pts_cv[0, :] / z_safe) + K_img[0, 2]
    v = K_img[1, 1] * (pts_cv[1, :] / z_safe) + K_img[1, 2]
    uv = np.column_stack([u, v]).astype(np.float32)

    # Extract unique edges from front-facing triangles (cap dense meshes cleanly)
    e0 = tri_idx[:, [0, 1]]
    e1 = tri_idx[:, [1, 2]]
    e2 = tri_idx[:, [2, 0]]
    edges = np.vstack([e0, e1, e2])
    edges.sort(axis=1)
    edges = np.unique(edges, axis=0)
    if len(edges) > 6000:
        step = max(1, len(edges) // 6000)
        edges = edges[::step]
    return uv[edges]  # (E, 2, 2)


class MaskPaintCanvas(QtWidgets.QWidget):
    """Zoomable/pannable 2D footage canvas supporting Smart Select (AI) prompts & Brush/Eraser strokes."""

    maskChanged = QtCore.Signal()
    smartPromptChanged = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setMinimumSize(640, 380)

        self.base_rgb: Optional[np.ndarray] = None
        self.mask_u8: Optional[np.ndarray] = None
        self.wire_edges: np.ndarray = np.empty((0, 2, 2), dtype=np.float32)
        self.show_wireframe: bool = True

        self.tool_mode: str = "smart"  # "smart" | "paint" | "erase"
        self.brush_radius: int = 28
        self.eraser_mode: bool = False
        self.overlay_opacity: float = 0.50
        self.feather_px: int = 0

        # SynthEyes-style interactive point (+ FG / - BG) and box prompts in image pixel coords
        self.prompt_points: List[Tuple[float, float]] = []
        self.prompt_labels: List[int] = []
        self.prompt_box: Optional[Tuple[float, float, float, float]] = None

        self._zoom: float = 1.0
        self._pan: QtCore.QPointF = QtCore.QPointF(0.0, 0.0)
        self._auto_fit: bool = True
        self._last_fit_img_size: Optional[Tuple[int, int]] = None
        self._drawing: bool = False
        self._stroke_erase: bool = False
        self._panning: bool = False
        self._box_drag_active: bool = False
        self._box_drag_start_w: Optional[QtCore.QPointF] = None
        self._box_drag_cur_w: Optional[QtCore.QPointF] = None
        self._last_img_pt: Optional[Tuple[int, int]] = None
        self._last_mouse_pt: QtCore.QPointF = QtCore.QPointF()
        self._hover_img_pt: Optional[Tuple[float, float]] = None

        # Each undo snapshot stores (mask_u8, prompt_points, prompt_labels, prompt_box)
        self._undo_stack: List[
            Tuple[np.ndarray, List[Tuple[float, float]], List[int], Optional[Tuple[float, float, float, float]]]
        ] = []
        self._max_undo: int = 25
        self._cached_qimg: Optional[QtGui.QImage] = None

    def set_frame_data(
        self,
        rgb_img: np.ndarray,
        mask_u8: np.ndarray,
        wire_edges: Optional[np.ndarray] = None,
        fit_view: bool = False,
        clear_prompts: bool = True,
    ) -> None:
        self.base_rgb = np.ascontiguousarray(rgb_img, dtype=np.uint8)
        self.mask_u8 = np.ascontiguousarray(mask_u8, dtype=np.uint8)
        if wire_edges is not None:
            self.wire_edges = wire_edges
        if clear_prompts:
            self.prompt_points.clear()
            self.prompt_labels.clear()
            self.prompt_box = None
        self._box_drag_active = False
        self._undo_stack.clear()
        self._rebuild_composite()
        ih, iw = self.base_rgb.shape[:2]
        if fit_view or (self._auto_fit and (iw, ih) != self._last_fit_img_size):
            self.fit_to_view()
        else:
            self.update()

    def clear_prompts(self, push_undo: bool = False) -> None:
        if push_undo and (self.prompt_points or self.prompt_box is not None):
            self._push_undo()
        self.prompt_points.clear()
        self.prompt_labels.clear()
        self.prompt_box = None
        self._box_drag_active = False
        self.update()

    def set_mask(self, mask_u8: np.ndarray, push_undo: bool = True) -> None:
        if self.base_rgb is None:
            return
        if push_undo and self.mask_u8 is not None:
            self._push_undo()
        self.mask_u8 = np.ascontiguousarray(mask_u8, dtype=np.uint8)
        self._rebuild_composite()
        self.maskChanged.emit()
        self.update()

    def set_wire_edges(self, wire_edges: np.ndarray) -> None:
        self.wire_edges = wire_edges
        self.update()

    def reset_auto_fit(self) -> None:
        self._auto_fit = True
        self.fit_to_view()

    def fit_to_view(self) -> None:
        if self.base_rgb is None:
            return
        ih, iw = self.base_rgb.shape[:2]
        ww = max(1, self.width())
        wh = max(1, self.height())
        sc = min(float(ww) / float(iw), float(wh) / float(ih)) * 0.96
        self._zoom = max(0.05, sc)
        self._pan = QtCore.QPointF((ww - iw * self._zoom) * 0.5, (wh - ih * self._zoom) * 0.5)
        self._last_fit_img_size = (iw, ih)
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        if self._auto_fit:
            QtCore.QTimer.singleShot(0, self.fit_to_view)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._auto_fit:
            self.fit_to_view()

    def mouseDoubleClickEvent(self, event):
        if event.button() == QtCore.Qt.MiddleButton:
            self.reset_auto_fit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _push_undo(self) -> None:
        if self.mask_u8 is None:
            return
        self._undo_stack.append(
            (
                self.mask_u8.copy(),
                list(self.prompt_points),
                list(self.prompt_labels),
                self.prompt_box,
            )
        )
        if len(self._undo_stack) > self._max_undo:
            self._undo_stack.pop(0)

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        mask_prev, pts_prev, lbls_prev, box_prev = self._undo_stack.pop()
        self.mask_u8 = mask_prev
        self.prompt_points = list(pts_prev)
        self.prompt_labels = list(lbls_prev)
        self.prompt_box = box_prev
        self._rebuild_composite()
        self.maskChanged.emit()
        self.update()
        return True

    def _widget_to_image(self, pt: QtCore.QPointF) -> Tuple[float, float]:
        ix = (pt.x() - self._pan.x()) / max(1e-6, self._zoom)
        iy = (pt.y() - self._pan.y()) / max(1e-6, self._zoom)
        return ix, iy

    def _clamp_image_pt(self, ix: float, iy: float) -> Tuple[float, float]:
        if self.base_rgb is None:
            return ix, iy
        ih, iw = self.base_rgb.shape[:2]
        return (
            float(np.clip(ix, 0.0, max(0, iw - 1))),
            float(np.clip(iy, 0.0, max(0, ih - 1))),
        )

    def _rebuild_composite(self) -> None:
        if self.base_rgb is None or self.mask_u8 is None:
            self._cached_qimg = None
            return
        comp = self.base_rgb.copy()
        disp_mask = apply_mask_feather(self.mask_u8, self.feather_px) if int(self.feather_px) > 0 else self.mask_u8
        ys, xs = np.nonzero(disp_mask > 2)
        if len(xs) > 0:
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            a = float(np.clip(self.overlay_opacity, 0.05, 0.95))
            alpha = (disp_mask[y0:y1, x0:x1].astype(np.float32) * (a / 255.0))[:, :, None]
            tint = np.array([255.0, 48.0, 48.0], dtype=np.float32)
            roi = comp[y0:y1, x0:x1].astype(np.float32) * (1.0 - alpha) + tint * alpha
            comp[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)

        h, w = comp.shape[:2]
        qimg = QtGui.QImage(comp.data, w, h, w * 3, QtGui.QImage.Format_RGB888)
        self._cached_qimg = qimg.copy()

    def _paint_segment(self, p0: Tuple[int, int], p1: Tuple[int, int], erase: bool) -> None:
        if self.mask_u8 is None:
            return
        val = 0 if erase else 255
        r = max(1, int(self.brush_radius))
        cv2.line(self.mask_u8, p0, p1, val, thickness=r * 2, lineType=cv2.LINE_AA)
        cv2.circle(self.mask_u8, p1, r, val, thickness=-1, lineType=cv2.LINE_AA)
        self.mask_u8[:] = np.where(self.mask_u8 > 127, 255, 0).astype(np.uint8)
        self._rebuild_composite()
        self.maskChanged.emit()
        self.update()

    def mousePressEvent(self, event):
        pos = _evt_pos(event)
        if event.button() == QtCore.Qt.MiddleButton:
            self._panning = True
            self._auto_fit = False
            self._last_mouse_pt = pos
            event.accept()
            return
        if self.base_rgb is None or self.mask_u8 is None:
            return

        if self.tool_mode == "smart":
            if event.button() == QtCore.Qt.LeftButton:
                self._box_drag_active = True
                self._box_drag_start_w = pos
                self._box_drag_cur_w = pos
                event.accept()
                return
            if event.button() == QtCore.Qt.RightButton:
                self._push_undo()
                ix, iy = self._clamp_image_pt(*self._widget_to_image(pos))
                self.prompt_points.append((ix, iy))
                self.prompt_labels.append(0)
                self.update()
                self.smartPromptChanged.emit()
                event.accept()
                return
            return

        if event.button() in (QtCore.Qt.LeftButton, QtCore.Qt.RightButton):
            self._push_undo()
            self._drawing = True
            self._stroke_erase = (event.button() == QtCore.Qt.RightButton) or (self.tool_mode == "erase") or self.eraser_mode
            ix, iy = self._widget_to_image(pos)
            ipt = (int(round(ix)), int(round(iy)))
            self._last_img_pt = ipt
            self._paint_segment(ipt, ipt, self._stroke_erase)
            event.accept()

    def mouseMoveEvent(self, event):
        pos = _evt_pos(event)
        self._hover_img_pt = self._widget_to_image(pos)
        if self._panning:
            delta = pos - self._last_mouse_pt
            self._pan += delta
            self._last_mouse_pt = pos
            self.update()
            event.accept()
            return
        if self._box_drag_active:
            self._box_drag_cur_w = pos
            self.update()
            event.accept()
            return
        if self._drawing and self._last_img_pt is not None:
            ix, iy = self._hover_img_pt
            ipt = (int(round(ix)), int(round(iy)))
            self._paint_segment(self._last_img_pt, ipt, self._stroke_erase)
            self._last_img_pt = ipt
            event.accept()
            return
        self.update()

    def mouseReleaseEvent(self, event):
        pos = _evt_pos(event)
        if event.button() == QtCore.Qt.MiddleButton:
            self._panning = False
            event.accept()
            return
        if self._box_drag_active and event.button() == QtCore.Qt.LeftButton:
            self._box_drag_active = False
            p0 = self._box_drag_start_w or pos
            dx = float(pos.x() - p0.x())
            dy = float(pos.y() - p0.y())
            self._push_undo()
            if math.hypot(dx, dy) >= 6.0:
                x0, y0 = self._clamp_image_pt(*self._widget_to_image(p0))
                x1, y1 = self._clamp_image_pt(*self._widget_to_image(pos))
                self.prompt_box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            else:
                ix, iy = self._clamp_image_pt(*self._widget_to_image(pos))
                self.prompt_points.append((ix, iy))
                self.prompt_labels.append(1)
            self._box_drag_start_w = None
            self._box_drag_cur_w = None
            self.update()
            self.smartPromptChanged.emit()
            event.accept()
            return
        if event.button() in (QtCore.Qt.LeftButton, QtCore.Qt.RightButton):
            self._drawing = False
            self._last_img_pt = None

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta == 0:
            return
        if event.modifiers() & QtCore.Qt.ControlModifier:
            step = 4 if delta > 0 else -4
            self.brush_radius = max(2, min(250, self.brush_radius + step))
            self.update()
            event.accept()
            return
        pos = _evt_pos(event)
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        old_zoom = self._zoom
        new_zoom = float(np.clip(old_zoom * factor, 0.05, 16.0))
        ix, iy = self._widget_to_image(pos)
        self._auto_fit = False
        self._zoom = new_zoom
        self._pan = QtCore.QPointF(pos.x() - ix * new_zoom, pos.y() - iy * new_zoom)
        self.update()
        event.accept()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QtGui.QColor(28, 28, 30))

        z = self._zoom
        px, py = self._pan.x(), self._pan.y()

        if self._cached_qimg is not None and self.base_rgb is not None:
            ih, iw = self.base_rgb.shape[:2]
            target_rect = QtCore.QRectF(px, py, iw * z, ih * z)
            painter.drawImage(target_rect, self._cached_qimg)

            # Optional cyan wireframe overlay of Target Mesh
            if self.show_wireframe and len(self.wire_edges) > 0:
                painter.setPen(QtGui.QPen(QtGui.QColor(60, 225, 255, 140), 1.0))
                lines = [
                    QtCore.QLineF(
                        px + float(seg[0, 0]) * z,
                        py + float(seg[0, 1]) * z,
                        px + float(seg[1, 0]) * z,
                        py + float(seg[1, 1]) * z,
                    )
                    for seg in self.wire_edges
                ]
                painter.drawLines(lines)

        # Committed or in-progress Smart Select box
        box_rect = None
        if self._box_drag_active and self._box_drag_start_w is not None and self._box_drag_cur_w is not None:
            box_rect = QtCore.QRectF(self._box_drag_start_w, self._box_drag_cur_w).normalized()
        elif self.prompt_box is not None and self.base_rgb is not None:
            bx0, by0, bx1, by1 = self.prompt_box
            box_rect = QtCore.QRectF(px + bx0 * z, py + by0 * z, (bx1 - bx0) * z, (by1 - by0) * z)

        if box_rect is not None and box_rect.width() > 2 and box_rect.height() > 2:
            box_pen = QtGui.QPen(QtGui.QColor(70, 235, 255, 230), 1.6, QtCore.Qt.DashLine)
            painter.setPen(box_pen)
            painter.setBrush(QtGui.QColor(70, 235, 255, 24))
            painter.drawRect(box_rect)

        # Interactive + / - prompt pins
        if self.prompt_points and self.base_rgb is not None:
            for (ix, iy), lbl in zip(self.prompt_points, self.prompt_labels):
                sx = px + float(ix) * z
                sy = py + float(iy) * z
                fill_c = QtGui.QColor(46, 215, 115) if int(lbl) > 0 else QtGui.QColor(235, 65, 65)
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 240), 1.8))
                painter.setBrush(fill_c)
                painter.drawEllipse(QtCore.QPointF(sx, sy), 7.5, 7.5)
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 1.8))
                painter.drawLine(QtCore.QPointF(sx - 3.5, sy), QtCore.QPointF(sx + 3.5, sy))
                if int(lbl) > 0:
                    painter.drawLine(QtCore.QPointF(sx, sy - 3.5), QtCore.QPointF(sx, sy + 3.5))

        # Cursor feedback: precision crosshair in Smart Select mode, brush circle in Paint/Erase mode
        if self._hover_img_pt is not None and self.base_rgb is not None:
            hx = px + self._hover_img_pt[0] * z
            hy = py + self._hover_img_pt[1] * z
            if self.tool_mode == "smart":
                painter.setPen(QtGui.QPen(QtGui.QColor(80, 245, 220, 220), 1.2))
                painter.drawLine(QtCore.QPointF(hx - 10, hy), QtCore.QPointF(hx + 10, hy))
                painter.drawLine(QtCore.QPointF(hx, hy - 10), QtCore.QPointF(hx, hy + 10))
            else:
                rr = self.brush_radius * z
                is_er = (self.tool_mode == "erase") or self.eraser_mode
                ring_color = QtGui.QColor(110, 220, 255, 220) if is_er else QtGui.QColor(255, 95, 95, 230)
                painter.setPen(QtGui.QPen(ring_color, 1.5))
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.drawEllipse(QtCore.QPointF(hx, hy), rr, rr)

        painter.end()


class MaskPainterDialog(QtWidgets.QDialog):
    """Interactive 2D Occlusion Mask Painter, SynthEyes-style Smart Select (AI), & Playback Viewer."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Maya GeoTracker v1.0.0 — Interactive 2D Mask Painter & Smart Select (AI)")
        self.resize(1120, 780)
        self.setWindowFlags(self.windowFlags() ^ QtCore.Qt.WindowContextHelpButtonHint)

        self.state = state_mod.GeoTrackerState.instance()
        self._dirty: bool = False
        self._cancel_roto: bool = False
        self._current_img_size: Tuple[int, int] = (1920, 1080)
        self._current_bgr: Optional[np.ndarray] = None
        self._current_img_path: str = ""
        self._committed_base_mask: Optional[np.ndarray] = None
        self._last_raw_smart_mask: Optional[np.ndarray] = None
        self._smart_session_active: bool = False
        self._is_playing: bool = False
        self._mask_dir: str = get_default_mask_dir(self.state.camera_transform)

        self._play_timer = QtCore.QTimer(self)
        self._play_timer.timeout.connect(self._on_play_tick)

        self._build_ui()
        self.canvas.feather_px = int(getattr(self.state, "mask_2d_feather_px", 0) or 0)
        self._connect_signals()
        self._sync_timeline_bounds()
        self._refresh_mask_keys_bar()
        self._set_tool_mode("smart")
        self._load_frame(self.state.current_frame(), fit_view=True)

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setSpacing(6)
        root.setContentsMargins(8, 8, 8, 8)

        # Row 1: Sequence Mode + Interactive Tools (Smart Select AI / Paint / Erase) + Expand + View
        top_row = QtWidgets.QHBoxLayout()
        self.mode_static_rb = QtWidgets.QRadioButton("Static")
        self.mode_seq_rb = QtWidgets.QRadioButton("Per-Frame")
        is_seq = bool(self.state.mask_2d_sequence_mode)
        self.mode_seq_rb.setChecked(is_seq)
        self.mode_static_rb.setChecked(not is_seq)
        top_row.addWidget(self.mode_static_rb)
        top_row.addWidget(self.mode_seq_rb)

        top_row.addSpacing(8)
        self.smart_btn = QtWidgets.QPushButton("Smart Select (AI)")
        self.smart_btn.setIcon(icons.get_icon("wand"))
        self.smart_btn.setCheckable(True)
        self.smart_btn.setChecked(True)
        self.smart_btn.setToolTip(
            "SynthEyes-style AI Select (1): LMB Click (+Include), RMB Click (-Exclude), or LMB Drag (Box)"
        )
        self.paint_btn = QtWidgets.QPushButton("Paint")
        self.paint_btn.setIcon(icons.get_icon("brush"))
        self.paint_btn.setCheckable(True)
        self.paint_btn.setToolTip("Manual Paint Brush (2)")
        self.erase_btn = QtWidgets.QPushButton("Erase")
        self.erase_btn.setIcon(icons.get_icon("eraser"))
        self.erase_btn.setCheckable(True)
        self.erase_btn.setToolTip("Manual Eraser Brush (3)")
        top_row.addWidget(self.smart_btn)
        top_row.addWidget(self.paint_btn)
        top_row.addWidget(self.erase_btn)

        top_row.addSpacing(6)
        top_row.addWidget(QtWidgets.QLabel("Brush:"))
        self.brush_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.brush_slider.setRange(2, 200)
        self.brush_slider.setValue(28)
        self.brush_slider.setFixedWidth(85)
        self.brush_lbl = QtWidgets.QLabel("28px")
        self.brush_lbl.setFixedWidth(36)
        top_row.addWidget(self.brush_slider)
        top_row.addWidget(self.brush_lbl)

        top_row.addWidget(QtWidgets.QLabel("Expand:"))
        self.expand_spin = QtWidgets.QSpinBox()
        self.expand_spin.setRange(0, 30)
        self.expand_spin.setValue(4)
        self.expand_spin.setSuffix("px")
        self.expand_spin.setFixedWidth(58)
        self.expand_spin.setToolTip("Grow Smart Select & Auto-Track AI mask edges outward by N pixels")
        top_row.addWidget(self.expand_spin)

        top_row.addWidget(QtWidgets.QLabel("Feather:"))
        self.feather_spin = QtWidgets.QSpinBox()
        self.feather_spin.setRange(0, 30)
        self.feather_spin.setValue(int(getattr(self.state, "mask_2d_feather_px", 0) or 0))
        self.feather_spin.setSuffix("px")
        self.feather_spin.setFixedWidth(58)
        self.feather_spin.setToolTip("Soft Gaussian edge feathering (px) for exported Nuke/AE alpha mattes")
        top_row.addWidget(self.feather_spin)

        top_row.addWidget(QtWidgets.QLabel("Opacity:"))
        self.opacity_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.opacity_slider.setRange(10, 90)
        self.opacity_slider.setValue(50)
        self.opacity_slider.setFixedWidth(70)
        top_row.addWidget(self.opacity_slider)

        self.show_wire_cb = QtWidgets.QCheckBox("Wire")
        self.show_wire_cb.setChecked(True)
        self.fit_btn = QtWidgets.QPushButton("Fit")
        self.fit_btn.setIcon(icons.get_icon("fit"))
        self.fit_btn.setToolTip("Auto-Fit View (F or MMB Double-Click) — auto-fits on open & resize")
        top_row.addWidget(self.show_wire_cb)
        top_row.addWidget(self.fit_btn)
        top_row.addStretch()
        root.addLayout(top_row)

        # Row 2: Prompt & Mask Ops + Quick Copy / Flow
        ops_row = QtWidgets.QHBoxLayout()
        self.undo_btn = QtWidgets.QPushButton("Undo")
        self.undo_btn.setIcon(icons.get_icon("undo"))
        self.reset_pts_btn = QtWidgets.QPushButton("Reset Pts")
        self.reset_pts_btn.setIcon(icons.get_icon("reset"))
        self.reset_pts_btn.setToolTip("Clear active + / - points & box")
        self.add_obj_btn = QtWidgets.QPushButton("Add Object")
        self.add_obj_btn.setIcon(icons.get_icon("add_obj"))
        self.add_obj_btn.setStyleSheet("background-color: #245c4c; color: white; font-weight: bold;")
        self.add_obj_btn.setToolTip("Bake current AI selection into mask so you can Smart-Select another object")
        self.dilate_btn = QtWidgets.QPushButton("Dilate +4px")
        self.dilate_btn.setIcon(icons.get_icon("dilate"))
        self.invert_btn = QtWidgets.QPushButton("Invert")
        self.invert_btn.setIcon(icons.get_icon("invert"))
        self.clear_btn = QtWidgets.QPushButton("Clear")
        self.clear_btn.setIcon(icons.get_icon("trash"))

        ops_row.addWidget(self.undo_btn)
        ops_row.addWidget(self.reset_pts_btn)
        ops_row.addWidget(self.add_obj_btn)
        ops_row.addSpacing(8)
        ops_row.addWidget(self.dilate_btn)
        ops_row.addWidget(self.invert_btn)
        ops_row.addWidget(self.clear_btn)

        ops_row.addSpacing(12)
        self.copy_prev_btn = QtWidgets.QPushButton("Copy Prev")
        self.copy_prev_btn.setIcon(icons.get_icon("copy"))
        self.warp_next_btn = QtWidgets.QPushButton("Warp Flow -> Next")
        self.warp_next_btn.setIcon(icons.get_icon("flow"))
        self.warp_next_btn.setStyleSheet("background-color: #2f5d80; color: white; font-weight: bold;")
        self.autosave_cb = QtWidgets.QCheckBox("Auto-Save on Step")
        self.autosave_cb.setChecked(True)
        ops_row.addWidget(self.copy_prev_btn)
        ops_row.addWidget(self.warp_next_btn)
        ops_row.addWidget(self.autosave_cb)
        ops_row.addStretch()
        root.addLayout(ops_row)

        # Row 3: 3-Mode Auto-Roto & AI Mask Tracking
        roto_row = QtWidgets.QHBoxLayout()
        roto_row.addWidget(QtWidgets.QLabel("Auto-Roto:"))
        self.roto_mode_combo = QtWidgets.QComboBox()
        for label, key in auto_roto.ROTO_MODES:
            self.roto_mode_combo.addItem(label, key)
        roto_row.addWidget(self.roto_mode_combo)

        self.roto_frame_btn = QtWidgets.QPushButton("Auto-Roto Frame")
        self.roto_frame_btn.setIcon(icons.get_icon("sparkle"))
        self.roto_frame_btn.setToolTip("Detect occlusion mask automatically on current frame (Ctrl+Z to undo)")
        self.roto_all_btn = QtWidgets.QPushButton("Auto-Roto All")
        self.roto_all_btn.setIcon(icons.get_icon("sparkle"))
        self.roto_all_btn.setStyleSheet("background-color: #1f7a6e; color: white; font-weight: bold;")
        self.roto_all_btn.setToolTip("Automatically generate per-frame masks across the timeline using the selected mode")

        roto_row.addSpacing(8)
        self.track_back_btn = QtWidgets.QPushButton("Track Back")
        self.track_back_btn.setIcon(icons.get_icon("track_back"))
        self.track_back_btn.setStyleSheet("background-color: #4b3d7a; color: white; font-weight: bold;")
        self.track_back_btn.setToolTip("Track current mask backward to Start Frame with live preview (Optical Flow + MobileSAM)")
        self.track_fwd_btn = QtWidgets.QPushButton("Track Fwd")
        self.track_fwd_btn.setIcon(icons.get_icon("track_fwd"))
        self.track_fwd_btn.setStyleSheet("background-color: #5c4396; color: white; font-weight: bold;")
        self.track_fwd_btn.setToolTip("Track current mask forward to End Frame with live preview (Optical Flow + MobileSAM)")
        self.track_mask_all_btn = QtWidgets.QPushButton("Track All")
        self.track_mask_all_btn.setIcon(icons.get_icon("track_all"))
        self.track_mask_all_btn.setStyleSheet("background-color: #3f3566; color: white; font-weight: bold;")
        self.track_mask_all_btn.setToolTip("Track current mask both forward & backward across the timeline")
        self.roto_stop_btn = QtWidgets.QPushButton("Stop")
        self.roto_stop_btn.setIcon(icons.get_icon("stop"))
        self.roto_stop_btn.setEnabled(False)

        self.sam_status_lbl = QtWidgets.QLabel("")
        sam_ok, sam_msg = auto_roto.is_sam_available()
        if sam_ok:
            self.sam_status_lbl.setText("AI Engine: MobileSAM Ready")
            self.sam_status_lbl.setStyleSheet("color: #6fe3b5; font-weight: bold; font-size: 11px;")
        else:
            self.sam_status_lbl.setText("GrabCut Mode (run drag_drop_install.py for AI)")
            self.sam_status_lbl.setStyleSheet("color: #e6b86a; font-size: 11px;")
            self.sam_status_lbl.setToolTip(sam_msg)

        roto_row.addWidget(self.roto_frame_btn)
        roto_row.addWidget(self.roto_all_btn)
        roto_row.addWidget(self.track_back_btn)
        roto_row.addWidget(self.track_fwd_btn)
        roto_row.addWidget(self.track_mask_all_btn)
        roto_row.addWidget(self.roto_stop_btn)
        roto_row.addStretch()
        roto_row.addWidget(self.sam_status_lbl)
        root.addLayout(roto_row)

        self.roto_progress = QtWidgets.QProgressBar()
        self.roto_progress.setVisible(False)
        self.roto_progress.setMaximumHeight(12)
        root.addWidget(self.roto_progress)

        # Row 3b: Mask Keyframes Bar & Refine Mask Keys
        keys_row = QtWidgets.QHBoxLayout()
        keys_row.setSpacing(5)
        keys_row.addWidget(QtWidgets.QLabel("Mask Keys:"))
        self.mark_key_btn = QtWidgets.QPushButton("Mark Key")
        self.mark_key_btn.setIcon(icons.get_icon("pin"))
        self.mark_key_btn.setToolTip("Save current frame mask and mark it as a Mask Keyframe")
        self.del_key_btn = QtWidgets.QPushButton("Del Key")
        self.del_key_btn.setToolTip("Remove current frame from Mask Keyframes")

        self.mask_keys_scroll = QtWidgets.QScrollArea()
        self.mask_keys_scroll.setWidgetResizable(True)
        self.mask_keys_scroll.setFixedHeight(28)
        self.mask_keys_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.mask_keys_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.mask_keys_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.mask_keys_container = QtWidgets.QWidget()
        self.mask_keys_layout = QtWidgets.QHBoxLayout(self.mask_keys_container)
        self.mask_keys_layout.setContentsMargins(0, 0, 0, 0)
        self.mask_keys_layout.setSpacing(4)
        self.mask_keys_scroll.setWidget(self.mask_keys_container)

        self.refine_mask_keys_btn = QtWidgets.QPushButton("Refine Mask Keys")
        self.refine_mask_keys_btn.setIcon(icons.get_icon("refine"))
        self.refine_mask_keys_btn.setStyleSheet("background-color: #1f5c8a; color: white; font-weight: bold;")
        self.refine_mask_keys_btn.setToolTip(
            "Bidirectional Forward+Backward SDF + MobileSAM AI interpolation between all consecutive Mask Keyframes"
        )

        keys_row.addWidget(self.mark_key_btn)
        keys_row.addWidget(self.del_key_btn)
        keys_row.addWidget(self.mask_keys_scroll, 1)
        keys_row.addWidget(self.refine_mask_keys_btn)
        root.addLayout(keys_row)

        # Canvas
        self.canvas = MaskPaintCanvas(self)
        root.addWidget(self.canvas, 1)

        # Row 4: Playback Transport & Timeline Scrubber Bar
        play_row = QtWidgets.QHBoxLayout()
        self.first_btn = QtWidgets.QPushButton("")
        self.first_btn.setIcon(icons.get_icon("first"))
        self.first_btn.setToolTip("Jump to First Frame")
        self.prev_btn = QtWidgets.QPushButton("")
        self.prev_btn.setIcon(icons.get_icon("prev"))
        self.prev_btn.setToolTip("Previous Frame (Left Arrow)")
        self.play_btn = QtWidgets.QPushButton("Play")
        self.play_btn.setIcon(icons.get_icon("play"))
        self.play_btn.setCheckable(True)
        self.play_btn.setStyleSheet("background-color: #2f6b47; color: white; font-weight: bold; min-width: 78px;")
        self.play_btn.setToolTip("Play / Pause mask sequence preview (Space)")
        self.next_btn = QtWidgets.QPushButton("")
        self.next_btn.setIcon(icons.get_icon("next"))
        self.next_btn.setToolTip("Next Frame (Right Arrow)")
        self.last_btn = QtWidgets.QPushButton("")
        self.last_btn.setIcon(icons.get_icon("last"))
        self.last_btn.setToolTip("Jump to Last Frame")
        for b in (self.first_btn, self.prev_btn, self.play_btn, self.next_btn, self.last_btn):
            b.setFocusPolicy(QtCore.Qt.NoFocus)
            if b is not self.play_btn:
                b.setFixedWidth(30)

        self.timeline_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.timeline_slider.setFocusPolicy(QtCore.Qt.NoFocus)
        self.frame_spin = QtWidgets.QSpinBox()
        self.frame_spin.setRange(-100000, 100000)
        self.frame_spin.setValue(self.state.current_frame())
        self.range_lbl = QtWidgets.QLabel("/ 0..0")
        self.range_lbl.setStyleSheet("color: #aaaaaa;")
        self.loop_cb = QtWidgets.QCheckBox("Loop")
        self.loop_cb.setChecked(True)
        self.loop_cb.setFocusPolicy(QtCore.Qt.NoFocus)
        self.mask_badge_lbl = QtWidgets.QLabel("EMPTY")
        self.mask_badge_lbl.setFixedWidth(68)
        self.mask_badge_lbl.setAlignment(QtCore.Qt.AlignCenter)

        play_row.addWidget(self.first_btn)
        play_row.addWidget(self.prev_btn)
        play_row.addWidget(self.play_btn)
        play_row.addWidget(self.next_btn)
        play_row.addWidget(self.last_btn)
        play_row.addWidget(self.timeline_slider, 1)
        play_row.addWidget(self.frame_spin)
        play_row.addWidget(self.range_lbl)
        play_row.addWidget(self.loop_cb)
        play_row.addWidget(self.mask_badge_lbl)
        root.addLayout(play_row)

        # Bottom bar
        bot_row = QtWidgets.QHBoxLayout()
        self.info_lbl = QtWidgets.QLabel("")
        self.info_lbl.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        self.save_apply_btn = QtWidgets.QPushButton("Save & Apply to GeoTracker")
        self.save_apply_btn.setIcon(icons.get_icon("save"))
        self.save_apply_btn.setStyleSheet("background-color: #2d5a3c; color: white; font-weight: bold; padding: 6px 14px;")
        self.close_btn = QtWidgets.QPushButton("Close")
        self.close_btn.setIcon(icons.get_icon("close"))
        bot_row.addWidget(self.info_lbl, 1)
        bot_row.addWidget(self.save_apply_btn)
        bot_row.addWidget(self.close_btn)
        root.addLayout(bot_row)

    def _connect_signals(self) -> None:
        self.smart_btn.clicked.connect(lambda: self._set_tool_mode("smart"))
        self.paint_btn.clicked.connect(lambda: self._set_tool_mode("paint"))
        self.erase_btn.clicked.connect(lambda: self._set_tool_mode("erase"))

        self.brush_slider.valueChanged.connect(self._on_brush_changed)
        self.expand_spin.valueChanged.connect(self._on_expand_changed)
        self.feather_spin.valueChanged.connect(self._on_feather_changed)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        self.show_wire_cb.toggled.connect(self._on_toggle_wire)
        self.fit_btn.clicked.connect(self.canvas.reset_auto_fit)

        self.undo_btn.clicked.connect(self._on_undo)
        self.reset_pts_btn.clicked.connect(self._on_reset_prompts)
        self.add_obj_btn.clicked.connect(self._on_add_object)
        self.dilate_btn.clicked.connect(self._on_dilate)
        self.invert_btn.clicked.connect(self._on_invert)
        self.clear_btn.clicked.connect(self._on_clear)

        self.first_btn.clicked.connect(self._on_first_frame)
        self.prev_btn.clicked.connect(lambda: self._step_frame(-1))
        self.play_btn.clicked.connect(self._toggle_playback)
        self.next_btn.clicked.connect(lambda: self._step_frame(1))
        self.last_btn.clicked.connect(self._on_last_frame)
        self.timeline_slider.sliderPressed.connect(self._stop_playback)
        self.timeline_slider.valueChanged.connect(self._on_slider_frame_changed)
        self.frame_spin.valueChanged.connect(self._on_spin_frame_changed)

        self.copy_prev_btn.clicked.connect(self._on_copy_prev)
        self.warp_next_btn.clicked.connect(self._on_warp_next)

        self.roto_frame_btn.clicked.connect(self._on_auto_roto_frame)
        self.roto_all_btn.clicked.connect(self._on_auto_roto_all)
        self.track_back_btn.clicked.connect(lambda: self._on_track_mask("backward"))
        self.track_fwd_btn.clicked.connect(lambda: self._on_track_mask("forward"))
        self.track_mask_all_btn.clicked.connect(lambda: self._on_track_mask("both"))
        self.roto_stop_btn.clicked.connect(self._on_roto_stop)
        self.mark_key_btn.clicked.connect(self._on_mark_mask_key)
        self.del_key_btn.clicked.connect(self._on_del_mask_key)
        self.refine_mask_keys_btn.clicked.connect(self._on_refine_mask_keys)

        self.canvas.maskChanged.connect(self._mark_dirty)
        self.canvas.smartPromptChanged.connect(self._on_smart_prompt_changed)
        self.save_apply_btn.clicked.connect(self._on_save_and_apply)
        self.close_btn.clicked.connect(self.close)

        self._space_shortcut = QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Space), self)
        self._space_shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        self._space_shortcut.activated.connect(self._toggle_playback)

    def _set_tool_mode(self, mode: str) -> None:
        self.canvas.tool_mode = mode
        self.canvas.eraser_mode = mode == "erase"
        self.smart_btn.setChecked(mode == "smart")
        self.paint_btn.setChecked(mode == "paint")
        self.erase_btn.setChecked(mode == "erase")

        if mode == "smart":
            self.smart_btn.setStyleSheet("background-color: #1f6e7a; color: white; font-weight: bold;")
            self.paint_btn.setStyleSheet("")
            self.erase_btn.setStyleSheet("")
            self.info_lbl.setText(
                "Smart Select: LMB Click (+Include) | RMB Click (-Exclude) | LMB Drag (Box) | Space: Play/Pause | MMB: Pan | Wheel: Zoom"
            )
        else:
            self.smart_btn.setStyleSheet("")
            if mode == "paint":
                self.paint_btn.setStyleSheet("background-color: #7a2c2c; color: white; font-weight: bold;")
                self.erase_btn.setStyleSheet("")
            else:
                self.paint_btn.setStyleSheet("")
                self.erase_btn.setStyleSheet("background-color: #2f5d80; color: white; font-weight: bold;")
            self.info_lbl.setText(
                "Brush: LMB Paint (Red = Ignored) | RMB Erase | Space: Play/Pause | MMB Pan | Wheel Zoom | Ctrl+Wheel or [ ]: Size"
            )
        self.canvas.update()

    def _update_mask_badge(self) -> None:
        has_mask = self.canvas.mask_u8 is not None and bool(np.any(self.canvas.mask_u8 > 127))
        if has_mask:
            self.mask_badge_lbl.setText("MASKED")
            self.mask_badge_lbl.setStyleSheet(
                "background-color: #2b6642; color: #d8ffe4; font-weight: bold; font-size: 10px; border-radius: 3px; padding: 2px;"
            )
        else:
            self.mask_badge_lbl.setText("EMPTY")
            self.mask_badge_lbl.setStyleSheet(
                "background-color: #363638; color: #8c8c8e; font-size: 10px; border-radius: 3px; padding: 2px;"
            )

    def _mark_dirty(self) -> None:
        self._dirty = True
        self.brush_slider.blockSignals(True)
        self.brush_slider.setValue(self.canvas.brush_radius)
        self.brush_slider.blockSignals(False)
        self.brush_lbl.setText(f"{self.canvas.brush_radius}px")
        self._update_mask_badge()

    def _on_brush_changed(self, val: int) -> None:
        self.canvas.brush_radius = int(val)
        self.brush_lbl.setText(f"{val}px")
        self.canvas.update()

    def _on_expand_changed(self, _val: int) -> None:
        if self.canvas.tool_mode == "smart" and (self.canvas.prompt_points or self.canvas.prompt_box is not None):
            self._run_smart_select()

    def _on_feather_changed(self, val: int) -> None:
        fpx = max(0, min(30, int(val)))
        self.canvas.feather_px = fpx
        self.state.mask_2d_feather_px = fpx
        self.state.save_to_scene()
        self.canvas._rebuild_composite()
        self.canvas.update()
        self._dirty = True
        self.info_lbl.setText(
            f"Edge Feather set to {fpx}px (applied on Save/Track/Auto-Roto/Refine; tracking remains sharp)."
        )

    def _refresh_mask_keys_bar(self) -> None:
        while self.mask_keys_layout.count():
            child = self.mask_keys_layout.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()
        keys = sorted({int(f) for f in getattr(self.state, "mask_2d_keyframes", [])})
        cur_f = int(self.frame_spin.value()) if hasattr(self, "frame_spin") else self.state.current_frame()
        if keys:
            for kf in keys:
                btn = QtWidgets.QPushButton(f"F{kf}")
                btn.setFixedHeight(22)
                btn.setMinimumWidth(36)
                btn.setFocusPolicy(QtCore.Qt.NoFocus)
                if kf == cur_f:
                    btn.setStyleSheet("background-color: #d4a017; color: #111111; font-weight: bold; padding: 0 6px;")
                else:
                    btn.setStyleSheet("background-color: #2e6b3e; color: white; padding: 0 6px;")
                btn.clicked.connect(lambda _=False, f_num=kf: self._switch_to_frame(f_num))
                self.mask_keys_layout.addWidget(btn)
            self.mask_keys_layout.addStretch()
        else:
            lbl = QtWidgets.QLabel("None (click 'Mark Key' on 2+ frames to enable Refine Mask Keys)")
            lbl.setStyleSheet("color: #888888; font-size: 11px;")
            self.mask_keys_layout.addWidget(lbl)
            self.mask_keys_layout.addStretch()

    def _on_mark_mask_key(self) -> None:
        self._stop_playback()
        cur_f = int(self.frame_spin.value())
        if self.canvas.mask_u8 is not None:
            self.mode_seq_rb.setChecked(True)
            self._save_current_mask(apply_to_state=True)
        keys = set(getattr(self.state, "mask_2d_keyframes", []))
        keys.add(cur_f)
        self.state.mask_2d_keyframes = sorted(keys)
        self.state.save_to_scene()
        self._refresh_mask_keys_bar()
        self.info_lbl.setText(f"Marked F{cur_f} as Mask Keyframe ({len(keys)} total).")

    def _on_del_mask_key(self) -> None:
        self._stop_playback()
        cur_f = int(self.frame_spin.value())
        keys = [int(f) for f in getattr(self.state, "mask_2d_keyframes", []) if int(f) != cur_f]
        self.state.mask_2d_keyframes = keys
        self.state.save_to_scene()
        self._refresh_mask_keys_bar()
        self.info_lbl.setText(f"Removed F{cur_f} from Mask Keyframes ({len(keys)} remaining).")

    def _on_opacity_changed(self, val: int) -> None:
        self.canvas.overlay_opacity = float(val) / 100.0
        self.canvas._rebuild_composite()
        self.canvas.update()

    def _on_toggle_wire(self, checked: bool) -> None:
        self.canvas.show_wireframe = bool(checked)
        self.canvas.update()

    def _on_undo(self) -> None:
        self._stop_playback()
        if self.canvas.undo():
            self._smart_session_active = bool(self.canvas.prompt_points or self.canvas.prompt_box is not None)
            self._last_raw_smart_mask = None
            if not self._smart_session_active and self.canvas.mask_u8 is not None:
                self._committed_base_mask = self.canvas.mask_u8.copy()
            self._update_mask_badge()

    def _on_reset_prompts(self) -> None:
        self._stop_playback()
        if not self.canvas.prompt_points and self.canvas.prompt_box is None:
            return
        self.canvas.clear_prompts(push_undo=True)
        if self._smart_session_active and self._committed_base_mask is not None:
            self.canvas.set_mask(self._committed_base_mask.copy(), push_undo=False)
        self._last_raw_smart_mask = None
        self._smart_session_active = False
        self.info_lbl.setText("Cleared active Smart Select points.")

    def _on_add_object(self) -> None:
        self._stop_playback()
        if self.canvas.mask_u8 is not None:
            self._committed_base_mask = self.canvas.mask_u8.copy()
        self._last_raw_smart_mask = None
        self._smart_session_active = False
        self.canvas.clear_prompts(push_undo=False)
        self.info_lbl.setText("Object baked into mask! Click or drag a box to select the next object.")

    def _on_smart_prompt_changed(self) -> None:
        self._stop_playback()
        self._run_smart_select()

    def _run_smart_select(self) -> None:
        if self._current_bgr is None:
            self.info_lbl.setText("Load footage on active camera first.")
            return
        if not self._smart_session_active and self.canvas.mask_u8 is not None:
            self._committed_base_mask = self.canvas.mask_u8.copy()
            self._smart_session_active = True

        self.info_lbl.setText("Smart Select: segmenting object...")
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            ok, obj_mask, raw_obj_mask, engine_msg = auto_roto.smart_select_object(
                self._current_bgr,
                points_xy=self.canvas.prompt_points,
                point_labels=self.canvas.prompt_labels,
                box_xyxy=self.canvas.prompt_box,
                dilate_px=int(self.expand_spin.value()),
                cache_key=self._current_img_path,
                return_raw=True,
            )
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

        if not ok:
            self.info_lbl.setText(engine_msg)
            return

        if self._committed_base_mask is not None and self._committed_base_mask.shape == obj_mask.shape:
            merged = np.where((self._committed_base_mask > 127) | (obj_mask > 127), 255, 0).astype(np.uint8)
            self._last_raw_smart_mask = np.where(
                (self._committed_base_mask > 127) | (raw_obj_mask > 127), 255, 0
            ).astype(np.uint8)
        else:
            merged = obj_mask
            self._last_raw_smart_mask = raw_obj_mask
        self.canvas.set_mask(merged, push_undo=False)
        n_pts = len(self.canvas.prompt_points)
        has_box = self.canvas.prompt_box is not None
        self.info_lbl.setText(
            f"{engine_msg} ({n_pts} pt{'s' if n_pts != 1 else ''}{', box' if has_box else ''}) — click '+/-' to refine, '+ Add Object', or 'Track Fwd >>'."
        )

    def _on_dilate(self) -> None:
        self._stop_playback()
        if self.canvas.mask_u8 is None:
            return
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        dilated = cv2.dilate(self.canvas.mask_u8, k)
        self.canvas.set_mask(dilated)
        self._committed_base_mask = dilated.copy()
        self._last_raw_smart_mask = None
        self._smart_session_active = False

    def _on_invert(self) -> None:
        self._stop_playback()
        if self.canvas.mask_u8 is None:
            return
        inv = np.where(self.canvas.mask_u8 > 127, 0, 255).astype(np.uint8)
        self.canvas.set_mask(inv)
        self._committed_base_mask = inv.copy()
        self._last_raw_smart_mask = None
        self._smart_session_active = False

    def _on_clear(self) -> None:
        self._stop_playback()
        if self.canvas.mask_u8 is None:
            return
        zeros = np.zeros_like(self.canvas.mask_u8)
        self.canvas.set_mask(zeros)
        self.canvas.clear_prompts(push_undo=False)
        self._committed_base_mask = zeros.copy()
        self._last_raw_smart_mask = None
        self._smart_session_active = False

    def _current_target_mask_path(self, frame: int) -> str:
        per_frame = self.mode_seq_rb.isChecked()
        if self.state.mask_2d_path:
            existing_dir = os.path.dirname(self.state.mask_2d_path)
            if existing_dir and os.path.isdir(existing_dir):
                self._mask_dir = existing_dir
        return get_mask_file_path(self._mask_dir, frame, per_frame=per_frame)

    def _save_current_mask(self, apply_to_state: bool = False) -> Optional[str]:
        if self.canvas.mask_u8 is None:
            return None
        cur_f = int(self.frame_spin.value())
        per_frame = self.mode_seq_rb.isChecked()
        feather_px = int(self.feather_spin.value())
        out_path = self._current_target_mask_path(cur_f)
        if not save_painted_mask(self.canvas.mask_u8, out_path, feather_px=feather_px):
            return None
        self._dirty = False

        if apply_to_state:
            self.state.mask_2d_path = out_path
            self.state.mask_2d_sequence_mode = per_frame
            self.state.mask_2d_invert = False
            self.state.save_to_scene()
            mode_str = "Per-Frame Sequence" if per_frame else "Static"
            self.state.last_status = f"Saved 2D Mask ({mode_str}) -> {os.path.basename(out_path)}"
            self.state.notify()
        return out_path

    def _load_frame(self, frame: int, fit_view: bool = False) -> None:
        cam = self.state.camera_transform
        img_plane = tracker.get_camera_image_plane(cam) if cam else None
        img_path = tracker.resolve_image_path_for_frame(img_plane, frame) if img_plane else None

        self._current_img_path = img_path or ""
        if img_path and os.path.isfile(img_path):
            bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        else:
            bgr = None

        self._current_bgr = bgr
        if bgr is None:
            rgb = np.full((720, 1280, 3), 38, dtype=np.uint8)
            cv2.putText(
                rgb,
                f"No footage image found for Frame {frame}",
                (310, 360),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (180, 180, 180),
                2,
            )
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        ih, iw = rgb.shape[:2]
        self._current_img_size = (iw, ih)

        mask_u8 = None
        per_frame = self.mode_seq_rb.isChecked()
        target_path = self._current_target_mask_path(frame)
        if os.path.isfile(target_path):
            mask_u8 = tracker.load_2d_occlusion_mask(
                target_path, frame, iw, ih, invert=False, strict_sequence=True
            )
        elif self.state.mask_2d_path:
            mask_u8 = tracker.load_2d_occlusion_mask(
                self.state.mask_2d_path,
                frame,
                iw,
                ih,
                invert=self.state.mask_2d_invert,
                strict_sequence=per_frame,
            )
        if mask_u8 is None:
            mask_u8 = np.zeros((ih, iw), dtype=np.uint8)

        self._committed_base_mask = mask_u8.copy()
        self._last_raw_smart_mask = None
        self._smart_session_active = False

        wire_edges = (
            project_mesh_wireframe_edges(self.state.mesh_transform, cam, iw, ih)
            if self.show_wire_cb.isChecked()
            else np.empty((0, 2, 2), dtype=np.float32)
        )
        self.canvas.set_frame_data(rgb, mask_u8, wire_edges=wire_edges, fit_view=fit_view, clear_prompts=True)
        self._dirty = False
        self._update_mask_badge()
        self._refresh_mask_keys_bar()

    def _get_timeline_range(self) -> Tuple[int, int]:
        try:
            f0 = int(round(cmds.playbackOptions(q=True, minTime=True)))
            f1 = int(round(cmds.playbackOptions(q=True, maxTime=True)))
            return min(f0, f1), max(f0, f1)
        except Exception:
            cur_f = int(self.frame_spin.value())
            return cur_f, cur_f

    def _get_scene_fps(self) -> float:
        fps_map = {
            "game": 15.0,
            "film": 24.0,
            "pal": 25.0,
            "ntsc": 30.0,
            "show": 48.0,
            "palf": 50.0,
            "ntscf": 60.0,
        }
        try:
            unit = cmds.currentUnit(q=True, time=True)
            if unit in fps_map:
                return fps_map[unit]
            if unit.endswith("fps"):
                return max(1.0, float(unit[:-3]))
        except Exception:
            pass
        return 24.0

    def _sync_timeline_bounds(self) -> None:
        f0, f1 = self._get_timeline_range()
        cur_f = int(self.frame_spin.value())
        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setRange(f0, max(f0, f1))
        self.timeline_slider.setValue(int(np.clip(cur_f, f0, max(f0, f1))))
        self.timeline_slider.blockSignals(False)
        self.range_lbl.setText(f"[{f0}..{f1}]")

    def _switch_to_frame(self, new_frame: int, sync_maya: bool = True) -> None:
        if (not self._is_playing) and self._dirty and self.autosave_cb.isChecked():
            self._save_current_mask(apply_to_state=True)
        new_f = int(new_frame)
        if sync_maya:
            cmds.currentTime(new_f, edit=True)
        self.frame_spin.blockSignals(True)
        self.frame_spin.setValue(new_f)
        self.frame_spin.blockSignals(False)
        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setValue(int(np.clip(new_f, self.timeline_slider.minimum(), self.timeline_slider.maximum())))
        self.timeline_slider.blockSignals(False)
        self._load_frame(new_f, fit_view=False)

    def _step_frame(self, delta: int) -> None:
        self._stop_playback()
        self._switch_to_frame(int(self.frame_spin.value()) + int(delta))

    def _on_first_frame(self) -> None:
        self._stop_playback()
        f0, _ = self._get_timeline_range()
        self._switch_to_frame(f0)

    def _on_last_frame(self) -> None:
        self._stop_playback()
        _, f1 = self._get_timeline_range()
        self._switch_to_frame(f1)

    def _on_spin_frame_changed(self, val: int) -> None:
        self._stop_playback()
        self._switch_to_frame(int(val))

    def _on_slider_frame_changed(self, val: int) -> None:
        self._stop_playback()
        self._switch_to_frame(int(val))

    def _toggle_playback(self) -> None:
        if self._is_playing:
            self._stop_playback()
        else:
            self._start_playback()

    def _start_playback(self) -> None:
        if self._dirty and self.autosave_cb.isChecked():
            self._save_current_mask(apply_to_state=True)
        self._sync_timeline_bounds()
        f0, f1 = self._get_timeline_range()
        if f1 <= f0:
            self.play_btn.setChecked(False)
            return
        self._is_playing = True
        self.play_btn.setChecked(True)
        self.play_btn.setText("Pause")
        self.play_btn.setIcon(icons.get_icon("pause"))
        self.play_btn.setStyleSheet("background-color: #9b5228; color: white; font-weight: bold; min-width: 78px;")
        interval_ms = max(15, int(round(1000.0 / self._get_scene_fps())))
        self._play_timer.start(interval_ms)

    def _stop_playback(self) -> None:
        was_playing = self._is_playing
        self._play_timer.stop()
        self._is_playing = False
        self.play_btn.setChecked(False)
        self.play_btn.setText("Play")
        self.play_btn.setIcon(icons.get_icon("play"))
        self.play_btn.setStyleSheet("background-color: #2f6b47; color: white; font-weight: bold; min-width: 78px;")
        if was_playing:
            cmds.currentTime(int(self.frame_spin.value()), edit=True)

    def _on_play_tick(self) -> None:
        if not self._is_playing:
            return
        f0, f1 = self._get_timeline_range()
        next_f = int(self.frame_spin.value()) + 1
        if next_f > f1:
            if self.loop_cb.isChecked():
                next_f = f0
            else:
                self._stop_playback()
                return
        self._switch_to_frame(next_f, sync_maya=bool(self.show_wire_cb.isChecked()))

    def _on_copy_prev(self) -> None:
        self._stop_playback()
        cur_f = int(self.frame_spin.value())
        prev_f = cur_f - 1
        iw, ih = self._current_img_size
        prev_path = self._current_target_mask_path(prev_f)
        src_path = prev_path if os.path.isfile(prev_path) else self.state.mask_2d_path
        if not src_path:
            return
        m = tracker.load_2d_occlusion_mask(src_path, prev_f, iw, ih, invert=False, strict_sequence=True)
        if m is not None:
            self.canvas.set_mask(m)
            self._committed_base_mask = m.copy()
            self._smart_session_active = False

    def _on_warp_next(self) -> None:
        self._stop_playback()
        if self.canvas.mask_u8 is None:
            return
        cur_f = int(self.frame_spin.value())
        next_f = cur_f + 1
        self._save_current_mask(apply_to_state=True)

        cam = self.state.camera_transform
        img_plane = tracker.get_camera_image_plane(cam) if cam else None
        if not img_plane:
            return
        p0 = tracker.resolve_image_path_for_frame(img_plane, cur_f)
        p1 = tracker.resolve_image_path_for_frame(img_plane, next_f)
        if not p0 or not p1:
            self.info_lbl.setText(f"Cannot warp: missing image for frame {cur_f} or {next_f}.")
            return
        g0 = cv2.imread(p0, cv2.IMREAD_GRAYSCALE)
        g1 = cv2.imread(p1, cv2.IMREAD_GRAYSCALE)
        if g0 is None or g1 is None:
            return

        warped = warp_mask_optical_flow(g0, g1, self.canvas.mask_u8)
        self._switch_to_frame(next_f)
        self.canvas.set_mask(warped, push_undo=False)
        self._committed_base_mask = warped.copy()
        self._save_current_mask(apply_to_state=True)
        self.info_lbl.setText(f"Warped mask F{cur_f} -> F{next_f} via Optical Flow & saved.")

    def _on_save_and_apply(self) -> None:
        self._stop_playback()
        out_path = self._save_current_mask(apply_to_state=True)
        if out_path:
            self.info_lbl.setText(f"Saved & Applied: {out_path}")

    def _on_roto_stop(self) -> None:
        self._cancel_roto = True

    def _on_auto_roto_frame(self) -> None:
        self._stop_playback()
        if self._current_bgr is None:
            self.info_lbl.setText("Load footage on active camera first.")
            return
        mode = str(self.roto_mode_combo.currentData() or "hands")
        self.info_lbl.setText(f"Running Auto-Roto ({mode})...")
        QtWidgets.QApplication.processEvents()
        ok, mask_u8, msg = auto_roto.roto_frame(mode, self._current_bgr)
        if not ok or mask_u8 is None:
            self.info_lbl.setText(msg)
            return
        self.canvas.clear_prompts(push_undo=False)
        self.canvas.set_mask(mask_u8, push_undo=True)
        self._committed_base_mask = mask_u8.copy()
        self._last_raw_smart_mask = None
        self._smart_session_active = False
        self.info_lbl.setText(msg + " Click 'Save & Apply' (or 'Auto-Track Mask') to use.")

    def _run_roto_batch(self, worker_fn) -> None:
        self._stop_playback()
        self._cancel_roto = False
        self.roto_stop_btn.setEnabled(True)
        self.roto_stop_btn.setStyleSheet("background-color: #9e2b2b; color: white; font-weight: bold;")
        self.roto_progress.setVisible(True)
        self.roto_progress.setValue(0)
        disable_widgets = (
            self.roto_frame_btn,
            self.roto_all_btn,
            self.track_back_btn,
            self.track_fwd_btn,
            self.track_mask_all_btn,
            self.mark_key_btn,
            self.del_key_btn,
            self.refine_mask_keys_btn,
            self.play_btn,
            self.timeline_slider,
        )
        for w in disable_widgets:
            w.setEnabled(False)

        last_frame_seen = [int(self.frame_spin.value())]

        def on_prog(done: int, total: int, msg: str):
            pct = int(round(100.0 * done / max(1, total)))
            self.roto_progress.setValue(pct)
            self.info_lbl.setText(msg)
            QtWidgets.QApplication.processEvents()

        def on_frame(f_num: int, bgr_img: np.ndarray, out_mask_u8: np.ndarray, pts=None, lbls=None):
            last_frame_seen[0] = int(f_num)
            if bgr_img is not None and out_mask_u8 is not None:
                rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
                if pts is not None and lbls is not None:
                    self.canvas.prompt_points = list(pts)
                    self.canvas.prompt_labels = list(lbls)
                    self.canvas.prompt_box = None
                self.canvas.set_frame_data(
                    rgb,
                    out_mask_u8,
                    wire_edges=np.empty((0, 2, 2), dtype=np.float32),
                    fit_view=False,
                    clear_prompts=(pts is None),
                )
            self.frame_spin.blockSignals(True)
            self.frame_spin.setValue(int(f_num))
            self.frame_spin.blockSignals(False)
            self.timeline_slider.blockSignals(True)
            self.timeline_slider.setValue(
                int(np.clip(int(f_num), self.timeline_slider.minimum(), self.timeline_slider.maximum()))
            )
            self.timeline_slider.blockSignals(False)
            self._dirty = False
            self._update_mask_badge()
            QtWidgets.QApplication.processEvents()

        try:
            ok, _cnt, msg = worker_fn(on_prog, lambda: self._cancel_roto, on_frame)
            if ok:
                self.mode_seq_rb.setChecked(True)
                self._dirty = False
                self._switch_to_frame(last_frame_seen[0], sync_maya=True)
            if self._cancel_roto:
                self.info_lbl.setText(f"Stopped at Frame {last_frame_seen[0]} — adjust +/- points or paint, then Track again.")
            else:
                self.info_lbl.setText(msg)
        finally:
            self.roto_stop_btn.setEnabled(False)
            self.roto_stop_btn.setStyleSheet("")
            self.roto_progress.setVisible(False)
            for w in disable_widgets:
                w.setEnabled(True)

    def _on_auto_roto_all(self) -> None:
        f0, f1 = self._get_timeline_range()
        mode = str(self.roto_mode_combo.currentData() or "hands")
        mask_dir = os.path.dirname(self._current_target_mask_path(f0)) or self._mask_dir
        feather_px = int(self.feather_spin.value())
        self._run_roto_batch(
            lambda prog, cancel, on_frame: auto_roto.run_auto_roto_range(
                mode,
                f0,
                f1,
                mask_dir,
                feather_px=feather_px,
                apply_to_state=True,
                progress_cb=prog,
                cancel_cb=cancel,
                frame_cb=on_frame,
            )
        )

    def _on_track_mask(self, direction: str = "both") -> None:
        if self.canvas.mask_u8 is None or not np.any(self.canvas.mask_u8 > 127):
            self.info_lbl.setText("Click or paint a mask on the current frame first.")
            return
        cur_f = int(self.frame_spin.value())
        f0, f1 = self._get_timeline_range()
        mask_dir = os.path.dirname(self._current_target_mask_path(cur_f)) or self._mask_dir
        seed_mask = self.canvas.mask_u8.copy()
        seed_pts = list(self.canvas.prompt_points)
        seed_lbls = list(self.canvas.prompt_labels)
        dilate_px = int(self.expand_spin.value())
        feather_px = int(self.feather_spin.value())
        raw_seed = (
            self._last_raw_smart_mask.copy()
            if (self._last_raw_smart_mask is not None and self._last_raw_smart_mask.shape == seed_mask.shape)
            else None
        )
        self._run_roto_batch(
            lambda prog, cancel, on_frame: auto_roto.propagate_mask_range(
                cur_f,
                seed_mask,
                f0,
                f1,
                mask_dir,
                refine_edge=True,
                apply_to_state=True,
                progress_cb=prog,
                cancel_cb=cancel,
                seed_points=seed_pts,
                seed_labels=seed_lbls,
                dilate_px=dilate_px,
                feather_px=feather_px,
                use_sam=True,
                direction=direction,
                frame_cb=on_frame,
                raw_seed_mask=raw_seed,
            )
        )

    def _on_refine_mask_keys(self) -> None:
        self._stop_playback()
        if self._dirty and self.autosave_cb.isChecked():
            self.mode_seq_rb.setChecked(True)
            self._save_current_mask(apply_to_state=True)
        keys = sorted({int(f) for f in getattr(self.state, "mask_2d_keyframes", [])})
        if len(keys) < 2:
            self.info_lbl.setText("Mark at least 2 Mask Keyframes ('Mark Key' on F1 & another frame) first.")
            return
        mask_dir = os.path.dirname(self._current_target_mask_path(keys[0])) or self._mask_dir
        dilate_px = int(self.expand_spin.value())
        feather_px = int(self.feather_spin.value())
        self._run_roto_batch(
            lambda prog, cancel, on_frame: auto_roto.refine_mask_between_keyframes(
                keys,
                mask_dir,
                dilate_px=dilate_px,
                feather_px=feather_px,
                use_sam=True,
                apply_to_state=True,
                progress_cb=prog,
                cancel_cb=cancel,
                frame_cb=on_frame,
            )
        )

    def _on_track_mask_all(self) -> None:
        self._on_track_mask("both")

    def closeEvent(self, event):
        self._stop_playback()
        if self._dirty and self.autosave_cb.isChecked():
            self._save_current_mask(apply_to_state=True)
        super().closeEvent(event)

    def keyPressEvent(self, event):
        key = event.key()
        if key == QtCore.Qt.Key_Space:
            self._toggle_playback()
            event.accept()
            return
        if key == QtCore.Qt.Key_Escape:
            if self._is_playing:
                self._stop_playback()
            else:
                self._on_reset_prompts()
            event.accept()
            return
        if key == QtCore.Qt.Key_Left:
            self._step_frame(-1)
            event.accept()
            return
        if key == QtCore.Qt.Key_Right:
            self._step_frame(1)
            event.accept()
            return
        if key == QtCore.Qt.Key_F:
            self.canvas.reset_auto_fit()
            event.accept()
            return
        if key == QtCore.Qt.Key_1:
            self._set_tool_mode("smart")
            event.accept()
            return
        if key == QtCore.Qt.Key_2:
            self._set_tool_mode("paint")
            event.accept()
            return
        if key == QtCore.Qt.Key_3:
            self._set_tool_mode("erase")
            event.accept()
            return
        if key == QtCore.Qt.Key_BracketLeft:
            self.brush_slider.setValue(max(2, self.brush_slider.value() - 4))
            event.accept()
            return
        if key == QtCore.Qt.Key_BracketRight:
            self.brush_slider.setValue(min(200, self.brush_slider.value() + 4))
            event.accept()
            return
        if (event.modifiers() & QtCore.Qt.ControlModifier) and key == QtCore.Qt.Key_Z:
            self._on_undo()
            event.accept()
            return
        super().keyPressEvent(event)


def show_mask_painter(parent=None) -> MaskPainterDialog:
    dlg = MaskPainterDialog(parent=parent)
    dlg.show()
    return dlg
