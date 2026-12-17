"""Interactive 2D Occlusion Mask Painter inside Maya (Static or Per-Frame Sequence + Optical Flow Warp)."""

import os
from typing import List, Optional, Tuple

import numpy as np
import cv2

try:
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError:
    from PySide2 import QtCore, QtGui, QtWidgets

import maya.cmds as cmds
import maya.api.OpenMaya as om2

import maya_geotracker.state as state_mod
from maya_geotracker import camera_utils, tracker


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


def save_painted_mask(mask_u8: np.ndarray, out_path: str) -> bool:
    """Write an 8-bit PNG occlusion mask (255 = occluded/ignored, 0 = valid)."""
    if mask_u8 is None or mask_u8.size == 0:
        return False
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    clean = np.where(mask_u8 > 127, 255, 0).astype(np.uint8)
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
    """Zoomable/pannable 2D footage canvas with smooth brush/eraser strokes for occlusion masks."""

    maskChanged = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setMinimumSize(640, 380)

        self.base_rgb: Optional[np.ndarray] = None
        self.mask_u8: Optional[np.ndarray] = None
        self.wire_edges: np.ndarray = np.empty((0, 2, 2), dtype=np.float32)
        self.show_wireframe: bool = True

        self.brush_radius: int = 28
        self.eraser_mode: bool = False
        self.overlay_opacity: float = 0.50

        self._zoom: float = 1.0
        self._pan: QtCore.QPointF = QtCore.QPointF(0.0, 0.0)
        self._drawing: bool = False
        self._stroke_erase: bool = False
        self._panning: bool = False
        self._last_img_pt: Optional[Tuple[int, int]] = None
        self._last_mouse_pt: QtCore.QPointF = QtCore.QPointF()
        self._hover_img_pt: Optional[Tuple[float, float]] = None

        self._undo_stack: List[np.ndarray] = []
        self._max_undo: int = 25
        self._cached_qimg: Optional[QtGui.QImage] = None

    def set_frame_data(
        self,
        rgb_img: np.ndarray,
        mask_u8: np.ndarray,
        wire_edges: Optional[np.ndarray] = None,
        fit_view: bool = False,
    ) -> None:
        self.base_rgb = np.ascontiguousarray(rgb_img, dtype=np.uint8)
        self.mask_u8 = np.ascontiguousarray(mask_u8, dtype=np.uint8)
        if wire_edges is not None:
            self.wire_edges = wire_edges
        self._undo_stack.clear()
        self._rebuild_composite()
        if fit_view:
            self.fit_to_view()
        else:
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

    def fit_to_view(self) -> None:
        if self.base_rgb is None:
            return
        ih, iw = self.base_rgb.shape[:2]
        ww = max(1, self.width())
        wh = max(1, self.height())
        sc = min(float(ww) / float(iw), float(wh) / float(ih)) * 0.96
        self._zoom = max(0.05, sc)
        self._pan = QtCore.QPointF((ww - iw * self._zoom) * 0.5, (wh - ih * self._zoom) * 0.5)
        self.update()

    def _push_undo(self) -> None:
        if self.mask_u8 is None:
            return
        self._undo_stack.append(self.mask_u8.copy())
        if len(self._undo_stack) > self._max_undo:
            self._undo_stack.pop(0)

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self.mask_u8 = self._undo_stack.pop()
        self._rebuild_composite()
        self.maskChanged.emit()
        self.update()
        return True

    def _widget_to_image(self, pt: QtCore.QPointF) -> Tuple[float, float]:
        ix = (pt.x() - self._pan.x()) / max(1e-6, self._zoom)
        iy = (pt.y() - self._pan.y()) / max(1e-6, self._zoom)
        return ix, iy

    def _rebuild_composite(self) -> None:
        if self.base_rgb is None or self.mask_u8 is None:
            self._cached_qimg = None
            return
        comp = self.base_rgb.copy()
        masked = self.mask_u8 > 127
        if np.any(masked):
            a = float(np.clip(self.overlay_opacity, 0.05, 0.95))
            # Tint occluded areas vivid red-orange so painted regions pop immediately
            tint = np.array([255.0, 48.0, 48.0], dtype=np.float32)
            comp_m = comp[masked].astype(np.float32) * (1.0 - a) + tint * a
            comp[masked] = np.clip(comp_m, 0, 255).astype(np.uint8)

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
        # Keep mask strictly binary after anti-aliased stroke
        self.mask_u8[:] = np.where(self.mask_u8 > 127, 255, 0).astype(np.uint8)
        self._rebuild_composite()
        self.maskChanged.emit()
        self.update()

    def mousePressEvent(self, event):
        pos = _evt_pos(event)
        if event.button() == QtCore.Qt.MiddleButton:
            self._panning = True
            self._last_mouse_pt = pos
            event.accept()
            return
        if self.base_rgb is None or self.mask_u8 is None:
            return
        if event.button() in (QtCore.Qt.LeftButton, QtCore.Qt.RightButton):
            self._push_undo()
            self._drawing = True
            self._stroke_erase = (event.button() == QtCore.Qt.RightButton) or self.eraser_mode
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
        if self._drawing and self._last_img_pt is not None:
            ix, iy = self._hover_img_pt
            ipt = (int(round(ix)), int(round(iy)))
            self._paint_segment(self._last_img_pt, ipt, self._stroke_erase)
            self._last_img_pt = ipt
            event.accept()
            return
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.MiddleButton:
            self._panning = False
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
        self._zoom = new_zoom
        self._pan = QtCore.QPointF(pos.x() - ix * new_zoom, pos.y() - iy * new_zoom)
        self.update()
        event.accept()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(28, 28, 30))

        if self._cached_qimg is not None and self.base_rgb is not None:
            ih, iw = self.base_rgb.shape[:2]
            target_rect = QtCore.QRectF(
                self._pan.x(), self._pan.y(), iw * self._zoom, ih * self._zoom
            )
            painter.drawImage(target_rect, self._cached_qimg)

            # Optional cyan wireframe overlay of Target Mesh
            if self.show_wireframe and len(self.wire_edges) > 0:
                pen = QtGui.QPen(QtGui.QColor(60, 225, 255, 140), 1.0)
                painter.setPen(pen)
                z = self._zoom
                px, py = self._pan.x(), self._pan.y()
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

        # Brush cursor ring
        if self._hover_img_pt is not None and self.base_rgb is not None:
            hx = self._pan.x() + self._hover_img_pt[0] * self._zoom
            hy = self._pan.y() + self._hover_img_pt[1] * self._zoom
            rr = self.brush_radius * self._zoom
            ring_color = QtGui.QColor(110, 220, 255, 220) if self.eraser_mode else QtGui.QColor(255, 95, 95, 230)
            painter.setPen(QtGui.QPen(ring_color, 1.5))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawEllipse(QtCore.QPointF(hx, hy), rr, rr)

        painter.end()


class MaskPainterDialog(QtWidgets.QDialog):
    """Interactive 2D Occlusion Mask Painter window synced with Maya's active camera footage."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Maya GeoTracker — Interactive 2D Mask Painter")
        self.resize(980, 680)
        self.setWindowFlags(self.windowFlags() ^ QtCore.Qt.WindowContextHelpButtonHint)

        self.state = state_mod.GeoTrackerState.instance()
        self._dirty: bool = False
        self._current_img_size: Tuple[int, int] = (1920, 1080)
        self._mask_dir: str = get_default_mask_dir(self.state.camera_transform)

        self._build_ui()
        self._connect_signals()
        self._load_frame(self.state.current_frame(), fit_view=True)

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setSpacing(6)
        root.setContentsMargins(8, 8, 8, 8)

        # Row 1: Mode + Brush controls
        top_row = QtWidgets.QHBoxLayout()
        self.mode_static_rb = QtWidgets.QRadioButton("Static Mask (Whole Shot)")
        self.mode_seq_rb = QtWidgets.QRadioButton("Per-Frame Sequence")
        is_seq = bool(self.state.mask_2d_sequence_mode)
        self.mode_seq_rb.setChecked(is_seq)
        self.mode_static_rb.setChecked(not is_seq)
        top_row.addWidget(self.mode_static_rb)
        top_row.addWidget(self.mode_seq_rb)

        top_row.addSpacing(12)
        self.paint_btn = QtWidgets.QPushButton("Paint (LMB)")
        self.paint_btn.setCheckable(True)
        self.paint_btn.setChecked(True)
        self.erase_btn = QtWidgets.QPushButton("Erase (RMB / Tool)")
        self.erase_btn.setCheckable(True)
        top_row.addWidget(self.paint_btn)
        top_row.addWidget(self.erase_btn)

        top_row.addWidget(QtWidgets.QLabel("Brush:"))
        self.brush_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.brush_slider.setRange(2, 200)
        self.brush_slider.setValue(28)
        self.brush_slider.setFixedWidth(110)
        self.brush_lbl = QtWidgets.QLabel("28px")
        self.brush_lbl.setFixedWidth(40)
        top_row.addWidget(self.brush_slider)
        top_row.addWidget(self.brush_lbl)

        top_row.addWidget(QtWidgets.QLabel("Opacity:"))
        self.opacity_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.opacity_slider.setRange(10, 90)
        self.opacity_slider.setValue(50)
        self.opacity_slider.setFixedWidth(80)
        top_row.addWidget(self.opacity_slider)

        self.show_wire_cb = QtWidgets.QCheckBox("Mesh Wire")
        self.show_wire_cb.setChecked(True)
        self.fit_btn = QtWidgets.QPushButton("Fit")
        top_row.addWidget(self.show_wire_cb)
        top_row.addWidget(self.fit_btn)
        top_row.addStretch()
        root.addLayout(top_row)

        # Row 2: Mask Edit Operations & Frame Nav
        nav_row = QtWidgets.QHBoxLayout()
        self.undo_btn = QtWidgets.QPushButton("Undo")
        self.dilate_btn = QtWidgets.QPushButton("Dilate +4px")
        self.invert_btn = QtWidgets.QPushButton("Invert")
        self.clear_btn = QtWidgets.QPushButton("Clear")
        nav_row.addWidget(self.undo_btn)
        nav_row.addWidget(self.dilate_btn)
        nav_row.addWidget(self.invert_btn)
        nav_row.addWidget(self.clear_btn)

        nav_row.addSpacing(14)
        self.prev_btn = QtWidgets.QPushButton("< Prev")
        self.frame_spin = QtWidgets.QSpinBox()
        self.frame_spin.setRange(-100000, 100000)
        self.frame_spin.setValue(self.state.current_frame())
        self.next_btn = QtWidgets.QPushButton("Next >")
        self.copy_prev_btn = QtWidgets.QPushButton("Copy Prev")
        self.warp_next_btn = QtWidgets.QPushButton("Warp Flow -> Next")
        self.warp_next_btn.setStyleSheet("background-color: #2f5d80; color: white; font-weight: bold;")
        self.autosave_cb = QtWidgets.QCheckBox("Auto-Save on Step")
        self.autosave_cb.setChecked(True)

        nav_row.addWidget(self.prev_btn)
        nav_row.addWidget(self.frame_spin)
        nav_row.addWidget(self.next_btn)
        nav_row.addWidget(self.copy_prev_btn)
        nav_row.addWidget(self.warp_next_btn)
        nav_row.addWidget(self.autosave_cb)
        nav_row.addStretch()
        root.addLayout(nav_row)

        # Canvas
        self.canvas = MaskPaintCanvas(self)
        root.addWidget(self.canvas, 1)

        # Bottom bar
        bot_row = QtWidgets.QHBoxLayout()
        self.info_lbl = QtWidgets.QLabel(
            "LMB: Paint Occlusion (Red = Ignored) | RMB: Erase | MMB: Pan | Wheel: Zoom | Ctrl+Wheel or [ ]: Brush Size"
        )
        self.info_lbl.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        self.save_apply_btn = QtWidgets.QPushButton("Save & Apply to GeoTracker")
        self.save_apply_btn.setStyleSheet("background-color: #2d5a3c; color: white; font-weight: bold; padding: 6px 14px;")
        self.close_btn = QtWidgets.QPushButton("Close")
        bot_row.addWidget(self.info_lbl, 1)
        bot_row.addWidget(self.save_apply_btn)
        bot_row.addWidget(self.close_btn)
        root.addLayout(bot_row)

    def _connect_signals(self) -> None:
        self.paint_btn.clicked.connect(lambda: self._set_eraser(False))
        self.erase_btn.clicked.connect(lambda: self._set_eraser(True))
        self.brush_slider.valueChanged.connect(self._on_brush_changed)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        self.show_wire_cb.toggled.connect(self._on_toggle_wire)
        self.fit_btn.clicked.connect(self.canvas.fit_to_view)

        self.undo_btn.clicked.connect(self.canvas.undo)
        self.dilate_btn.clicked.connect(self._on_dilate)
        self.invert_btn.clicked.connect(self._on_invert)
        self.clear_btn.clicked.connect(self._on_clear)

        self.prev_btn.clicked.connect(lambda: self._step_frame(-1))
        self.next_btn.clicked.connect(lambda: self._step_frame(1))
        self.frame_spin.valueChanged.connect(self._on_spin_frame_changed)
        self.copy_prev_btn.clicked.connect(self._on_copy_prev)
        self.warp_next_btn.clicked.connect(self._on_warp_next)

        self.canvas.maskChanged.connect(self._mark_dirty)
        self.save_apply_btn.clicked.connect(self._on_save_and_apply)
        self.close_btn.clicked.connect(self.close)

    def _mark_dirty(self) -> None:
        self._dirty = True
        self.brush_slider.blockSignals(True)
        self.brush_slider.setValue(self.canvas.brush_radius)
        self.brush_slider.blockSignals(False)
        self.brush_lbl.setText(f"{self.canvas.brush_radius}px")

    def _set_eraser(self, erase: bool) -> None:
        self.canvas.eraser_mode = bool(erase)
        self.paint_btn.setChecked(not erase)
        self.erase_btn.setChecked(erase)

    def _on_brush_changed(self, val: int) -> None:
        self.canvas.brush_radius = int(val)
        self.brush_lbl.setText(f"{val}px")
        self.canvas.update()

    def _on_opacity_changed(self, val: int) -> None:
        self.canvas.overlay_opacity = float(val) / 100.0
        self.canvas._rebuild_composite()
        self.canvas.update()

    def _on_toggle_wire(self, checked: bool) -> None:
        self.canvas.show_wireframe = bool(checked)
        self.canvas.update()

    def _on_dilate(self) -> None:
        if self.canvas.mask_u8 is None:
            return
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self.canvas.set_mask(cv2.dilate(self.canvas.mask_u8, k))

    def _on_invert(self) -> None:
        if self.canvas.mask_u8 is None:
            return
        self.canvas.set_mask(np.where(self.canvas.mask_u8 > 127, 0, 255).astype(np.uint8))

    def _on_clear(self) -> None:
        if self.canvas.mask_u8 is None:
            return
        self.canvas.set_mask(np.zeros_like(self.canvas.mask_u8))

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
        out_path = self._current_target_mask_path(cur_f)
        if not save_painted_mask(self.canvas.mask_u8, out_path):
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

        if img_path and os.path.isfile(img_path):
            bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        else:
            bgr = None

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

        # Load existing mask for this frame (check target path first, then current state.mask_2d_path)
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

        wire_edges = project_mesh_wireframe_edges(self.state.mesh_transform, cam, iw, ih)
        self.canvas.set_frame_data(rgb, mask_u8, wire_edges=wire_edges, fit_view=fit_view)
        self._dirty = False

    def _switch_to_frame(self, new_frame: int) -> None:
        if self._dirty and self.autosave_cb.isChecked():
            self._save_current_mask(apply_to_state=True)
        cmds.currentTime(int(new_frame), edit=True)
        self.frame_spin.blockSignals(True)
        self.frame_spin.setValue(int(new_frame))
        self.frame_spin.blockSignals(False)
        self._load_frame(int(new_frame), fit_view=False)

    def _step_frame(self, delta: int) -> None:
        self._switch_to_frame(int(self.frame_spin.value()) + int(delta))

    def _on_spin_frame_changed(self, val: int) -> None:
        self._switch_to_frame(int(val))

    def _on_copy_prev(self) -> None:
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

    def _on_warp_next(self) -> None:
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
        self._save_current_mask(apply_to_state=True)
        self.info_lbl.setText(f"Warped mask F{cur_f} -> F{next_f} via Optical Flow & saved.")

    def _on_save_and_apply(self) -> None:
        out_path = self._save_current_mask(apply_to_state=True)
        if out_path:
            self.info_lbl.setText(f"Saved & Applied: {out_path}")

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_BracketLeft:
            self.brush_slider.setValue(max(2, self.brush_slider.value() - 4))
            event.accept()
            return
        if event.key() == QtCore.Qt.Key_BracketRight:
            self.brush_slider.setValue(min(200, self.brush_slider.value() + 4))
            event.accept()
            return
        if (event.modifiers() & QtCore.Qt.ControlModifier) and event.key() == QtCore.Qt.Key_Z:
            self.canvas.undo()
            event.accept()
            return
        super().keyPressEvent(event)


def show_mask_painter(parent=None) -> MaskPainterDialog:
    dlg = MaskPainterDialog(parent=parent)
    dlg.show()
    return dlg
